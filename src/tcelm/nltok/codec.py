"""Exact bijective non-linear / discontinuous tokenizers (Track 3C · NL-Tok).

Implements the full controlled ablation ladder at strict equal total vocab size V_total:
  - B0         : Standard regex ByteLevel BPE baseline
  - B1-MW      : Two-stage contiguous cross-whitespace BPE (SuperBPE-style mandatory control)
  - NL1-raw    : Nested 1-hole [a □ b] <interior> </slot> (no-fix ablation; -2+1+1=0 step tax)
  - NL1-fixed  : Nested zero-delimiter fixed-child-arity [a □_c b] (c in {1, 2}, Fix #1)
  - NL1-hybrid : Nested fixed-arity [a □_c b] (c in {1, 2}) + variable [a □ b] ... </slot> (c >= 3)
  - NL2a       : Crossing-capable inline [a □ b] [<GAP=k>] (collision-free open-slot, no-fix)
  - NL2b       : Crossing-capable factored (tok_id, gap_k) dual-head (collision-free open-slot, Fix #2)

All discontinuous variants guarantee 100% byte-exact lossless round-trip decode, strict
equal-V_total accounting (every </slot> and <GAP=k> token lives inside V_total), optional
stochastic derivation dropout (Fix #3 for non-prefix-consistent PBP mitigation), and exact
Shannon MDL merge scoring.
"""
from __future__ import annotations

import heapq
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

# GPT-2 / Qwen-style pre-tokenization regex (isolates words & punctuation cleanly)
GPT2_SPLIT_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

VALID_MODES = (
    "B0",
    "B1-MW",
    "NL1-raw",
    "NL1-fixed",
    "NL1-hybrid",
    "NL2a",
    "NL2b",
)


@dataclass(frozen=True)
class DiscontinuousRule:
    """A single arity-1 discontinuous token (a, □, b)."""

    tok_id: int
    a: int
    b: int
    kind: str  # "slot" | "fixed" | "gap_inline" | "gap_factored"
    fixed_c: int | None = None  # exact child-subtree count for kind == "fixed"
    rank: int = 0
    mdl_gain: float = 0.0
    train_count: int = 0


@dataclass
class EncodedStream:
    """Encoded representation of a document with exact LM-step & gap metadata."""

    tokens: list[int]  # emitted token IDs (includes </slot> for NL1-raw/hybrid, <GAP=k> for NL2a)
    gaps: list[int] | None  # for NL2b: parallel list same len as tokens (-1 for arity-0, 0..W for arity-1)
    n_base_tokens: int
    n_contig_tokens: int
    n_disc_matches: int
    n_fixed_matches: int
    n_slot_matches: int
    n_crossing_pairs: int = 0
    # Optional spans in contiguous-token coordinates (i, j, tok_id) for linguistic/PBP probes
    spans: list[tuple[int, int, int]] | None = None

    @property
    def lm_steps(self) -> int:
        return len(self.tokens)


def _xlog2x(x: np.ndarray | float) -> np.ndarray | float:
    if isinstance(x, np.ndarray):
        out = np.zeros_like(x, dtype=np.float64)
        m = x > 0
        out[m] = x[m] * np.log2(x[m])
        return out
    return float(x * math.log2(x)) if x > 0 else 0.0


def _train_base_bytelevel_bpe(
    texts: Sequence[str],
    vocab_size: int,
    min_frequency: int = 2,
) -> Tokenizer:
    """Train a Rust-backed ByteLevel BPE base tokenizer to exact vocab_size."""
    assert vocab_size >= 256, f"vocab_size must be >= 256, got {vocab_size}"
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(GPT2_SPLIT_PATTERN), behavior="isolated", invert=False
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def _apply_contig_merges_doc(
    ids: list[int],
    pair_to_rule: dict[tuple[int, int], tuple[int, int]],
) -> list[int]:
    """Apply Stage-2 contiguous merges to one doc in exact rank-priority order via linked list + heap."""
    n = len(ids)
    if n < 2 or not pair_to_rule:
        return list(ids)

    vals = list(ids)
    prev = [i - 1 for i in range(n)]
    nxt = [i + 1 if i + 1 < n else -1 for i in range(n)]
    alive = [True] * n

    heap: list[tuple[int, int, int, int]] = []
    for i in range(n - 1):
        r = pair_to_rule.get((vals[i], vals[i + 1]))
        if r is not None:
            rank, new_id = r
            heap.append((rank, i, vals[i], vals[i + 1]))
    if not heap:
        return vals
    heapq.heapify(heap)

    while heap:
        rank, i, va, vb = heapq.heappop(heap)
        if not alive[i]:
            continue
        j = nxt[i]
        if j == -1 or not alive[j] or vals[i] != va or vals[j] != vb:
            continue
        rule = pair_to_rule.get((va, vb))
        if rule is None or rule[0] != rank:
            continue
        new_id = rule[1]
        vals[i] = new_id
        alive[j] = False
        nj = nxt[j]
        nxt[i] = nj
        if nj != -1:
            prev[nj] = i
        pi = prev[i]
        if pi != -1 and alive[pi]:
            r_left = pair_to_rule.get((vals[pi], new_id))
            if r_left is not None:
                heapq.heappush(heap, (r_left[0], pi, vals[pi], new_id))
        if nj != -1 and alive[nj]:
            r_right = pair_to_rule.get((new_id, vals[nj]))
            if r_right is not None:
                heapq.heappush(heap, (r_right[0], i, new_id, vals[nj]))

    out: list[int] = []
    cur = 0
    while cur != -1:
        if alive[cur]:
            out.append(vals[cur])
        cur = nxt[cur]
    return out


class _TreeNode:
    __slots__ = ("tok", "children", "needs_close")

    def __init__(
        self,
        tok: int,
        children: list["_TreeNode"] | None = None,
        needs_close: bool = False,
    ):
        self.tok = tok
        self.children = children
        self.needs_close = needs_close

    @property
    def is_leaf(self) -> bool:
        return self.children is None


class NLTokenizer:
    """Unified tokenizer supporting B0, B1-MW, NL1-raw, NL1-fixed, NL1-hybrid, NL2a, NL2b."""

    def __init__(
        self,
        mode: str,
        base_tok: Tokenizer,
        v_total: int,
        window_W: int = 6,
        contig_merges: list[tuple[int, int, int]] | None = None,  # (a, b, new_id)
        disc_rules: list[DiscontinuousRule] | None = None,
        slot_close_id: int | None = None,
        gap_token_ids: list[int] | None = None,
        meta: dict | None = None,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")
        self.mode = mode
        self.base_tok = base_tok
        self.v_base = base_tok.get_vocab_size()
        self.v_total = v_total
        self.window_W = window_W
        self.contig_merges = list(contig_merges or [])
        self.disc_rules = list(disc_rules or [])
        self.slot_close_id = slot_close_id
        self.gap_token_ids = list(gap_token_ids) if gap_token_ids is not None else None
        self.meta = dict(meta or {})

        # Fast lookup tables
        self._contig_pair_to_rule: dict[tuple[int, int], tuple[int, int]] = {}
        self._contig_expand: dict[int, tuple[int, ...]] = {}
        for rank, (a, b, nid) in enumerate(self.contig_merges):
            self._contig_pair_to_rule[(a, b)] = (rank, nid)
            exp_a = self._contig_expand.get(a, (a,))
            exp_b = self._contig_expand.get(b, (b,))
            self._contig_expand[nid] = exp_a + exp_b

        self._disc_by_id: dict[int, DiscontinuousRule] = {}
        # Nested lookups:
        #   fixed: (a, b, c) -> rule
        #   slot : (a, b) -> rule
        # Open-slot lookups:
        #   gap  : (a, b) -> rule
        self._fixed_lookup: dict[tuple[int, int, int], DiscontinuousRule] = {}
        self._slot_lookup: dict[tuple[int, int], DiscontinuousRule] = {}
        self._gap_lookup: dict[tuple[int, int], DiscontinuousRule] = {}
        self._gap_id_to_k: dict[int, int] = {}
        if self.gap_token_ids is not None:
            for k, gid in enumerate(self.gap_token_ids):
                self._gap_id_to_k[gid] = k

        for rule in self.disc_rules:
            self._disc_by_id[rule.tok_id] = rule
            if rule.kind == "fixed":
                assert rule.fixed_c is not None
                self._fixed_lookup[(rule.a, rule.b, rule.fixed_c)] = rule
            elif rule.kind == "slot":
                self._slot_lookup[(rule.a, rule.b)] = rule
            elif rule.kind in ("gap_inline", "gap_factored"):
                self._gap_lookup[(rule.a, rule.b)] = rule
            else:
                raise ValueError(f"Unknown discontinuous rule kind: {rule.kind}")

        self._max_fixed_c = max(
            (r.fixed_c for r in self.disc_rules if r.kind == "fixed" and r.fixed_c is not None),
            default=0,
        )

    @property
    def actual_vocab_size(self) -> int:
        max_id = self.v_base - 1
        for _, _, nid in self.contig_merges:
            if nid > max_id:
                max_id = nid
        for r in self.disc_rules:
            if r.tok_id > max_id:
                max_id = r.tok_id
        if self.slot_close_id is not None and self.slot_close_id > max_id:
            max_id = self.slot_close_id
        if self.gap_token_ids:
            max_id = max(max_id, max(self.gap_token_ids))
        return max_id + 1

    def token_to_base_ids(self, tok_id: int) -> tuple[int, ...]:
        return self._contig_expand.get(tok_id, (tok_id,))

    def token_to_str(self, tok_id: int) -> str:
        """Human-readable representation of any vocab entry."""
        if self.slot_close_id is not None and tok_id == self.slot_close_id:
            return "</slot>"
        if tok_id in self._gap_id_to_k:
            return f"<GAP={self._gap_id_to_k[tok_id]}>"
        if tok_id in self._disc_by_id:
            r = self._disc_by_id[tok_id]
            sa = self.base_tok.decode(list(self.token_to_base_ids(r.a)))
            sb = self.base_tok.decode(list(self.token_to_base_ids(r.b)))
            if r.kind == "fixed":
                return f"[{sa!r} □_{r.fixed_c} {sb!r}]"
            return f"[{sa!r} □ {sb!r}]"
        return self.base_tok.decode(list(self.token_to_base_ids(tok_id)))

    def encode_base_and_contig(self, text: str) -> tuple[list[int], list[int]]:
        base_ids = self.base_tok.encode(text).ids
        if not self.contig_merges:
            return base_ids, base_ids
        c_ids = _apply_contig_merges_doc(base_ids, self._contig_pair_to_rule)
        return base_ids, c_ids

    def encode(
        self,
        text: str,
        derivation_dropout: float = 0.0,
        rng: random.Random | None = None,
        return_spans: bool = False,
    ) -> EncodedStream:
        """Encode a UTF-8 string into an EncodedStream (100% lossless)."""
        base_ids, c_ids = self.encode_base_and_contig(text)
        n_base = len(base_ids)
        n_contig = len(c_ids)

        if self.mode in ("B0", "B1-MW") or not self.disc_rules or n_contig < 3:
            gaps = [-1] * n_contig if self.mode == "NL2b" else None
            return EncodedStream(
                tokens=list(c_ids),
                gaps=gaps,
                n_base_tokens=n_base,
                n_contig_tokens=n_contig,
                n_disc_matches=0,
                n_fixed_matches=0,
                n_slot_matches=0,
                n_crossing_pairs=0,
                spans=[] if return_spans else None,
            )

        if self.mode in ("NL1-raw", "NL1-fixed", "NL1-hybrid"):
            return self._encode_nested(
                c_ids,
                n_base=n_base,
                derivation_dropout=derivation_dropout,
                rng=rng,
                return_spans=return_spans,
            )
        else:
            return self._encode_open_slot(
                c_ids,
                n_base=n_base,
                derivation_dropout=derivation_dropout,
                rng=rng,
                return_spans=return_spans,
            )

    def _encode_nested(
        self,
        c_ids: list[int],
        n_base: int,
        derivation_dropout: float = 0.0,
        rng: random.Random | None = None,
        return_spans: bool = False,
    ) -> EncodedStream:
        """Bottom-up shortest-gap-first nested tree construction -> prefix stream."""
        nodes: list[_TreeNode] = [_TreeNode(t) for t in c_ids]
        # Track original contiguous-token index of each leaf for optional span reporting
        orig_idx: list[int] = list(range(len(c_ids)))
        spans: list[tuple[int, int, int]] = []
        n_fixed = 0
        n_slot = 0

        W = self.window_W
        fixed_lu = self._fixed_lookup
        slot_lu = self._slot_lookup
        has_slot = bool(slot_lu)
        max_c = W if has_slot else min(W, self._max_fixed_c)

        # Repeat from shortest interior c = 1..max_c whenever a collapse enables a new shorter outer span!
        while True:
            made_any = False
            for c in range(1, max_c + 1):
                if len(nodes) < c + 2:
                    break
                new_nodes: list[_TreeNode] = []
                new_orig: list[int] = []
                i = 0
                L = len(nodes)
                changed_c = False
                while i < L:
                    j = i + c + 1
                    matched_rule: DiscontinuousRule | None = None
                    if j < L and nodes[i].is_leaf and nodes[j].is_leaf:
                        a, b = nodes[i].tok, nodes[j].tok
                        # Prefer zero-delimiter fixed rule over variable slot rule when both exist
                        r = fixed_lu.get((a, b, c))
                        if r is None and has_slot:
                            r = slot_lu.get((a, b))
                        if r is not None:
                            if derivation_dropout <= 0.0 or (
                                (rng.random() if rng is not None else random.random())
                                >= derivation_dropout
                            ):
                                matched_rule = r
                    if matched_rule is not None:
                        needs_close = matched_rule.kind == "slot"
                        branch = _TreeNode(
                            tok=matched_rule.tok_id,
                            children=nodes[i + 1 : j],
                            needs_close=needs_close,
                        )
                        new_nodes.append(branch)
                        new_orig.append(-1)
                        if needs_close:
                            n_slot += 1
                        else:
                            n_fixed += 1
                        if return_spans:
                            spans.append((orig_idx[i], orig_idx[j], matched_rule.tok_id))
                        changed_c = True
                        made_any = True
                        i = j + 1
                    else:
                        new_nodes.append(nodes[i])
                        new_orig.append(orig_idx[i])
                        i += 1
                nodes = new_nodes
                orig_idx = new_orig
                if changed_c:
                    break  # Restart from c=1 so newly collapsed nodes can participate in outer c=1 spans!
            if not made_any:
                break

        # Pre-order serialization
        out: list[int] = []
        close_id = self.slot_close_id

        def _emit(node: _TreeNode) -> None:
            out.append(node.tok)
            if node.children is not None:
                for ch in node.children:
                    _emit(ch)
                if node.needs_close:
                    assert close_id is not None
                    out.append(close_id)

        for root in nodes:
            _emit(root)

        return EncodedStream(
            tokens=out,
            gaps=None,
            n_base_tokens=n_base,
            n_contig_tokens=len(c_ids),
            n_disc_matches=n_fixed + n_slot,
            n_fixed_matches=n_fixed,
            n_slot_matches=n_slot,
            n_crossing_pairs=0,
            spans=spans if return_spans else None,
        )

    def _encode_open_slot(
        self,
        c_ids: list[int],
        n_base: int,
        derivation_dropout: float = 0.0,
        rng: random.Random | None = None,
        return_spans: bool = False,
    ) -> EncodedStream:
        """Collision-free open-slot encoding allowing arbitrary nested & crossing spans."""
        L = len(c_ids)
        W = self.window_W
        gap_lu = self._gap_lookup

        # Greedy shortest-gap-first matching (crossing allowed; each index used at most once)
        claimed = [False] * L
        pair_right: dict[int, tuple[int, int]] = {}  # i -> (j, tok_id)
        matched_pairs: list[tuple[int, int, int]] = []

        for d in range(1, W + 1):
            limit = L - d - 1
            for i in range(limit):
                if claimed[i]:
                    continue
                j = i + d + 1
                if claimed[j]:
                    continue
                r = gap_lu.get((c_ids[i], c_ids[j]))
                if r is not None:
                    if derivation_dropout > 0.0 and (
                        (rng.random() if rng is not None else random.random())
                        < derivation_dropout
                    ):
                        continue
                    claimed[i] = True
                    claimed[j] = True
                    pair_right[i] = (j, r.tok_id)
                    matched_pairs.append((i, j, r.tok_id))

        # Count true crossing pairs among matched_pairs (diagnostic)
        n_crossing = 0
        if matched_pairs:
            sorted_p = sorted(matched_pairs)
            # Only nearby pairs within W can cross
            for idx_a, (i1, j1, _) in enumerate(sorted_p):
                for idx_b in range(idx_a + 1, len(sorted_p)):
                    i2, j2, _ = sorted_p[idx_b]
                    if i2 >= j1:
                        break
                    if j2 > j1:
                        n_crossing += 1

        # Emit left-to-right computing exact collision-free open-slot offset k
        # k = number of positions m strictly in (i, j) NOT already claimed by an earlier emission
        emitted_claimed = [False] * L
        out_tokens: list[int] = []
        out_gaps: list[int] | None = [] if self.mode == "NL2b" else None
        gap_ids = self.gap_token_ids

        for i in range(L):
            if emitted_claimed[i]:
                continue
            pr = pair_right.get(i)
            if pr is not None:
                j, tok_id = pr
                k = 0
                for m in range(i + 1, j):
                    if not emitted_claimed[m]:
                        k += 1
                emitted_claimed[i] = True
                emitted_claimed[j] = True
                if self.mode == "NL2a":
                    assert gap_ids is not None
                    out_tokens.append(tok_id)
                    out_tokens.append(gap_ids[k])
                else:
                    assert out_gaps is not None
                    out_tokens.append(tok_id)
                    out_gaps.append(k)
            else:
                emitted_claimed[i] = True
                out_tokens.append(c_ids[i])
                if out_gaps is not None:
                    out_gaps.append(-1)

        return EncodedStream(
            tokens=out_tokens,
            gaps=out_gaps,
            n_base_tokens=n_base,
            n_contig_tokens=L,
            n_disc_matches=len(matched_pairs),
            n_fixed_matches=0,
            n_slot_matches=0,
            n_crossing_pairs=n_crossing,
            spans=matched_pairs if return_spans else None,
        )

    def decode_to_contig_ids(
        self,
        tokens: Sequence[int],
        gaps: Sequence[int] | None = None,
    ) -> tuple[list[int], dict]:
        """Decode token stream back to contiguous-token IDs + validity diagnostics."""
        if self.mode in ("B0", "B1-MW") or not self.disc_rules:
            return list(tokens), {"valid": True, "unclosed_slots": 0, "stray_closes": 0, "unfilled_holes": 0}

        if self.mode in ("NL1-raw", "NL1-fixed", "NL1-hybrid"):
            return self._decode_nested(tokens)
        return self._decode_open_slot(tokens, gaps)

    def _decode_nested(self, tokens: Sequence[int]) -> tuple[list[int], dict]:
        res: list[int] = []
        # stack elements: [closing_b_tok, remaining_children_or_None]
        stack: list[list[int | None]] = []
        stray_closes = 0
        close_id = self.slot_close_id
        disc_by_id = self._disc_by_id

        def finish_one_child() -> None:
            while stack and stack[-1][1] is not None:
                rem = int(stack[-1][1]) - 1
                stack[-1][1] = rem
                if rem == 0:
                    b_tok = int(stack.pop()[0])
                    res.append(b_tok)
                else:
                    break

        for tok in tokens:
            if close_id is not None and tok == close_id:
                if stack and stack[-1][1] is None:
                    b_tok = int(stack.pop()[0])
                    res.append(b_tok)
                    finish_one_child()
                else:
                    stray_closes += 1
            else:
                rule = disc_by_id.get(tok)
                if rule is not None:
                    res.append(rule.a)
                    stack.append([rule.b, rule.fixed_c])
                else:
                    res.append(tok)
                    finish_one_child()

        unclosed = len(stack)
        # Gracefully flush any unclosed slots on truncated free-running samples
        while stack:
            b_tok = int(stack.pop()[0])
            res.append(b_tok)

        return res, {
            "valid": (unclosed == 0 and stray_closes == 0),
            "unclosed_slots": unclosed,
            "stray_closes": stray_closes,
            "unfilled_holes": 0,
        }

    def _decode_open_slot(
        self,
        tokens: Sequence[int],
        gaps: Sequence[int] | None = None,
    ) -> tuple[list[int], dict]:
        disc_by_id = self._disc_by_id
        gap_id_to_k = self._gap_id_to_k
        out: list[int | None] = []
        cur = 0
        malformed_gap = 0

        def advance_cur() -> None:
            nonlocal cur
            while cur < len(out) and out[cur] is not None:
                cur += 1

        def set_slot(idx: int, val: int) -> None:
            if idx >= len(out):
                out.extend([None] * (idx - len(out) + 1))
            out[idx] = val

        def place_pair(a_tok: int, b_tok: int, k: int) -> None:
            nonlocal cur
            advance_cur()
            set_slot(cur, a_tok)
            cur += 1
            # Walk k empty slots strictly after a_tok, place b_tok in the (k+1)-th empty slot
            p = cur
            empty_seen = 0
            while True:
                if p >= len(out):
                    # All positions >= len(out) are empty; jump directly!
                    target = p + (k - empty_seen)
                    set_slot(target, b_tok)
                    break
                if out[p] is None:
                    if empty_seen == k:
                        out[p] = b_tok
                        break
                    empty_seen += 1
                p += 1

        if self.mode == "NL2a":
            idx = 0
            n = len(tokens)
            while idx < n:
                tok = tokens[idx]
                if tok in gap_id_to_k:
                    malformed_gap += 1
                    idx += 1
                    continue
                rule = disc_by_id.get(tok)
                if rule is not None:
                    if idx + 1 < n and tokens[idx + 1] in gap_id_to_k:
                        k = gap_id_to_k[tokens[idx + 1]]
                        idx += 2
                    else:
                        malformed_gap += 1
                        k = 0
                        idx += 1
                    place_pair(rule.a, rule.b, k)
                else:
                    advance_cur()
                    set_slot(cur, tok)
                    cur += 1
                    idx += 1
        else:
            assert gaps is not None and len(gaps) == len(tokens)
            for tok, k in zip(tokens, gaps):
                rule = disc_by_id.get(tok)
                if rule is not None:
                    if k < 0:
                        malformed_gap += 1
                        k_eff = 0
                    else:
                        k_eff = k
                    place_pair(rule.a, rule.b, k_eff)
                else:
                    advance_cur()
                    set_slot(cur, tok)
                    cur += 1

        unfilled_holes = sum(1 for x in out if x is None)
        res = [x for x in out if x is not None]
        return res, {
            "valid": (unfilled_holes == 0 and malformed_gap == 0),
            "unclosed_slots": 0,
            "stray_closes": malformed_gap,
            "unfilled_holes": unfilled_holes,
        }

    def decode(
        self,
        tokens: Sequence[int],
        gaps: Sequence[int] | None = None,
        return_diag: bool = False,
    ) -> str | tuple[str, dict]:
        c_ids, diag = self.decode_to_contig_ids(tokens, gaps)
        base_ids: list[int] = []
        expand = self._contig_expand
        for t in c_ids:
            exp = expand.get(t)
            if exp is not None:
                base_ids.extend(exp)
            else:
                base_ids.append(t)
        text = self.base_tok.decode(base_ids)
        if return_diag:
            return text, diag
        return text

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": self.mode,
            "v_total": self.v_total,
            "window_W": self.window_W,
            "slot_close_id": self.slot_close_id,
            "gap_token_ids": self.gap_token_ids,
            "contig_merges": self.contig_merges,
            "disc_rules": [asdict(r) for r in self.disc_rules],
            "meta": self.meta,
            "base_tok_json": self.base_tok.to_str(),
        }
        p.write_text(json.dumps(payload, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "NLTokenizer":
        data = json.loads(Path(path).read_text())
        base_tok = Tokenizer.from_str(data["base_tok_json"])
        rules = [DiscontinuousRule(**r) for r in data["disc_rules"]]
        contig = [tuple(x) for x in data["contig_merges"]]
        return cls(
            mode=data["mode"],
            base_tok=base_tok,
            v_total=data["v_total"],
            window_W=data["window_W"],
            contig_merges=contig,
            disc_rules=rules,
            slot_close_id=data["slot_close_id"],
            gap_token_ids=data["gap_token_ids"],
            meta=data.get("meta", {}),
        )


# ---------------------------------------------------------------------------
# Fast Vectorized Exact-MDL Stage-2 Discovery Engine
# ---------------------------------------------------------------------------


def _pack_docs_to_array(seqs: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Pack token sequences into a flat int32 array with -1 doc separators + doc_id array."""
    total = sum(len(s) + 1 for s in seqs)
    arr = np.full(total, -1, dtype=np.int32)
    doc_ids = np.full(total, -1, dtype=np.int32)
    pos = 0
    for d_idx, s in enumerate(seqs):
        L = len(s)
        if L > 0:
            arr[pos : pos + L] = s
            doc_ids[pos : pos + L] = d_idx
            pos += L + 1
    return arr[:pos], doc_ids[:pos]


def _unpack_array_to_docs(arr: np.ndarray) -> list[list[int]]:
    """Split flat array on -1 sentinels back to non-empty token lists."""
    splits = np.flatnonzero(arr == -1)
    docs: list[list[int]] = []
    start = 0
    for sp in splits:
        if sp > start:
            docs.append(arr[start:sp].tolist())
        start = int(sp) + 1
    if start < len(arr):
        docs.append(arr[start:].tolist())
    return docs


def _count_pairs_at_gap(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    d: int,
    min_count: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (a_ids, b_ids, counts) for all valid (a, b) pairs separated by gap d."""
    shift = d + 1
    if len(arr) <= shift:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, np.empty(0, dtype=np.int64)
    a = arr[:-shift]
    b = arr[shift:]
    valid = (a >= 0) & (b >= 0) & (doc_ids[:-shift] == doc_ids[shift:])
    if not np.any(valid):
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, np.empty(0, dtype=np.int64)
    av = a[valid].astype(np.int64)
    bv = b[valid].astype(np.int64)
    keys = (av << 32) | bv
    uniq, counts = np.unique(keys, return_counts=True)
    keep = counts >= min_count
    uniq = uniq[keep]
    counts = counts[keep]
    a_out = (uniq >> 32).astype(np.int32)
    b_out = (uniq & 0xFFFFFFFF).astype(np.int32)
    return a_out, b_out, counts


def _mdl_gain_contig_or_fixed(
    c: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
    N: float,
    same_ab: np.ndarray,
) -> np.ndarray:
    """Exact Shannon unigram code-length reduction (bits) when merging c pairs (a, b) -> z (-1 tok)."""
    c = c.astype(np.float64)
    ca = ca.astype(np.float64)
    cb = cb.astype(np.float64)
    # Clamp effective c so remaining counts stay >= 0 (e.g., overlapping 'aaa')
    c_eff = np.where(same_ab, np.minimum(c, np.floor(ca / 2.0)), np.minimum(c, np.minimum(ca, cb)))
    c_eff = np.maximum(c_eff, 0.0)
    term_N = _xlog2x(N) - _xlog2x(np.maximum(N - c_eff, 1.0))
    # For a == b, count drops by 2*c_eff once instead of ca-c and cb-c separately
    ca_rem = np.where(same_ab, np.maximum(ca - 2.0 * c_eff, 0.0), np.maximum(ca - c_eff, 0.0))
    cb_rem = np.maximum(cb - c_eff, 0.0)
    term_ab = np.where(
        same_ab,
        _xlog2x(ca_rem) - _xlog2x(ca),
        (_xlog2x(ca_rem) - _xlog2x(ca)) + (_xlog2x(cb_rem) - _xlog2x(cb)),
    )
    return term_N + term_ab + _xlog2x(c_eff)


def _mdl_gain_slot(
    c: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
    c_slot: float,
    same_ab: np.ndarray,
) -> np.ndarray:
    """Exact Shannon unigram code-length reduction (bits) for NL1-raw [a □ b] + </slot> (N unchanged!)."""
    c = c.astype(np.float64)
    ca = ca.astype(np.float64)
    cb = cb.astype(np.float64)
    c_eff = np.where(same_ab, np.minimum(c, np.floor(ca / 2.0)), np.minimum(c, np.minimum(ca, cb)))
    c_eff = np.maximum(c_eff, 0.0)
    ca_rem = np.where(same_ab, np.maximum(ca - 2.0 * c_eff, 0.0), np.maximum(ca - c_eff, 0.0))
    cb_rem = np.maximum(cb - c_eff, 0.0)
    term_ab = np.where(
        same_ab,
        _xlog2x(ca_rem) - _xlog2x(ca),
        (_xlog2x(ca_rem) - _xlog2x(ca)) + (_xlog2x(cb_rem) - _xlog2x(cb)),
    )
    # </slot> count increases from c_slot to c_slot + c_eff (note: N is unchanged!)
    term_slot = _xlog2x(c_slot + c_eff) - _xlog2x(c_slot)
    return term_ab + _xlog2x(c_eff) + term_slot


def _apply_batch_contig_flat(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    batch_map: dict[tuple[int, int], int],
) -> tuple[np.ndarray, np.ndarray]:
    """Single left-to-right pass replacing adjacent pairs in batch_map."""
    if not batch_map:
        return arr, doc_ids
    a_list = arr.tolist()
    d_list = doc_ids.tolist()
    n = len(a_list)
    out_a: list[int] = []
    out_d: list[int] = []
    i = 0
    while i < n:
        if i + 1 < n and d_list[i] == d_list[i + 1] and a_list[i] >= 0 and a_list[i + 1] >= 0:
            nid = batch_map.get((a_list[i], a_list[i + 1]))
            if nid is not None:
                out_a.append(nid)
                out_d.append(d_list[i])
                i += 2
                continue
        out_a.append(a_list[i])
        out_d.append(d_list[i])
        i += 1
    return np.asarray(out_a, dtype=np.int32), np.asarray(out_d, dtype=np.int32)


def _apply_batch_nested_flat(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    fixed_batch: dict[tuple[int, int, int], int],
    slot_batch: dict[tuple[int, int], int],
    W: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Collapse newly matched nested spans into a -2 non-leaf placeholder & split interior as isolated sub-segment.

    Preserves exact nested tree structure and exact child counts c for outer merges!
    """
    if not fixed_batch and not slot_batch:
        return arr, doc_ids, 0
    docs = _unpack_array_to_docs(arr)
    next_docs: list[list[int]] = []
    total_matches = 0
    max_c = W if slot_batch else max((c for (_, _, c) in fixed_batch), default=0)

    for seg in docs:
        if len(seg) < 3:
            next_docs.append(seg)
            continue
        cur = seg
        extracted: list[list[int]] = []
        for c in range(1, max_c + 1):
            if len(cur) < c + 2:
                break
            nxt_cur: list[int] = []
            i = 0
            L = len(cur)
            while i < L:
                j = i + c + 1
                matched = False
                if j < L and cur[i] >= 0 and cur[j] >= 0:
                    a, b = cur[i], cur[j]
                    if (a, b, c) in fixed_batch or (a, b) in slot_batch:
                        matched = True
                if matched:
                    # Interior becomes an isolated sub-segment (cannot cross walls)
                    interior = cur[i + 1 : j]
                    if len(interior) >= 3:
                        extracted.append(interior)
                    # Outer sees ONE collapsed non-leaf node (-2), preserving exact child count!
                    nxt_cur.append(-2)
                    total_matches += 1
                    i = j + 1
                else:
                    nxt_cur.append(cur[i])
                    i += 1
            cur = nxt_cur
        next_docs.append(cur)
        next_docs.extend(extracted)

    new_arr, new_doc = _pack_docs_to_array(next_docs)
    return new_arr, new_doc, total_matches


def _apply_batch_crossing_flat(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    gap_batch: dict[tuple[int, int], int],
    W: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Mark endpoints of newly matched crossing-capable pairs as -2 (claimed), leaving interior live."""
    if not gap_batch:
        return arr, doc_ids, 0
    a_list = arr.tolist()
    d_list = doc_ids.tolist()
    n = len(a_list)
    total_matches = 0
    for d in range(1, W + 1):
        shift = d + 1
        limit = n - shift
        for i in range(limit):
            ai = a_list[i]
            if ai < 0:
                continue
            j = i + shift
            bj = a_list[j]
            if bj < 0 or d_list[i] != d_list[j]:
                continue
            if (ai, bj) in gap_batch:
                a_list[i] = -2
                a_list[j] = -2
                total_matches += 1
    return np.asarray(a_list, dtype=np.int32), doc_ids, total_matches


def _train_contiguous_stage2(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    start_id: int,
    n_merges: int,
    n_rounds: int = 24,
    min_count: int = 5,
) -> tuple[list[tuple[int, int, int]], np.ndarray, np.ndarray]:
    """Discover up to n_merges cross-whitespace contiguous merges maximizing exact MDL gain."""
    merges: list[tuple[int, int, int]] = []
    next_id = start_id
    remaining = n_merges
    batch_target = max(16, math.ceil(n_merges / max(1, n_rounds)))

    while remaining > 0:
        valid_toks = arr[arr >= 0]
        N = float(len(valid_toks))
        if N < 100:
            break
        max_tok = int(valid_toks.max()) + 1
        unigram = np.bincount(valid_toks, minlength=max_tok).astype(np.float64)

        a_ids, b_ids, counts = _count_pairs_at_gap(arr, doc_ids, d=0, min_count=min_count)
        if len(counts) == 0:
            break
        ca = unigram[a_ids]
        cb = unigram[b_ids]
        same_ab = a_ids == b_ids
        gains = _mdl_gain_contig_or_fixed(counts, ca, cb, N, same_ab)
        pos_mask = gains > 1e-6
        if not np.any(pos_mask):
            break
        a_ids = a_ids[pos_mask]
        b_ids = b_ids[pos_mask]
        gains = gains[pos_mask]

        order = np.argsort(-gains)
        want = min(remaining, batch_target)
        used_tokens: set[int] = set()
        batch_map: dict[tuple[int, int], int] = {}
        for idx in order:
            a = int(a_ids[idx])
            b = int(b_ids[idx])
            # Disjoint endpoints within one batch avoid order conflicts
            if a in used_tokens or b in used_tokens:
                continue
            used_tokens.add(a)
            used_tokens.add(b)
            batch_map[(a, b)] = next_id
            merges.append((a, b, next_id))
            next_id += 1
            remaining -= 1
            if len(batch_map) >= want:
                break

        if not batch_map:
            break
        arr, doc_ids = _apply_batch_contig_flat(arr, doc_ids, batch_map)

    return merges, arr, doc_ids


def _train_discontinuous_stage2(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    mode: str,
    start_id: int,
    n_disc_budget: int,
    window_W: int,
    fixed_gaps: tuple[int, ...] = (1, 2),
    n_rounds: int = 16,
    min_count: int = 5,
    strict_mdl_filter: bool = True,
) -> list[DiscontinuousRule]:
    """Discover up to n_disc_budget discontinuous rules via multi-round exact Shannon MDL."""
    rules: list[DiscontinuousRule] = []
    seen_keys: set[tuple] = set()
    next_id = start_id
    remaining = n_disc_budget
    batch_target = max(16, math.ceil(n_disc_budget / max(1, n_rounds)))

    # Track running counts of </slot> or <GAP=d> for exact MDL pricing
    c_slot_running = 1.0  # Laplace prior 1
    c_gap_running = np.ones(window_W + 1, dtype=np.float64)

    for _round in range(n_rounds * 2):
        if remaining <= 0:
            break
        valid_toks = arr[arr >= 0]
        N = float(len(valid_toks))
        if N < 100:
            break
        max_tok = int(valid_toks.max()) + 1
        unigram = np.bincount(valid_toks, minlength=max_tok).astype(np.float64)

        # Gather pair counts per gap d = 1..W
        gap_tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        max_d_scan = window_W if mode != "NL1-fixed" else min(window_W, max(fixed_gaps))
        for d in range(1, max_d_scan + 1):
            gap_tables[d] = _count_pairs_at_gap(arr, doc_ids, d=d, min_count=min_count)

        # Score candidates according to mode's exact MDL objective:
        # candidate tuple: (gain, count, kind, a, b, fixed_c, gap_dist_or_None)
        cands: list[tuple[float, int, str, int, int, int | None]] = []

        if mode in ("NL1-fixed", "NL1-hybrid"):
            for d in fixed_gaps:
                if d > window_W or d not in gap_tables:
                    continue
                a_ids, b_ids, cnts = gap_tables[d]
                if len(cnts) == 0:
                    continue
                ca = unigram[a_ids]
                cb = unigram[b_ids]
                gains = _mdl_gain_contig_or_fixed(cnts, ca, cb, N, a_ids == b_ids)
                for a, b, c_val, g in zip(a_ids, b_ids, cnts, gains):
                    if strict_mdl_filter and g <= 0.0:
                        continue
                    key = ("fixed", int(a), int(b), d)
                    if key in seen_keys:
                        continue
                    cands.append((float(g), int(c_val), "fixed", int(a), int(b), d))

        if mode in ("NL1-raw", "NL1-hybrid", "NL2a", "NL2b"):
            # Aggregate counts across allowed gaps per (a, b)
            d_list = (
                [d for d in range(1, window_W + 1) if d not in fixed_gaps]
                if mode == "NL1-hybrid"
                else list(range(1, window_W + 1))
            )
            if d_list:
                # Merge per-gap counts into a dict of arrays via vectorized concatenation
                all_keys: list[np.ndarray] = []
                all_ds: list[np.ndarray] = []
                all_cnts: list[np.ndarray] = []
                for d in d_list:
                    a_ids, b_ids, cnts = gap_tables[d]
                    if len(cnts) == 0:
                        continue
                    k = (a_ids.astype(np.int64) << 32) | b_ids.astype(np.int64)
                    all_keys.append(k)
                    all_ds.append(np.full(len(cnts), d, dtype=np.int32))
                    all_cnts.append(cnts)

                if all_keys:
                    cat_k = np.concatenate(all_keys)
                    cat_d = np.concatenate(all_ds)
                    cat_c = np.concatenate(all_cnts)
                    # Sort by key to aggregate across gaps in O(M log M)
                    ord_k = np.argsort(cat_k, kind="mergesort")
                    sk = cat_k[ord_k]
                    sd = cat_d[ord_k]
                    sc = cat_c[ord_k]
                    # Group boundaries
                    change = np.empty(len(sk), dtype=bool)
                    change[0] = True
                    change[1:] = sk[1:] != sk[:-1]
                    starts = np.flatnonzero(change)
                    uniq_k = sk[starts]
                    tot_c = np.add.reduceat(sc, starts)
                    # Compute conditional gap entropy sum_d c_d log2(tot_c / c_d) per key!
                    tot_c_rep = np.repeat(tot_c, np.diff(np.append(starts, len(sk))))
                    cond_gap_bits_each = sc.astype(np.float64) * np.log2(
                        tot_c_rep.astype(np.float64) / sc.astype(np.float64)
                    )
                    cond_gap_bits = np.add.reduceat(cond_gap_bits_each, starts)

                    ua = (uniq_k >> 32).astype(np.int32)
                    ub = (uniq_k & 0xFFFFFFFF).astype(np.int32)
                    ca = unigram[ua]
                    cb = unigram[ub]
                    same_ab = ua == ub

                    if mode in ("NL1-raw", "NL1-hybrid"):
                        gains = _mdl_gain_slot(tot_c, ca, cb, c_slot_running, same_ab)
                        kind_str = "slot"
                    elif mode == "NL2b":
                        # Factored dual-head: saves 1 LM step, pays conditional gap entropy!
                        base_g = _mdl_gain_contig_or_fixed(tot_c, ca, cb, N, same_ab)
                        gains = base_g - cond_gap_bits
                        kind_str = "gap_factored"
                    else:  # NL2a: inline <GAP=d> pays global gap token cost (no step saved!)
                        # Approximate exact global gap token cost using current running counts
                        # delta_gap_cost = sum_d [(c_gap[d] + c_d) log2(c_gap[d] + c_d) - c_gap[d] log2(c_gap[d])]
                        cg_d = c_gap_running[sd]
                        sc_f = sc.astype(np.float64)
                        gap_term_each = _xlog2x(cg_d + sc_f) - _xlog2x(cg_d)
                        gap_term = np.add.reduceat(gap_term_each, starts)
                        # NL2a has N unchanged (like NL1-raw), replacing term_slot with gap_term
                        c_eff = np.where(
                            same_ab,
                            np.minimum(tot_c, np.floor(ca / 2.0)),
                            np.minimum(tot_c, np.minimum(ca, cb)),
                        ).astype(np.float64)
                        ca_rem = np.where(
                            same_ab,
                            np.maximum(ca - 2.0 * c_eff, 0.0),
                            np.maximum(ca - c_eff, 0.0),
                        )
                        cb_rem = np.maximum(cb - c_eff, 0.0)
                        term_ab = np.where(
                            same_ab,
                            _xlog2x(ca_rem) - _xlog2x(ca),
                            (_xlog2x(ca_rem) - _xlog2x(ca)) + (_xlog2x(cb_rem) - _xlog2x(cb)),
                        )
                        gains = term_ab + _xlog2x(c_eff) + gap_term
                        kind_str = "gap_inline"

                    # Pre-filter to top candidates before Python loop
                    if strict_mdl_filter:
                        keep = gains > 0.0
                    else:
                        keep = tot_c >= min_count
                    if np.any(keep):
                        ua_k = ua[keep]
                        ub_k = ub[keep]
                        tc_k = tot_c[keep]
                        gn_k = gains[keep]
                        # Take top 8 * batch_target to avoid sorting huge tails
                        top_n = min(len(gn_k), max(512, batch_target * 8))
                        if len(gn_k) > top_n:
                            part = np.argpartition(-gn_k, top_n - 1)[:top_n]
                            ua_k, ub_k, tc_k, gn_k = ua_k[part], ub_k[part], tc_k[part], gn_k[part]
                        for a, b, c_val, g in zip(ua_k, ub_k, tc_k, gn_k):
                            key = (kind_str, int(a), int(b), None)
                            if key in seen_keys:
                                continue
                            cands.append((float(g), int(c_val), kind_str, int(a), int(b), None))

        if not cands:
            break

        cands.sort(key=lambda x: -x[0])
        want = min(remaining, batch_target)
        used_tokens: set[int] = set()
        fixed_batch: dict[tuple[int, int, int], int] = {}
        slot_batch: dict[tuple[int, int], int] = {}
        gap_batch: dict[tuple[int, int], int] = {}

        admitted = 0
        for gain, cnt, kind_str, a, b, fc in cands:
            if a in used_tokens or b in used_tokens:
                continue
            used_tokens.add(a)
            used_tokens.add(b)
            seen_keys.add((kind_str, a, b, fc))
            rule = DiscontinuousRule(
                tok_id=next_id,
                a=a,
                b=b,
                kind=kind_str,
                fixed_c=fc,
                rank=len(rules),
                mdl_gain=gain,
                train_count=cnt,
            )
            rules.append(rule)
            if kind_str == "fixed":
                assert fc is not None
                fixed_batch[(a, b, fc)] = next_id
            elif kind_str == "slot":
                slot_batch[(a, b)] = next_id
                c_slot_running += cnt
            else:
                gap_batch[(a, b)] = next_id
                c_gap_running[1:] += cnt / max(1, window_W)
            next_id += 1
            remaining -= 1
            admitted += 1
            if admitted >= want:
                break

        if admitted == 0:
            break

        if mode in ("NL1-raw", "NL1-fixed", "NL1-hybrid"):
            arr, doc_ids, _ = _apply_batch_nested_flat(arr, doc_ids, fixed_batch, slot_batch, window_W)
        else:
            arr, doc_ids, _ = _apply_batch_crossing_flat(arr, doc_ids, gap_batch, window_W)

    return rules


def train_nl_tokenizer(
    texts: Sequence[str],
    mode: str,
    v_total: int = 32768,
    window_W: int = 6,
    onset: str = "late",  # "late" (0.80 * V) or "early" (0.15 * V)
    disc_policy: str = "unified",  # "unified" (contig+disc compete) or "quota"
    disc_quota: float = 0.10,  # fraction of V_total reserved for discontinuous if quota/fallback
    fixed_gaps: tuple[int, ...] = (1, 2),
    min_count: int = 5,
    base_tok_cache: dict[tuple[int, str], Tokenizer] | None = None,
    cache_key: str = "",
) -> NLTokenizer:
    """Train any tokenizer in the Track 3C ablation ladder at strict equal V_total.

    Every auxiliary token (</slot> for NL1-raw/hybrid, <GAP=0..W> for NL2a) is
    counted strictly inside v_total!
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode: {mode}")

    # Aux tokens subtracted strictly from v_total budget (M24)
    n_aux = 0
    if mode in ("NL1-raw", "NL1-hybrid"):
        n_aux = 1  # </slot>
    elif mode == "NL2a":
        n_aux = window_W + 1  # <GAP=0..W>

    if mode == "B0":
        key = (v_total, cache_key)
        if base_tok_cache is not None and key in base_tok_cache:
            base_tok = base_tok_cache[key]
        else:
            base_tok = _train_base_bytelevel_bpe(texts, vocab_size=v_total)
            if base_tok_cache is not None:
                base_tok_cache[key] = base_tok
        return NLTokenizer(
            mode="B0",
            base_tok=base_tok,
            v_total=v_total,
            window_W=window_W,
            meta={"onset": onset, "disc_policy": "none"},
        )

    # Determine Stage-1 base vocab size V_base (supports small unit-test V_total >= 280 cleanly)
    usable = v_total - n_aux
    if onset == "late":
        v_base = max(256, min(usable - 16, int(round(0.80 * usable))))
    elif onset == "early":
        v_base = max(256, min(4096, usable - 16, int(round(0.15 * usable))))
    else:
        raise ValueError(f"Unknown onset: {onset}")

    stage2_budget = (v_total - n_aux) - v_base
    assert stage2_budget > 0, f"Invalid stage2_budget={stage2_budget}"

    # Train or reuse Stage-1 base tokenizer
    key = (v_base, cache_key)
    if base_tok_cache is not None and key in base_tok_cache:
        base_tok = base_tok_cache[key]
    else:
        base_tok = _train_base_bytelevel_bpe(texts, vocab_size=v_base)
        if base_tok_cache is not None:
            base_tok_cache[key] = base_tok

    # Encode training corpus with Rust-backed base tokenizer (fast batch encode)
    encs = base_tok.encode_batch(list(texts))
    seqs = [e.ids for e in encs]
    arr, doc_ids = _pack_docs_to_array(seqs)

    # Assign auxiliary token IDs immediately after v_base (so all IDs < v_total!)
    next_id = v_base
    slot_close_id: int | None = None
    gap_token_ids: list[int] | None = None
    if mode in ("NL1-raw", "NL1-hybrid"):
        slot_close_id = next_id
        next_id += 1
    elif mode == "NL2a":
        gap_token_ids = list(range(next_id, next_id + window_W + 1))
        next_id += window_W + 1

    if mode == "B1-MW":
        contig_merges, _, _ = _train_contiguous_stage2(
            arr, doc_ids, start_id=next_id, n_merges=stage2_budget, min_count=min_count
        )
        return NLTokenizer(
            mode="B1-MW",
            base_tok=base_tok,
            v_total=v_total,
            window_W=window_W,
            contig_merges=contig_merges,
            meta={"onset": onset, "v_base": v_base, "n_contig": len(contig_merges)},
        )

    # For discontinuous modes:
    #   - If disc_policy == "quota": reserve n_disc = int(disc_quota * v_total), give rest to contig
    #   - If disc_policy == "unified": run a competitive MDL budget split!
    #     Specifically, let contiguous merges take half of stage2 first if onset=="early" (or
    #     compute exact MDL distribution across d=0 and d=1..W to pick exact unified share),
    #     then top up any unused MDL-positive discontinuous slots with contiguous merges so
    #     every tokenizer uses the FULL v_total budget fairly!
    if disc_policy == "quota":
        n_disc_budget = min(stage2_budget, max(32, int(round(disc_quota * v_total))))
        n_contig_first = stage2_budget - n_disc_budget
        contig_merges, arr_c, doc_c = (
            _train_contiguous_stage2(
                arr, doc_ids, start_id=next_id, n_merges=n_contig_first, min_count=min_count
            )
            if n_contig_first > 0
            else ([], arr, doc_ids)
        )
        next_id += len(contig_merges)
        disc_rules = _train_discontinuous_stage2(
            arr_c,
            doc_c,
            mode=mode,
            start_id=next_id,
            n_disc_budget=n_disc_budget,
            window_W=window_W,
            fixed_gaps=fixed_gaps,
            min_count=min_count,
            strict_mdl_filter=False,  # Quota mode fills its reserved slots even if low-gain (ablation)
        )
        next_id += len(disc_rules)
    elif disc_policy == "unified":
        # Unified MDL competition:
        # 1) Measure top-K exact MDL gains for d=0 vs d=1..W on the current corpus to split
        #    stage2_budget cleanly by true competitive MDL share!
        #    For onset=="early", allow an initial contiguous pass only if d=0 beats d=1..W,
        #    otherwise let discontinuous rules take their true MDL-winning share first, and
        #    allocate remaining slots to contiguous merges up to v_total.
        valid_toks = arr[arr >= 0]
        N = float(len(valid_toks))
        unigram = np.bincount(valid_toks, minlength=int(valid_toks.max()) + 1).astype(np.float64)

        # Sample top MDL scores from d=0 and d=1..W to find competitive MDL share
        a0, b0, c0 = _count_pairs_at_gap(arr, doc_ids, d=0, min_count=min_count)
        g0 = (
            _mdl_gain_contig_or_fixed(c0, unigram[a0], unigram[b0], N, a0 == b0)
            if len(c0) > 0
            else np.empty(0)
        )
        g0 = g0[g0 > 0]

        disc_gains_list: list[np.ndarray] = []
        scan_ds = fixed_gaps if mode == "NL1-fixed" else tuple(range(1, window_W + 1))
        for d in scan_ds:
            if d > window_W:
                continue
            ad, bd, cd = _count_pairs_at_gap(arr, doc_ids, d=d, min_count=min_count)
            if len(cd) == 0:
                continue
            ca, cb = unigram[ad], unigram[bd]
            if mode == "NL1-raw" or (mode == "NL1-hybrid" and d not in fixed_gaps):
                gd = _mdl_gain_slot(cd, ca, cb, max(1.0, 0.02 * N), ad == bd)
            elif mode == "NL2a":
                gd = _mdl_gain_slot(cd, ca, cb, max(1.0, 0.005 * N), ad == bd)
            else:
                # NL1-fixed or NL2b (conservatively subtract ~1 bit for NL2b gap entropy in initial estimate)
                gd = _mdl_gain_contig_or_fixed(cd, ca, cb, N, ad == bd)
                if mode == "NL2b":
                    gd = gd - cd.astype(np.float64) * 1.0
            gd = gd[gd > 0]
            if len(gd) > 0:
                disc_gains_list.append(gd)

        gd_all = np.concatenate(disc_gains_list) if disc_gains_list else np.empty(0)
        # Find threshold at stage2_budget-th largest gain across union(g0, gd_all)
        if len(gd_all) == 0:
            n_disc_target = 0
        else:
            combined = np.concatenate([g0, gd_all])
            if len(combined) <= stage2_budget:
                n_disc_target = len(gd_all)
            else:
                thresh = float(np.partition(combined, -stage2_budget)[-stage2_budget])
                n_disc_target = int(np.sum(gd_all >= thresh))
            # Cap at 50% of stage2_budget so contiguous phrases still get capacity
            n_disc_target = min(n_disc_target, stage2_budget // 2)

        n_contig_target = stage2_budget - n_disc_target
        contig_merges, arr_c, doc_c = (
            _train_contiguous_stage2(
                arr, doc_ids, start_id=next_id, n_merges=n_contig_target, min_count=min_count
            )
            if n_contig_target > 0
            else ([], arr, doc_ids)
        )
        next_id += len(contig_merges)

        disc_rules = (
            _train_discontinuous_stage2(
                arr_c,
                doc_c,
                mode=mode,
                start_id=next_id,
                n_disc_budget=n_disc_target,
                window_W=window_W,
                fixed_gaps=fixed_gaps,
                min_count=min_count,
                strict_mdl_filter=True,
            )
            if n_disc_target > 0
            else []
        )
        next_id += len(disc_rules)

        # If strict MDL admitted fewer discontinuous rules than target (e.g., NL1-raw/NL2a!),
        # return unused vocab slots to contiguous merges so total vocab stays matched at V_total!
        leftover = (v_total - next_id)
        if leftover > 0:
            extra_contig, _, _ = _train_contiguous_stage2(
                arr_c, doc_c, start_id=next_id, n_merges=leftover, min_count=min_count
            )
            contig_merges.extend(extra_contig)
            next_id += len(extra_contig)
    else:
        raise ValueError(f"Unknown disc_policy: {disc_policy}")

    return NLTokenizer(
        mode=mode,
        base_tok=base_tok,
        v_total=v_total,
        window_W=window_W,
        contig_merges=contig_merges,
        disc_rules=disc_rules,
        slot_close_id=slot_close_id,
        gap_token_ids=gap_token_ids,
        meta={
            "onset": onset,
            "disc_policy": disc_policy,
            "disc_quota": disc_quota,
            "v_base": v_base,
            "n_aux": n_aux,
            "n_contig": len(contig_merges),
            "n_disc": len(disc_rules),
            "n_fixed": sum(1 for r in disc_rules if r.kind == "fixed"),
            "n_slot": sum(1 for r in disc_rules if r.kind == "slot"),
        },
    )
