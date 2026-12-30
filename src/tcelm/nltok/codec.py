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
import re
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
        scope_wall_ids: Iterable[int] | None = None,
        meta: dict | None = None,
        unified_heap: bool = False,
        allow_d0: bool = False,
        contig_ranks: list[int] | None = None,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")
        self.mode = mode
        self.base_tok = base_tok
        self.v_base = base_tok.get_vocab_size()
        self.v_total = v_total
        self.window_W = window_W
        self.contig_merges = list(contig_merges or [])
        self.contig_ranks = list(contig_ranks) if contig_ranks is not None else None
        self.disc_rules = list(disc_rules or [])
        self.slot_close_id = slot_close_id
        self.gap_token_ids = list(gap_token_ids) if gap_token_ids is not None else None
        self.scope_wall_ids: set[int] = set(int(x) for x in (scope_wall_ids or ()))
        self.unified_heap = bool(unified_heap)
        self.allow_d0 = bool(allow_d0)
        self.meta = dict(meta or {})

        # Fast lookup tables
        self._contig_pair_to_rule: dict[tuple[int, int], tuple[int, int]] = {}
        self._contig_expand: dict[int, tuple[int, ...]] = {}
        for idx, (a, b, nid) in enumerate(self.contig_merges):
            rank = int(self.contig_ranks[idx]) if (self.contig_ranks is not None and idx < len(self.contig_ranks)) else idx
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

    def encode_from_base_ids(
        self,
        base_ids: list[int],
        derivation_dropout: float = 0.0,
        rng: random.Random | None = None,
        return_spans: bool = False,
    ) -> EncodedStream:
        """Encode pre-computed base BPE IDs into an EncodedStream (fast batch path)."""
        if self.unified_heap:
            return self._encode_unified_open_slot(
                base_ids,
                derivation_dropout=derivation_dropout,
                rng=rng,
                return_spans=return_spans,
            )
        c_ids = (
            _apply_contig_merges_doc(base_ids, self._contig_pair_to_rule)
            if self.contig_merges
            else base_ids
        )
        return self._encode_from_contig_ids(
            c_ids,
            n_base=len(base_ids),
            derivation_dropout=derivation_dropout,
            rng=rng,
            return_spans=return_spans,
        )

    def encode_batch(
        self,
        texts: Sequence[str],
        derivation_dropout: float = 0.0,
        rng: random.Random | None = None,
        return_spans: bool = False,
    ) -> list[EncodedStream]:
        """Batch-encode documents using Rust-accelerated base_tok.encode_batch."""
        encs = self.base_tok.encode_batch(list(texts))
        return [
            self.encode_from_base_ids(
                e.ids,
                derivation_dropout=derivation_dropout,
                rng=rng,
                return_spans=return_spans,
            )
            for e in encs
        ]

    def encode(
        self,
        text: str,
        derivation_dropout: float = 0.0,
        rng: random.Random | None = None,
        return_spans: bool = False,
    ) -> EncodedStream:
        """Encode a UTF-8 string into an EncodedStream (100% lossless)."""
        if self.unified_heap:
            return self._encode_unified_open_slot(
                self.base_tok.encode(text).ids,
                derivation_dropout=derivation_dropout,
                rng=rng,
                return_spans=return_spans,
            )
        base_ids, c_ids = self.encode_base_and_contig(text)
        return self._encode_from_contig_ids(
            c_ids,
            n_base=len(base_ids),
            derivation_dropout=derivation_dropout,
            rng=rng,
            return_spans=return_spans,
        )

    def _encode_from_contig_ids(
        self,
        c_ids: list[int],
        n_base: int,
        derivation_dropout: float = 0.0,
        rng: random.Random | None = None,
        return_spans: bool = False,
    ) -> EncodedStream:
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

        if self.scope_wall_ids:
            return self._encode_scoped(
                c_ids,
                n_base=n_base,
                derivation_dropout=derivation_dropout,
                rng=rng,
                return_spans=return_spans,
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

    def _encode_scoped(
        self,
        c_ids: list[int],
        n_base: int,
        derivation_dropout: float = 0.0,
        rng: random.Random | None = None,
        return_spans: bool = False,
    ) -> EncodedStream:
        """Deterministically partition c_ids at scope_wall_ids; encode each scope losslessly.

        Because every scope closes all nested stack frames / open slots before the wall,
        concatenating encoded scopes is 100% bijective with zero decoder changes and guarantees
        0.0% open frames across every scope/clause wall.
        """
        walls = self.scope_wall_ids
        is_nested = self.mode in ("NL1-raw", "NL1-fixed", "NL1-hybrid")
        is_nl2b = self.mode == "NL2b"

        out_tokens: list[int] = []
        out_gaps: list[int] | None = [] if is_nl2b else None
        out_spans: list[tuple[int, int, int]] | None = [] if return_spans else None
        n_disc = 0
        n_fixed = 0
        n_slot = 0
        n_cross = 0

        L = len(c_ids)
        seg_start = 0

        def _flush_segment(s0: int, s1: int) -> None:
            nonlocal n_disc, n_fixed, n_slot, n_cross
            seg_len = s1 - s0
            if seg_len <= 0:
                return
            seg = c_ids[s0:s1]
            if seg_len < 3:
                out_tokens.extend(seg)
                if out_gaps is not None:
                    out_gaps.extend([-1] * seg_len)
                return
            st = (
                self._encode_nested(
                    seg,
                    n_base=seg_len,
                    derivation_dropout=derivation_dropout,
                    rng=rng,
                    return_spans=return_spans,
                )
                if is_nested
                else self._encode_open_slot(
                    seg,
                    n_base=seg_len,
                    derivation_dropout=derivation_dropout,
                    rng=rng,
                    return_spans=return_spans,
                )
            )
            out_tokens.extend(st.tokens)
            if out_gaps is not None and st.gaps is not None:
                out_gaps.extend(st.gaps)
            n_disc += st.n_disc_matches
            n_fixed += st.n_fixed_matches
            n_slot += st.n_slot_matches
            n_cross += st.n_crossing_pairs
            if out_spans is not None and st.spans:
                for si, sj, tid in st.spans:
                    out_spans.append((si + s0, sj + s0, tid))

        for idx, cid in enumerate(c_ids):
            if cid in walls:
                _flush_segment(seg_start, idx)
                out_tokens.append(cid)
                if out_gaps is not None:
                    out_gaps.append(-1)
                seg_start = idx + 1
        _flush_segment(seg_start, L)

        return EncodedStream(
            tokens=out_tokens,
            gaps=out_gaps,
            n_base_tokens=n_base,
            n_contig_tokens=L,
            n_disc_matches=n_disc,
            n_fixed_matches=n_fixed,
            n_slot_matches=n_slot,
            n_crossing_pairs=n_cross,
            spans=out_spans,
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

    def _encode_unified_open_slot(
        self,
        base_ids: list[int],
        derivation_dropout: float = 0.0,
        rng: random.Random | None = None,
        return_spans: bool = False,
    ) -> EncodedStream:
        """Single-pass rank-ordered unified encoder executing contiguous (d=0, arity-0) and
        elastic gapped (d in {0..W} or {1..W}, arity-1) rules in exact shared MDL rank order.

        Guarantees 100% collision-free, 100% byte-exact lossless open-slot decode and strict
        0 <= k <= W gap bounds (interior contiguous merges can only shrink k, never exceed W).
        """
        n = len(base_ids)
        is_nl2b = self.mode == "NL2b"
        if n < 2 or (not self._contig_pair_to_rule and not self._gap_lookup):
            return EncodedStream(
                tokens=list(base_ids),
                gaps=[-1] * n if is_nl2b else None,
                n_base_tokens=n,
                n_contig_tokens=n,
                n_disc_matches=0,
                n_fixed_matches=0,
                n_slot_matches=0,
                n_crossing_pairs=0,
                spans=[] if return_spans else None,
            )

        W = self.window_W
        allow_d0 = self.allow_d0
        contig_lu = self._contig_pair_to_rule
        gap_lu = self._gap_lookup
        walls = self.scope_wall_ids

        vals = list(base_ids)
        prev = [i - 1 for i in range(n)]
        nxt = [i + 1 if i + 1 < n else -1 for i in range(n)]
        alive = [True] * n
        claimed = [False] * n
        pair_right: dict[int, tuple[int, int]] = {}

        # Heap entries: (rank, d_hint, i, j, va, vb, is_disc, tok_or_new_id)
        heap: list[tuple[int, int, int, int, int, int, bool, int]] = []

        def _push_from(i: int) -> None:
            if not alive[i] or claimed[i]:
                return
            va = vals[i]
            va_wall = va in walls
            cur = nxt[i]
            if cur == -1:
                return
            # d = 0 (directly adjacent node)
            if not claimed[cur]:
                vb = vals[cur]
                rc = contig_lu.get((va, vb))
                if rc is not None:
                    heapq.heappush(heap, (rc[0], 0, i, cur, va, vb, False, rc[1]))
                if allow_d0 and not va_wall and (vb not in walls):
                    re_ = gap_lu.get((va, vb))
                    if re_ is not None:
                        heapq.heappush(heap, (re_.rank, 0, i, cur, va, vb, True, re_.tok_id))
            if va_wall or not gap_lu or W <= 0:
                return
            if vals[cur] in walls:
                return
            cur = nxt[cur]
            d = 1
            while cur != -1 and d <= W:
                vb = vals[cur]
                if vb in walls:
                    break
                if not claimed[cur]:
                    re_ = gap_lu.get((va, vb))
                    if re_ is not None:
                        heapq.heappush(heap, (re_.rank, d, i, cur, va, vb, True, re_.tok_id))
                cur = nxt[cur]
                d += 1

        # Initial linear scan (builds heap directly then heapifies in O(N))
        for i in range(n - 1):
            va = vals[i]
            va_wall = va in walls
            cur = i + 1
            vb = vals[cur]
            rc = contig_lu.get((va, vb))
            if rc is not None:
                heap.append((rc[0], 0, i, cur, va, vb, False, rc[1]))
            if allow_d0 and not va_wall and (vb not in walls):
                re_ = gap_lu.get((va, vb))
                if re_ is not None:
                    heap.append((re_.rank, 0, i, cur, va, vb, True, re_.tok_id))
            if va_wall or not gap_lu or W <= 0 or (vb in walls):
                continue
            lim = min(n, i + W + 2)
            for j in range(i + 2, lim):
                vbj = vals[j]
                if vbj in walls:
                    break
                re_ = gap_lu.get((va, vbj))
                if re_ is not None:
                    heap.append((re_.rank, j - i - 1, i, j, va, vbj, True, re_.tok_id))

        if heap:
            heapq.heapify(heap)

        while heap:
            rank, _dh, i, j, va, vb, is_disc, tid = heapq.heappop(heap)
            if not alive[i] or not alive[j] or claimed[i] or claimed[j]:
                continue
            if vals[i] != va or vals[j] != vb:
                continue
            if not is_disc:
                if nxt[i] != j:
                    continue
                vals[i] = tid
                alive[j] = False
                nj = nxt[j]
                nxt[i] = nj
                if nj != -1:
                    prev[nj] = i
                # Re-scan i and up to W alive nodes to its left
                _push_from(i)
                u = prev[i]
                steps_l = 0
                while u != -1 and steps_l <= W:
                    _push_from(u)
                    u = prev[u]
                    steps_l += 1
            else:
                # Re-verify reachability within <= W alive hops & no intermediate scope wall
                cur = nxt[i]
                d_now = 0
                ok = False
                crossed_wall = (va in walls) or (vb in walls)
                while cur != -1 and d_now <= W:
                    if cur == j:
                        if (d_now == 0 and allow_d0 and not crossed_wall) or (d_now >= 1 and not crossed_wall):
                            ok = True
                        break
                    if vals[cur] in walls:
                        crossed_wall = True
                        break
                    cur = nxt[cur]
                    d_now += 1
                if not ok:
                    continue
                if derivation_dropout > 0.0 and (
                    (rng.random() if rng is not None else random.random()) < derivation_dropout
                ):
                    continue
                claimed[i] = True
                claimed[j] = True
                pair_right[i] = (j, tid)

        # Compact alive nodes into contiguous sequence for clean left-to-right open-slot emission
        alive_nodes: list[int] = []
        node_to_pos: dict[int, int] = {}
        cur = 0
        while cur != -1:
            if alive[cur]:
                node_to_pos[cur] = len(alive_nodes)
                alive_nodes.append(cur)
            cur = nxt[cur]

        L = len(alive_nodes)
        matched_pairs: list[tuple[int, int, int]] = []
        pos_pair_right: dict[int, tuple[int, int]] = {}
        for ni, (nj, tid) in pair_right.items():
            pi = node_to_pos[ni]
            pj = node_to_pos[nj]
            pos_pair_right[pi] = (pj, tid)
            matched_pairs.append((pi, pj, tid))

        n_crossing = 0
        if matched_pairs:
            sorted_p = sorted(matched_pairs)
            for idx_a, (i1, j1, _) in enumerate(sorted_p):
                for idx_b in range(idx_a + 1, len(sorted_p)):
                    i2, j2, _ = sorted_p[idx_b]
                    if i2 >= j1:
                        break
                    if j2 > j1:
                        n_crossing += 1

        emitted_claimed = [False] * L
        out_tokens: list[int] = []
        out_gaps: list[int] | None = [] if is_nl2b else None
        gap_ids = self.gap_token_ids

        for pi in range(L):
            if emitted_claimed[pi]:
                continue
            pr = pos_pair_right.get(pi)
            if pr is not None:
                pj, tok_id = pr
                k = 0
                for pm in range(pi + 1, pj):
                    if not emitted_claimed[pm]:
                        k += 1
                emitted_claimed[pi] = True
                emitted_claimed[pj] = True
                if self.mode == "NL2a":
                    assert gap_ids is not None
                    out_tokens.append(tok_id)
                    out_tokens.append(gap_ids[k])
                else:
                    assert out_gaps is not None
                    out_tokens.append(tok_id)
                    out_gaps.append(k)
            else:
                emitted_claimed[pi] = True
                out_tokens.append(vals[alive_nodes[pi]])
                if out_gaps is not None:
                    out_gaps.append(-1)

        return EncodedStream(
            tokens=out_tokens,
            gaps=out_gaps,
            n_base_tokens=n,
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
            "scope_wall_ids": sorted(self.scope_wall_ids),
            "contig_merges": self.contig_merges,
            "contig_ranks": self.contig_ranks,
            "unified_heap": self.unified_heap,
            "allow_d0": self.allow_d0,
            "disc_rules": [asdict(r) for r in self.disc_rules],
            "meta": self.meta,
            "base_tok_json": self.base_tok.to_str(),
        }
        p.write_text(json.dumps(payload, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "NLTokenizer":
        p = Path(path)
        if p.is_dir() and (p / "nltok.json").exists():
            p = p / "nltok.json"
        data = json.loads(p.read_text())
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
            scope_wall_ids=data.get("scope_wall_ids", []),
            meta=data.get("meta", {}),
            unified_heap=bool(data.get("unified_heap", False)),
            allow_d0=bool(data.get("allow_d0", False)),
            contig_ranks=data.get("contig_ranks"),
        )


# ---------------------------------------------------------------------------
# Data-Informed Scope Walls, Punctuation Guards & Vectorized Exact-MDL Engine
# ---------------------------------------------------------------------------

_BALANCED_DELIM_PAIRS: set[tuple[str, str]] = {
    ("(", ")"),
    ("[", "]"),
    ("{", "}"),
    ("<", ">"),
    ('"', '"'),
    ("'", "'"),
    ("”", "”"),
    ("“", "”"),
    ("„", "“"),
    ("«", "»"),
    ("»", "«"),
}

_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)


def _build_contig_token_strings(
    base_tok: Tokenizer,
    contig_merges: Sequence[tuple[int, int, int]],
) -> dict[int, str]:
    """Decode every base and contiguous-merged token ID to its surface UTF-8 string once."""
    v_base = base_tok.get_vocab_size()
    out: dict[int, str] = {}
    for tid in range(v_base):
        out[tid] = base_tok.decode([tid])
    for a, b, nid in contig_merges:
        out[nid] = out.get(a, "") + out.get(b, "")
    return out


def _identify_hard_clause_wall_ids(
    tok_strings: dict[int, str],
    wall_chars: str = ".!?;\n\r",
) -> set[int]:
    """Return token IDs containing hard sentence/clause terminator punctuation."""
    wset = set(wall_chars)
    return {tid for tid, s in tok_strings.items() if any(ch in wset for ch in s)}


def _identify_punct_only_ids(tok_strings: dict[int, str]) -> set[int]:
    """Return token IDs consisting exclusively of punctuation/whitespace (no alnum)."""
    return {
        tid
        for tid, s in tok_strings.items()
        if (not s) or bool(_PUNCT_ONLY_RE.match(s))
    }


def _is_balanced_delim_pair(sa: str, sb: str) -> bool:
    """True when stripped endpoints form a matched opening/closing delimiter pair."""
    a_s = sa.strip()
    b_s = sb.strip()
    if (a_s, b_s) in _BALANCED_DELIM_PAIRS:
        return True
    if a_s and b_s and (a_s[-1], b_s[0]) in _BALANCED_DELIM_PAIRS:
        return True
    return False


def _identify_entropy_wall_ids(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    base_walls: set[int],
    tok_strings: dict[int, str] | None = None,
    top_mass_frac: float = 0.06,
    min_occ: int = 40,
) -> set[int]:
    """Unsupervised data-informed phrase/clause boundary discovery via bidirectional branching entropy.

    Computes exact left-branching H(T_{i-1} | T_i = t) and right-branching H(T_{i+1} | T_i = t)
    across all valid adjacent bigrams in O(M log M), scoring each candidate by
        score(t) = min(H_left(t), H_right(t)).
    Requiring BOTH left and right branching to be high eliminates determiners (' the', ' den', ' a')
    whose left-context entropy is low while cleanly surfacing true phrase/clause separators (',',
    ' and'/' och', ' or'/' eller', ' that'/' som', ':'). Mid-word continuation tokens (starting with
    an alphanumeric char) are excluded so intra-word morphology is never broken.
    """
    walls = set(base_walls)
    if len(arr) < 100 or top_mass_frac <= 0.0:
        return walls
    a = arr[:-1]
    b = arr[1:]
    valid = (a >= 0) & (b >= 0) & (doc_ids[:-1] == doc_ids[1:])
    if not np.any(valid):
        return walls
    av = a[valid].astype(np.int64)
    bv = b[valid].astype(np.int64)

    def _branch_ent(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        keys = (src << 32) | dst
        uniq, cnts = np.unique(keys, return_counts=True)
        us = (uniq >> 32).astype(np.int32)
        ch = np.empty(len(us), dtype=bool)
        ch[0] = True
        ch[1:] = us[1:] != us[:-1]
        st = np.flatnonzero(ch)
        tids = us[st]
        tots = np.add.reduceat(cnts, st)
        tot_rep = np.repeat(tots, np.diff(np.append(st, len(us))))
        p = cnts.astype(np.float64) / tot_rep.astype(np.float64)
        h = np.add.reduceat(-p * np.log2(p), st)
        return tids, tots, h

    r_tids, r_tots, r_h = _branch_ent(av, bv)
    l_tids, _, l_h = _branch_ent(bv, av)
    l_map = dict(zip(l_tids.tolist(), l_h.tolist()))

    cands: list[tuple[float, int, int]] = []
    for tid_np, tot_np, hr_np in zip(r_tids, r_tots, r_h):
        tot = int(tot_np)
        if tot < min_occ:
            continue
        tid = int(tid_np)
        if tid in walls:
            continue
        hl = l_map.get(tid)
        if hl is None:
            continue
        if tok_strings is not None:
            s = tok_strings.get(tid, "")
            # Exclude mid-word continuation subwords (alnum-initial) and matched brackets
            if not s or s[0].isalnum() or s.strip() in ("(", ")", "[", "]", "{", "}", '"', "'", "“", "”"):
                continue
        cands.append((min(float(hr_np), float(hl)), tid, tot))

    if not cands:
        return walls
    cands.sort(key=lambda x: -x[0])
    corpus_n = float(np.sum(valid))
    mass_budget = top_mass_frac * corpus_n
    acc_mass = 0.0
    for _score, tid, tot in cands:
        walls.add(tid)
        acc_mass += float(tot)
        if acc_mass >= mass_budget:
            break
    return walls


def _apply_scope_walls_to_packed(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    wall_ids: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Turn every wall token into a -1 separator & increment scope_ids across walls."""
    if not wall_ids:
        return arr, doc_ids
    max_id = max(int(arr.max()) if len(arr) else 0, max(wall_ids)) + 1
    lut = np.zeros(max_id, dtype=bool)
    for wid in wall_ids:
        if 0 <= wid < max_id:
            lut[wid] = True
    is_wall = np.zeros(len(arr), dtype=bool)
    pos = arr >= 0
    is_wall[pos] = lut[arr[pos]]
    is_break = (arr < 0) | is_wall
    scoped_arr = arr.copy()
    scoped_arr[is_wall] = -1
    scoped_ids = np.cumsum(is_break, dtype=np.int32)
    scoped_ids[is_break] = -1
    return scoped_arr, scoped_ids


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
    """Vectorized left-to-right greedy pass replacing adjacent pairs in batch_map (exact match, O(N) C speed)."""
    if not batch_map or len(arr) < 2:
        return arr, doc_ids
    n = len(arr)
    pair_keys = np.fromiter(
        ((int(a) << 32) | int(b) for (a, b) in batch_map.keys()),
        dtype=np.int64,
        count=len(batch_map),
    )
    pair_vals = np.fromiter(batch_map.values(), dtype=np.int32, count=len(batch_map))
    order = np.argsort(pair_keys)
    pair_keys = pair_keys[order]
    pair_vals = pair_vals[order]

    a = arr[:-1]
    b = arr[1:]
    valid = (a >= 0) & (b >= 0) & (doc_ids[:-1] == doc_ids[1:])
    v_idx = np.flatnonzero(valid)
    if len(v_idx) == 0:
        return arr, doc_ids

    keys = (a[v_idx].astype(np.int64) << 32) | b[v_idx].astype(np.int64)
    pos = np.searchsorted(pair_keys, keys)
    in_bounds = pos < len(pair_keys)
    pos_c = np.minimum(pos, len(pair_keys) - 1)
    hit = in_bounds & (pair_keys[pos_c] == keys)
    if not np.any(hit):
        return arr, doc_ids

    hit_idx = v_idx[hit]
    hit_nid = pair_vals[pos_c[hit]]

    # Resolve any overlapping adjacent matches left-to-right (e.g., runs of self-pair x, x, x)
    if len(hit_idx) > 1 and np.any(hit_idx[1:] == hit_idx[:-1] + 1):
        keep_hit = np.ones(len(hit_idx), dtype=bool)
        last_taken = -2
        for k_i, pos_i in enumerate(hit_idx.tolist()):
            if pos_i == last_taken + 1:
                keep_hit[k_i] = False
            else:
                last_taken = pos_i
        hit_idx = hit_idx[keep_hit]
        hit_nid = hit_nid[keep_hit]

    out_a = arr.copy()
    out_a[hit_idx] = hit_nid
    keep_pos = np.ones(n, dtype=bool)
    keep_pos[hit_idx + 1] = False
    return out_a[keep_pos], doc_ids[keep_pos]


def _apply_batch_nested_flat(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    fixed_batch: dict[tuple[int, int, int], int],
    slot_batch: dict[tuple[int, int], int],
    W: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Collapse newly matched nested spans into a -2 non-leaf placeholder & split interior as isolated sub-segment.

    Vectorized NumPy pre-scan identifies only segments containing >=1 match; untouched segments
    are preserved in flat C arrays without Python list conversion, giving 10-30x speedup with exact parity.
    """
    if (not fixed_batch and not slot_batch) or len(arr) < 3:
        return arr, doc_ids, 0

    max_c = W if slot_batch else max((c for (_, _, c) in fixed_batch), default=0)

    # Vectorized pre-scan: find which segment IDs actually have at least one candidate match
    slot_keys = (
        np.sort(np.fromiter(((int(a) << 32) | int(b) for (a, b) in slot_batch.keys()), dtype=np.int64, count=len(slot_batch)))
        if slot_batch
        else None
    )
    fixed_by_c: dict[int, np.ndarray] = {}
    for (a, b, c) in fixed_batch.keys():
        fixed_by_c.setdefault(c, []).append((int(a) << 32) | int(b))
    fixed_keys_by_c = {c: np.sort(np.asarray(v, dtype=np.int64)) for c, v in fixed_by_c.items()}

    hit_seg_parts: list[np.ndarray] = []
    n = len(arr)
    for c in range(1, max_c + 1):
        shift = c + 1
        if n <= shift:
            break
        f_keys = fixed_keys_by_c.get(c)
        if f_keys is None and slot_keys is None:
            continue
        a = arr[:-shift]
        b = arr[shift:]
        valid = (a >= 0) & (b >= 0) & (doc_ids[:-shift] == doc_ids[shift:])
        v_idx = np.flatnonzero(valid)
        if len(v_idx) == 0:
            continue
        keys = (a[v_idx].astype(np.int64) << 32) | b[v_idx].astype(np.int64)
        hit = np.zeros(len(v_idx), dtype=bool)
        if f_keys is not None and len(f_keys) > 0:
            p = np.searchsorted(f_keys, keys)
            pc = np.minimum(p, len(f_keys) - 1)
            hit |= (p < len(f_keys)) & (f_keys[pc] == keys)
        if slot_keys is not None and len(slot_keys) > 0:
            p = np.searchsorted(slot_keys, keys)
            pc = np.minimum(p, len(slot_keys) - 1)
            hit |= (p < len(slot_keys)) & (slot_keys[pc] == keys)
        if np.any(hit):
            hit_seg_parts.append(doc_ids[v_idx[hit]])

    if not hit_seg_parts:
        return arr, doc_ids, 0

    hit_segs = np.unique(np.concatenate(hit_seg_parts))
    # Locate segment boundaries in arr (segments are contiguous runs of arr != -1)
    is_sep = arr == -1
    # Fast exact processing only for segments whose doc_id is in hit_segs
    max_did = int(doc_ids.max()) + 1 if len(doc_ids) else 1
    seg_is_hit = np.zeros(max_did, dtype=bool)
    seg_is_hit[hit_segs[hit_segs >= 0]] = True

    # Partition arr into untouched slices vs hit segments
    in_hit_mask = np.zeros(n, dtype=bool)
    pos_d = doc_ids >= 0
    in_hit_mask[pos_d] = seg_is_hit[doc_ids[pos_d]]

    # Keep all untouched segments verbatim in one vectorized slice!
    # Also keep their trailing -1 separators cleanly by keeping non-hit positions where
    # either doc_id is not hit OR separator precedes/follows untouched tokens.
    keep_untouched = ~in_hit_mask
    # Extract hit segments cleanly via boundary transitions of in_hit_mask
    padded = np.empty(n + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = in_hit_mask
    padded[-1] = False
    starts = np.flatnonzero((~padded[:-1]) & padded[1:])
    ends = np.flatnonzero(padded[:-1] & (~padded[1:]))

    rebuilt_docs: list[list[int]] = []
    total_matches = 0
    for s0, s1 in zip(starts.tolist(), ends.tolist()):
        cur = arr[s0:s1].tolist()
        if len(cur) < 3:
            rebuilt_docs.append(cur)
            continue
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
                    ai, bi = cur[i], cur[j]
                    if (ai, bi, c) in fixed_batch or (ai, bi) in slot_batch:
                        matched = True
                if matched:
                    interior = cur[i + 1 : j]
                    if len(interior) >= 3:
                        extracted.append(interior)
                    nxt_cur.append(-2)
                    total_matches += 1
                    i = j + 1
                else:
                    nxt_cur.append(cur[i])
                    i += 1
            cur = nxt_cur
        rebuilt_docs.append(cur)
        rebuilt_docs.extend(extracted)

    # Combine untouched slice (with fresh monotonic segment IDs) + rebuilt_docs
    unt_arr = arr[keep_untouched]
    unt_sep = unt_arr == -1
    # Collapse consecutive -1 separators in unt_arr
    if len(unt_arr) > 1:
        dup_sep = unt_sep[:-1] & unt_sep[1:]
        if np.any(dup_sep):
            keep_u = np.ones(len(unt_arr), dtype=bool)
            keep_u[1:] = ~dup_sep
            unt_arr = unt_arr[keep_u]
            unt_sep = unt_arr == -1
    if len(unt_arr) > 0 and unt_arr[0] == -1:
        unt_arr = unt_arr[1:]
        unt_sep = unt_arr == -1
    if len(unt_arr) > 0 and unt_arr[-1] != -1:
        unt_arr = np.append(unt_arr, np.int32(-1))
        unt_sep = unt_arr == -1

    unt_doc = np.cumsum(unt_sep, dtype=np.int32)
    unt_doc[unt_sep] = -1
    next_seg_id = int(unt_doc.max()) + 1 if len(unt_doc) > 0 else 0

    reb_arr, reb_doc = _pack_docs_to_array(rebuilt_docs)
    if len(reb_doc) > 0:
        reb_doc = np.where(reb_doc >= 0, reb_doc + next_seg_id, -1).astype(np.int32)

    if len(unt_arr) == 0:
        return reb_arr, reb_doc, total_matches
    if len(reb_arr) == 0:
        return unt_arr, unt_doc, total_matches
    return np.concatenate([unt_arr, reb_arr]), np.concatenate([unt_doc, reb_doc]), total_matches


def _apply_batch_crossing_flat(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    gap_batch: dict[tuple[int, int], int],
    W: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Vectorized pre-scan marking endpoints of newly matched crossing-capable pairs as -2."""
    if not gap_batch or len(arr) < 3:
        return arr, doc_ids, 0
    gap_keys = np.sort(
        np.fromiter(
            ((int(a) << 32) | int(b) for (a, b) in gap_batch.keys()),
            dtype=np.int64,
            count=len(gap_batch),
        )
    )
    out = arr.copy()
    n = len(out)
    total_matches = 0
    for d in range(1, W + 1):
        shift = d + 1
        if n <= shift:
            break
        a = out[:-shift]
        b = out[shift:]
        valid = (a >= 0) & (b >= 0) & (doc_ids[:-shift] == doc_ids[shift:])
        v_idx = np.flatnonzero(valid)
        if len(v_idx) == 0:
            continue
        keys = (a[v_idx].astype(np.int64) << 32) | b[v_idx].astype(np.int64)
        pos = np.searchsorted(gap_keys, keys)
        pos_c = np.minimum(pos, len(gap_keys) - 1)
        hit = (pos < len(gap_keys)) & (gap_keys[pos_c] == keys)
        if not np.any(hit):
            continue
        for i in v_idx[hit].tolist():
            j = i + shift
            if out[i] >= 0 and out[j] >= 0:
                out[i] = -2
                out[j] = -2
                total_matches += 1
    return out, doc_ids, total_matches


def _apply_batch_crossing_flat_elastic(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    clause_ids: np.ndarray,
    gap_batch: dict[tuple[int, int], int],
    W: int,
    allow_d0: bool = True,
) -> tuple[np.ndarray, int]:
    """Mark endpoints of newly matched elastic (d in 0..W or 1..W) pairs as -2.
    Uses doc_ids at d=0 and clause_ids (respecting scope walls) at d>=1."""
    if not gap_batch or len(arr) < 2:
        return arr, 0
    gap_keys = np.sort(
        np.fromiter(
            ((int(a) << 32) | int(b) for (a, b) in gap_batch.keys()),
            dtype=np.int64,
            count=len(gap_batch),
        )
    )
    out = arr.copy()
    n = len(out)
    total_matches = 0
    d_start = 0 if allow_d0 else 1
    for d in range(d_start, W + 1):
        shift = d + 1
        if n <= shift:
            break
        a = out[:-shift]
        b = out[shift:]
        if d == 0:
            valid = (a >= 0) & (b >= 0) & (doc_ids[:-1] == doc_ids[1:])
        else:
            c_a = clause_ids[:-shift]
            valid = (a >= 0) & (b >= 0) & (c_a >= 0) & (c_a == clause_ids[shift:])
        v_idx = np.flatnonzero(valid)
        if len(v_idx) == 0:
            continue
        keys = (a[v_idx].astype(np.int64) << 32) | b[v_idx].astype(np.int64)
        pos = np.searchsorted(gap_keys, keys)
        pos_c = np.minimum(pos, len(gap_keys) - 1)
        hit = (pos < len(gap_keys)) & (gap_keys[pos_c] == keys)
        if not np.any(hit):
            continue
        for i in v_idx[hit].tolist():
            j = i + shift
            if out[i] >= 0 and out[j] >= 0:
                out[i] = -2
                out[j] = -2
                total_matches += 1
    return out, total_matches


def _train_joint_elastic_stage2(
    arr: np.ndarray,
    doc_ids: np.ndarray,
    base_tok: Tokenizer,
    start_id: int,
    budget: int,
    window_W: int = 4,
    allow_d0: bool = True,
    min_split_frac: float = 0.05,
    n_rounds: int = 32,
    min_count: int = 5,
    min_pmi: float = 0.0,
    min_split_pmi: float | None = None,
    max_gap_entropy: float | None = None,
    ban_punct_pairs: bool = True,
    scope_mode: str = "punct_clause",
    clause_wall_chars: str = ".!?;\n\r",
    elastic_cap_frac: float | None = None,
) -> tuple[list[tuple[int, int, int]], list[int], list[DiscontinuousRule], set[int]]:
    """True joint round-by-round MDL competition between contiguous (d=0, arity-0) and
    elastic gapped (d in {0..W} or {1..W}, arity-1) rules with NO preset quota by default.

    Every candidate is scored in exact bits saved:
      - Contiguous (a, b):   DeltaL(c_0)                                (0 gap bits)
      - Elastic (a, □, b):   DeltaL(c_0 + c_1..W) - H_bits(d | a, b)    (exact conditional gap cost)
    """
    tok_strs: dict[int, str] = _build_contig_token_strings(base_tok, ())
    eff_wall_chars = clause_wall_chars + ",:" if scope_mode == "phrase_punct" else clause_wall_chars
    wall_ids: set[int] = (
        _identify_hard_clause_wall_ids(tok_strs, wall_chars=eff_wall_chars)
        if scope_mode in ("punct_clause", "phrase_punct", "entropy_clause")
        else set()
    )
    punct_ids: set[int] = _identify_punct_only_ids(tok_strs) if ban_punct_pairs else set()

    def _pair_allowed_elastic(a: int, b: int) -> bool:
        if a in wall_ids or b in wall_ids:
            return False
        if not ban_punct_pairs:
            return True
        if (a in punct_ids) and (b in punct_ids):
            return _is_balanced_delim_pair(tok_strs.get(a, ""), tok_strs.get(b, ""))
        return True

    def _make_clause_ids(a_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not wall_ids:
            is_break = a_arr == -1
            c_ids = np.cumsum(is_break, dtype=np.int32)
            c_ids[is_break] = -1
            return a_arr, c_ids
        max_id = max(int(a_arr.max()) if len(a_arr) else 0, max(wall_ids)) + 1
        lut = np.zeros(max_id, dtype=bool)
        for wid in wall_ids:
            if 0 <= wid < max_id:
                lut[wid] = True
        pos = a_arr >= 0
        is_wall = np.zeros(len(a_arr), dtype=bool)
        is_wall[pos] = lut[a_arr[pos]]
        # Keep -2 claimed endpoints inside the same clause so crossing/nested pairs still see each other
        is_break = (a_arr == -1) | is_wall
        c_ids = np.cumsum(is_break, dtype=np.int32)
        c_ids[is_break] = -1
        a_nw = np.where(is_wall, np.int32(-1), a_arr)
        return a_nw, c_ids

    contig_merges: list[tuple[int, int, int]] = []
    contig_ranks: list[int] = []
    disc_rules: list[DiscontinuousRule] = []
    seen_pairs: set[tuple[int, int]] = set()
    next_id = start_id
    next_rank = 0
    remaining = budget
    elastic_cap = int(round(elastic_cap_frac * budget)) if elastic_cap_frac is not None else budget
    batch_target = max(16, math.ceil(budget / max(1, n_rounds)))

    for _round in range(n_rounds * 3):
        if remaining <= 0:
            break
        valid_toks = arr[arr >= 0]
        N = float(len(valid_toks))
        if N < 100:
            break
        max_tok = int(valid_toks.max()) + 1
        unigram = np.bincount(valid_toks, minlength=max_tok).astype(np.float64)

        arr_nw, clause_ids = _make_clause_ids(arr)

        # 1. Contiguous d=0 candidates (entire document adjacency)
        a0, b0, c0 = _count_pairs_at_gap(arr, doc_ids, d=0, min_count=min_count)
        k0 = (a0.astype(np.int64) << 32) | b0.astype(np.int64) if len(c0) > 0 else np.empty(0, dtype=np.int64)

        cands: list[tuple[float, int, bool, int, int]] = []
        if len(c0) > 0:
            g0 = _mdl_gain_contig_or_fixed(c0, unigram[a0], unigram[b0], N, a0 == b0)
            keep0 = g0 > 1e-6
            if np.any(keep0):
                ak, bk, ck, gk = a0[keep0], b0[keep0], c0[keep0], g0[keep0]
                top_n = min(len(gk), max(2048, batch_target * 16))
                if len(gk) > top_n:
                    part = np.argpartition(-gk, top_n - 1)[:top_n]
                    ak, bk, ck, gk = ak[part], bk[part], ck[part], gk[part]
                for a_v, b_v, c_v, g_v in zip(ak, bk, ck, gk):
                    ai, bi = int(a_v), int(b_v)
                    if (ai, bi) in seen_pairs:
                        continue
                    cands.append((float(g_v), int(c_v), False, ai, bi))

        # 2. Elastic d in {0..W} (or {1..W}) candidates (strictly clause-scoped for d>=1)
        if len(disc_rules) < elastic_cap and window_W >= 1:
            all_k: list[np.ndarray] = []
            all_c: list[np.ndarray] = []
            for d in range(1, window_W + 1):
                ad, bd, cd = _count_pairs_at_gap(arr_nw, clause_ids, d=d, min_count=min_count)
                if len(cd) == 0:
                    continue
                all_k.append((ad.astype(np.int64) << 32) | bd.astype(np.int64))
                all_c.append(cd)
            if all_k:
                cat_k = np.concatenate(all_k)
                cat_c = np.concatenate(all_c)
                ord_k = np.argsort(cat_k, kind="mergesort")
                sk = cat_k[ord_k]
                sc = cat_c[ord_k]
                change = np.empty(len(sk), dtype=bool)
                change[0] = True
                change[1:] = sk[1:] != sk[:-1]
                starts = np.flatnonzero(change)
                uniq_k = sk[starts]
                split_c = np.add.reduceat(sc, starts).astype(np.float64)
                split_xlogx = np.add.reduceat(_xlog2x(sc.astype(np.float64)), starts)

                if allow_d0 and len(k0) > 0:
                    pos0 = np.searchsorted(k0, uniq_k)
                    pos0_c = np.minimum(pos0, len(k0) - 1)
                    hit0 = (pos0 < len(k0)) & (k0[pos0_c] == uniq_k)
                    c0_match = np.where(hit0, c0[pos0_c], 0).astype(np.float64)
                else:
                    c0_match = np.zeros(len(uniq_k), dtype=np.float64)

                tot_c = split_c + c0_match
                # Exact conditional gap entropy bits: sum_{d=0..W} c_d * log2(tot_c / c_d)
                cond_gap_bits = np.maximum(0.0, _xlog2x(tot_c) - (split_xlogx + _xlog2x(c0_match)))

                ua = (uniq_k >> 32).astype(np.int32)
                ub = (uniq_k & 0xFFFFFFFF).astype(np.int32)
                ca = unigram[ua]
                cb = unigram[ub]
                base_g = _mdl_gain_contig_or_fixed(tot_c, ca, cb, N, ua == ub)
                g_el = base_g - cond_gap_bits

                keep_e = g_el > 1e-6
                if allow_d0 and min_split_frac > 0.0:
                    keep_e = keep_e & (split_c >= min_split_frac * tot_c)
                if min_pmi > 0.0:
                    n_slots = float(window_W + (1 if allow_d0 else 0))
                    pmi = np.log2((tot_c * N) / np.maximum(ca * cb * n_slots, 1.0))
                    keep_e = keep_e & (pmi >= min_pmi)
                # Fix N1: when allow_d0=True, also gate the gapped (d >= 1) co-occurrence PMI itself
                # so predominantly adjacent pairs/contractions cannot sneak in on c0 PMI alone, and
                # high-frequency stopword pairs (e.g. 'the'...'of') with chance gapped rate are rejected.
                eff_split_pmi = float(min_pmi) if (min_split_pmi is None and allow_d0) else float(min_split_pmi or 0.0)
                if eff_split_pmi > 0.0:
                    split_pmi = np.log2((split_c * N) / np.maximum(ca * cb * float(window_W), 1.0))
                    keep_e = keep_e & (split_pmi >= eff_split_pmi)
                if max_gap_entropy is not None:
                    h_gap = cond_gap_bits / np.maximum(tot_c, 1.0)
                    keep_e = keep_e & (h_gap <= max_gap_entropy)

                if np.any(keep_e):
                    ua_k, ub_k, tc_k, gn_k = ua[keep_e], ub[keep_e], tot_c[keep_e], g_el[keep_e]
                    top_n = min(len(gn_k), max(2048, batch_target * 16))
                    if len(gn_k) > top_n:
                        part = np.argpartition(-gn_k, top_n - 1)[:top_n]
                        ua_k, ub_k, tc_k, gn_k = ua_k[part], ub_k[part], tc_k[part], gn_k[part]
                    for a_v, b_v, c_v, g_v in zip(ua_k, ub_k, tc_k, gn_k):
                        ai, bi = int(a_v), int(b_v)
                        if (ai, bi) in seen_pairs or not _pair_allowed_elastic(ai, bi):
                            continue
                        cands.append((float(g_v), int(c_v), True, ai, bi))

        if not cands:
            break

        cands.sort(key=lambda x: -x[0])
        want = min(remaining, batch_target)
        used_tokens: set[int] = set()
        contig_batch: dict[tuple[int, int], int] = {}
        elastic_batch: dict[tuple[int, int], int] = {}
        admitted = 0

        for gain, cnt, is_disc, a, b in cands:
            if (a, b) in seen_pairs or a in used_tokens or b in used_tokens:
                continue
            if is_disc and len(disc_rules) >= elastic_cap:
                continue
            used_tokens.add(a)
            used_tokens.add(b)
            seen_pairs.add((a, b))
            if is_disc:
                rule = DiscontinuousRule(
                    tok_id=next_id,
                    a=a,
                    b=b,
                    kind="gap_factored",
                    fixed_c=None,
                    rank=next_rank,
                    mdl_gain=gain,
                    train_count=cnt,
                )
                disc_rules.append(rule)
                elastic_batch[(a, b)] = next_id
            else:
                contig_merges.append((a, b, next_id))
                contig_ranks.append(next_rank)
                contig_batch[(a, b)] = next_id
                s_new = tok_strs.get(a, "") + tok_strs.get(b, "")
                tok_strs[next_id] = s_new
                if scope_mode in ("punct_clause", "phrase_punct", "entropy_clause") and any(
                    ch in eff_wall_chars for ch in s_new
                ):
                    wall_ids.add(next_id)
                if ban_punct_pairs and (a in punct_ids) and (b in punct_ids):
                    punct_ids.add(next_id)
            next_id += 1
            next_rank += 1
            remaining -= 1
            admitted += 1
            if admitted >= want:
                break

        if admitted == 0:
            break
        if contig_batch:
            arr, doc_ids = _apply_batch_contig_flat(arr, doc_ids, contig_batch)
        if elastic_batch:
            _, clause_ids_post = _make_clause_ids(arr)
            arr, _ = _apply_batch_crossing_flat_elastic(
                arr, doc_ids, clause_ids_post, elastic_batch, window_W, allow_d0=allow_d0
            )

    return contig_merges, contig_ranks, disc_rules, wall_ids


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
    min_pmi: float = 0.0,
    max_gap_entropy: float | None = None,
    ban_punct_pairs: bool = False,
    punct_ids: set[int] | None = None,
    tok_strings: dict[int, str] | None = None,
) -> list[DiscontinuousRule]:
    """Discover up to n_disc_budget discontinuous rules via multi-round exact Shannon MDL.

    Optional data-informed filters (P0.8b):
      - min_pmi         : require PMI(a, b; d) >= min_pmi bits (blocks high-freq weak pairs)
      - max_gap_entropy : for NL2b, cap per-pair conditional gap entropy H(d | a, b) <= max_gap_entropy
      - ban_punct_pairs : drop pure-punctuation pairs unless they form a balanced delimiter pair
    """
    rules: list[DiscontinuousRule] = []
    seen_keys: set[tuple] = set()
    next_id = start_id
    remaining = n_disc_budget
    batch_target = max(16, math.ceil(n_disc_budget / max(1, n_rounds)))

    # Track running counts of </slot> or <GAP=d> for exact MDL pricing
    c_slot_running = 1.0  # Laplace prior 1
    c_gap_running = np.ones(window_W + 1, dtype=np.float64)

    p_ids = punct_ids or set()
    t_strs = tok_strings or {}

    def _pair_allowed(a: int, b: int) -> bool:
        if not ban_punct_pairs:
            return True
        if (a in p_ids) and (b in p_ids):
            return _is_balanced_delim_pair(t_strs.get(a, ""), t_strs.get(b, ""))
        return True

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
                keep = gains > 0.0 if strict_mdl_filter else (cnts >= min_count)
                if min_pmi > 0.0:
                    pmi = np.log2((cnts.astype(np.float64) * N) / np.maximum(ca * cb, 1.0))
                    keep = keep & (pmi >= min_pmi)
                if not np.any(keep):
                    continue
                ak = a_ids[keep]
                bk = b_ids[keep]
                ck = cnts[keep]
                gk = gains[keep]
                top_n = min(len(gk), max(1024, batch_target * 12))
                if len(gk) > top_n:
                    part = np.argpartition(-gk, top_n - 1)[:top_n]
                    ak, bk, ck, gk = ak[part], bk[part], ck[part], gk[part]
                for a, b, c_val, g in zip(ak, bk, ck, gk):
                    ai, bi = int(a), int(b)
                    if not _pair_allowed(ai, bi):
                        continue
                    key = ("fixed", ai, bi, d)
                    if key in seen_keys:
                        continue
                    cands.append((float(g), int(c_val), "fixed", ai, bi, d))

        if mode in ("NL1-raw", "NL1-hybrid", "NL2a", "NL2b"):
            # Aggregate counts across allowed gaps per (a, b)
            d_list = (
                [d for d in range(1, window_W + 1) if d not in fixed_gaps]
                if mode == "NL1-hybrid"
                else list(range(1, window_W + 1))
            )
            if d_list:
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
                    ord_k = np.argsort(cat_k, kind="mergesort")
                    sk = cat_k[ord_k]
                    sd = cat_d[ord_k]
                    sc = cat_c[ord_k]
                    change = np.empty(len(sk), dtype=bool)
                    change[0] = True
                    change[1:] = sk[1:] != sk[:-1]
                    starts = np.flatnonzero(change)
                    uniq_k = sk[starts]
                    tot_c = np.add.reduceat(sc, starts)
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
                        base_g = _mdl_gain_contig_or_fixed(tot_c, ca, cb, N, same_ab)
                        gains = base_g - cond_gap_bits
                        kind_str = "gap_factored"
                    else:  # NL2a
                        cg_d = c_gap_running[sd]
                        sc_f = sc.astype(np.float64)
                        gap_term_each = _xlog2x(cg_d + sc_f) - _xlog2x(cg_d)
                        gap_term = np.add.reduceat(gap_term_each, starts)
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

                    if strict_mdl_filter:
                        keep = gains > 0.0
                    else:
                        keep = tot_c >= min_count
                    if min_pmi > 0.0:
                        pmi = np.log2(
                            (tot_c.astype(np.float64) * N)
                            / np.maximum(ca * cb * float(len(d_list)), 1.0)
                        )
                        keep = keep & (pmi >= min_pmi)
                    if max_gap_entropy is not None and mode == "NL2b":
                        h_gap = cond_gap_bits / np.maximum(tot_c.astype(np.float64), 1.0)
                        keep = keep & (h_gap <= max_gap_entropy)

                    if np.any(keep):
                        ua_k = ua[keep]
                        ub_k = ub[keep]
                        tc_k = tot_c[keep]
                        gn_k = gains[keep]
                        top_n = min(len(gn_k), max(1024, batch_target * 12))
                        if len(gn_k) > top_n:
                            part = np.argpartition(-gn_k, top_n - 1)[:top_n]
                            ua_k, ub_k, tc_k, gn_k = ua_k[part], ub_k[part], tc_k[part], gn_k[part]
                        for a, b, c_val, g in zip(ua_k, ub_k, tc_k, gn_k):
                            ai, bi = int(a), int(b)
                            if not _pair_allowed(ai, bi):
                                continue
                            key = (kind_str, ai, bi, None)
                            if key in seen_keys:
                                continue
                            cands.append((float(g), int(c_val), kind_str, ai, bi, None))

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
    onset: str = "late",  # "late" (0.80*V), "early" (0.15*V), "cap64k", "cap32k", "cap16k", "cap8k"
    disc_policy: str = "unified",  # "unified" | "quota" | "joint_elastic" (unconstrained joint MDL + d=0)
    disc_quota: float = 0.10,  # fraction of V_total reserved for discontinuous if quota/fallback
    fixed_gaps: tuple[int, ...] = (1, 2),
    min_count: int = 5,
    scope_mode: str = "doc",  # "doc" | "punct_clause" | "phrase_punct" | "entropy_clause"
    clause_wall_chars: str = ".!?;\n\r",
    entropy_wall_frac: float = 0.06,
    min_pmi: float = 0.0,
    min_split_pmi: float | None = None,
    max_gap_entropy: float | None = None,
    ban_punct_pairs: bool = False,
    stage2_rounds: int | None = None,
    base_tok_cache: dict[tuple[int, str], Tokenizer] | None = None,
    base_enc_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] | None = None,
    cache_key: str = "",
    v_base_override: int | None = None,
    allow_d0: bool = True,
    min_split_frac: float = 0.05,
    elastic_cap_frac: float | None = None,
) -> NLTokenizer:
    """Train any tokenizer in the Track 3C ablation ladder at strict equal V_total.

    Every auxiliary token (</slot> for NL1-raw/hybrid, <GAP=0..W> for NL2a) is
    counted strictly inside v_total!
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode: {mode}")
    if scope_mode not in ("doc", "punct_clause", "phrase_punct", "entropy_clause"):
        raise ValueError(f"Unknown scope_mode: {scope_mode}")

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
            meta={"onset": onset, "disc_policy": "none", "scope_mode": "doc"},
        )

    # Determine Stage-1 base vocab size V_base (supports small unit-test V_total >= 280 cleanly)
    usable = v_total - n_aux
    if v_base_override is not None:
        v_base = max(256, min(usable - 16, int(v_base_override)))
    elif onset == "late":
        v_base = max(256, min(usable - 16, int(round(0.80 * usable))))
    elif onset == "early":
        v_base = max(256, min(4096, usable - 16, int(round(0.15 * usable))))
    elif onset == "cap64k":
        v_base = max(256, min(65536, usable - 16, int(round(0.80 * usable))))
    elif onset == "cap32k":
        v_base = max(256, min(32768, usable - 16, int(round(0.80 * usable))))
    elif onset == "cap16k":
        v_base = max(256, min(16384, usable - 16, int(round(0.80 * usable))))
    elif onset == "cap8k":
        v_base = max(256, min(8192, usable - 16, int(round(0.80 * usable))))
    else:
        raise ValueError(f"Unknown onset: {onset}")

    stage2_budget = (v_total - n_aux) - v_base
    assert stage2_budget > 0, f"Invalid stage2_budget={stage2_budget}"

    n_c_rounds = stage2_rounds if stage2_rounds is not None else (10 if len(texts) >= 5000 or v_total >= 131072 else 20)
    n_d_rounds = stage2_rounds if stage2_rounds is not None else (10 if len(texts) >= 5000 or v_total >= 131072 else 14)

    # Train or reuse Stage-1 base tokenizer
    key = (v_base, cache_key)
    if base_tok_cache is not None and key in base_tok_cache:
        base_tok = base_tok_cache[key]
    else:
        base_tok = _train_base_bytelevel_bpe(texts, vocab_size=v_base)
        if base_tok_cache is not None:
            base_tok_cache[key] = base_tok

    # Encode training corpus with Rust-backed base tokenizer (fast batch encode + optional cache)
    if base_enc_cache is not None and key in base_enc_cache:
        arr0, doc_ids0 = base_enc_cache[key]
        arr, doc_ids = arr0.copy(), doc_ids0.copy()
    else:
        encs = base_tok.encode_batch(list(texts))
        seqs = [e.ids for e in encs]
        arr, doc_ids = _pack_docs_to_array(seqs)
        if base_enc_cache is not None:
            base_enc_cache[key] = (arr.copy(), doc_ids.copy())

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
            arr, doc_ids, start_id=next_id, n_merges=stage2_budget, n_rounds=n_c_rounds, min_count=min_count
        )
        return NLTokenizer(
            mode="B1-MW",
            base_tok=base_tok,
            v_total=v_total,
            window_W=window_W,
            contig_merges=contig_merges,
            meta={
                "onset": onset,
                "disc_policy": "unified",
                "scope_mode": "doc",
                "v_base": v_base,
                "n_contig": len(contig_merges),
            },
        )

    eff_wall_chars = clause_wall_chars + ",:" if scope_mode == "phrase_punct" else clause_wall_chars

    def _build_scope_and_filters(
        arr_cur: np.ndarray,
        doc_cur: np.ndarray,
        contig_list: Sequence[tuple[int, int, int]],
    ) -> tuple[np.ndarray, np.ndarray, set[int], set[int], dict[int, str]]:
        tok_strs = (
            _build_contig_token_strings(base_tok, contig_list)
            if (scope_mode != "doc" or ban_punct_pairs)
            else {}
        )
        walls: set[int] = set()
        if scope_mode in ("punct_clause", "phrase_punct", "entropy_clause"):
            walls = _identify_hard_clause_wall_ids(tok_strs, wall_chars=eff_wall_chars)
            if scope_mode == "entropy_clause":
                walls = _identify_entropy_wall_ids(
                    arr_cur,
                    doc_cur,
                    base_walls=walls,
                    tok_strings=tok_strs,
                    top_mass_frac=entropy_wall_frac,
                )
        p_ids = _identify_punct_only_ids(tok_strs) if ban_punct_pairs else set()
        s_arr, s_doc = _apply_scope_walls_to_packed(arr_cur, doc_cur, walls) if walls else (arr_cur, doc_cur)
        return s_arr, s_doc, walls, p_ids, tok_strs

    scope_wall_ids: set[int] = set()

    if disc_policy == "joint_elastic":
        if mode != "NL2b":
            raise ValueError(f"disc_policy='joint_elastic' requires mode='NL2b', got {mode!r}")
        n_j_rounds = stage2_rounds if stage2_rounds is not None else 32
        contig_merges, contig_ranks, disc_rules, scope_wall_ids = _train_joint_elastic_stage2(
            arr,
            doc_ids,
            base_tok=base_tok,
            start_id=next_id,
            budget=stage2_budget,
            window_W=window_W,
            allow_d0=allow_d0,
            min_split_frac=min_split_frac,
            n_rounds=n_j_rounds,
            min_count=min_count,
            min_pmi=min_pmi,
            min_split_pmi=min_split_pmi,
            max_gap_entropy=max_gap_entropy,
            ban_punct_pairs=ban_punct_pairs,
            scope_mode=scope_mode,
            clause_wall_chars=clause_wall_chars,
            elastic_cap_frac=elastic_cap_frac,
        )
        return NLTokenizer(
            mode=mode,
            base_tok=base_tok,
            v_total=v_total,
            window_W=window_W,
            contig_merges=contig_merges,
            contig_ranks=contig_ranks,
            disc_rules=disc_rules,
            slot_close_id=slot_close_id,
            gap_token_ids=gap_token_ids,
            scope_wall_ids=scope_wall_ids,
            unified_heap=True,
            allow_d0=allow_d0,
            meta={
                "onset": onset,
                "disc_policy": disc_policy,
                "allow_d0": allow_d0,
                "min_split_frac": min_split_frac,
                "elastic_cap_frac": elastic_cap_frac,
                "scope_mode": scope_mode,
                "min_pmi": min_pmi,
                "min_split_pmi": min_split_pmi,
                "max_gap_entropy": max_gap_entropy,
                "ban_punct_pairs": ban_punct_pairs,
                "n_scope_walls": len(scope_wall_ids),
                "v_base": v_base,
                "n_aux": n_aux,
                "n_contig": len(contig_merges),
                "n_disc": len(disc_rules),
                "n_fixed": 0,
                "n_slot": 0,
            },
        )

    if disc_policy == "quota":
        n_disc_budget = min(stage2_budget, max(32, int(round(disc_quota * v_total))))
        n_contig_first = stage2_budget - n_disc_budget
        contig_merges, arr_c, doc_c = (
            _train_contiguous_stage2(
                arr, doc_ids, start_id=next_id, n_merges=n_contig_first, n_rounds=n_c_rounds, min_count=min_count
            )
            if n_contig_first > 0
            else ([], arr, doc_ids)
        )
        next_id += len(contig_merges)
        s_arr, s_doc, scope_wall_ids, p_ids, tok_strs = _build_scope_and_filters(arr_c, doc_c, contig_merges)
        disc_rules = _train_discontinuous_stage2(
            s_arr,
            s_doc,
            mode=mode,
            start_id=next_id,
            n_disc_budget=n_disc_budget,
            window_W=window_W,
            fixed_gaps=fixed_gaps,
            n_rounds=n_d_rounds,
            min_count=min_count,
            strict_mdl_filter=False,
            min_pmi=min_pmi,
            max_gap_entropy=max_gap_entropy,
            ban_punct_pairs=ban_punct_pairs,
            punct_ids=p_ids,
            tok_strings=tok_strs,
        )
        next_id += len(disc_rules)
        leftover = v_total - next_id
        if leftover > 0:
            extra_contig, _, _ = _train_contiguous_stage2(
                arr_c, doc_c, start_id=next_id, n_merges=leftover, n_rounds=max(4, n_c_rounds // 2), min_count=min_count
            )
            contig_merges.extend(extra_contig)
            next_id += len(extra_contig)
            if scope_mode in ("punct_clause", "phrase_punct", "entropy_clause") and extra_contig:
                extra_strs = _build_contig_token_strings(base_tok, contig_merges)
                scope_wall_ids.update(_identify_hard_clause_wall_ids(extra_strs, wall_chars=eff_wall_chars))
    elif disc_policy == "unified":
        s_arr0, s_doc0, _, _, _ = _build_scope_and_filters(arr, doc_ids, ())
        valid_toks = arr[arr >= 0]
        N = float(len(valid_toks))
        unigram = np.bincount(valid_toks, minlength=int(valid_toks.max()) + 1).astype(np.float64)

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
            ad, bd, cd = _count_pairs_at_gap(s_arr0, s_doc0, d=d, min_count=min_count)
            if len(cd) == 0:
                continue
            ca, cb = unigram[ad], unigram[bd]
            if mode == "NL1-raw" or (mode == "NL1-hybrid" and d not in fixed_gaps):
                gd = _mdl_gain_slot(cd, ca, cb, max(1.0, 0.02 * N), ad == bd)
            elif mode == "NL2a":
                gd = _mdl_gain_slot(cd, ca, cb, max(1.0, 0.005 * N), ad == bd)
            else:
                gd = _mdl_gain_contig_or_fixed(cd, ca, cb, N, ad == bd)
                if mode == "NL2b":
                    gd = gd - cd.astype(np.float64) * 1.0
            keep = gd > 0
            if min_pmi > 0.0:
                pmi = np.log2((cd.astype(np.float64) * N) / np.maximum(ca * cb, 1.0))
                keep = keep & (pmi >= min_pmi)
            gd = gd[keep]
            if len(gd) > 0:
                disc_gains_list.append(gd)

        gd_all = np.concatenate(disc_gains_list) if disc_gains_list else np.empty(0)
        if len(gd_all) == 0:
            n_disc_target = 0
        else:
            combined = np.concatenate([g0, gd_all])
            if len(combined) <= stage2_budget:
                n_disc_target = len(gd_all)
            else:
                thresh = float(np.partition(combined, -stage2_budget)[-stage2_budget])
                n_disc_target = int(np.sum(gd_all >= thresh))
            n_disc_target = min(n_disc_target, stage2_budget // 2)

        n_contig_target = stage2_budget - n_disc_target
        contig_merges, arr_c, doc_c = (
            _train_contiguous_stage2(
                arr, doc_ids, start_id=next_id, n_merges=n_contig_target, n_rounds=n_c_rounds, min_count=min_count
            )
            if n_contig_target > 0
            else ([], arr, doc_ids)
        )
        next_id += len(contig_merges)

        s_arr, s_doc, scope_wall_ids, p_ids, tok_strs = _build_scope_and_filters(arr_c, doc_c, contig_merges)
        disc_rules = (
            _train_discontinuous_stage2(
                s_arr,
                s_doc,
                mode=mode,
                start_id=next_id,
                n_disc_budget=n_disc_target,
                window_W=window_W,
                fixed_gaps=fixed_gaps,
                n_rounds=n_d_rounds,
                min_count=min_count,
                strict_mdl_filter=True,
                min_pmi=min_pmi,
                max_gap_entropy=max_gap_entropy,
                ban_punct_pairs=ban_punct_pairs,
                punct_ids=p_ids,
                tok_strings=tok_strs,
            )
            if n_disc_target > 0
            else []
        )
        next_id += len(disc_rules)

        leftover = v_total - next_id
        if leftover > 0:
            extra_contig, _, _ = _train_contiguous_stage2(
                arr_c, doc_c, start_id=next_id, n_merges=leftover, n_rounds=max(4, n_c_rounds // 2), min_count=min_count
            )
            contig_merges.extend(extra_contig)
            next_id += len(extra_contig)
            if scope_mode in ("punct_clause", "phrase_punct", "entropy_clause") and extra_contig:
                extra_strs = _build_contig_token_strings(base_tok, contig_merges)
                scope_wall_ids.update(_identify_hard_clause_wall_ids(extra_strs, wall_chars=eff_wall_chars))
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
        scope_wall_ids=scope_wall_ids,
        meta={
            "onset": onset,
            "disc_policy": disc_policy,
            "disc_quota": disc_quota,
            "scope_mode": scope_mode,
            "min_pmi": min_pmi,
            "max_gap_entropy": max_gap_entropy,
            "ban_punct_pairs": ban_punct_pairs,
            "fixed_gaps": list(fixed_gaps),
            "n_scope_walls": len(scope_wall_ids),
            "v_base": v_base,
            "n_aux": n_aux,
            "n_contig": len(contig_merges),
            "n_disc": len(disc_rules),
            "n_fixed": sum(1 for r in disc_rules if r.kind == "fixed"),
            "n_slot": sum(1 for r in disc_rules if r.kind == "slot"),
        },
    )
