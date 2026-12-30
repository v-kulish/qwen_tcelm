"""Rigorous CPU evaluation metrics for Track 3C (P0.8 Non-Linear Tokenizer Gate).

Covers all six preregistered metric families in docs/prereg/phase0_addendum_p08_nltok.md:
  1. 100% byte-exact lossless round-trip verification
  2. True sequence compression (bytes / LM step, counting </slot> and <GAP=k>)
  3. Held-out unigram H_1 & interpolated bigram H_2 cross-entropy (bits/byte),
     strictly adding conditional gap cross-entropy -log2 P(k | tok) for NL2b
  4. Vocabulary utilization & Rényi efficiency (alpha = 2.5)
  5. Prompt-Boundary Problem (PBP) random prefix-cut audit
  6. Domain-specific gold discontinuous alignment (UD treebanks, Semitic fertility/roots, Code)
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

from .codec import EncodedStream, NLTokenizer


def compute_renyi_efficiency(counts: Counter[int], alpha: float = 2.5) -> float:
    """Rényi efficiency H_alpha(p) / log2(|V_active|) (Zouhar et al., ACL 2023)."""
    total = sum(counts.values())
    k = len(counts)
    if total == 0 or k <= 1:
        return 0.0
    probs = np.fromiter(counts.values(), dtype=np.float64) / float(total)
    h_alpha = float(np.log2(np.sum(probs ** alpha)) / (1.0 - alpha))
    return h_alpha / math.log2(k)


def compute_ngram_bpb(
    train_streams: Sequence[EncodedStream],
    test_streams: Sequence[EncodedStream],
    test_utf8_bytes: int,
    v_total: int,
    window_W: int,
    mode: str,
    bigram_discount: float = 0.75,
    unigram_alpha: float = 0.05,
) -> dict[str, float]:
    """Fit unigram, Abs-Discounted, Witten-Bell, & Kneser-Ney bigram LMs on train; score test in bpb.

    Uses a fast vectorized NumPy bigram index so V = 512k on 64-100 MB runs in ~1-2 seconds
    with low RAM, while computing:
      - h1_total_bpb   : Unigram MDL bpb (zero V^2 sparsity)
      - h2_total_bpb   : Absolute-discounted bigram (D = 0.75, exact match with P0.8 v1)
      - h2_wb_total_bpb: Witten-Bell adaptive-backoff bigram (lambda = T(u)/(c(u)+T(u)))
      - h2_kn_total_bpb: True Kneser-Ney continuation-probability bigram (gold-standard non-neural LM)

    For NL2b, strictly adds Dirichlet-smoothed conditional gap cross-entropy
      -log2 P_train(k | tok)
    to ALL four code-length metrics (M24 exact accounting!).
    """
    BOS = v_total + 1  # non-negative sentinel so bit-packing stays unsigned/positive
    v_alloc = max(v_total + 4, BOS + 2)

    # Pack train bigrams (prev, curr) into flat int64 keys
    n_train = sum(len(st.tokens) for st in train_streams)
    train_prev = np.empty(n_train, dtype=np.int64)
    train_curr = np.empty(n_train, dtype=np.int64)
    pos = 0
    gap_cond: dict[int, Counter[int]] = defaultdict(Counter)
    gap_global: Counter[int] = Counter()
    gap_total = 0

    for st in train_streams:
        toks = st.tokens
        L = len(toks)
        if L == 0:
            continue
        arr_t = np.asarray(toks, dtype=np.int64)
        train_curr[pos : pos + L] = arr_t
        train_prev[pos] = BOS
        if L > 1:
            train_prev[pos + 1 : pos + L] = arr_t[:-1]
        pos += L
        if mode == "NL2b" and st.gaps is not None:
            for t, g in zip(toks, st.gaps):
                if g >= 0:
                    gap_cond[t][g] += 1
                    gap_global[g] += 1
                    gap_total += 1

    max_seen = int(train_curr.max()) + 1 if n_train > 0 else 0
    if max_seen >= v_alloc:
        v_alloc = max_seen + 4
        # Re-encode BOS if any token collided (should never happen since ids < v_total)

    uni_counts = np.bincount(train_curr, minlength=v_alloc).astype(np.float64)
    ctx_totals = np.bincount(train_prev, minlength=v_alloc).astype(np.float64)

    # Sorted unique bigram keys & counts
    tr_keys = (train_prev << 32) | train_curr
    bi_keys, bi_cnts = np.unique(tr_keys, return_counts=True)
    bi_prev = (bi_keys >> 32).astype(np.int64)
    bi_curr = (bi_keys & 0xFFFFFFFF).astype(np.int64)

    # T(u) = number of unique continuations after prev u; N_{1+}(., w) = unique predecessors of w
    ctx_unique = np.bincount(bi_prev, minlength=v_alloc).astype(np.float64)
    cont_counts = np.bincount(bi_curr, minlength=v_alloc).astype(np.float64)
    total_bi_types = float(len(bi_keys))

    denom_uni = float(n_train) + unigram_alpha * float(v_total)
    p_uni_arr = (uni_counts + unigram_alpha) / max(denom_uni, 1.0)
    # Kneser-Ney continuation backoff (smoothed slightly with unigram for zero-count vocab items)
    denom_kn = total_bi_types + unigram_alpha * float(v_total)
    p_kn_arr = (cont_counts + unigram_alpha) / max(denom_kn, 1.0)

    # Pack test bigrams for fast vectorized lookup via np.searchsorted!
    n_test = sum(len(st.tokens) for st in test_streams)
    test_prev = np.empty(n_test, dtype=np.int64)
    test_curr = np.empty(n_test, dtype=np.int64)
    tpos = 0
    bits_gap = 0.0
    test_disc = 0
    n_gap_bins = window_W + 1
    gap_prior_denom = gap_total + n_gap_bins

    for st in test_streams:
        toks = st.tokens
        L = len(toks)
        if L == 0:
            continue
        arr_t = np.asarray(toks, dtype=np.int64)
        test_curr[tpos : tpos + L] = arr_t
        test_prev[tpos] = BOS
        if L > 1:
            test_prev[tpos + 1 : tpos + L] = arr_t[:-1]
        tpos += L
        if mode == "NL2b" and st.gaps is not None:
            for t, g in zip(toks, st.gaps):
                if g >= 0:
                    test_disc += 1
                    p_g_glob = (gap_global.get(g, 0) + 1.0) / gap_prior_denom
                    gc_t = gap_cond.get(t)
                    if gc_t:
                        n_t = sum(gc_t.values())
                        p_g = (gc_t.get(g, 0) + 2.0 * p_g_glob) / (n_t + 2.0)
                    else:
                        p_g = p_g_glob
                    bits_gap += -math.log2(max(p_g, 1e-12))

    if n_test == 0:
        return {
            "h1_tok_bpb": 0.0,
            "h2_tok_bpb": 0.0,
            "h2_wb_tok_bpb": 0.0,
            "h2_kn_tok_bpb": 0.0,
            "gap_cond_bpb": 0.0,
            "h1_total_bpb": 0.0,
            "h2_total_bpb": 0.0,
            "h2_wb_total_bpb": 0.0,
            "h2_kn_total_bpb": 0.0,
            "mean_gap_bits_per_disc": 0.0,
            "test_steps": 0,
            "bigram_hit_rate": 0.0,
        }

    # Ensure test IDs fit lookup arrays
    safe_curr = np.minimum(test_curr, v_alloc - 1)
    safe_prev = np.minimum(test_prev, v_alloc - 1)
    pu = p_uni_arr[safe_curr]
    pkn = p_kn_arr[safe_curr]
    ct = ctx_totals[safe_prev]
    nu = ctx_unique[safe_prev]

    # Exact lookup of c_bi(prev, curr) in sorted bi_keys
    te_keys = (test_prev << 32) | test_curr
    if len(bi_keys) > 0:
        idx = np.searchsorted(bi_keys, te_keys)
        in_bounds = idx < len(bi_keys)
        idx_clamped = np.minimum(idx, len(bi_keys) - 1)
        matched = in_bounds & (bi_keys[idx_clamped] == te_keys)
        c_bi = np.where(matched, bi_cnts[idx_clamped], 0).astype(np.float64)
    else:
        matched = np.zeros(n_test, dtype=bool)
        c_bi = np.zeros(n_test, dtype=np.float64)

    has_ctx = ct > 0.0
    ct_safe = np.where(has_ctx, ct, 1.0)

    # 1) Absolute-discounted bigram with unigram backoff (exact P0.8 v1 formula)
    lam_abs = (bigram_discount * nu) / ct_safe
    pb_abs = np.where(
        has_ctx,
        np.maximum(c_bi - bigram_discount, 0.0) / ct_safe + lam_abs * pu,
        pu,
    )

    # 2) Witten-Bell adaptive-backoff bigram
    wb_denom = ct_safe + nu
    pb_wb = np.where(
        has_ctx,
        (c_bi + nu * pu) / np.maximum(wb_denom, 1.0),
        pu,
    )

    # 3) Kneser-Ney continuation-probability bigram
    pb_kn = np.where(
        has_ctx,
        np.maximum(c_bi - bigram_discount, 0.0) / ct_safe + lam_abs * pkn,
        pkn,
    )

    bits_h1_tok = float(np.sum(-np.log2(np.maximum(pu, 1e-12))))
    bits_h2_tok = float(np.sum(-np.log2(np.maximum(pb_abs, 1e-12))))
    bits_h2_wb_tok = float(np.sum(-np.log2(np.maximum(pb_wb, 1e-12))))
    bits_h2_kn_tok = float(np.sum(-np.log2(np.maximum(pb_kn, 1e-12))))

    b = max(1, test_utf8_bytes)
    return {
        "h1_tok_bpb": bits_h1_tok / b,
        "h2_tok_bpb": bits_h2_tok / b,
        "h2_wb_tok_bpb": bits_h2_wb_tok / b,
        "h2_kn_tok_bpb": bits_h2_kn_tok / b,
        "gap_cond_bpb": bits_gap / b,
        "h1_total_bpb": (bits_h1_tok + bits_gap) / b,
        "h2_total_bpb": (bits_h2_tok + bits_gap) / b,
        "h2_wb_total_bpb": (bits_h2_wb_tok + bits_gap) / b,
        "h2_kn_total_bpb": (bits_h2_kn_tok + bits_gap) / b,
        "mean_gap_bits_per_disc": (bits_gap / test_disc) if test_disc > 0 else 0.0,
        "test_steps": n_test,
        "bigram_hit_rate": float(np.mean(matched)),
    }


def compute_pbp_audit(
    tok: NLTokenizer,
    test_docs: Sequence[str],
    n_cuts: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Prompt-Boundary Problem (PBP) audit across random UTF-8 character-aligned prefix cuts.

    Measures:
      - pbp_mismatch_rate: fraction of prefix cuts where encode(x[:p]) != prefix of encode(x)
        covering x[:p] (quantifies non-prefix-consistency!)
      - pbp_open_frame_rate: fraction of cuts landing strictly inside an open discontinuous span
      - pbp_mean_rewrite_tokens: mean number of trailing tokens rewritten when full doc is seen
    """
    rng = random.Random(seed)
    # Sample short-to-medium slices (<= 400 chars) so 1,000 cuts run in < 1 second
    eligible = [d[:400] for d in test_docs if len(d) >= 40]
    if not eligible:
        return {"pbp_mismatch_rate": 0.0, "pbp_open_frame_rate": 0.0, "pbp_mean_rewrite_tokens": 0.0}

    mismatches = 0
    open_frames = 0
    rewrite_sum = 0
    total_checked = 0

    # Pre-cache full encodings for sampled docs
    sample_docs = [eligible[rng.randrange(len(eligible))] for _ in range(min(n_cuts, len(eligible) * 4))]
    # Group cuts per unique doc snippet for speed
    by_doc: dict[str, list[int]] = defaultdict(list)
    for _ in range(n_cuts):
        d = eligible[rng.randrange(len(eligible))]
        cut = rng.randint(15, len(d) - 10)
        by_doc[d].append(cut)

    for d, cuts in by_doc.items():
        full_enc = tok.encode(d, return_spans=True)
        full_c_ids, _ = tok.decode_to_contig_ids(full_enc.tokens, full_enc.gaps)
        # Map each contiguous token index -> end char offset in d
        c_end_chars: list[int] = []
        acc_str = ""
        for cid in full_c_ids:
            acc_str += tok.base_tok.decode(list(tok.token_to_base_ids(cid)))
            c_end_chars.append(len(acc_str))
        spans = full_enc.spans or []

        for cut in cuts:
            pref = d[:cut]
            pref_enc = tok.encode(pref)
            # Check if pref_enc.tokens is a prefix of full_enc.tokens
            pt = pref_enc.tokens
            ft = full_enc.tokens
            # Find longest common prefix
            lcp = 0
            lim = min(len(pt), len(ft))
            while lcp < lim and pt[lcp] == ft[lcp]:
                lcp += 1
            if lcp < len(pt):
                mismatches += 1
                rewrite_sum += len(pt) - lcp

            # Check if cut lands strictly inside any discontinuous span (orig_i < cut_tok <= orig_j)
            # Locate contiguous token index containing char `cut`
            tok_pos = 0
            while tok_pos < len(c_end_chars) and c_end_chars[tok_pos] < cut:
                tok_pos += 1
            inside = any(i < tok_pos <= j for (i, j, _) in spans)
            if inside:
                open_frames += 1
            total_checked += 1

    # Also audit clause/sentence-boundary cuts ('. ', '! ', '? ', '\n') to verify scope walls!
    clause_open = 0
    clause_total = 0
    clause_pat = re.compile(r"[.!?\n]")
    for d in eligible[: min(200, len(eligible))]:
        matches = [m.end() for m in clause_pat.finditer(d) if 10 <= m.end() <= len(d) - 5]
        if not matches:
            continue
        full_enc = tok.encode(d, return_spans=True)
        full_c_ids, _ = tok.decode_to_contig_ids(full_enc.tokens, full_enc.gaps)
        c_end_chars: list[int] = []
        acc_str = ""
        for cid in full_c_ids:
            acc_str += tok.base_tok.decode(list(tok.token_to_base_ids(cid)))
            c_end_chars.append(len(acc_str))
        spans = full_enc.spans or []
        for cut in matches[:3]:
            tok_pos = 0
            while tok_pos < len(c_end_chars) and c_end_chars[tok_pos] < cut:
                tok_pos += 1
            if any(i < tok_pos <= j for (i, j, _) in spans):
                clause_open += 1
            clause_total += 1

    denom = max(1, total_checked)
    return {
        "pbp_cuts": total_checked,
        "pbp_mismatch_rate": mismatches / denom,
        "pbp_open_frame_rate": open_frames / denom,
        "pbp_clause_open_frame_rate": clause_open / max(1, clause_total),
        "pbp_mean_rewrite_tokens": rewrite_sum / denom,
    }


# ---------------------------------------------------------------------------
# Gold Linguistic & Structural Probes (UD Treebanks, Semitic Roots, Code)
# ---------------------------------------------------------------------------


def parse_conllu_sentences(conllu_path: Path, max_sents: int = 1500) -> list[dict]:
    """Parse Universal Dependencies .conllu test file into surface text + token/dep records."""
    sents: list[dict] = []
    cur_text: str | None = None
    cur_tokens: list[dict] = []

    with conllu_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# text = "):
                cur_text = line[len("# text = ") :]
            elif not line:
                if cur_text and cur_tokens:
                    sents.append({"text": cur_text, "tokens": cur_tokens})
                    if len(sents) >= max_sents:
                        break
                cur_text = None
                cur_tokens = []
            elif not line.startswith("#"):
                parts = line.split("\t")
                if len(parts) < 8 or "-" in parts[0] or "." in parts[0]:
                    continue
                cur_tokens.append(
                    {
                        "id": int(parts[0]),
                        "form": parts[1],
                        "lemma": parts[2],
                        "upos": parts[3],
                        "feats": parts[5],
                        "head": int(parts[6]) if parts[6].isdigit() else 0,
                        "deprel": parts[7],
                    }
                )
    return sents


def _locate_word_char_spans(text: str, words: list[str]) -> list[tuple[int, int] | None]:
    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for w in words:
        idx = text.find(w, cursor)
        if idx == -1:
            spans.append(None)
        else:
            spans.append((idx, idx + len(w)))
            cursor = idx + len(w)
    return spans


def evaluate_ud_discontinuous_alignment(
    tok: NLTokenizer,
    conllu_path: Path,
    lang: str,
    max_sents: int = 1000,
) -> dict[str, float]:
    """Measure exact discontinuous linguistic capture on Universal Dependencies test sentences."""
    if not conllu_path.exists():
        return {}
    sents = parse_conllu_sentences(conllu_path, max_sents=max_sents)
    if not sents:
        return {}

    gold_pairs_total = 0
    gold_pairs_captured_disc = 0
    gold_pairs_captured_contig = 0
    by_phenom: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # [total, disc, contig]

    # Semitic/morphological fertility & root-sharing metrics
    total_words = 0
    total_lm_steps = 0
    lemma_to_forms: dict[str, set[str]] = defaultdict(set)
    lemma_to_disc_toks: dict[str, Counter[int]] = defaultdict(Counter)

    for sent in sents:
        text = sent["text"]
        words = sent["tokens"]
        forms = [w["form"] for w in words]
        char_spans = _locate_word_char_spans(text, forms)
        id_to_idx = {w["id"]: idx for idx, w in enumerate(words)}

        # Encode sentence & map decoded contiguous token index -> char span in `text`
        enc = tok.encode(text, return_spans=True)
        c_ids, _ = tok.decode_to_contig_ids(enc.tokens, enc.gaps)
        total_words += len(words)
        total_lm_steps += enc.lm_steps

        c_char_spans: list[tuple[int, int]] = []
        pos = 0
        for cid in c_ids:
            piece = tok.base_tok.decode(list(tok.token_to_base_ids(cid)))
            c_char_spans.append((pos, pos + len(piece)))
            pos += len(piece)

        disc_spans = enc.spans or []
        # Precompute char spans of each discontinuous pair's left & right pieces
        disc_char_pairs: list[tuple[tuple[int, int], tuple[int, int], int]] = []
        for i, j, tid in disc_spans:
            if i < len(c_char_spans) and j < len(c_char_spans):
                disc_char_pairs.append((c_char_spans[i], c_char_spans[j], tid))

        # Track lemma -> discontinuous tokens overlapping that word (for AR/HE root-sharing)
        if lang in ("AR", "HE", "SV"):
            for idx, w in enumerate(words):
                cs = char_spans[idx]
                if cs is None or w["upos"] in ("PUNCT", "NUM", "SYM") or len(w["form"]) < 3:
                    continue
                lem = w["lemma"]
                if lem and lem != "_":
                    lemma_to_forms[lem].add(w["form"])
                    for (a_cs, b_cs, tid) in disc_char_pairs:
                        # Both pieces lie inside (or overlap) the same word span!
                        if a_cs[0] >= cs[0] - 1 and b_cs[1] <= cs[1] + 1:
                            lemma_to_disc_toks[lem][tid] += 1

        # Extract gold discontinuous syntactic pairs depending on language
        sent_gold: list[tuple[str, int, int]] = []  # (phenom, idx1, idx2)
        for idx, w in enumerate(words):
            h_idx = id_to_idx.get(w["head"])
            if h_idx is None:
                continue
            lo, hi = (idx, h_idx) if idx < h_idx else (h_idx, idx)
            dist = hi - lo
            rel = w["deprel"].split(":")[0]
            full_rel = w["deprel"]

            # 1) Split phrasal / particle / separable verbs (EN, SV, DE)
            if full_rel == "compound:prt" and dist >= 2:
                sent_gold.append(("split_particle_verb", lo, hi))
            # 2) Swedish double definiteness: det ("den/det/de") ... Definite=Def noun with >=1 intervening word
            elif lang == "SV" and rel == "det" and dist >= 2:
                head_w = words[h_idx]
                if "Definite=Def" in head_w["feats"] and w["form"].lower() in ("den", "det", "de"):
                    sent_gold.append(("sv_double_def", lo, hi))
            # 3) German Satzklammer: aux/modal ... verb with >= 2 intervening words
            elif lang == "DE" and rel == "aux" and dist >= 3:
                sent_gold.append(("de_satzklammer", lo, hi))
            # 4) Correlatives / paired punctuation across >= 2 words
            elif full_rel == "cc" and dist >= 3 and w["form"].lower() in ("nor", "eller", "noch", "but", "utan"):
                sent_gold.append(("correlative", lo, hi))

        for phenom, i1, i2 in sent_gold:
            cs1, cs2 = char_spans[i1], char_spans[i2]
            if cs1 is None or cs2 is None:
                continue
            gold_pairs_total += 1
            by_phenom[phenom][0] += 1
            # Check if any discontinuous token overlaps BOTH word 1 (with left piece) and word 2 (with right piece)
            hit_disc = any(
                (a_cs[0] < cs1[1] and a_cs[1] > cs1[0])
                and (b_cs[0] < cs2[1] and b_cs[1] > cs2[0])
                for (a_cs, b_cs, _) in disc_char_pairs
            )
            # Check if a single contiguous token covers both words (sanity check for B1-MW)
            hit_contig = any(c_lo <= cs1[0] and c_hi >= cs2[1] for (c_lo, c_hi) in c_char_spans)
            if hit_disc:
                gold_pairs_captured_disc += 1
                by_phenom[phenom][1] += 1
            if hit_contig:
                gold_pairs_captured_contig += 1
                by_phenom[phenom][2] += 1

    # Compute intra-word root/lemma discontinuous sharing across multi-form lemmas
    multi_form_lemmas = [lem for lem, fset in lemma_to_forms.items() if len(fset) >= 2]
    lemmas_with_shared_disc = sum(
        1
        for lem in multi_form_lemmas
        if any(cnt >= 2 for cnt in lemma_to_disc_toks[lem].values())
    )

    out: dict[str, float] = {
        "ud_sents": len(sents),
        "ud_steps_per_word": total_lm_steps / max(1, total_words),
        "ud_gold_disc_pairs": gold_pairs_total,
        "ud_disc_capture_rate": gold_pairs_captured_disc / max(1, gold_pairs_total),
        "ud_contig_capture_rate": gold_pairs_captured_contig / max(1, gold_pairs_total),
        "ud_multi_form_lemmas": len(multi_form_lemmas),
        "ud_intra_word_lemma_disc_share_rate": (
            lemmas_with_shared_disc / max(1, len(multi_form_lemmas))
        ),
    }
    for ph, (tot, d_hit, c_hit) in by_phenom.items():
        out[f"ud_{ph}_n"] = tot
        out[f"ud_{ph}_disc_rate"] = d_hit / max(1, tot)
    return out


_CODE_PAIR_PATTERNS = [
    ("parens", re.compile(r"\(([^()\n]{2,40})\)")),
    ("brackets", re.compile(r"\[([^\[\]\n]{2,40})\]")),
    ("html_tag", re.compile(r"<([a-zA-Z][a-zA-Z0-9]{0,12})[^>]{0,40}>([^<\n]{1,40})</\1>")),
    ("def_colon", re.compile(r"\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\([^)\n]{0,40}\):")),
]


def evaluate_code_delimiter_alignment(
    tok: NLTokenizer,
    test_docs: Sequence[str],
    max_docs: int = 200,
) -> dict[str, float]:
    """Measure exact capture rate on paired code/HTML delimiters & structural frames."""
    total_pairs = 0
    disc_hits = 0
    contig_hits = 0

    for doc in test_docs[:max_docs]:
        snippet = doc[:4000]
        enc = tok.encode(snippet, return_spans=True)
        c_ids, _ = tok.decode_to_contig_ids(enc.tokens, enc.gaps)

        c_char_spans: list[tuple[int, int]] = []
        pos = 0
        for cid in c_ids:
            piece = tok.base_tok.decode(list(tok.token_to_base_ids(cid)))
            c_char_spans.append((pos, pos + len(piece)))
            pos += len(piece)

        disc_char_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for i, j, _ in enc.spans or []:
            if i < len(c_char_spans) and j < len(c_char_spans):
                disc_char_pairs.append((c_char_spans[i], c_char_spans[j]))

        for name, pat in _CODE_PAIR_PATTERNS:
            for m in pat.finditer(snippet):
                s0, s1 = m.start(), m.end()
                if name == "html_tag":
                    # Opening '<tag' and closing '</tag>'
                    left_span = (s0, s0 + len(m.group(1)) + 2)
                    right_span = (s1 - len(m.group(1)) - 3, s1)
                elif name == "def_colon":
                    left_span = (s0, s0 + 3)
                    right_span = (s1 - 1, s1)
                else:
                    left_span = (s0, s0 + 1)
                    right_span = (s1 - 1, s1)

                total_pairs += 1
                hit_d = any(
                    (a_cs[0] < left_span[1] and a_cs[1] > left_span[0])
                    and (b_cs[0] < right_span[1] and b_cs[1] > right_span[0])
                    for (a_cs, b_cs) in disc_char_pairs
                )
                hit_c = any(c_lo <= left_span[0] and c_hi >= right_span[1] for (c_lo, c_hi) in c_char_spans)
                if hit_d:
                    disc_hits += 1
                if hit_c:
                    contig_hits += 1

    return {
        "code_gold_pairs": total_pairs,
        "code_disc_capture_rate": disc_hits / max(1, total_pairs),
        "code_contig_capture_rate": contig_hits / max(1, total_pairs),
    }


def evaluate_tokenizer_suite(
    tok: NLTokenizer,
    train_docs: Sequence[str],
    test_docs: Sequence[str],
    lang: str,
    ud_conllu_path: Path | None = None,
    pbp_cuts: int = 1000,
    max_train_eval_docs: int | None = 3000,
) -> dict:
    """Run all 6 preregistered P0.8 metrics on a trained NLTokenizer (Rust batch-accelerated)."""
    # Encode train subset (for fitting held-out unigram/bigram & conditional gap models) and full test
    train_sub = train_docs if max_train_eval_docs is None else train_docs[:max_train_eval_docs]
    train_streams = tok.encode_batch(train_sub)

    test_streams = tok.encode_batch(test_docs)
    roundtrip_ok = 0
    test_utf8_bytes = 0
    total_base = 0
    total_contig = 0
    total_steps = 0
    total_disc_matches = 0
    total_fixed_matches = 0
    total_slot_matches = 0
    total_crossing = 0
    tok_counts: Counter[int] = Counter()
    disc_tok_ids = {r.tok_id for r in tok.disc_rules}

    for d, st in zip(test_docs, test_streams):
        decoded, diag = tok.decode(st.tokens, st.gaps, return_diag=True)
        if decoded == d and diag["valid"]:
            roundtrip_ok += 1
        test_utf8_bytes += len(d.encode("utf-8"))
        total_base += st.n_base_tokens
        total_contig += st.n_contig_tokens
        total_steps += st.lm_steps
        total_disc_matches += st.n_disc_matches
        total_fixed_matches += st.n_fixed_matches
        total_slot_matches += st.n_slot_matches
        total_crossing += st.n_crossing_pairs
        tok_counts.update(st.tokens)

    ngram = compute_ngram_bpb(
        train_streams=train_streams,
        test_streams=test_streams,
        test_utf8_bytes=test_utf8_bytes,
        v_total=tok.v_total,
        window_W=tok.window_W,
        mode=tok.mode,
    )
    pbp = compute_pbp_audit(tok, test_docs, n_cuts=pbp_cuts)

    active_total = len(tok_counts)
    active_disc = sum(1 for t in tok_counts if t in disc_tok_ids)
    renyi = compute_renyi_efficiency(tok_counts, alpha=2.5)

    # Top 15 most frequent discontinuous tokens on test (qualitative interpretability check!)
    top_disc = [
        {"id": tid, "repr": tok.token_to_str(tid), "test_count": cnt}
        for tid, cnt in tok_counts.most_common()
        if tid in disc_tok_ids
    ][:15]

    result = {
        "mode": tok.mode,
        "lang": lang,
        "v_total": tok.v_total,
        "actual_vocab_size": tok.actual_vocab_size,
        "window_W": tok.window_W,
        "meta": tok.meta,
        "test_docs": len(test_docs),
        "test_utf8_bytes": test_utf8_bytes,
        "roundtrip_exact_rate": roundtrip_ok / max(1, len(test_docs)),
        "bytes_per_lm_step": test_utf8_bytes / max(1, total_steps),
        "bytes_per_base_tok": test_utf8_bytes / max(1, total_base),
        "lm_steps": total_steps,
        "disc_matches": total_disc_matches,
        "fixed_matches": total_fixed_matches,
        "slot_matches": total_slot_matches,
        "crossing_pairs": total_crossing,
        "disc_share_of_steps": total_disc_matches / max(1, total_steps),
        "vocab_util_total": active_total / max(1, tok.v_total),
        "vocab_util_disc": active_disc / max(1, len(disc_tok_ids)) if disc_tok_ids else 0.0,
        "renyi_eff_2p5": renyi,
        **ngram,
        **pbp,
        "top_disc_tokens": top_disc,
    }

    if ud_conllu_path is not None and ud_conllu_path.exists():
        result["ud"] = evaluate_ud_discontinuous_alignment(tok, ud_conllu_path, lang=lang)
    if lang == "Code":
        result["code_align"] = evaluate_code_delimiter_alignment(tok, test_docs)

    return result
