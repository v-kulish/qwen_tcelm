"""Unit tests for Track 3C (NL-Tok) non-linear / discontinuous tokenization."""
from __future__ import annotations

import random
import tempfile
from pathlib import Path

import pytest

from tcelm.nltok import (
    DiscontinuousRule,
    NLTokenizer,
    compute_ngram_bpb,
    compute_pbp_audit,
    train_nl_tokenizer,
)
from tcelm.nltok.codec import VALID_MODES, _train_base_bytelevel_bpe


SAMPLE_CORPUS = [
    "Han tycker inte om kaffe, men han tycker alltid om te på morgonen. "
    "Den stora röda bilen stängde inte av motorn igår. ",
    "She picked the heavy wooden box up and turned the bright kitchen light off. "
    "Not only did she pick the box up, but also she turned the radio off. ",
    "Er hat gestern das ganze dicke Buch gelesen und gibt sein Vorhaben nicht auf. "
    "Sie fängt morgen früh mit der Arbeit an. ",
    "def compute_total(x, y):\n    if (x > 0):\n        return (x + y)\n    else:\n        return (0)\n",
    "<div class='card'><p>Hello world</p><span>test</span></div>\n",
    "الكتاب الجديد في المكتبة، كتب الطالب الدرس في كتابه القديم ويكتبون كل يوم. ",
    "הספר החדש בספרייה, התלמיד כתב מכתב ארוך והם כותבים כל יום. ",
] * 40


def test_nested_mixed_fixed_and_variadic_bijection():
    """Verify exact stack decoding across deeply nested combinations of fixed-arity and variadic slots."""
    base = _train_base_bytelevel_bpe(SAMPLE_CORPUS, vocab_size=320)
    # Build synthetic rules over actual token IDs of a multi-token sequence
    seq = "A p q r B x y z C"
    base_ids = base.encode(seq).ids
    assert len(base_ids) >= 9
    # Construct: inner fixed (base_ids[1], □_1, base_ids[3]) inside outer fixed (base_ids[0], □_1, base_ids[4])
    # AND outer variadic (base_ids[0], □, base_ids[-1]) wrapping everything
    v = base.get_vocab_size()
    slot_close = v
    r_inner_fixed = DiscontinuousRule(tok_id=v + 1, a=base_ids[1], b=base_ids[3], kind="fixed", fixed_c=1)
    r_mid_fixed = DiscontinuousRule(tok_id=v + 2, a=base_ids[0], b=base_ids[4], kind="fixed", fixed_c=1)
    r_outer_slot = DiscontinuousRule(tok_id=v + 3, a=base_ids[5], b=base_ids[-1], kind="slot", fixed_c=None)

    tok = NLTokenizer(
        mode="NL1-hybrid",
        base_tok=base,
        v_total=v + 4,
        window_W=8,
        disc_rules=[r_inner_fixed, r_mid_fixed, r_outer_slot],
        slot_close_id=slot_close,
    )
    enc = tok.encode(seq)
    dec, diag = tok.decode(enc.tokens, return_diag=True)
    assert dec == seq
    assert diag["valid"] is True
    assert enc.n_fixed_matches == 2
    assert enc.n_slot_matches == 1
    # Two fixed matches save 2 tokens; 1 variadic match saves 0 tokens -> net -2 LM steps!
    assert enc.lm_steps == len(base_ids) - 2


def test_open_slot_crossing_spans_bijection():
    """Verify collision-free open-slot encoding & decoding on true crossing spans A1 ... B1 ... A2 ... B2."""
    base = _train_base_bytelevel_bpe(SAMPLE_CORPUS, vocab_size=320)
    text = "alpha beta gamma delta epsilon zeta"
    b_ids = base.encode(text).ids
    assert len(b_ids) >= 6
    # Force crossing pairs: (0, 2) and (1, 3) plus nested (4, 6) if present
    v = base.get_vocab_size()
    W = 6

    for mode in ("NL2a", "NL2b"):
        gap_ids = list(range(v, v + W + 1)) if mode == "NL2a" else None
        r_start = v + (W + 1 if mode == "NL2a" else 0)
        kind = "gap_inline" if mode == "NL2a" else "gap_factored"
        r1 = DiscontinuousRule(tok_id=r_start, a=b_ids[0], b=b_ids[2], kind=kind)
        r2 = DiscontinuousRule(tok_id=r_start + 1, a=b_ids[1], b=b_ids[3], kind=kind)
        tok = NLTokenizer(
            mode=mode,
            base_tok=base,
            v_total=r_start + 2,
            window_W=W,
            disc_rules=[r1, r2],
            gap_token_ids=gap_ids,
        )
        enc = tok.encode(text, return_spans=True)
        assert enc.n_disc_matches >= 2
        assert enc.n_crossing_pairs >= 1, f"Expected crossing pair in {enc.spans}"
        dec, diag = tok.decode(enc.tokens, enc.gaps, return_diag=True)
        assert dec == text
        assert diag["valid"] is True
        if mode == "NL2a":
            # Inline gap tags pay -2 + 1 + 1 = 0 token reduction!
            assert enc.lm_steps == len(b_ids)
        else:
            # Factored dual-head saves 1 full LM step per discontinuous match!
            assert enc.lm_steps == len(b_ids) - enc.n_disc_matches


@pytest.mark.parametrize("mode", VALID_MODES)
def test_all_modes_train_roundtrip_dropout_and_save_load(mode: str):
    """End-to-end test across all 7 modes: strict V_total, 100% lossless roundtrip, dropout, save/load."""
    v_total = 420
    tok = train_nl_tokenizer(
        SAMPLE_CORPUS,
        mode=mode,
        v_total=v_total,
        window_W=6,
        onset="late",
        disc_policy="quota" if mode != "B0" else "unified",
        disc_quota=0.10,
        min_count=3,
    )
    assert tok.actual_vocab_size <= v_total

    # Test deterministic & stochastic derivation dropout roundtrip on diverse Unicode & code
    rng = random.Random(123)
    for doc in SAMPLE_CORPUS[:7]:
        enc0 = tok.encode(doc, derivation_dropout=0.0, return_spans=True)
        dec0, diag0 = tok.decode(enc0.tokens, enc0.gaps, return_diag=True)
        assert dec0 == doc, f"Roundtrip failed for {mode}"
        assert diag0["valid"] is True

        enc_drop = tok.encode(doc, derivation_dropout=0.5, rng=rng)
        dec_drop, diag_drop = tok.decode(enc_drop.tokens, enc_drop.gaps, return_diag=True)
        assert dec_drop == doc, f"Dropout roundtrip failed for {mode}"
        assert diag_drop["valid"] is True

    # Test exact n-gram BPB & PBP metrics run cleanly
    streams = [tok.encode(d) for d in SAMPLE_CORPUS[:14]]
    tot_bytes = sum(len(d.encode("utf-8")) for d in SAMPLE_CORPUS[:7])
    res = compute_ngram_bpb(streams, streams[:7], tot_bytes, v_total, 6, mode)
    assert res["h1_total_bpb"] > 0.0 and res["h2_total_bpb"] > 0.0
    if mode == "NL2b" and any(s.n_disc_matches > 0 for s in streams[:7]):
        assert res["gap_cond_bpb"] >= 0.0
    pbp = compute_pbp_audit(tok, SAMPLE_CORPUS[:7], n_cuts=50, seed=7)
    assert 0.0 <= pbp["pbp_mismatch_rate"] <= 1.0
    assert 0.0 <= pbp["pbp_open_frame_rate"] <= 1.0

    # Test save/load roundtrip
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"{mode}.json"
        tok.save(p)
        tok2 = NLTokenizer.load(p)
        for doc in SAMPLE_CORPUS[:7]:
            e1 = tok.encode(doc)
            e2 = tok2.encode(doc)
            assert e1.tokens == e2.tokens
            assert e1.gaps == e2.gaps
            assert tok2.decode(e2.tokens, e2.gaps) == doc


def test_nl1_raw_zero_step_tax_vs_nl1_fixed_and_nl2b():
    """Verify M24 mathematically: NL1-raw & NL2a save 0 LM steps on arity-1 pairs, NL1-fixed & NL2b save 1."""
    base = _train_base_bytelevel_bpe(SAMPLE_CORPUS, vocab_size=320)
    text = "Han tycker inte om kaffe och han tycker alltid om te."
    b_ids = base.encode(text).ids
    # Find a repeated gap-1 pair in b_ids
    pair = None
    for i in range(len(b_ids) - 2):
        a, b = b_ids[i], b_ids[i + 2]
        if a != b:
            pair = (a, b)
            break
    assert pair is not None
    a, b = pair
    v = base.get_vocab_size()

    t_raw = NLTokenizer("NL1-raw", base, v + 2, 6, disc_rules=[DiscontinuousRule(v + 1, a, b, "slot")], slot_close_id=v)
    t_fix = NLTokenizer("NL1-fixed", base, v + 1, 6, disc_rules=[DiscontinuousRule(v, a, b, "fixed", fixed_c=1)])
    t_2a = NLTokenizer("NL2a", base, v + 8, 6, disc_rules=[DiscontinuousRule(v + 7, a, b, "gap_inline")], gap_token_ids=list(range(v, v + 7)))
    t_2b = NLTokenizer("NL2b", base, v + 1, 6, disc_rules=[DiscontinuousRule(v, a, b, "gap_factored")])

    e_raw, e_fix, e_2a, e_2b = t_raw.encode(text), t_fix.encode(text), t_2a.encode(text), t_2b.encode(text)
    assert e_raw.n_disc_matches >= 1
    assert e_raw.lm_steps == len(b_ids), "NL1-raw must have 0 step reduction (-2+1+1=0)!"
    assert e_2a.lm_steps == len(b_ids), "NL2a must have 0 step reduction (-2+1+1=0)!"
    assert e_fix.lm_steps == len(b_ids) - e_fix.n_disc_matches, "NL1-fixed must save 1 LM step per match!"
    assert e_2b.lm_steps == len(b_ids) - e_2b.n_disc_matches, "NL2b must save 1 LM step per match!"


@pytest.mark.parametrize("scope_mode", ["punct_clause", "phrase_punct", "entropy_clause"])
@pytest.mark.parametrize("mode", ["NL1-fixed", "NL2b"])
def test_scope_walls_zero_clause_open_frames_and_bijection(scope_mode: str, mode: str):
    """P0.8b: Verify deterministic scope walls preserve 100% bijection, zero clause open frames, batch parity & save/load."""
    base_tok_cache = {}
    base_enc_cache = {}
    tok = train_nl_tokenizer(
        SAMPLE_CORPUS,
        mode=mode,
        v_total=420,
        window_W=4,
        onset="cap64k",
        disc_policy="quota",
        disc_quota=0.15,
        fixed_gaps=(1, 2, 3, 4),
        min_count=3,
        scope_mode=scope_mode,
        min_pmi=1.5,
        max_gap_entropy=1.5 if mode == "NL2b" else None,
        ban_punct_pairs=True,
        base_tok_cache=base_tok_cache,
        base_enc_cache=base_enc_cache,
        cache_key="unit_scope",
    )
    assert tok.actual_vocab_size <= 420
    assert len(tok.scope_wall_ids) > 0

    # Batch encode parity with single-doc encode + 100% lossless round-trip + dropout round-trip
    docs = SAMPLE_CORPUS[:7]
    batch_encs = tok.encode_batch(docs, return_spans=True)
    rng = random.Random(99)
    for d, b_enc in zip(docs, batch_encs):
        s_enc = tok.encode(d, return_spans=True)
        assert b_enc.tokens == s_enc.tokens
        assert b_enc.gaps == s_enc.gaps
        assert b_enc.spans == s_enc.spans
        dec, diag = tok.decode(b_enc.tokens, b_enc.gaps, return_diag=True)
        assert dec == d
        assert diag["valid"] is True

        drop_enc = tok.encode(d, derivation_dropout=0.5, rng=rng)
        dec_d, diag_d = tok.decode(drop_enc.tokens, drop_enc.gaps, return_diag=True)
        assert dec_d == d
        assert diag_d["valid"] is True

    # Clause/sentence open-frame rate MUST be strictly 0.0% across [.!?\n] walls!
    pbp = compute_pbp_audit(tok, docs, n_cuts=60, seed=11)
    assert pbp["pbp_clause_open_frame_rate"] == 0.0, f"Open frame leaked across wall in {scope_mode}/{mode}: {pbp}"

    # Save / load must preserve scope_wall_ids identically
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"{mode}_{scope_mode}.json"
        tok.save(p)
        tok2 = NLTokenizer.load(p)
        assert tok2.scope_wall_ids == tok.scope_wall_ids
        for d in docs:
            assert tok2.encode(d).tokens == tok.encode(d).tokens


def test_balanced_delim_guard():
    """Verify ban_punct_pairs allows true matched brackets/quotes while rejecting stray punctuation pairs."""
    from tcelm.nltok.codec import _is_balanced_delim_pair

    for a, b in [(" (", ")"), ("[", "]"), (" {", "}"), ("<", ">"), (' "', '"'), (" “", "”"), (" „", "“")]:
        assert _is_balanced_delim_pair(a, b) is True, f"Should allow balanced pair {(a, b)}"
    for a, b in [(",", ","), (".", ","), (" -", "-"), (":", ";"), (".", "."), (" ,", " .")]:
        assert _is_balanced_delim_pair(a, b) is False, f"Should reject unbalanced punct pair {(a, b)}"


def test_vectorized_ngram_bpb_matches_exact_reference():
    """Verify fast NumPy compute_ngram_bpb matches exact pure-Python reference to <1e-10 on all 4 LMs."""
    import math
    from collections import Counter, defaultdict
    from tcelm.nltok.codec import EncodedStream

    v_total = 32
    W = 4
    D = 0.75
    alpha = 0.05
    def _mk(toks, gaps):
        return EncodedStream(
            tokens=toks,
            gaps=gaps,
            n_base_tokens=len(toks),
            n_contig_tokens=len(toks),
            n_disc_matches=sum(1 for g in gaps if g >= 0),
            n_fixed_matches=0,
            n_slot_matches=0,
        )

    train_streams = [
        _mk([1, 2, 3, 4, 2, 3, 5], [-1, 1, -1, -1, 2, -1, -1]),
        _mk([1, 2, 6, 4, 2, 3, 1], [-1, 1, -1, -1, 1, -1, -1]),
        _mk([7, 2, 3, 8, 2, 6, 5], [-1, 3, -1, -1, 2, -1, -1]),
    ]
    test_streams = [
        _mk([1, 2, 3, 9, 2, 6, 10], [-1, 1, -1, -1, 2, -1, -1]),
        _mk([11, 2, 3, 4, 5], [-1, 3, -1, -1, -1]),
    ]
    test_bytes = 40

    got = compute_ngram_bpb(train_streams, test_streams, test_bytes, v_total, W, "NL2b", bigram_discount=D, unigram_alpha=alpha)

    # Pure-Python reference
    BOS = -1
    uni = Counter()
    bi = defaultdict(Counter)
    ctx_tot = Counter()
    cont = Counter()
    gap_cond = defaultdict(Counter)
    gap_glob = Counter()
    n_tr = 0
    for st in train_streams:
        prev = BOS
        for t, g in zip(st.tokens, st.gaps):
            uni[t] += 1
            bi[prev][t] += 1
            ctx_tot[prev] += 1
            n_tr += 1
            prev = t
            if g >= 0:
                gap_cond[t][g] += 1
                gap_glob[g] += 1
    tot_bi_types = 0
    for u, mp in bi.items():
        for w in mp:
            cont[w] += 1
            tot_bi_types += 1

    denom_u = n_tr + alpha * v_total
    denom_kn = tot_bi_types + alpha * v_total
    g_tot = sum(gap_glob.values())

    b_h1 = b_abs = b_wb = b_kn = b_gap = 0.0
    hits = 0
    n_te = 0
    for st in test_streams:
        prev = BOS
        for t, g in zip(st.tokens, st.gaps):
            n_te += 1
            pu = (uni[t] + alpha) / denom_u
            pkn = (cont[t] + alpha) / denom_kn
            b_h1 += -math.log2(pu)
            ct = ctx_tot[prev]
            if ct > 0:
                c_bi = bi[prev].get(t, 0)
                if c_bi > 0:
                    hits += 1
                nu = len(bi[prev])
                lam = (D * nu) / ct
                b_abs += -math.log2(max(c_bi - D, 0.0) / ct + lam * pu)
                b_wb += -math.log2((c_bi + nu * pu) / (ct + nu))
                b_kn += -math.log2(max(c_bi - D, 0.0) / ct + lam * pkn)
            else:
                b_abs += -math.log2(pu)
                b_wb += -math.log2(pu)
                b_kn += -math.log2(pkn)
            if g >= 0:
                pg_glob = (gap_glob[g] + 1.0) / (g_tot + W + 1)
                nt = sum(gap_cond[t].values())
                pg = (gap_cond[t][g] + 2.0 * pg_glob) / (nt + 2.0) if nt > 0 else pg_glob
                b_gap += -math.log2(pg)
            prev = t

    assert abs(got["h1_total_bpb"] - (b_h1 + b_gap) / test_bytes) < 1e-10
    assert abs(got["h2_total_bpb"] - (b_abs + b_gap) / test_bytes) < 1e-10
    assert abs(got["h2_wb_total_bpb"] - (b_wb + b_gap) / test_bytes) < 1e-10
    assert abs(got["h2_kn_total_bpb"] - (b_kn + b_gap) / test_bytes) < 1e-10
    assert abs(got["gap_cond_bpb"] - b_gap / test_bytes) < 1e-10
    assert abs(got["bigram_hit_rate"] - hits / n_te) < 1e-10
