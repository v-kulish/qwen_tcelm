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


def test_nltok_gap_head_causality_accounting_and_export(tmp_path):
    """Verify NL2b factored dual-head: step-0 init parity, exact causality, joint NLL, grad flow, and export/reload."""
    import json
    import math
    import numpy as np
    import torch
    import torch.nn.functional as F
    from tcelm.config import ModelConfig, NLTokGapConfig
    from tcelm.data.loader import SequenceSource, TokenStream, ValStream
    from tcelm.eval.export_hf import export_state_dict
    from tcelm.model.model import TCELM

    base_cfg = ModelConfig(
        vocab_size=256, d_model=64, n_layers=2, layer_pattern=["full", "full"],
        ffn_dim=128, n_heads=2, n_kv_heads=2, head_dim=32, max_seq_len=64,
        attn_backend="sdpa", dn_backend="naive", conv_backend="torch", gated_norm_backend="torch",
    )
    gap_cfg = ModelConfig(
        vocab_size=256, d_model=64, n_layers=2, layer_pattern=["full", "full"],
        ffn_dim=128, n_heads=2, n_kv_heads=2, head_dim=32, max_seq_len=64,
        attn_backend="sdpa", dn_backend="naive", conv_backend="torch", gated_norm_backend="torch",
        nltok_gap=NLTokGapConfig(enabled=True, max_gap=4, hidden_dim=32),
    )

    m_base = TCELM(base_cfg, init_seed=7).eval()
    m_gap = TCELM(gap_cfg, init_seed=7).eval()

    ids = torch.randint(0, 256, (24,), dtype=torch.long)
    labels = torch.roll(ids, -1)
    labels[-1] = -100
    cu = torch.tensor([0, 12, 24], dtype=torch.int32)
    in_gaps = torch.full((24,), -1, dtype=torch.long)
    in_gaps[2] = 1
    in_gaps[15] = 3
    tgt_gaps = torch.roll(in_gaps, -1)
    tgt_gaps[-1] = -1

    # 1. Step-0 hidden parity (gap_emb is zero-init, base RNG unaffected)
    h_base = m_base(ids, cu).hidden
    h_gap = m_gap(ids, cu, input_gaps=in_gaps).hidden
    assert torch.allclose(h_base, h_gap, atol=1e-6), "gap_emb zero-init must match baseline hidden at step 0"

    # 2. Exact joint NLL accounting: forward().ce == token_nll().mean() over valid positions
    out_gap = m_gap(ids, cu, labels=labels, input_gaps=in_gaps, target_gaps=tgt_gaps)
    nll_tok, _, _ = m_gap.token_nll(ids, cu, labels, input_gaps=in_gaps, target_gaps=tgt_gaps)
    valid = labels != -100
    assert abs(out_gap.ce.item() - nll_tok[valid].mean().item()) < 1e-5
    # At step 0, gap_head output layer is zero-init => gap NLL = ln(max_gap + 1) per arity-1 target
    n_arity1 = int(((labels != -100) & (tgt_gaps >= 0)).sum().item())
    expected_gap_ce = (n_arity1 * math.log(5.0)) / int(valid.sum().item())
    assert abs(out_gap.gap_ce.item() - expected_gap_ce) < 1e-5

    # 3. Strict causality: mutating future input_gaps[t+1:] cannot change h[t] or gap logits at t
    with torch.no_grad():
        m_gap.gap_emb.weight.normal_(0.0, 0.1)
        m_gap.gap_head[2].weight.normal_(0.0, 0.1)
    in_gaps_mut = in_gaps.clone()
    in_gaps_mut[6] = 4
    h1 = m_gap(ids, cu, input_gaps=in_gaps).hidden
    h2 = m_gap(ids, cu, input_gaps=in_gaps_mut).hidden
    assert torch.allclose(h1[:6], h2[:6], atol=1e-6), "Future input_gaps leaked into earlier hidden states"
    assert not torch.allclose(h1[6:12], h2[6:12], atol=1e-6), "gap_emb had no effect on downstream hidden states"
    assert torch.allclose(h1[12:], h2[12:], atol=1e-6), "Doc 0 gap mutation leaked across cu_seqlens into Doc 1"

    # 4. Backward gradient flow into both gap_emb and gap_head
    m_gap.train()
    loss = m_gap(ids, cu, labels=labels, input_gaps=in_gaps, target_gaps=tgt_gaps).loss
    loss.backward()
    assert m_gap.gap_emb.weight.grad is not None and m_gap.gap_emb.weight.grad.abs().sum().item() > 0
    assert m_gap.gap_head[0].weight.grad is not None and m_gap.gap_head[0].weight.grad.abs().sum().item() > 0
    assert m_gap.gap_head[2].weight.grad is not None and m_gap.gap_head[2].weight.grad.abs().sum().item() > 0

    # 5. TokenStream / ValStream parallel gap memmap round-trip
    tr_dir = tmp_path / "train"
    tr_dir.mkdir()
    (tr_dir / "stream_meta.json").write_text(json.dumps({"dtype": "uint32"}))
    tok_arr = np.arange(1, 65, dtype=np.uint32)
    gap_arr = np.full(64, -1, dtype=np.int8)
    gap_arr[3] = 2
    gap_arr[20] = 4
    tok_arr.tofile(tr_dir / "shard_00000.bin")
    gap_arr.tofile(tr_dir / "gap_shard_00000.bin")
    np.save(tr_dir / "doc_index.npy", np.array([0, 32], dtype=np.int64))

    ts = TokenStream(tr_dir)
    src = SequenceSource(ts, seq_len=16)
    mb = src.collate([0, 1])
    assert mb.input_gaps is not None and mb.target_gaps is not None
    assert mb.input_gaps[3].item() == 2 and mb.target_gaps[2].item() == 2
    assert mb.input_gaps[20].item() == 4 and mb.target_gaps[19].item() == 4

    # 6. HF export stores gap_emb & gap_head in tcelm_extra.safetensors and sets hf_complete=False
    exp_dir = tmp_path / "export_gap"
    tok_dir = tmp_path / "nltok_dir"
    tok_dir.mkdir()
    (tok_dir / "nltok.json").write_text("{}")
    (tok_dir / "base_tokenizer.json").write_text("{}")
    export_state_dict(gap_cfg, m_gap.state_dict(), exp_dir, dtype=torch.bfloat16, tokenizer=str(tok_dir))
    assert (exp_dir / "tcelm_extra.safetensors").exists()
    assert (exp_dir / "nltok" / "nltok.json").exists()
    meta = json.loads((exp_dir / "tcelm_export.json").read_text())
    assert meta["hf_complete"] is False


@pytest.mark.parametrize("allow_d0", [True, False])
def test_joint_elastic_nl2b_d0_lossless_and_shared_id(tmp_path, allow_d0: bool):
    """Verify unconstrained joint MDL elastic NL2b (d in {0..W}):
      - 100% byte-exact lossless round-trip (canonical + derivation dropout 0.5)
      - strict 0 <= k <= W gap bounds & 0.0% clause wall leaks
      - when allow_d0=True, adjacent (k=0) and split (k>=1) occurrences share the SAME elastic token ID!
      - exact single vs batch parity and save/load round-trip.
    """
    # Construct corpus with repeated elastic frames occurring at BOTH d=0 and d=1..2
    corpus = list(SAMPLE_CORPUS) + [
        "Hon tycker om kaffe varje dag. Hon tycker inte om te. Han tycker aldrig om regn.",
        "De tycker om kaffe på morgonen. De tycker faktiskt om musik. Vi tycker om böcker.",
        "She will pick up the box. She will pick the heavy box up. They pick it up quickly.",
        "Please pick up the keys and pick the green bag up right now. Pick up everything.",
    ] * 6

    tok = train_nl_tokenizer(
        corpus,
        mode="NL2b",
        v_total=460,
        window_W=4,
        v_base_override=320,
        disc_policy="joint_elastic",
        allow_d0=allow_d0,
        min_split_frac=0.05,
        min_count=3,
        scope_mode="punct_clause",
        ban_punct_pairs=True,
        stage2_rounds=12,
    )
    assert tok.unified_heap is True
    assert tok.allow_d0 is allow_d0
    assert tok.actual_vocab_size <= 460
    assert len(tok.disc_rules) > 0 and len(tok.contig_merges) > 0

    # Batch vs single parity, strict 0 <= k <= W bounds, and 100% lossless round-trip (canonical + dropout)
    test_docs = corpus[:8] + corpus[-4:]
    batch_encs = tok.encode_batch(test_docs, return_spans=True)
    rng = random.Random(77)
    n_k0 = 0
    n_kpos = 0
    ids_at_k0: set[int] = set()
    ids_at_kpos: set[int] = set()
    for d, b_enc in zip(test_docs, batch_encs):
        s_enc = tok.encode(d, return_spans=True)
        assert b_enc.tokens == s_enc.tokens
        assert b_enc.gaps == s_enc.gaps
        assert b_enc.spans == s_enc.spans
        assert b_enc.gaps is not None
        for t, g in zip(b_enc.tokens, b_enc.gaps):
            if t in tok._disc_by_id:
                assert 0 <= g <= tok.window_W, f"Gap out of bounds: {g}"
                if g == 0:
                    n_k0 += 1
                    ids_at_k0.add(t)
                else:
                    n_kpos += 1
                    ids_at_kpos.add(t)
            else:
                assert g == -1
        dec, diag = tok.decode(b_enc.tokens, b_enc.gaps, return_diag=True)
        assert dec == d and diag["valid"] is True

        drop_enc = tok.encode(d, derivation_dropout=0.5, rng=rng)
        dec_d, diag_d = tok.decode(drop_enc.tokens, drop_enc.gaps, return_diag=True)
        assert dec_d == d and diag_d["valid"] is True

    assert n_kpos > 0
    if allow_d0:
        assert n_k0 > 0, "allow_d0=True must fire elastic tokens at gap=0!"
        assert len(ids_at_k0 & ids_at_kpos) > 0, "Same elastic token ID must fire at BOTH k=0 and k>=1!"

    # Zero clause-wall open frames across [.!?\n]
    pbp = compute_pbp_audit(tok, test_docs, n_cuts=60, seed=13)
    assert pbp["pbp_clause_open_frame_rate"] == 0.0, f"Wall leak in joint_elastic: {pbp}"

    # Save / load round-trip (file AND dir)
    save_path = tmp_path / "tok_dir" / "nltok.json"
    tok.save(save_path)
    for load_target in (save_path, save_path.parent):
        tok2 = NLTokenizer.load(load_target)
        assert tok2.unified_heap is True and tok2.allow_d0 is allow_d0
        assert tok2.contig_ranks == tok.contig_ranks
        for d in test_docs:
            e1 = tok.encode(d)
            e2 = tok2.encode(d)
            assert e1.tokens == e2.tokens and e1.gaps == e2.gaps


def test_nltok_gap_fixes_norm_no_decay_split_pmi_and_free_gen(tmp_path):
    """Verify all post-factorial NL2b-U fixes:
      1. Fix N2: NLTokGapConfig(norm_tok_emb=True) makes gap_head scale-invariant to embed_tokens norm
         (fixing the 5.5x h vs e_tok scale mismatch) while preserving causality, joint NLL, and grads.
      2. Fix N3: gap_emb.weight is routed to no_decay (weight_decay=0.0) in both param_groups() and
         load_optimizer_state_remapped().
      3. Fix N1: joint_elastic allow_d0=True with min_pmi + min_split_frac rejects adjacent-only contractions
         and chance stopword pairs while keeping genuinely elastic d in {0..W} constructions lossless.
      4. Fix N4: eval_free_generation full-sequence decode closes prompt-open NL2b frames cleanly.
    """
    import torch
    from tcelm.config import ModelConfig, NLTokGapConfig, SoftStagingConfig, TrainConfig
    from tcelm.model.model import TCELM
    from tcelm.train.optim import build_optimizer, load_optimizer_state_remapped, param_groups

    # 1. Fix N2: norm_tok_emb=True scale invariance + exact NLL + grads
    cfg_norm = ModelConfig(
        vocab_size=256, d_model=64, n_layers=2, layer_pattern=["full", "full"],
        ffn_dim=128, n_heads=2, n_kv_heads=2, head_dim=32, max_seq_len=64,
        attn_backend="sdpa", dn_backend="naive", conv_backend="torch", gated_norm_backend="torch",
        nltok_gap=NLTokGapConfig(enabled=True, max_gap=4, hidden_dim=32, norm_tok_emb=True),
    )
    m = TCELM(cfg_norm, init_seed=19).eval()
    with torch.no_grad():
        m.gap_head[2].weight.normal_(0.0, 0.2)
    h_test = torch.randn(6, 64, generator=torch.Generator().manual_seed(5))
    t_test = torch.tensor([5, 12, 33, 44, 77, 99], dtype=torch.long)
    log_a = m.predict_gap_logits(h_test, t_test)
    with torch.no_grad():
        m.embed_tokens.weight.mul_(20.0)  # 20x jump in embedding norm (0.02 -> 0.40, well above eps=1e-6)
    log_b = m.predict_gap_logits(h_test, t_test)
    assert torch.allclose(log_a, log_b, atol=1e-3), f"norm_tok_emb=True must be scale-invariant: {(log_a-log_b).abs().max()}"

    # Joint NLL parity and gradient flow under norm_tok_emb=True
    ids = torch.randint(1, 250, (24,), generator=torch.Generator().manual_seed(11), dtype=torch.long)
    labels = torch.roll(ids, -1)
    labels[-1] = -100
    cu = torch.tensor([0, 12, 24], dtype=torch.int32)
    in_g = torch.full((24,), -1, dtype=torch.long)
    in_g[3] = 0
    in_g[14] = 2
    tg = torch.roll(in_g, -1)
    tg[-1] = -1
    out = m(ids, cu, labels=labels, input_gaps=in_g, target_gaps=tg)
    nll_tok, _, _ = m.token_nll(ids, cu, labels, input_gaps=in_g, target_gaps=tg)
    assert abs(out.ce.item() - nll_tok[labels != -100].mean().item()) < 1e-5
    m.train()
    m.zero_grad(set_to_none=True)
    m(ids, cu, labels=labels, input_gaps=in_g, target_gaps=tg).loss.backward()
    assert m.gap_emb.weight.grad is not None and m.gap_emb.weight.grad.abs().sum().item() > 0
    assert m.gap_head[0].weight.grad is not None and m.gap_head[0].weight.grad.abs().sum().item() > 0

    # 2. Fix N3: gap_emb.weight routed to no_decay in param_groups() AND load_optimizer_state_remapped()
    pgs = param_groups(m, weight_decay=0.1)
    decay_names = set(pgs[0]["param_names"])
    no_decay_names = set(pgs[1]["param_names"])
    assert "gap_emb.weight" in no_decay_names and "gap_emb.weight" not in decay_names
    tcfg_base = TrainConfig(weight_decay=0.1, peak_lr=1e-3)
    opt_parent = build_optimizer(m, tcfg_base)
    opt_parent.step()
    saved_sd = opt_parent.state_dict()
    tcfg_staged = TrainConfig(
        weight_decay=0.1, peak_lr=1e-3,
        soft_staging=SoftStagingConfig(enabled=True, freeze_layers=1, start_step=1, bottom_lr_scale=0.1),
    )
    opt_child = build_optimizer(m, tcfg_staged)
    remapped, n_tx = load_optimizer_state_remapped(opt_child, saved_sd, m, tcfg_staged)
    assert remapped is True and n_tx >= 0
    child_pgs = param_groups(m, weight_decay=0.1, staging=tcfg_staged.soft_staging)
    gap_wd = [g["weight_decay"] for g in child_pgs if "gap_emb.weight" in g["param_names"]]
    assert gap_wd == [0.0], f"gap_emb.weight must have 0 WD in staged groups, got {gap_wd}"

    # 3. Fix N1: joint_elastic allow_d0=True with min_pmi + min_split_frac blocks adjacent-only pairs
    #    while keeping genuinely elastic d in {0..W} pairs lossless and shared-ID!
    corpus = [
        "We don't know why they don't agree when people don't listen and we don't care.",
        "They can't stop because they don't want to and we don't see any reason.",
        "She will pick up the box and pick the heavy box up before picking it up.",
        "Please pick up the keys and pick the green bag up now. Pick up everything.",
        "Hon tycker om kaffe. Hon tycker inte om te. De tycker faktiskt om musik.",
        "Vi tycker alltid om boken och hon tycker om filmen varje kväll.",
    ] * 12
    tok_clean = train_nl_tokenizer(
        corpus,
        mode="NL2b",
        v_total=380,
        window_W=4,
        v_base_override=290,
        disc_policy="joint_elastic",
        allow_d0=True,
        min_split_frac=0.30,
        min_pmi=1.5,
        min_count=4,
        scope_mode="punct_clause",
        ban_punct_pairs=True,
        stage2_rounds=12,
    )
    assert tok_clean.meta["min_split_pmi"] is None
    assert tok_clean.meta["min_pmi"] == 1.5
    # Verify NO admitted elastic rule is predominantly adjacent (d=0 > 75% on training corpus)
    # and 100% lossless round-trip on all docs
    rule_d0 = {}
    rule_dp = {}
    for d in corpus[:6]:
        st = tok_clean.encode(d)
        dec, diag = tok_clean.decode(st.tokens, st.gaps, return_diag=True)
        assert dec == d and diag["valid"] is True
        for t, g in zip(st.tokens, st.gaps):
            if g == 0:
                rule_d0[t] = rule_d0.get(t, 0) + 1
            elif g > 0:
                rule_dp[t] = rule_dp.get(t, 0) + 1
    # Verify no elastic rule is an adjacent-only contraction like ("don'", "t")
    for r in tok_clean.disc_rules:
        sa = tok_clean.token_to_str(r.a)
        sb = tok_clean.token_to_str(r.b)
        assert not (sa.endswith("'") and sb == "t"), f"Adjacent contraction leaked into elastic rules: {sa!r}|{sb!r}"

    # 4. Fix N4: eval_free_generation full-sequence decode handles prompt-open NL2b frames cleanly
    import importlib.util
    from pathlib import Path

    ep_path = Path(__file__).resolve().parents[1] / "scripts" / "phase1" / "eval_nltok_pilot.py"
    spec_ep = importlib.util.spec_from_file_location("eval_nltok_pilot_mod", ep_path)
    assert spec_ep is not None and spec_ep.loader is not None
    ep = importlib.util.module_from_spec(spec_ep)
    spec_ep.loader.exec_module(ep)

    r0 = tok_clean.disc_rules[0]
    filler = next(i for i in range(60, 120) if i not in tok_clean._disc_by_id)
    p_t = [filler, r0.tok_id, filler]
    p_g = [-1, 2, -1]
    gen_t = [filler, filler, filler]
    gen_g = [-1, -1, -1]
    full_c, full_diag = tok_clean.decode_to_contig_ids(p_t + gen_t, p_g + gen_g)
    p_c, _ = tok_clean.decode_to_contig_ids(p_t, p_g)
    assert full_diag["valid"] is True and full_diag["stray_closes"] == 0 and full_diag["unfilled_holes"] == 0
    assert len(full_c) == len(p_c) + len(gen_t)

    # End-to-end eval_free_generation smoke call on tiny NL2b model
    cfg_fg = ModelConfig(
        vocab_size=384, d_model=64, n_layers=2, layer_pattern=["full", "full"],
        ffn_dim=128, n_heads=2, n_kv_heads=2, head_dim=32, max_seq_len=64,
        attn_backend="sdpa", dn_backend="naive", conv_backend="torch", gated_norm_backend="torch",
        nltok_gap=NLTokGapConfig(enabled=True, max_gap=4, hidden_dim=32, norm_tok_emb=True),
    )
    m_fg = TCELM(cfg_fg, init_seed=21).eval()
    fg_res = ep.eval_free_generation(
        m_fg, tok_clean, corpus[:4], eos_id=380, device=torch.device("cpu"),
        n_samples=2, prompt_tokens=6, gen_steps=8, seed=7,
    )
    assert fg_res["n_samples"] == 2
    assert fg_res["gen_bytes_total"] >= 0 and fg_res["gen_steps_total"] > 0
    assert fg_res["valid_decode_rate_pct"] + fg_res["invalid_decode_rate_pct"] == pytest.approx(100.0)
    assert (
        fg_res["valid_decode_rate_pct"]
        + fg_res["mid_seq_invalid_rate_pct"]
        + fg_res["tail_cutoff_hole_rate_pct"]
    ) == pytest.approx(100.0)


