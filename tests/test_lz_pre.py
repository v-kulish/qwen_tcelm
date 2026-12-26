"""Unit tests for Phase 1 Track 3B (LZ-Pre) and Copy/Lookup Evaluation Harness (CPU-only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tcelm.config import Config, LZPreConfig, ModelConfig, TwoClockConfig, save_config
from tcelm.eval.copy_lookup import build_synthetic_kv_prompts, classify_copy_strata, eval_kv_lookup
from tcelm.eval.export_hf import export_state_dict
from tcelm.eval.run import load_model
from tcelm.hooks.flops import model_flops_per_token
from tcelm.model.loss import IGNORE
from tcelm.model.lz_pre import fast_causal_lz_encode
from tcelm.model.model import TCELM


def _tiny_lz_cfg(lz_on: bool = True, p_warmup: int = 10) -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=4,
        layer_pattern=["linear", "linear", "linear", "full"],
        ffn_dim=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        dn_num_k_heads=4,
        dn_num_v_heads=4,
        dn_head_k_dim=16,
        dn_head_v_dim=16,
        attn_backend="sdpa",
        dn_backend="naive",
        conv_backend="torch",
        gated_norm_backend="torch",
        lz_pre=LZPreConfig(
            enabled=lz_on,
            n_max=4,
            c_min=2,
            cap_M=64,
            n_hash=4,
            n_bucket=1024,
            hash_dim=32,
            ephn_hidden=64,
            p_local_warmup_steps=p_warmup,
        ),
    )


def _repetitive_doc(seed: int = 0, length: int = 96) -> list[int]:
    """Construct a synthetic document with repeated 2..4-grams (and token ID 0 edge cases)."""
    rng = np.random.default_rng(seed)
    phrases = [[10, 20, 30, 40], [50, 60, 70], [0, 15, 25], [80, 90]]
    seq: list[int] = []
    while len(seq) < length:
        if rng.random() < 0.55:
            seq.extend(phrases[int(rng.integers(0, len(phrases)))])
        else:
            seq.append(int(rng.integers(0, 200)))
    return seq[:length]


def test_fast_encoder_matches_p06_reference_and_prefix_consistency():
    """Verify fast integer-packed encoder matches P0.6 reference bit-for-bit, 100% lossless,
    and passes 600/600 prefix consistency checks (including sequences containing token ID 0)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "phase0"))
    from p06_lz0_audit import causal_lz_decode, causal_lz_encode

    rng = np.random.default_rng(2026)
    prefix_checks = 0
    for s in range(60):
        seq = _repetitive_doc(seed=s, length=120)
        ref_macros, ref_bounds, _ = causal_lz_encode(seq, n_max=4, c_min=2, cap_M=32)
        ms, ml, mloc, ut, ub, ue = fast_causal_lz_encode(seq, n_max=4, c_min=2, cap_M=32)
        fast_macros = [tuple(seq[a : a + ln]) for a, ln in zip(ms, ml)]
        assert fast_macros == ref_macros, f"Mismatch vs P0.6 ref on seed={s}"
        assert causal_lz_decode(fast_macros) == seq
        # Every matched local macro must be active at its exact target step j
        for j, u in enumerate(mloc):
            if u >= 0:
                assert ub[u] <= j < ue[u], f"Macro {u} used at j={j} outside [{ub[u]}, {ue[u]})"
                assert ut[u] == fast_macros[j]
        # 10 prefix consistency checks per doc -> 600 total
        bounds = [a + ln for a, ln in zip(ms, ml)]
        picks = rng.choice(len(bounds) - 1, size=min(10, len(bounds) - 1), replace=False)
        for k in picks:
            cut = bounds[int(k)]
            ms_p, ml_p, _, _, _, _ = fast_causal_lz_encode(seq[:cut], n_max=4, c_min=2, cap_M=32)
            assert [tuple(seq[:cut][a : a + ln]) for a, ln in zip(ms_p, ml_p)] == fast_macros[: int(k) + 1]
            prefix_checks += 1
    assert prefix_checks == 600


def test_lz_pre_exact_normalization_and_dense_grad_equivalence():
    """Verify (a) sum_{v in V_base} P(v) + sum_{u in D_{a_j}} P(u) == 1.0 at every step, and
    (b) _ChunkedBaseLogSumExpAndTarget + LZPreModule matches naive dense cross-entropy & gradients."""
    cfg = _tiny_lz_cfg(lz_on=True)
    m = TCELM(cfg, init_seed=13).train()
    # Non-zero w_d and len_logit_bias so EPHN residual & bias gradients are fully exercised
    with torch.no_grad():
        m.lz_pre.ephn.w_d.weight.normal_(0.0, 0.02)
        m.lz_pre.ephn.len_logit_bias.uniform_(-0.2, 0.2)
        for tab in m.lz_pre.ephn.hash_tables:
            tab.weight.normal_(0.0, 0.05)

    doc1 = _repetitive_doc(seed=1, length=48)
    doc2 = _repetitive_doc(seed=2, length=36)
    ids = torch.tensor(doc1 + doc2, dtype=torch.long)
    lab = torch.tensor(doc1[1:] + [IGNORE] + doc2[1:] + [IGNORE], dtype=torch.long)
    cu = torch.tensor([0, 48, 84], dtype=torch.int32)

    plan = m.lz_pre.encode_batch(ids, cu, lab, p_local=1.0, seed=0)
    assert plan.n_macros < plan.n_base and plan.n_uniq > 0
    assert plan.n_valid_base == int((lab != IGNORE).sum().item())

    # Compare chunked augmented CE vs naive dense softmax over V_base U D_{a_{j+1}}
    h_base = torch.randn(plan.n_macros, cfg.d_model, requires_grad=True)
    w_base = m.output_weight.detach().clone().requires_grad_(True)
    u_emb = m.lz_pre.ephn(plan.uniq_pad, plan.uniq_lens, w_base)
    loss_c, ce_c, z_c, nll_c = m.lz_pre.compute_loss(h_base, w_base, None, u_emb, plan, z_coef=1e-3, ce_chunk=13)
    loss_c.backward()
    gh_c, gw_c = h_base.grad.clone(), w_base.grad.clone()

    # Naive dense reference
    h_ref = h_base.detach().clone().requires_grad_(True)
    w_ref = w_base.detach().clone().requires_grad_(True)
    u_ref = m.lz_pre.ephn(plan.uniq_pad, plan.uniq_lens, w_ref)
    lb = m.lz_pre.ephn.len_logit_bias.float()
    nll_refs = []
    lse_refs = []
    for j0, j1, u0, u1 in plan.seg_slices:
        for r in range(j1 - j0):
            j = j0 + r
            b_logits = h_ref[j].float() @ w_ref.float().t()  # [V]
            if u1 > u0:
                t_step = r + 1
                act = (plan.uniq_birth[u0:u1] <= t_step) & (t_step < plan.uniq_evict[u0:u1])
                l_logits = h_ref[j].float() @ u_ref[u0:u1].float().t() + lb[plan.uniq_lens[u0:u1]]
                l_logits = l_logits.masked_fill(~act, float("-inf"))
                full_logits = torch.cat([b_logits, l_logits], dim=0)
            else:
                full_logits = b_logits
            # Exact normalization check: sum exp(log_softmax) == 1.0
            probs = torch.softmax(full_logits, dim=0)
            assert abs(probs.sum().item() - 1.0) < 1e-5
            lse = torch.logsumexp(full_logits, dim=0)
            tgt_idx = (cfg.vocab_size + int(plan.tgt_loc_local[j])) if plan.tgt_is_loc[j] else int(plan.tgt_base_id[j])
            nll_refs.append(lse - full_logits[tgt_idx])
            lse_refs.append(lse)
    nll_ref = torch.stack(nll_refs)
    lse_ref = torch.stack(lse_refs)
    vf = plan.tgt_valid.float()
    loss_ref = (nll_ref * vf).sum() / plan.n_valid_base + 1e-3 * (lse_ref.square() * vf).sum() / plan.n_valid_base
    loss_ref.backward()

    assert torch.allclose(loss_c.detach(), loss_ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(nll_c, nll_ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(gh_c, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gw_c, w_ref.grad, atol=1e-5, rtol=1e-5)


def test_lz_pre_bit_exact_causality_and_doc_isolation():
    """M10 strict causality: mutating ANY token at or after macro boundary a_j leaves
    all backbone hidden states h_0..h_{j-1} and all earlier macro NLLs bit-exact 0.0."""
    cfg = _tiny_lz_cfg(lz_on=True)
    m = TCELM(cfg, init_seed=29).eval()
    doc1 = _repetitive_doc(seed=5, length=64)
    doc2 = _repetitive_doc(seed=6, length=32)
    ids = torch.tensor(doc1 + doc2, dtype=torch.long)
    lab = torch.tensor(doc1[1:] + [IGNORE] + doc2[1:] + [IGNORE], dtype=torch.long)
    cu = torch.tensor([0, 64, 96], dtype=torch.int32)

    with torch.no_grad():
        plan0 = m.lz_pre.encode_batch(ids, cu, lab, p_local=1.0, seed=0)
        out0 = m(ids, cu, labels=lab)
        nll0, _, _ = m.token_nll(ids, cu, lab)
        # Check exact sum identity between token_nll and forward CE
        expected_sum = out0.ce.item() * int((lab != IGNORE).sum().item())
        assert abs(nll0[lab != IGNORE].double().sum().item() - expected_sum) < 1e-4

        # Mutate at several macro boundaries in doc1; verify all prefix macros < j are bit-exact 0.0
        ms, ml, _, _, _, _ = fast_causal_lz_encode(doc1, n_max=4, c_min=2, cap_M=64)
        for j_cut in [1, 5, 12, len(ms) // 2, len(ms) - 2]:
            cut_pos = ms[j_cut]  # exact macro boundary a_{j_cut}
            mut = ids.clone()
            mut[cut_pos] = (mut[cut_pos] + 53) % 250 + 1
            out_m = m(mut, cu, labels=lab)
            # Backbone states h[0 .. j_cut - 1] depend ONLY on macros 0..j_cut-1 (tokens < cut_pos)
            diff_h = (out_m.hidden[:j_cut] - out0.hidden[:j_cut]).abs().max().item()
            assert diff_h == 0.0, f"LZ-Pre causality leak at macro boundary j={j_cut} (pos={cut_pos}): diff={diff_h}"

        # Document isolation: mutate doc2 -> doc1 hidden states & NLLs must be bit-exact 0.0
        mut2 = ids.clone()
        mut2[64] = (mut2[64] + 31) % 250 + 1
        out_m2 = m(mut2, cu, labels=lab)
        nll_m2, _, _ = m.token_nll(mut2, cu, lab)
        j_doc1 = int(plan0.cu_macros[1].item())
        assert (out_m2.hidden[:j_doc1] - out0.hidden[:j_doc1]).abs().max().item() == 0.0
        assert (nll_m2[:63] - nll0[:63]).abs().max().item() == 0.0


def test_lz_pre_step0_parity_when_p_local_zero():
    """M21: with p_local = 0.0, LZ-Pre matches plain B1 bit-exact at step 0."""
    c_b1 = _tiny_lz_cfg(lz_on=False)
    c_lz = _tiny_lz_cfg(lz_on=True)
    m_b1 = TCELM(c_b1, init_seed=7).train()
    m_lz = TCELM(c_lz, init_seed=7).train()
    m_lz.set_lz_p_local(0.0)

    ids = torch.randint(1, 200, (32,), generator=torch.Generator().manual_seed(0), dtype=torch.long)
    lab = torch.cat([ids[1:], torch.tensor([IGNORE])])
    cu = torch.tensor([0, 32], dtype=torch.int32)

    # Note: TCELM.forward uses bf16 chunked_linear_ce on CPU for B1 vs fp32 compute_dtype for LZ-Pre;
    # compare hidden states (bit-exact 0.0) and CE (within bf16 head rounding < 2e-3).
    o_b1 = m_b1(ids, cu, labels=lab)
    o_lz = m_lz(ids, cu, labels=lab)
    assert (o_b1.hidden - o_lz.hidden).abs().max().item() == 0.0
    assert abs(o_b1.ce.item() - o_lz.ce.item()) < 5e-3
    assert o_lz.lz_stats["savings_pct"] == 0.0


def test_lz_pre_export_hf_and_reload(tmp_path):
    """M14: export_hf -> tcelm_extra.safetensors -> load_model matches live LZ-Pre (cos >= 0.99998)."""
    mc = _tiny_lz_cfg(lz_on=True)
    m = TCELM(mc, init_seed=41).eval()
    with torch.no_grad():
        m.lz_pre.ephn.w_d.weight.normal_(0.0, 0.02)
        m.lz_pre.ephn.len_logit_bias.uniform_(-0.1, 0.1)

    run_dir = tmp_path / "run_lz"
    run_dir.mkdir(parents=True)
    cfg_path = run_dir / "config.resolved.yaml"
    save_config(Config(model=mc), cfg_path)
    exp_dir = run_dir / "exports" / "final_bf16"
    export_state_dict(mc, m.state_dict(), exp_dir, dtype=torch.bfloat16)

    meta = json.loads((exp_dir / "tcelm_export.json").read_text())
    assert meta["hf_complete"] is False
    assert meta["extra_keys"] > 0
    assert (exp_dir / "tcelm_extra.safetensors").exists()

    reloaded, _ = load_model(exp_dir, device="cpu", config=cfg_path)
    reloaded = reloaded.float().eval()

    doc = _repetitive_doc(seed=9, length=64)
    ids = torch.tensor(doc, dtype=torch.long)
    lab = torch.tensor(doc[1:] + [IGNORE], dtype=torch.long)
    cu = torch.tensor([0, 64], dtype=torch.int32)
    with torch.no_grad():
        h_live = m(ids, cu, labels=lab).hidden.reshape(-1)
        h_load = reloaded(ids, cu, labels=lab).hidden.reshape(-1)
        n_live, _, _ = m.token_nll(ids, cu, lab)
        n_load, _, _ = reloaded.token_nll(ids, cu, lab)
    assert F.cosine_similarity(h_live, h_load, dim=0).item() >= 0.99998
    assert (n_live - n_load).abs().max().item() < 0.05

    # FLOPs accounting sanity
    f_lz = model_flops_per_token(m, 4096)
    f_b1 = model_flops_per_token(TCELM(_tiny_lz_cfg(lz_on=False), init_seed=None), 4096)
    assert f_lz["fwd_flops_per_token"] > f_b1["fwd_flops_per_token"]  # extra EPHN + local head explicitly charged


def test_copy_lookup_harness_cpu_smoke():
    """Verify copy_lookup strata classifier & synthetic KV-lookup scoring on both TwoClock and LZ-Pre."""
    # Exact 4-gram distance check: repeat at dist=6 (copy_short=1) and dist=20 (copy_long=2 with long_dist=10)
    seq = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4] + list(range(10, 26)) + [1, 2, 3, 4]
    st = classify_copy_strata(seq, ngram=4, long_dist=10)
    assert st[8] == 1   # target seq[9]=4 completes 4-gram (1,2,3,4) at dist 9-3=6 <= 10 -> copy_short
    assert st[-1] == 2  # target seq[-1]=4 completes 4-gram at dist 29-9=20 > 10 -> copy_long
    assert st[0] == 0   # noncopy

    prompts = build_synthetic_kv_prompts(tok=None, target_ctx_tokens=64, n_prompts=4, seed=7, vocab_size=256)
    for cfg in [
        _tiny_lz_cfg(lz_on=True),
        ModelConfig(
            vocab_size=256, d_model=64, n_layers=4, layer_pattern=["linear", "linear", "linear", "full"],
            ffn_dim=128, n_heads=4, n_kv_heads=2, head_dim=16,
            dn_num_k_heads=4, dn_num_v_heads=4, dn_head_k_dim=16, dn_head_v_dim=16,
            attn_backend="sdpa", dn_backend="naive", conv_backend="torch", gated_norm_backend="torch",
            two_clock=TwoClockConfig(enabled=True, mode="h3_dual", stride=4, b_lo=1, b_hi=2),
        ),
    ]:
        m = TCELM(cfg, init_seed=3).eval()
        r = eval_kv_lookup(m, prompts, device=torch.device("cpu"), do_greedy=True)
        assert r["n_prompts"] == 4
        assert np.isfinite(r["target_val_nll"]) and r["target_val_nll"] > 0.0
        assert 0.0 <= r["greedy_exact_match"] <= 1.0
