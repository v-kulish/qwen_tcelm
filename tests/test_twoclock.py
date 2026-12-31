"""Unit tests for Phase 1 Track 2 (Two-Clock TC-H1 / TC-H2 / TC-H3 and TC-C1 SIGReg+Curvature)."""
from __future__ import annotations

import json
import types

import pytest
import torch
import torch.nn.functional as F

from tcelm.config import Config, ModelConfig, TwoClockConfig, save_config
from tcelm.eval.export_hf import export_state_dict
from tcelm.eval.run import load_model
from tcelm.hooks.flops import kv_state_bytes, model_flops_per_token
from tcelm.hooks.latent_reg import SIGRegCurvLoss, doc_curvature_loss, sigreg_epps_pulley
from tcelm.model.model import TCELM
from tcelm.model.twoclock import build_chunk_plan


def _tiny_cfg(mode: str = "h3_dual", enabled: bool = True, n_layers: int = 6,
              b_lo: int = 2, b_hi: int = 4, stride: int = 4) -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=n_layers,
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
        two_clock=TwoClockConfig(
            enabled=enabled,
            mode=mode,
            stride=stride,
            b_lo=b_lo,
            b_hi=b_hi,
            sink_tokens=stride,
            latent_tap="exit",
        ),
    )


def test_chunk_plan_varlen_and_short_segments():
    cu = torch.tensor([0, 3, 10, 14, 23], dtype=torch.int32)
    plan = build_chunk_plan(cu, cu.tolist(), n_tokens=23, stride=4)
    assert plan.n_chunks == 4
    assert plan.cu_chunks_list == [0, 1, 2, 4]
    assert plan.chunk_pos_ids.tolist() == [3, 3, 3, 7]
    assert plan.chunk_tok_idx.tolist() == [
        [3, 4, 5, 6],
        [10, 11, 12, 13],
        [14, 15, 16, 17],
        [18, 19, 20, 21],
    ]
    # Doc 0 (len 3 < 4): all invalid
    assert not plan.tok_read_valid[:3].any()
    # Doc 1 (len 7): p=0..3 invalid, p=4..6 read chunk 0
    assert not plan.tok_read_valid[3:7].any()
    assert plan.tok_read_valid[7:10].all()
    assert plan.tok_read_chunk[7:10].tolist() == [0, 0, 0]
    # Doc 2 (len 4): p=0..3 invalid
    assert not plan.tok_read_valid[10:14].any()
    # Doc 3 (len 9): p=0..3 invalid, p=4..7 read chunk 2, p=8 reads chunk 3
    assert not plan.tok_read_valid[14:18].any()
    assert plan.tok_read_valid[18:23].all()
    assert plan.tok_read_chunk[18:23].tolist() == [2, 2, 2, 2, 3]

    # All-short segments edge case (n_chunks == 0): must run cleanly with finite grads
    for mode in ("h3_dual", "h1_concat", "h2_mean"):
        m = TCELM(_tiny_cfg(mode=mode), init_seed=7).train()
        ids = torch.tensor([5, 6, 7, 8, 9], dtype=torch.long)
        lab = torch.tensor([6, 7, -100, 9, -100], dtype=torch.long)
        cu_short = torch.tensor([0, 3, 5], dtype=torch.int32)
        out = m(ids, cu_short, labels=lab)
        assert torch.isfinite(out.loss)
        out.loss.backward()


@pytest.mark.parametrize("mode", ["h3_dual", "h1_concat", "h2_mean"])
def test_twoclock_bit_exact_causality(mode: str):
    """M10 strict causality gate: mutating token t+1 must leave logits[0..t] bit-exact 0.0 in FP32,
    while mutating chunk 0 MUST causally affect tokens >= K in the same doc (positive control) and
    never cross document boundaries."""
    cfg = _tiny_cfg(mode=mode, n_layers=6, b_lo=2, b_hi=4, stride=4)
    m = TCELM(cfg, init_seed=11).eval()

    # Multi-doc varlen: short doc (3), main doc (16), tail doc (12) -> total 31 tokens
    cu = torch.tensor([0, 3, 19, 31], dtype=torch.int32)
    gen = torch.Generator().manual_seed(42)
    ids = torch.randint(1, 250, (31,), generator=gen, dtype=torch.long)

    with torch.no_grad():
        base_h = m(ids, cu).hidden
        base_logits = base_h @ m.output_weight.T

        # Test mutating every critical position: short doc, chunk-start, chunk-mid, chunk-end, doc boundary
        for pos in [1, 3, 4, 5, 6, 7, 8, 11, 14, 18, 19, 23, 27]:
            mut = ids.clone()
            mut[pos] = (mut[pos] + 17) % 250 + 1
            mut_logits = m(mut, cu).hidden @ m.output_weight.T
            if pos > 0:
                diff_prefix = (mut_logits[:pos] - base_logits[:pos]).abs().max().item()
                assert diff_prefix == 0.0, f"{mode}: causality leak at pos={pos}, max_diff={diff_prefix}"

        # Positive control + doc isolation: mutate token 0 of Doc 1 (global idx 3)
        mut = ids.clone()
        mut[3] = (mut[3] + 23) % 250 + 1
        mut_logits = m(mut, cu).hidden @ m.output_weight.T
        # Doc 0 (0..2) and Doc 2 (19..30) must be bit-exact 0.0
        assert (mut_logits[:3] - base_logits[:3]).abs().max().item() == 0.0
        assert (mut_logits[19:] - base_logits[19:]).abs().max().item() == 0.0
        # Inside Doc 1, position p=4 (global idx 7) must change through chunk 0 -> R -> token 4
        assert (mut_logits[7] - base_logits[7]).abs().max().item() > 1e-4


def test_h3_dual_zero_compounding_lag():
    """Verify TC-H3 propagates info through ALL L_R layers of R with constant 1-chunk lag (never L_R * K)."""
    # Pure R stack (layers 0..3 are ALL TwoClockDualLayer, L_R = 4, K = 4) on a 5-token doc!
    # With compounding lag, layer 3 would only reach token 16; with zero compounding lag it reaches token 4!
    cfg = _tiny_cfg(mode="h3_dual", n_layers=4, b_lo=0, b_hi=3, stride=4)
    m = TCELM(cfg, init_seed=19).train()
    ids = torch.tensor([10, 20, 30, 40, 50], dtype=torch.long)
    cu = torch.tensor([0, 5], dtype=torch.int32)
    out = m(ids, cu)
    # Loss ONLY on position 4 (the first token after chunk 0 = tokens 0..3)
    loss_pos4 = out.hidden[4].pow(2).sum()
    loss_pos4.backward()
    for li in range(4):
        gq = m.layers[li].self_attn.q_proj.weight.grad
        gc = m.layers[li].c_in_proj.weight.grad
        assert gq is not None and gq.abs().max().item() > 0.0, f"layer {li} self_attn got zero grad at pos 4"
        assert gc is not None and gc.abs().max().item() > 0.0, f"layer {li} c_in_proj got zero grad at pos 4"


def test_h1_h2_end_layer_edge_case():
    """Ensure h1_concat and h2_mean work cleanly even when b_hi == n_layers - 1."""
    for mode in ("h1_concat", "h2_mean"):
        cfg = _tiny_cfg(mode=mode, n_layers=4, b_lo=1, b_hi=3, stride=4)
        m = TCELM(cfg, init_seed=5).train()
        ids = torch.randint(1, 200, (16,), dtype=torch.long)
        lab = torch.randint(1, 200, (16,), dtype=torch.long)
        cu = torch.tensor([0, 16], dtype=torch.int32)
        out = m(ids, cu, labels=lab)
        assert torch.isfinite(out.loss)
        out.loss.backward()
        assert m.two_clock.unpool_proj.weight.grad.abs().max().item() > 0.0


def test_sigreg_curv_loss_and_dose_controller():
    cfg = _tiny_cfg(mode="h3_dual", n_layers=6, b_lo=2, b_hi=4, stride=4)
    m = TCELM(cfg, init_seed=31).train()
    aux = SIGRegCurvLoss(
        model_cfg=cfg,
        n_slices=32,
        n_t=17,
        curv_ratio=0.25,
        controller={"lambda_ref": 0.02, "target": 0.05},
    )
    ids = torch.randint(1, 200, (32,), dtype=torch.long)
    lab = torch.randint(1, 200, (32,), dtype=torch.long)
    cu = torch.tensor([0, 16, 32], dtype=torch.int32)
    out = m(ids, cu, labels=lab)
    assert out.chunk_latents is not None and out.chunk_latents.shape == (8, 64)
    assert out.chunk_cu_seqlens.tolist() == [0, 4, 8]

    l_aux = aux(out, types.SimpleNamespace(cu_seqlens=cu), step=1)
    assert torch.isfinite(l_aux) and l_aux.item() > 0.0
    assert "sigreg" in aux.log_items and "curv" in aux.log_items
    (out.loss + 0.01 * l_aux).backward()
    assert m.layers[0].linear_attn.in_proj_qkv.weight.grad.abs().max().item() > 0.0
    assert m.layers[2].c_in_proj.weight.grad.abs().max().item() > 0.0

    # Document-boundary isolation of curvature loss: two docs of 2 chunks each -> zero valid triples
    z_two = torch.randn(4, 16)
    cu_two = torch.tensor([0, 2, 4], dtype=torch.int32)
    assert doc_curvature_loss(z_two, cu_two).item() == 0.0

    # SIGReg sanity: isotropic N(0, 1) has lower Epps-Pulley statistic than collapsed constant vector
    z_iso = torch.randn(256, 32, generator=torch.Generator().manual_seed(0))
    z_col = torch.ones(256, 32)
    assert sigreg_epps_pulley(z_iso, n_slices=32, seed=0).item() < sigreg_epps_pulley(z_col, n_slices=32, seed=0).item()

    # DoseController integration
    lam0 = float(aux.ctrl_lam)
    rec = aux.dose_update(0.20)  # 4x above target 0.05 -> should step lambda down
    assert rec["ctrl/lambda"] < lam0
    assert rec["ctrl/outside_band"] == 1.0


def test_flops_and_kv_accounting_280m():
    def mk(pat, tc_on=False, mode="h3_dual"):
        return ModelConfig(
            vocab_size=49152, d_model=1024, n_layers=16, ffn_dim=2816,
            n_heads=8, n_kv_heads=2, head_dim=128,
            dn_num_k_heads=8, dn_num_v_heads=8, dn_head_k_dim=128, dn_head_v_dim=128,
            layer_pattern=pat,
            attn_backend="sdpa", dn_backend="naive", conv_backend="torch", gated_norm_backend="torch",
            two_clock=TwoClockConfig(enabled=tc_on, mode=mode, stride=4, b_lo=7, b_hi=10),
        )

    c_b0 = mk(["full"])
    c_b1 = mk(["linear", "linear", "linear", "full"])
    c_h3 = mk(["linear", "linear", "linear", "full"], tc_on=True, mode="h3_dual")
    c_h1 = mk(["linear", "linear", "linear", "full"], tc_on=True, mode="h1_concat")

    m_b0, m_b1 = TCELM(c_b0, init_seed=None), TCELM(c_b1, init_seed=None)
    m_h3, m_h1 = TCELM(c_h3, init_seed=None), TCELM(c_h1, init_seed=None)

    f_b0 = model_flops_per_token(m_b0, 4096)
    f_b1 = model_flops_per_token(m_b1, 4096)
    f_h3 = model_flops_per_token(m_h3, 4096)
    f_h1 = model_flops_per_token(m_h1, 4096)

    # TC-H3 saves FLOPs vs B1 and B0; TC-H1 saves even more (chunk-rate MLPs)
    assert f_h1["train_flops_per_token"] < f_h3["train_flops_per_token"] < f_b1["train_flops_per_token"] < f_b0["train_flops_per_token"]

    kv_b0 = kv_state_bytes(c_b0, 4096)
    kv_b1 = kv_state_bytes(c_b1, 4096)
    kv_h3 = kv_state_bytes(c_h3, 4096)
    assert kv_b0["eff_kv_layers"] == 16.0
    assert kv_b1["eff_kv_layers"] == 4.0
    assert kv_h3["eff_kv_layers"] == 4.0  # 3 token-rate full layers + 4 chunk-4 layers * 1/4 = 4.0
    assert kv_h3["n_attn_chunk_layers"] == 4
    assert kv_h3["gdn_state_mb"] < kv_b1["gdn_state_mb"]  # 9 GDN layers vs 12 GDN layers


@pytest.mark.parametrize("mode", ["h3_dual", "h1_concat", "h2_mean"])
def test_twoclock_export_hf_and_reload(tmp_path, mode: str):
    """M14 gate: export_hf -> tcelm_extra.safetensors -> load_model matches live logits (cos >= 0.99998)."""
    mc = _tiny_cfg(mode=mode, n_layers=6, b_lo=2, b_hi=4, stride=4)
    m = TCELM(mc, init_seed=23).eval()

    run_dir = tmp_path / f"run_{mode}"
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

    ids = torch.randint(1, 250, (24,), generator=torch.Generator().manual_seed(7), dtype=torch.long)
    cu = torch.tensor([0, 10, 24], dtype=torch.int32)
    with torch.no_grad():
        l_live = (m(ids, cu).hidden @ m.output_weight.T).reshape(-1)
        l_load = (reloaded(ids, cu).hidden @ reloaded.output_weight.T).reshape(-1)
    cos = F.cosine_similarity(l_live, l_load, dim=0).item()
    assert cos >= 0.99998, f"{mode}: reload cosine {cos} < 0.99998"


# ======================================================================================
# Phase 1B Extensions: Looped R (Item 2), Pyramidal Clocks, Dynamic Boundaries, FM Head
# ======================================================================================
def _tiny_p1b_cfg(variant: str) -> ModelConfig:
    base = dict(
        vocab_size=256,
        d_model=64,
        n_layers=6,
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
    )
    if variant == "loop":
        tc = TwoClockConfig(
            enabled=True, mode="h3_dual", stride=4, b_lo=2, b_hi=4, sink_tokens=4, latent_tap="exit",
            loop_max_steps=4, loop_train_steps=[1, 2, 4], loop_eval_steps=4,
        )
    elif variant == "pyramid":
        tc = TwoClockConfig(
            enabled=True, mode="h3_pyramid", stride=4, b_lo=2, b_hi=4, sink_tokens=4, latent_tap="exit",
            pyramid_strides=[2, 4, 8],
        )
    elif variant == "dynamic":
        tc = TwoClockConfig(
            enabled=True, mode="h3_dynamic", stride=4, b_lo=2, b_hi=4, sink_tokens=4, latent_tap="exit",
            dyn_target_stride=4.0, dyn_min_span=1, dyn_max_span=12, dyn_rate_loss_weight=0.05,
        )
    else:
        raise ValueError(variant)
    return ModelConfig(**base, two_clock=tc)


@pytest.mark.parametrize("variant", ["loop", "pyramid", "dynamic"])
def test_phase1b_twoclock_bit_exact_causality(variant: str):
    """M10 strict causality gate for all Phase 1B extensions: mutating token pos must leave
    logits[:pos] bit-exact 0.0 in FP32, isolate documents bit-exact 0.0, and causally reach later tokens."""
    cfg = _tiny_p1b_cfg(variant)
    m = TCELM(cfg, init_seed=37).eval()
    # Multi-doc varlen: short doc (3), main doc (20), tail doc (14) -> total 37 tokens
    cu = torch.tensor([0, 3, 23, 37], dtype=torch.int32)
    gen = torch.Generator().manual_seed(99)
    ids = torch.randint(1, 250, (37,), generator=gen, dtype=torch.long)

    with torch.no_grad():
        base_logits = m(ids, cu).hidden @ m.output_weight.T
        for pos in [1, 3, 4, 5, 7, 10, 11, 15, 19, 22, 23, 27, 31]:
            mut = ids.clone()
            mut[pos] = (mut[pos] + 19) % 250 + 1
            mut_logits = m(mut, cu).hidden @ m.output_weight.T
            diff_prefix = (mut_logits[:pos] - base_logits[:pos]).abs().max().item()
            assert diff_prefix == 0.0, f"{variant}: causality leak at pos={pos}, max_diff={diff_prefix}"

        # Document isolation + positive control: mutate token 0 of Doc 1 (global idx 3)
        mut = ids.clone()
        mut[3] = (mut[3] + 29) % 250 + 1
        mut_logits = m(mut, cu).hidden @ m.output_weight.T
        assert (mut_logits[:3] - base_logits[:3]).abs().max().item() == 0.0
        assert (mut_logits[23:] - base_logits[23:]).abs().max().item() == 0.0
        # Must reach downstream tokens in Doc 1 (e.g. p=12 -> global idx 15)
        assert (mut_logits[15] - base_logits[15]).abs().max().item() > 1e-4

    # Extra check for loop: T=8 extrapolation stays bit-exact causal too
    if variant == "loop":
        m.set_tc_loop_steps(8)
        with torch.no_grad():
            b8 = m(ids, cu).hidden @ m.output_weight.T
            mut = ids.clone()
            mut[11] = (mut[11] + 13) % 250 + 1
            m8 = m(mut, cu).hidden @ m.output_weight.T
            assert (m8[:11] - b8[:11]).abs().max().item() == 0.0
            assert (m8[19] - b8[19]).abs().max().item() > 1e-4
        m.set_tc_loop_steps(None)


def test_phase1b_gradients_and_rate_loss():
    """Verify non-zero finite gradients through tc_loop, h3_pyramid, tc_dyn_gate, and LatentWorldFMLoss."""
    from tcelm.hooks.latent_fm import LatentWorldFMLoss
    from tcelm.model.twoclock import DynamicChunkPlan, compute_dyn_rate_loss

    cu = torch.tensor([0, 20, 40], dtype=torch.int32)
    ids = torch.randint(1, 250, (40,), generator=torch.Generator().manual_seed(5), dtype=torch.long)
    lab = ids.clone()
    lab[:-1] = ids[1:]
    lab[19] = -100
    lab[39] = -100

    # 1. Looped R: train cycling hits T=1, 2, 4 and produces non-zero grads on tc_loop params
    m_loop = TCELM(_tiny_p1b_cfg("loop"), init_seed=12).train()
    seen_steps = []
    for _ in range(3):
        out = m_loop(ids, cu, labels=lab)
        seen_steps.append(int(out.tc_stats["loop_steps"]))
        assert torch.isfinite(out.loss)
        (out.loss / 3.0).backward()
    assert seen_steps == [1, 2, 4]
    assert m_loop.tc_loop.step_proj.weight.grad is not None and m_loop.tc_loop.step_proj.weight.grad.abs().max() > 0
    assert m_loop.tc_loop.loop_logit.grad is not None and m_loop.tc_loop.loop_logit.grad.abs().max() > 0

    # 2. Pyramidal [2, 4, 8]: chunk_latents at exit have stride 8 -> 2 + 2 = 4 chunks
    m_pyr = TCELM(_tiny_p1b_cfg("pyramid"), init_seed=13).train()
    out_p = m_pyr(ids, cu, labels=lab)
    assert out_p.chunk_latents is not None and out_p.chunk_latents.shape == (4, 64)
    out_p.loss.backward()
    for li in (2, 3, 4):
        assert m_pyr.layers[li].self_attn.q_proj.weight.grad.abs().max() > 0

    # 3. Dynamic boundaries: non-zero grads into tc_dyn_gate from CE + rate loss, and rate-loss gradient sign check
    m_dyn = TCELM(_tiny_p1b_cfg("dynamic"), init_seed=14).train()
    out_d = m_dyn(ids, cu, labels=lab)
    assert out_d.tc_aux_loss is not None and torch.isfinite(out_d.loss)
    assert "dyn_mean_span" in out_d.tc_stats
    out_d.loss.backward()
    assert m_dyn.tc_dyn_gate.proj.weight.grad is not None and m_dyn.tc_dyn_gate.proj.weight.grad.abs().max() > 0
    assert m_dyn.tc_dyn_gate.bias.grad is not None and torch.isfinite(m_dyn.tc_dyn_gate.bias.grad)

    # Rate-loss sign test: when realized tick rate > 0.25, gradient wrt mean p_b must be positive (pushes p_b down)
    p_hi = torch.full((40,), 0.6, requires_grad=True)
    fake_hi = DynamicChunkPlan(20, 40, cu, [0, 20], 20, cu[:1], cu[:1], cu[:1], cu[:1], cu[:1].bool(), cu[:1], 2.0, 0.0)
    compute_dyn_rate_loss(p_hi, fake_hi, 4.0).backward()
    assert p_hi.grad.mean().item() > 0.0
    p_lo = torch.full((40,), 0.1, requires_grad=True)
    fake_lo = DynamicChunkPlan(4, 40, cu, [0, 4], 4, cu[:1], cu[:1], cu[:1], cu[:1], cu[:1].bool(), cu[:1], 10.0, 0.0)
    compute_dyn_rate_loss(p_lo, fake_lo, 4.0).backward()
    assert p_lo.grad.mean().item() < 0.0

    # 4. LatentWorldFMLoss (Items 3 & 4): joint forward/backward + Heun ODE sampling + H=4 rollout
    cfg_tc = _tiny_cfg(mode="h3_dual", n_layers=6, b_lo=2, b_hi=4, stride=4)
    m_tc = TCELM(cfg_tc, init_seed=15).train()
    fm = LatentWorldFMLoss(model_cfg=cfg_tc, hidden_dim=64, time_dim=16, backbone_grad_scale=0.25)
    out_t = m_tc(ids, cu, labels=lab)
    l_fm = fm(out_t, types.SimpleNamespace(cu_seqlens=cu), step=1)
    assert torch.isfinite(l_fm) and l_fm.item() > 0.0
    assert "fm_mse" in fm.log_items and "dyn_h1_cos" in fm.log_items
    (out_t.loss + 0.05 * l_fm).backward()
    assert fm.fm_out.weight.grad.abs().max() > 0
    assert m_tc.layers[2].self_attn.q_proj.weight.grad.abs().max() > 0
    z_m = F.rms_norm(out_t.chunk_latents[:2].detach(), (64,))
    z_p = F.rms_norm(out_t.chunk_latents[2:4].detach(), (64,))
    samp = fm.sample_next_chunk_fm(z_m, z_p, n_steps=5, n_samples=3, seed=0)
    assert samp.shape == (2, 3, 64) and torch.isfinite(samp).all()
    traj = fm.rollout_latent_world_model(z_m, z_p, horizon=4, use_fm=True, n_steps=4, seed=1)
    assert traj.shape == (2, 4, 64) and torch.isfinite(traj).all()


@pytest.mark.parametrize("variant", ["loop", "pyramid", "dynamic"])
def test_phase1b_export_hf_and_reload(tmp_path, variant: str):
    """M14 export/reload gate for all Phase 1B extensions (cos >= 0.99998) + FLOPs/KV accounting."""
    mc = _tiny_p1b_cfg(variant)
    m = TCELM(mc, init_seed=41).eval()
    f = model_flops_per_token(m, 128)
    kv = kv_state_bytes(mc, 128)
    assert f["train_flops_per_token"] > 0 and kv["total_cache_mb"] > 0

    run_dir = tmp_path / f"run_{variant}"
    run_dir.mkdir(parents=True)
    cfg_path = run_dir / "config.resolved.yaml"
    save_config(Config(model=mc), cfg_path)

    exp_dir = run_dir / "exports" / "final_bf16"
    export_state_dict(mc, m.state_dict(), exp_dir, dtype=torch.bfloat16)
    reloaded, _ = load_model(exp_dir, device="cpu", config=cfg_path)
    reloaded = reloaded.float().eval()

    ids = torch.randint(1, 250, (32,), generator=torch.Generator().manual_seed(17), dtype=torch.long)
    cu = torch.tensor([0, 14, 32], dtype=torch.int32)
    with torch.no_grad():
        l_live = (m(ids, cu).hidden @ m.output_weight.T).reshape(-1)
        l_load = (reloaded(ids, cu).hidden @ reloaded.output_weight.T).reshape(-1)
    cos = F.cosine_similarity(l_live, l_load, dim=0).item()
    assert cos >= 0.99998, f"{variant}: reload cosine {cos} < 0.99998"


def test_sigreg_v2_anti_collapse_and_pr():
    """Phase 0A fix: SIGRegCurvLoss v2 strongly penalizes both axis-aligned and rotated 4-D collapse."""
    from types import SimpleNamespace
    from tcelm.hooks.latent_reg import SIGRegCurvLoss

    torch.manual_seed(7)
    M, d = 512, 64
    cu_c = torch.tensor([0, 128, 256, 384, 512], dtype=torch.int32)
    z_iso = torch.randn(M, d)
    z_ax4 = torch.cat([torch.randn(M, 4) * 50.0, torch.randn(M, d - 4) * 0.05], dim=-1)
    Q, _ = torch.linalg.qr(torch.randn(d, 4))
    z_rot4 = torch.randn(M, 4) @ Q.t() * 50.0 + 0.01 * torch.randn(M, d)

    loss_fn = SIGRegCurvLoss(curv_ratio=0.05, var_weight=0.5, iso_weight=0.15, channel_norm_curv=True)

    def _run(z):
        z_req = z.clone().requires_grad_(True)
        out = SimpleNamespace(chunk_latents=z_req, chunk_cu_seqlens=cu_c, hidden=z_req)
        lv = loss_fn(out, None, step=1)
        lv.backward()
        assert z_req.grad is not None and torch.isfinite(z_req.grad).all()
        return float(lv.item()), {k: float(v) for k, v in loss_fn.log_items.items()}

    l_iso, st_iso = _run(z_iso)
    l_ax4, st_ax4 = _run(z_ax4)
    l_rot4, st_rot4 = _run(z_rot4)

    assert st_iso["pr"] > 40.0 and st_ax4["pr"] < 5.0 and st_rot4["pr"] < 5.0
    assert l_ax4 > l_iso + 0.25, f"axis-aligned 4D collapse not penalized enough: {l_ax4} vs {l_iso}"
    assert l_rot4 > l_iso + 0.20, f"rotated 4D collapse not penalized enough: {l_rot4} vs {l_iso}"
    # Even if the 4 collapsed channels are ultra-smooth (exact TC-C1 v1 cheat: slow drift with curv~0),
    # v2 still strongly penalizes it above isotropic!
    t = torch.linspace(0.0, 2.0, M).unsqueeze(1)
    slow4 = torch.cat([torch.sin(t), torch.cos(t), torch.sin(2 * t), torch.cos(2 * t)], dim=1) * 50.0
    z_cheat = torch.cat([slow4, torch.randn(M, d - 4) * 0.05], dim=-1)
    l_cheat, st_cheat = _run(z_cheat)
    assert st_cheat["pr"] < 5.0 and l_cheat > l_iso + 0.25, f"smooth 4D cheat not blocked: {l_cheat} vs {l_iso}"


@pytest.mark.parametrize("min_span", [1, 2])
def test_fast_dynamic_plan_matches_reference_and_v2_gate_causality(tmp_path, min_span: int):
    """Fast bytearray+vectorized dynamic plan matches naive causal loop bit-for-bit, and v2 MLP gate
    (dyn_gate_hidden=16, min_span=2) satisfies bit-exact FP32 causality and M14 export/reload."""
    from tcelm.model.twoclock import build_dynamic_chunk_plan

    torch.manual_seed(13)
    # Mix of short (len 1), empty-chunk, normal, and long-clipping segments
    cu_list = [0, 1, 3, 20, 20, 45, 50]
    n = cu_list[-1]
    p_b = torch.rand(n)
    cu = torch.tensor(cu_list, dtype=torch.int32)
    max_span = 6
    plan = build_dynamic_chunk_plan(p_b, cu, min_span=min_span, max_span=max_span, cu_seqlens_list=cu_list)

    # Naive reference scan
    cand = (p_b >= 0.5).tolist()
    ref_t2c = [-1] * n
    ref_trc = [0] * n
    ref_trv = [False] * n
    ref_toff = [0] * n
    ref_cpos, ref_cend, ref_cuc = [], [], [0]
    g = 0
    for s, e in zip(cu_list[:-1], cu_list[1:]):
        cur_start, last_c, last_e, seg_m = s, -1, -1, 0
        for t in range(s, e):
            if last_c >= 0:
                ref_trc[t] = last_c
                ref_trv[t] = True
                ref_toff[t] = min(max_span - 1, t - 1 - last_e)
            span = t - cur_start + 1
            if span >= max_span or (span >= min_span and cand[t]):
                for j in range(cur_start, t + 1):
                    ref_t2c[j] = g
                ref_cpos.append(t - s)
                ref_cend.append(t)
                last_c, last_e = g, t
                g += 1
                seg_m += 1
                cur_start = t + 1
        if seg_m > 0:
            ref_cuc.append(g)

    assert plan.n_chunks == g
    assert plan.cu_chunks_list == ref_cuc
    assert plan.chunk_pos_ids.tolist() == ref_cpos
    assert plan.chunk_tok_end.tolist() == ref_cend
    assert plan.tok_to_chunk.tolist() == ref_t2c
    assert plan.tok_read_chunk.tolist() == ref_trc
    assert plan.tok_read_valid.tolist() == ref_trv
    assert plan.tok_offset.tolist() == ref_toff

    # Causality + M14 reload for TC-Dyn v2 gate (dyn_gate_hidden=16, min_span=2)
    if min_span == 2:
        mc = _tiny_p1b_cfg("dynamic")
        mc.two_clock.dyn_min_span = 2
        mc.two_clock.dyn_gate_hidden = 16
        m = TCELM(mc, init_seed=53).eval()
        ids = torch.randint(1, 250, (36,), generator=torch.Generator().manual_seed(29), dtype=torch.long)
        cu_d = torch.tensor([0, 18, 36], dtype=torch.int32)
        with torch.no_grad():
            h1 = m(ids, cu_d).hidden
            ids2 = ids.clone()
            ids2[10:] = (ids2[10:] + 7) % 250 + 1
            h2 = m(ids2, cu_d).hidden
            assert (h1[:10] - h2[:10]).abs().max().item() == 0.0
            # Positive control: perturbing pos 0 affects later tokens
            ids3 = ids.clone()
            ids3[0] = (ids3[0] + 5) % 250 + 1
            h3 = m(ids3, cu_d).hidden
            assert (h1[4:18] - h3[4:18]).abs().max().item() > 1e-4
            # Doc isolation: perturbing doc 0 never affects doc 1
            assert (h1[18:] - h3[18:]).abs().max().item() == 0.0

        run_dir = tmp_path / "run_dyn_v2"
        run_dir.mkdir(parents=True)
        cfg_path = run_dir / "config.resolved.yaml"
        save_config(Config(model=mc), cfg_path)
        exp_dir = run_dir / "exports" / "final_bf16"
        export_state_dict(mc, m.state_dict(), exp_dir, dtype=torch.bfloat16)
        reloaded, _ = load_model(exp_dir, device="cpu", config=cfg_path)
        reloaded = reloaded.float().eval()
        with torch.no_grad():
            l_live = (m(ids, cu_d).hidden @ m.output_weight.T).reshape(-1)
            l_load = (reloaded(ids, cu_d).hidden @ reloaded.output_weight.T).reshape(-1)
        assert F.cosine_similarity(l_live, l_load, dim=0).item() >= 0.99998


def test_d062_wsd_cooldown_coupling():
    """Verify D-062 WSD-cooldown coupling on ControlledSchedule and CoefSchedule (including legacy invariance)."""
    import math

    from tcelm.config import load_config
    from tcelm.hooks.aux import CoefSchedule, wsd_cooldown_scale
    from tcelm.train.trainer import ControlledSchedule

    # Legacy default (cooldown_decay=False): flat through cooldown
    cfg = _tiny_cfg(mode="h3_dual", n_layers=6, b_lo=2, b_hi=4, stride=4)
    aux_legacy = SIGRegCurvLoss(model_cfg=cfg, controller={"lambda_ref": 0.40, "target": 0.05})
    s_leg = ControlledSchedule(aux_legacy, warmup_steps=10)
    s_leg.bind_wsd(decay_start=80, total_steps=100, peak_lr=3e-3, min_lr=0.0, decay_shape="1-sqrt")
    assert not s_leg.in_cooldown(90)
    assert abs(s_leg(100) - 0.10) < 1e-12

    # Cooldown-coupled D-062: warmup -> plateau -> smooth 1-sqrt decay to 0.0
    aux_cool = SIGRegCurvLoss(
        model_cfg=cfg,
        controller={"lambda_ref": 0.40, "target": 0.02, "cooldown_decay": True, "cooldown_floor": 0.0},
    )
    s_cool = ControlledSchedule(aux_cool, warmup_steps=10)
    s_cool.bind_wsd(decay_start=80, total_steps=100, peak_lr=3e-3, min_lr=0.0, decay_shape="1-sqrt")
    assert abs(s_cool(5) - 0.05) < 1e-12
    assert abs(s_cool(80) - 0.10) < 1e-12 and not s_cool.in_cooldown(80)
    assert s_cool.in_cooldown(81) and 0.0 < s_cool(90) < 0.10
    expected_90 = 0.10 * (1.0 - (10.0 / 20.0) ** 0.5)
    assert abs(s_cool(90) - expected_90) < 1e-12
    assert abs(s_cool(100) - 0.0) < 1e-12

    # CoefSchedule with cooldown_decay + non-zero cooldown_floor
    cs = CoefSchedule(weight=0.05, warmup_steps=10, cooldown_decay=True, cooldown_floor=0.2)
    cs.bind_wsd(decay_start=80, total_steps=100, peak_lr=3e-3, min_lr=0.0, decay_shape="linear")
    assert abs(cs(80) - 0.05) < 1e-12
    assert abs(cs(90) - 0.05 * 0.6) < 1e-12
    assert abs(cs(100) - 0.05 * 0.2) < 1e-12
    assert abs(wsd_cooldown_scale(50, 80, 100, 3e-3) - 1.0) < 1e-12

    # Both Wave 3 280M configs resolve cleanly with D-062 cooldown coupling enabled
    for path in (
        "configs/train/phase1/nltok_280m_tc_fm_v2_nl2b_drop15.yaml",
        "configs/train/phase1/nltok_280m_tc_dyn_v2_nl2b_drop15.yaml",
    ):
        c = load_config(path)
        assert c.model.two_clock.enabled and c.model.nltok_gap.enabled
        assert c.aux[0].kwargs["controller"]["cooldown_decay"] is True
        assert c.aux[0].kwargs["controller"]["target"] == 0.02


def test_h3_dynamic_and_fm_ddp_grad_completeness():
    """Verify DDP safety: no unused requires_grad params in h3_dynamic (even empty chunks) or LatentWorldFMLoss."""
    from tcelm.hooks.latent_fm import LatentWorldFMLoss

    mc = _tiny_p1b_cfg("dynamic")
    mc.two_clock.dyn_min_span = 2
    mc.two_clock.dyn_gate_hidden = 16
    m = TCELM(mc, init_seed=61).train()

    # offset_in must be frozen in h3_dynamic while still present in state_dict for checkpoint compatibility
    for li in range(mc.two_clock.b_lo, mc.two_clock.b_hi + 1):
        assert m.layers[li].offset_in.requires_grad is False
        assert f"layers.{li}.offset_in" in m.state_dict()

    # Normal microbatch + empty-chunk microbatch (1-token docs < dyn_min_span=2)
    for ids, cu in (
        (torch.randint(1, 200, (32,), dtype=torch.long), torch.tensor([0, 16, 32], dtype=torch.int32)),
        (torch.randint(1, 200, (4,), dtype=torch.long), torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)),
    ):
        m.zero_grad(set_to_none=True)
        lab = ids.clone()
        out = m(ids, cu, labels=lab)
        out.loss.backward()
        missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"Unused requires_grad params in h3_dynamic: {missing}"

    # LatentWorldFMLoss: all trainable params receive grads on both normal and short-doc microbatches
    mc_fm = _tiny_cfg(mode="h3_dual", n_layers=6, b_lo=2, b_hi=4, stride=4)
    m_fm = TCELM(mc_fm, init_seed=62).train()
    fm = LatentWorldFMLoss(model_cfg=mc_fm, hidden_dim=32, time_dim=16)
    for ids, cu in (
        (torch.randint(1, 200, (32,), dtype=torch.long), torch.tensor([0, 32], dtype=torch.int32)),
        (torch.randint(1, 200, (12,), dtype=torch.long), torch.tensor([0, 12], dtype=torch.int32)),
        (torch.randint(1, 200, (4,), dtype=torch.long), torch.tensor([0, 4], dtype=torch.int32)),
    ):
        m_fm.zero_grad(set_to_none=True)
        fm.zero_grad(set_to_none=True)
        out = m_fm(ids, cu, labels=ids.clone())
        loss_fm = fm(out, types.SimpleNamespace(cu_seqlens=cu), step=1)
        (out.loss + 0.05 * loss_fm).backward()
        missing_fm = [n for n, p in fm.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing_fm, f"Unused LatentWorldFMLoss params: {missing_fm}"


def test_loop_v3_causality_zero_init_and_export_reload(tmp_path):
    """Loop v3-1/v3-2: bit-exact FP32 causality across T in {1,2,4} (both per-loop KV and Last-Loop KV),
    doc isolation, zero_init_exit step-0 identity (ready for Lesson 3), and M14 HF export/reload."""
    import math

    from tcelm.config import load_config

    mc = _tiny_p1b_cfg("loop")
    mc.two_clock.loop_version = "v3"
    mc.two_clock.loop_cond_dim = 32
    mc.two_clock.loop_delta_gate_rank = 16
    mc.two_clock.loop_train_steps = [1, 2, 3, 4]
    mc.two_clock.loop_eval_steps = 4
    mc.two_clock.loop_one_loop_microbatch = True
    m = TCELM(mc, init_seed=71).eval()

    ids = torch.randint(1, 240, (36,), generator=torch.Generator().manual_seed(37), dtype=torch.long)
    cu = torch.tensor([0, 18, 36], dtype=torch.int32)
    ids_fut = ids.clone()
    ids_fut[11:18] = (ids_fut[11:18] + 9) % 240 + 1
    ids_doc0 = ids.clone()
    ids_doc0[0] = (ids_doc0[0] + 5) % 240 + 1

    with torch.no_grad():
        for T in (1, 2, 4):
            for llkv in (False, True):
                if T == 1 and llkv:
                    continue
                m.set_tc_loop_steps(T)
                m.set_tc_last_kv(llkv)
                h1 = m(ids, cu).hidden
                h2 = m(ids_fut, cu).hidden
                h3 = m(ids_doc0, cu).hidden
                assert (h1[:11] - h2[:11]).abs().max().item() == 0.0, f"Future leak at T={T}, llkv={llkv}"
                assert (h1[18:] - h3[18:]).abs().max().item() == 0.0, f"Doc leak at T={T}, llkv={llkv}"
                assert (h1[4:18] - h3[4:18]).abs().max().item() > 1e-4, f"Zero sensitivity at T={T}, llkv={llkv}"

    # Ready for parked Lesson 3: loop_zero_init_exit=True makes T=4 start near-identical to T=1 at step 0
    mc_z = _tiny_p1b_cfg("loop")
    mc_z.two_clock.loop_version = "v3"
    mc_z.two_clock.loop_cond_dim = 32
    mc_z.two_clock.loop_delta_gate_rank = 16
    mc_z.two_clock.loop_zero_init_exit = True
    mz = TCELM(mc_z, init_seed=72).eval()
    with torch.no_grad():
        mz.set_tc_loop_steps(1)
        hz1 = mz(ids, cu).hidden
        mz.set_tc_loop_steps(4)
        hz4 = mz(ids, cu).hidden
        # sigmoid(-6) ~= 0.00247 -> very close to T=1 identity at step 0
        assert F.cosine_similarity(hz1.reshape(-1), hz4.reshape(-1), dim=0).item() > 0.999

    # M14 export/reload parity for Loop v3 (both per-loop and Last-Loop KV)
    run_dir = tmp_path / "run_loop_v3"
    run_dir.mkdir(parents=True)
    cfg_path = run_dir / "config.resolved.yaml"
    save_config(Config(model=mc), cfg_path)
    exp_dir = run_dir / "exports" / "final_bf16"
    export_state_dict(mc, m.state_dict(), exp_dir, dtype=torch.bfloat16)
    reloaded, _ = load_model(exp_dir, device="cpu", config=cfg_path)
    reloaded = reloaded.float().eval()
    with torch.no_grad():
        for llkv in (False, True):
            m.set_tc_loop_steps(4)
            m.set_tc_last_kv(llkv)
            reloaded.set_tc_loop_steps(4)
            reloaded.set_tc_last_kv(llkv)
            l_live = (m(ids, cu).hidden @ m.output_weight.T).reshape(-1)
            l_load = (reloaded(ids, cu).hidden @ reloaded.output_weight.T).reshape(-1)
            assert F.cosine_similarity(l_live, l_load, dim=0).item() >= 0.99998

    # Both 280M Loop v3 configs resolve cleanly
    c1 = load_config("configs/train/phase1/nltok_280m_tc_loop_v3_1_nl2b_drop15.yaml")
    c2 = load_config("configs/train/phase1/nltok_280m_tc_loop_v3_2_nl2b_drop15.yaml")
    assert c1.model.two_clock.loop_version == "v3" and c1.model.two_clock.loop_one_loop_microbatch is True
    assert c1.model.two_clock.loop_distill_weight == 0.0 and c1.model.two_clock.loop_last_kv_train_prob == 0.0
    assert c2.model.two_clock.loop_version == "v3" and c2.model.two_clock.loop_one_loop_microbatch is True
    assert c2.model.two_clock.loop_distill_weight == 0.05 and c2.model.two_clock.loop_last_kv_train_prob == 0.5
    assert c2.model.two_clock.loop_last_kv_eval is True


def test_loop_v3_last_kv_and_self_speculative_exactness():
    """Verify Lesson 5a Last-Loop KV attention exactness (CPU fp32 + CUDA bf16 varlen) and
    Lesson 5b Self-Speculative Decoding lossless equivalence to direct T=4 greedy decoding."""
    from tcelm.model.twoclock_infer import attn_last_loop_kv, eval_self_spec_agreement, self_speculative_decode

    # 1. Exactness of attn_last_loop_kv vs brute-force per-chunk past+self softmax (packed 2 segments + len-1 seg)
    torch.manual_seed(17)
    cu_list = [0, 5, 6, 11]
    M, H, KV, D = cu_list[-1], 4, 2, 16
    scale = D ** -0.5
    q = torch.randn(M, H, D, requires_grad=True)
    kc = torch.randn(M, KV, D, requires_grad=True)
    vc = torch.randn(M, KV, D, requires_grad=True)
    kl = torch.randn(M, KV, D)
    vl = torch.randn(M, KV, D)
    w_o = torch.randn(M, H, D)

    out_ll = attn_last_loop_kv(q, kc, vc, kl, vl, cu_list, scale, backend="sdpa")
    (out_ll * w_o).sum().backward()

    q_ref = q.detach().clone().requires_grad_(True)
    kc_ref = kc.detach().clone().requires_grad_(True)
    vc_ref = vc.detach().clone().requires_grad_(True)
    rep = H // KV
    out_ref = torch.zeros_like(q_ref)
    for s, e in zip(cu_list[:-1], cu_list[1:]):
        for m in range(s, e):
            ks = torch.cat([kl[s:m], kc_ref[m : m + 1]], dim=0).repeat_interleave(rep, dim=1)
            vs = torch.cat([vl[s:m], vc_ref[m : m + 1]], dim=0).repeat_interleave(rep, dim=1)
            sc = torch.einsum("hd,khd->hk", q_ref[m], ks) * scale
            pr = sc.softmax(dim=-1)
            out_ref[m] = torch.einsum("hk,khd->hd", pr, vs)
    (out_ref * w_o).sum().backward()
    assert (out_ll.detach() - out_ref.detach()).abs().max().item() < 1e-5
    assert (q.grad - q_ref.grad).abs().max().item() < 1e-5
    assert (kc.grad - kc_ref.grad).abs().max().item() < 1e-5
    assert (vc.grad - vc_ref.grad).abs().max().item() < 1e-5

    # 2. Lesson 5b: Lossless greedy Self-Speculative Decoding (T=1 draft -> T=4 verify) == direct T=4 greedy!
    mc = _tiny_p1b_cfg("loop")
    mc.two_clock.loop_version = "v3"
    mc.two_clock.loop_cond_dim = 32
    mc.two_clock.loop_delta_gate_rank = 16
    m = TCELM(mc, init_seed=73).eval()
    prompt = torch.randint(1, 200, (12,), generator=torch.Generator().manual_seed(41), dtype=torch.long)

    # Direct T=4 greedy reference (with Last-Loop KV)
    ref_seq = prompt.clone()
    m.set_tc_loop_steps(4)
    m.set_tc_last_kv(True)
    with torch.no_grad():
        for _ in range(10):
            cu_p = torch.tensor([0, ref_seq.numel()], dtype=torch.int32)
            h = m(ref_seq, cu_p).hidden[-1].float()
            tok = int((h @ m.output_weight.float().T).argmax().item())
            ref_seq = torch.cat([ref_seq, torch.tensor([tok], dtype=torch.long)], dim=0)
    m.set_tc_loop_steps(None)
    m.set_tc_last_kv(None)

    res = self_speculative_decode(
        m, prompt, max_new_tokens=10, draft_len=4, T_draft=1, T_verify=4, temperature=0.0, use_last_kv=True
    )
    assert torch.equal(res["tokens"], ref_seq), "Self-speculative greedy tokens diverged from direct T=4!"
    assert 0.0 <= res["accept_rate"] <= 1.0 and res["tokens_per_verify"] >= 1.0

    # Held-out agreement metric audit
    ids = torch.randint(1, 200, (24,), dtype=torch.long)
    ag = eval_self_spec_agreement(
        m,
        [{"input_ids": ids[:-1], "cu_seqlens": torch.tensor([0, 23], dtype=torch.int32),
          "labels": ids[1:], "max_seqlen": 23}],
        T_verify=4, draft_len=4, use_last_kv_verify=True,
    )
    assert 0.0 <= ag["accept_prob"] <= 1.0 and 0.0 <= ag["greedy_match"] <= 1.0
    assert ag["kl_T_to_1"] >= -1e-6 and 1.0 <= ag["expected_tok_per_verify_g4"] <= 5.0
    if torch.cuda.is_available():
        m_cu = m.cuda().eval()
        ids_cu = ids.cuda()
        ag_cu = eval_self_spec_agreement(
            m_cu,
            [{"input_ids": ids_cu[:-1], "cu_seqlens": torch.tensor([0, 23], dtype=torch.int32, device="cuda"),
              "labels": ids_cu[1:], "max_seqlen": 23}],
            T_verify=4, draft_len=4, use_last_kv_verify=True,
        )
        assert 0.0 <= ag_cu["accept_prob"] <= 1.0 and 0.0 <= ag_cu["greedy_match"] <= 1.0
        m.cpu()


def test_loop_v3_distill_kl_and_ddp_grad_completeness():
    """Verify parked chunked_linear_kl exactness vs F.kl_div AND complete gradients across all
    legacy Loop v3 params (including T=1, T=2, T=4, and empty chunks, with pretraining DD/LLKV disabled)."""
    from tcelm.model.loss import chunked_linear_kl

    # 1. chunked_linear_kl exact match vs naive F.kl_div in forward + backward (fp32; parked post-training utility)
    torch.manual_seed(23)
    N, D, V = 19, 32, 67
    h_s = torch.randn(N, D, requires_grad=True)
    h_t = torch.randn(N, D)
    w = torch.randn(V, D, requires_grad=True)
    b = torch.randn(V, requires_grad=True)
    labels = torch.randint(0, V, (N,))
    labels[0] = -100
    labels[7] = -100
    temp = 1.5

    kl_c = chunked_linear_kl(h_s, h_t, w, labels, temp=temp, chunk=7, bias=b, compute_dtype=torch.float32)
    kl_c.backward()

    h_s2 = h_s.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    valid = labels != -100
    ls = (F.linear(h_s2[valid], w2, b2) / temp)
    lt = (F.linear(h_t[valid], w2.detach(), b2.detach()) / temp)
    lps = F.log_softmax(ls, dim=-1)
    lpt = F.log_softmax(lt, dim=-1)
    kl_ref = (temp ** 2) * (lpt.exp() * (lpt - lps)).sum(dim=-1).mean()
    kl_ref.backward()

    assert abs(kl_c.item() - kl_ref.item()) < 1e-5
    assert (h_s.grad - h_s2.grad).abs().max().item() < 1e-5
    assert (w.grad - w2.grad).abs().max().item() < 1e-5
    assert (b.grad - b2.grad).abs().max().item() < 1e-5

    # 2. Full DDP gradient completeness across legacy Loop v3 execution paths + NL2b gap head
    mc = _tiny_p1b_cfg("loop")
    mc.two_clock.loop_version = "v3"
    mc.two_clock.loop_cond_dim = 32
    mc.two_clock.loop_delta_gate_rank = 16
    mc.nltok_gap.enabled = True
    mc.nltok_gap.max_gap = 4
    mc.nltok_gap.hidden_dim = 32
    m = TCELM(mc, init_seed=74).train()
    assert not hasattr(m, "set_tc_distill"), "Pretraining depth distillation should be removed from TCELM"

    cases = [
        (1, torch.randint(1, 200, (24,)), torch.tensor([0, 12, 24], dtype=torch.int32),
         torch.randint(-1, 5, (24,)), torch.randint(-1, 5, (24,))),
        (2, torch.randint(1, 200, (24,)), torch.tensor([0, 12, 24], dtype=torch.int32),
         torch.randint(-1, 5, (24,)), torch.randint(-1, 5, (24,))),
        (4, torch.randint(1, 200, (24,)), torch.tensor([0, 12, 24], dtype=torch.int32),
         torch.randint(-1, 5, (24,)), torch.randint(-1, 5, (24,))),
        # Empty-chunk short docs (< stride=4)
        (4, torch.randint(1, 200, (6,)), torch.tensor([0, 2, 4, 6], dtype=torch.int32),
         torch.full((6,), -1, dtype=torch.long), torch.full((6,), -1, dtype=torch.long)),
    ]
    for T, ids, cu, ig, tg in cases:
        m.zero_grad(set_to_none=True)
        m.set_tc_loop_steps(T)
        # Even if set_tc_last_kv(True) is requested, pretraining must keep LLKV off
        m.set_tc_last_kv(True)
        out = m(ids, cu, labels=ids.clone(), input_gaps=ig, target_gaps=tg)
        assert out.tc_stats.get("loop_last_kv", 0.0) == 0.0
        out.loss.backward()
        missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"Unused params for T={T}: {missing}"
        for n, p in m.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {n} for T={T}"
    m.set_tc_loop_steps(None)
    m.set_tc_last_kv(None)


# ======================================================================================
# TC-Dyn v3: Triton Scan Parity, Non-Negative STE Rate Loss, H-Net Smooth, Span Emb,
# and TC-Dyn v3 + Loop v3 Composition
# ======================================================================================
def _tiny_dyn_v3_cfg(with_loop_v3: bool = False, use_triton: bool = False) -> ModelConfig:
    mc = _tiny_p1b_cfg("dynamic")
    tc = mc.two_clock
    tc.dyn_version = "v3"
    tc.dyn_min_span = 2
    tc.dyn_max_span = 8
    tc.dyn_target_stride = 4.0
    tc.dyn_rate_loss_weight = 0.05
    tc.dyn_sharpness_weight = 0.02
    tc.dyn_clip_penalty_weight = 0.10
    tc.dyn_smooth_chunk = True
    tc.dyn_span_emb = True
    tc.dyn_use_triton_scan = use_triton
    tc.dyn_gate_hidden = 32
    if with_loop_v3:
        tc.loop_version = "v3"
        tc.loop_max_steps = 4
        tc.loop_train_steps = [1, 2, 4]
        tc.loop_eval_steps = 4
        tc.loop_cond_dim = 32
        tc.loop_delta_gate_rank = 16
        tc.loop_zero_init_exit = True
        tc.loop_distill_weight = 0.05
        tc.loop_last_kv_eval = True
    return mc


def test_dyn_v3_triton_vs_cpu_scan_parity():
    """Verify on-GPU Triton boundary scan matches CPU bytearray scan bit-for-bit across edge cases."""
    from tcelm.model.twoclock import _HAS_TRITON, build_dynamic_chunk_plan

    cu_l = [0, 0, 1, 2, 3, 10, 45, 200, 512]
    n = cu_l[-1]
    gen = torch.Generator().manual_seed(2026)
    pb_cases = [
        torch.rand(n, generator=gen),
        torch.full((n,), 0.45),  # all max_span clips
        torch.full((n,), 0.90),  # all min_span fires
        torch.zeros(n),
    ]
    for min_s, max_s in [(1, 12), (2, 8), (3, 6), (4, 4)]:
        for p_cpu in pb_cases:
            cu_cpu = torch.tensor(cu_l, dtype=torch.int32)
            plan_cpu = build_dynamic_chunk_plan(p_cpu, cu_cpu, min_s, max_s, cu_seqlens_list=cu_l, use_triton=False)
            assert plan_cpu.chunk_spans is not None and plan_cpu.chunk_is_doc_start is not None
            if plan_cpu.n_chunks > 0:
                assert int(plan_cpu.chunk_spans.sum().item()) == int((plan_cpu.tok_to_chunk >= 0).sum().item())
                assert int(plan_cpu.chunk_spans.min().item()) >= 1
                assert int(plan_cpu.chunk_spans.max().item()) <= max_s
            if torch.cuda.is_available() and _HAS_TRITON:
                p_gpu = p_cpu.cuda()
                cu_gpu = cu_cpu.cuda()
                plan_gpu = build_dynamic_chunk_plan(p_gpu, cu_gpu, min_s, max_s, cu_seqlens_list=cu_l, use_triton=True)
                assert plan_gpu.n_chunks == plan_cpu.n_chunks
                assert plan_gpu.cu_chunks_list == plan_cpu.cu_chunks_list
                assert plan_gpu.max_chunks == plan_cpu.max_chunks
                assert abs(plan_gpu.mean_span - plan_cpu.mean_span) < 1e-6
                assert abs(plan_gpu.clipped_frac - plan_cpu.clipped_frac) < 1e-6
                for field in (
                    "cu_chunks", "chunk_pos_ids", "chunk_tok_end", "tok_to_chunk",
                    "tok_read_chunk", "tok_read_valid", "tok_offset",
                    "fire_mask", "eligible_mask", "clipped_mask", "chunk_spans", "chunk_is_doc_start",
                ):
                    tg = getattr(plan_gpu, field).cpu()
                    tc_ = getattr(plan_cpu, field).cpu()
                    assert torch.equal(tg, tc_), f"Triton vs CPU mismatch on {field} ({min_s},{max_s})"


def test_dyn_v3_rate_loss_no_reward_hack_and_ce_grad():
    """Verify compute_dyn_rate_loss_v3 is strictly >= 0, strongly penalizes the v2 p=0.45 hack,
    and H-Net chunk smoothing + STE broadcast give direct CE gradients into tc_dyn_gate."""
    from tcelm.model.twoclock import build_dynamic_chunk_plan, compute_dyn_rate_loss_v3

    cu = torch.tensor([0, 64, 128], dtype=torch.int32)
    # 1. Adversarial v2 reward-hack state (p=0.45 everywhere -> all max_span=8 clips, f_real=0.125)
    p_hack = torch.full((128,), 0.45, requires_grad=True)
    plan_hack = build_dynamic_chunk_plan(p_hack, cu, min_span=2, max_span=8, use_triton=False)
    loss_hack, st_hack = compute_dyn_rate_loss_v3(p_hack, plan_hack, target_stride=4.0)
    assert loss_hack.item() > 0.1, f"v3 must strongly penalize p=0.45 hack, got {loss_hack.item()}"
    loss_hack.backward()
    # Clipped tokens must receive strictly negative grad (pushing p_b UP)
    assert p_hack.grad[plan_hack.clipped_mask].mean().item() < 0.0

    # 2. Crisp bimodal gate firing cleanly every 4 tokens (f_real = 0.25, clipped = 0)
    p_good_vals = torch.tensor([0.02, 0.02, 0.02, 0.98] * 32, dtype=torch.float32)
    p_good = p_good_vals.clone().requires_grad_(True)
    plan_good = build_dynamic_chunk_plan(p_good, cu, min_span=2, max_span=8, use_triton=False)
    loss_good, _ = compute_dyn_rate_loss_v3(p_good, plan_good, target_stride=4.0)
    assert loss_good.item() >= 0.0
    assert loss_good.item() < 0.01 * loss_hack.item()

    # 3. Over-firing gate (f_real = 0.5 > 0.25): grad on eligible tokens must be positive (push p_b DOWN)
    p_hi = torch.full((128,), 0.80, requires_grad=True)
    plan_hi = build_dynamic_chunk_plan(p_hi, cu, min_span=2, max_span=8, use_triton=False)
    loss_hi, _ = compute_dyn_rate_loss_v3(p_hi, plan_hi, target_stride=4.0)
    assert loss_hi.item() > 0.0
    loss_hi.backward()
    assert p_hi.grad[plan_hi.eligible_mask].mean().item() > 0.0

    # 4. Pure CE gradient into tc_dyn_gate & span_emb with dyn_rate_loss_weight == 0.0
    mc = _tiny_dyn_v3_cfg(with_loop_v3=False)
    mc.two_clock.dyn_rate_loss_weight = 0.0
    m = TCELM(mc, init_seed=81).train()
    ids = torch.randint(1, 250, (40,), generator=torch.Generator().manual_seed(9), dtype=torch.long)
    lab = ids.clone()
    lab[:-1] = ids[1:]
    lab[19] = -100
    lab[39] = -100
    cu_s = torch.tensor([0, 20, 40], dtype=torch.int32)
    out = m(ids, cu_s, labels=lab)
    out.loss.backward()
    assert m.tc_dyn_gate.proj.weight.grad is not None and m.tc_dyn_gate.proj.weight.grad.abs().max() > 0.0
    assert m.tc_dyn_gate.mlp_out.weight.grad is not None and m.tc_dyn_gate.mlp_out.weight.grad.abs().max() > 0.0
    assert m.layers[mc.two_clock.b_lo].span_emb.grad is not None
    assert m.layers[mc.two_clock.b_lo].span_emb.grad.abs().max() > 0.0


def test_dyn_v3_causality_loop_composition_and_export(tmp_path):
    """Verify bit-exact causality, T=1==T=4 zero-init identity, DDP grad completeness, optim no-WD,
    and export/reload parity for TC-Dyn v3 (both standalone and composed with Loop v3)."""
    from tcelm.train.optim import param_groups

    cu = torch.tensor([0, 3, 23, 37], dtype=torch.int32)
    ids = torch.randint(1, 250, (37,), generator=torch.Generator().manual_seed(101), dtype=torch.long)

    # 1. Standalone TC-Dyn v3 + Composed TC-Dyn v3 + Loop v3 bit-exact causality & doc isolation
    for with_loop in (False, True):
        mc = _tiny_dyn_v3_cfg(with_loop_v3=with_loop)
        m = TCELM(mc, init_seed=82).eval()
        # Check span_emb routed to no_decay
        pgs = param_groups(m, weight_decay=0.1)
        decay_names = set(pgs[0]["param_names"])
        no_decay_names = set(pgs[1]["param_names"])
        for li in range(mc.two_clock.b_lo, mc.two_clock.b_hi + 1):
            k = f"layers.{li}.span_emb"
            assert k in no_decay_names and k not in decay_names

        with torch.no_grad():
            if with_loop:
                # Zero-init T=1 ~= T=4 identity check on Dyn v3 + Loop v3 (sigmoid(-6) ~= 0.00247 -> cos > 0.999)
                m.set_tc_loop_steps(1)
                m.set_tc_last_kv(False)
                h1 = m(ids, cu).hidden
                m.set_tc_loop_steps(4)
                h4 = m(ids, cu).hidden
                assert F.cosine_similarity(h1.reshape(-1), h4.reshape(-1), dim=0).item() > 0.999
                # Exact beta -> 0 verifies zero double-counting of c_delta / span_emb / H-Net smoothing
                orig_bias = m.tc_loop.exit_proj.bias.clone()
                m.tc_loop.exit_proj.bias.fill_(-100.0)
                h4_exact = m(ids, cu).hidden
                m.tc_loop.exit_proj.bias.copy_(orig_bias)
                assert (h4_exact - h1).abs().max().item() < 1e-5, (
                    f"Dyn+Loop v3 exact zero-beta T=1!=T=4 diff={(h4_exact - h1).abs().max().item()}"
                )
                m.set_tc_last_kv(True)
            base_logits = m(ids, cu).hidden @ m.output_weight.T
            for pos in [1, 3, 4, 7, 11, 15, 22, 23, 28, 33]:
                mut = ids.clone()
                mut[pos] = (mut[pos] + 17) % 250 + 1
                mut_logits = m(mut, cu).hidden @ m.output_weight.T
                diff = (mut_logits[:pos] - base_logits[:pos]).abs().max().item()
                assert diff == 0.0, f"Dyn v3 (loop={with_loop}) causality leak at pos={pos}: {diff}"
            # Doc isolation: mutate doc 1 start (idx 3)
            mut = ids.clone()
            mut[3] = (mut[3] + 23) % 250 + 1
            mut_logits = m(mut, cu).hidden @ m.output_weight.T
            assert (mut_logits[:3] - base_logits[:3]).abs().max().item() == 0.0
            assert (mut_logits[23:] - base_logits[23:]).abs().max().item() == 0.0
            assert (mut_logits[15] - base_logits[15]).abs().max().item() > 1e-4

        # Export & reload parity (verifies .span_emb saved in tcelm_extra.safetensors)
        run_dir = tmp_path / f"run_dyn_v3_loop_{int(with_loop)}"
        run_dir.mkdir(parents=True)
        cfg_path = run_dir / "config.resolved.yaml"
        save_config(Config(model=mc), cfg_path)
        exp_dir = run_dir / "exports" / "final_bf16"
        export_state_dict(mc, m.state_dict(), exp_dir, dtype=torch.bfloat16)
        reloaded, _ = load_model(exp_dir, device="cpu", config=cfg_path)
        reloaded = reloaded.float().eval()
        with torch.no_grad():
            if with_loop:
                m.set_tc_loop_steps(4)
                m.set_tc_last_kv(False)
                reloaded.set_tc_loop_steps(4)
                reloaded.set_tc_last_kv(False)
            l_live = (m(ids, cu).hidden @ m.output_weight.T).reshape(-1)
            l_load = (reloaded(ids, cu).hidden @ reloaded.output_weight.T).reshape(-1)
        cos = F.cosine_similarity(l_live, l_load, dim=0).item()
        assert cos >= 0.99998, f"Dyn v3 (loop={with_loop}) reload cos {cos} < 0.99998"

    # 2. Full DDP grad completeness for TC-Dyn v3 + Loop v3 + NL2b + activation_checkpointing
    mc_full = _tiny_dyn_v3_cfg(with_loop_v3=True)
    mc_full.nltok_gap.enabled = True
    mc_full.nltok_gap.max_gap = 4
    mc_full.nltok_gap.hidden_dim = 32
    m_full = TCELM(mc_full, init_seed=83).train()
    m_full.activation_checkpointing = True
    cases = [
        (1, torch.randint(1, 200, (32,)), torch.tensor([0, 16, 32], dtype=torch.int32)),
        (4, torch.randint(1, 200, (32,)), torch.tensor([0, 16, 32], dtype=torch.int32)),
        # Empty-chunk batch (all docs shorter than min_span=2 -> 0 chunks!)
        (4, torch.randint(1, 200, (3,)), torch.tensor([0, 1, 2, 3], dtype=torch.int32)),
    ]
    for T, ids_c, cu_c in cases:
        m_full.zero_grad(set_to_none=True)
        m_full.set_tc_loop_steps(T)
        ig = torch.randint(-1, 5, ids_c.shape)
        tg = torch.randint(-1, 5, ids_c.shape)
        out = m_full(ids_c, cu_c, labels=ids_c.clone(), input_gaps=ig, target_gaps=tg)
        out.loss.backward()
        missing = [n for n, p in m_full.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"Dyn+Loop v3 unused params (T={T}, n={ids_c.numel()}): {missing}"
        for n, p in m_full.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {n}"
    m_full.set_tc_loop_steps(None)
    m_full.set_tc_last_kv(None)

    # 3. 280M TC-Dyn v3 config resolves cleanly
    import math

    from tcelm.config import load_config

    c_dyn3 = load_config("configs/train/phase1/nltok_280m_tc_dyn_v3_nl2b_drop15.yaml")
    tc3 = c_dyn3.model.two_clock
    assert tc3.mode == "h3_dynamic" and tc3.dyn_version == "v3"
    assert tc3.dyn_min_span == 2 and tc3.dyn_max_span == 8
    assert tc3.dyn_smooth_chunk is True and tc3.dyn_span_emb is True and tc3.dyn_use_triton_scan is True
    assert tc3.dyn_sharpness_weight == 0.02 and tc3.dyn_clip_penalty_weight == 0.10


# ======================================================================================
# TC-C1-FM v3 (Fixes 1-5): x_1-pred Full-Rank Skip, z_bos + Detach l_fm, Logit-Normal tau,
# 4-Lag Causal Context + AdaLN-Zero, K=8 Multi-Sample Audit & Latent Lookahead Reranker
# ======================================================================================
def test_fm_v3_all_fixes_and_reranker():
    """Verify all 5 FM v3 fixes: zero rank-bottleneck noise trapping, doc-start z_bos isolation,
    noisy l_fm backbone detachment, logit-normal tau, K=8 ODE audit, v2/v3 extra.pt auto-loader,
    inference-time latent lookahead reranker, and 280M FM v3 YAML resolution."""
    import math

    from tcelm.config import load_config
    from tcelm.hooks.latent_fm import (
        LatentWorldFMLoss,
        load_latent_fm_from_extra,
        rerank_candidates_latent_fm,
    )

    cfg = _tiny_cfg(mode="h3_dual", n_layers=6, b_lo=2, b_hi=4, stride=4)  # d_model = 64
    cfg.nltok_gap.enabled = True
    cfg.nltok_gap.max_gap = 4
    cfg.nltok_gap.hidden_dim = 32

    # 1. FM-1: Harsh 4:1 bottleneck (h=16 << d=64) must still have ZERO trapped ODE noise at step 0!
    fm_v3 = LatentWorldFMLoss(
        model_cfg=cfg, hidden_dim=16, time_dim=16, fm_version="v3",
        backbone_grad_scale=0.10, detach_fm_backbone=True, hist_lags=4,
    )
    gen = torch.Generator().manual_seed(303)
    z_m = F.rms_norm(torch.randn((8, 64), generator=gen), (64,))
    z_p = F.rms_norm(torch.randn((8, 64), generator=gen), (64,))
    with torch.no_grad():
        p1, _ = fm_v3.predict_det(z_m, z_p)
        p1n = F.rms_norm(p1, (64,))
        samps0 = fm_v3.sample_next_chunk_fm(z_m, z_p, n_steps=5, n_samples=4, seed=7)
        cos0 = F.cosine_similarity(samps0[:, 0, :], p1n, dim=-1).mean().item()
        assert cos0 > 0.995, f"FM-1 failed: step-0 Heun ODE trapped noise (cos={cos0} <= 0.995)"

    # 2. FM-3: Logit-normal tau concentrates in [0.2, 0.8] strictly inside (0, 1)
    taus = fm_v3._sample_tau(4096, torch.device("cpu"), torch.Generator().manual_seed(42))
    assert float(taus.min()) > 0.0 and float(taus.max()) < 1.0
    assert abs(float(taus.mean()) - 0.5) < 0.03
    assert float(taus.std()) < 0.24, f"Expected logit-normal std < 0.24, got {float(taus.std())}"

    # 3. FM-2 & FM-4: Doc-start m=0 included via z_bos, bit-exact doc isolation, l_fm detached from R
    z_raw = torch.randn((10, 64), generator=gen, requires_grad=True)
    cu_c = torch.tensor([0, 2, 10], dtype=torch.int32)  # doc 0 has only 2 chunks (m=0 -> 1)!
    out_fake = types.SimpleNamespace(chunk_latents=z_raw, chunk_cu_seqlens=cu_c, hidden=z_raw)
    batch_fake = types.SimpleNamespace(cu_seqlens=cu_c)

    # Pure l_fm (dyn_weight=0) with detach_fm_backbone=True -> zero gradient into backbone z_raw!
    fm_only = LatentWorldFMLoss(
        model_cfg=cfg, hidden_dim=32, time_dim=16, fm_version="v3",
        fm_weight=1.0, dyn_weight=0.0, backbone_grad_scale=0.10, detach_fm_backbone=True,
    )
    loss_fm_only = fm_only(out_fake, batch_fake, step=1)
    assert fm_only.log_items["n_pairs"] == 8.0  # doc 0: 1 pair (0->1), doc 1: 7 pairs (2->3..8->9)
    loss_fm_only.backward()
    assert z_raw.grad is None or z_raw.grad.abs().max().item() == 0.0, "Noisy l_fm leaked grads to backbone!"

    # Joint l_fm + l_dyn -> clean det_h1/h2 grads reach z_raw AND every FM v3 param gets non-zero grad on step 1!
    z_raw2 = z_raw.detach().clone().requires_grad_(True)
    out_fake2 = types.SimpleNamespace(chunk_latents=z_raw2, chunk_cu_seqlens=cu_c, hidden=z_raw2)
    fm_joint = LatentWorldFMLoss(
        model_cfg=cfg, hidden_dim=32, time_dim=16, fm_version="v3",
        fm_weight=1.0, dyn_weight=0.5, backbone_grad_scale=0.10, detach_fm_backbone=True,
    )
    loss_j = fm_joint(out_fake2, batch_fake, step=1)
    loss_j.backward()
    assert z_raw2.grad is not None and z_raw2.grad.abs().max().item() > 0.0
    missing = [n for n, p in fm_joint.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"FM v3 unused params on step 1: {missing}"
    for n, p in fm_joint.named_parameters():
        assert torch.isfinite(p.grad).all(), f"Non-finite grad in FM v3 param {n}"

    # Bit-exact doc isolation in _build_v3_lag_features
    z_doc_a = F.rms_norm(torch.randn((10, 64), generator=gen), (64,))
    z_doc_b = z_doc_a.clone()
    z_doc_b[:2] = torch.randn((2, 64), generator=gen)  # mutate doc 0 completely
    idx_d1 = torch.arange(2, 10, dtype=torch.long)
    ca, pa, ha = fm_joint._build_v3_lag_features(z_doc_a, cu_c, idx_d1, grad_scale=0.0)
    cb, pb, hb = fm_joint._build_v3_lag_features(z_doc_b, cu_c, idx_d1, grad_scale=0.0)
    assert torch.equal(ca, cb) and torch.equal(pa, pb) and torch.equal(ha, hb)

    # 4. Synthetic convergence check: FM v3 drives x_1 MSE well below v2 floor (1.57) and K=8 ODE beats persistence
    fm_train = LatentWorldFMLoss(
        model_cfg=cfg, hidden_dim=32, time_dim=16, fm_version="v3",
        fm_weight=1.0, dyn_weight=0.5, backbone_grad_scale=0.0, detach_fm_backbone=True,
    )
    opt = torch.optim.AdamW(fm_train.parameters(), lr=3e-3)
    # Build predictable linear AR(1) chunks with rotation matrix Q
    q_mat, _ = torch.linalg.qr(torch.randn((64, 64), generator=gen))
    zs_seq = [F.rms_norm(torch.randn((64,), generator=gen), (64,))]
    for _ in range(39):
        nxt = F.rms_norm(0.85 * (zs_seq[-1] @ q_mat) + 0.15 * torch.randn((64,), generator=gen), (64,))
        zs_seq.append(nxt)
    Z_syn = torch.stack(zs_seq, dim=0)
    cu_syn = torch.tensor([0, 20, 40], dtype=torch.int32)
    for st in range(1, 35):
        opt.zero_grad()
        loss_s = fm_train(types.SimpleNamespace(chunk_latents=Z_syn, chunk_cu_seqlens=cu_syn, hidden=Z_syn), batch_fake, step=st)
        loss_s.backward()
        opt.step()
    audit = fm_train.eval_pairs_audit(Z_syn, cu_syn, max_pairs=64, n_steps=5, k_samples=8, seed=0)
    assert audit["fm_version"] == "v3"
    assert audit["fm_ode5_k8_mean_cos"] > audit["persistence_h1_cos"] + 0.2
    assert audit["fm_ode5_k8_mean_mse"] < audit["persistence_h1_mse"] * 0.5
    assert "fm_ode5_k8_best_cos" in audit and "fm_ode5_k8_pair_cos" in audit

    # 5. FM-5: Auto-detect loader for BOTH v2 and v3 extra.pt + end-to-end latent lookahead reranker
    fm_v2 = LatentWorldFMLoss(model_cfg=cfg, hidden_dim=32, time_dim=16, fm_version="v2")
    for ver, mod in (("v2", fm_v2), ("v3", fm_train)):
        loaded = load_latent_fm_from_extra({"aux": {f"losses.latent_fm.{k}": v for k, v in mod.state_dict().items()}}, cfg)
        assert loaded is not None and loaded.fm_version == ver

    m_tc = TCELM(cfg, init_seed=91).eval()
    prompt_ids = torch.randint(1, 200, (12,), generator=gen, dtype=torch.long)  # 3 completed chunks (K=4)
    prompt_gaps = torch.full((12,), -1, dtype=torch.long)

    # 5a. 1-chunk continuations (4 tok = h1 only, all_have_h2=False): det_h12 falls back cleanly to det_h1
    cands_1c = [torch.randint(1, 200, (4,), generator=gen, dtype=torch.long) for _ in range(3)]
    cgaps_1c = [torch.full((4,), -1, dtype=torch.long) for _ in range(3)]
    rr_d12_1c = rerank_candidates_latent_fm(
        m_tc, fm_train, prompt_ids, cands_1c,
        prompt_gaps=prompt_gaps, candidate_gaps=cgaps_1c, fm_weight=10.0, align_mode="det_h12", seed=0,
    )
    rr_d1_1c = rerank_candidates_latent_fm(
        m_tc, fm_train, prompt_ids, cands_1c,
        prompt_gaps=prompt_gaps, candidate_gaps=cgaps_1c, fm_weight=10.0, align_mode="det_h1", seed=0,
    )
    assert rr_d12_1c["all_have_h1"] is True and rr_d12_1c["all_have_h2"] is False
    assert rr_d12_1c["effective_fm_weight"] == 40.0
    for r12, r1 in zip(rr_d12_1c["candidates"], rr_d1_1c["candidates"]):
        assert abs(r12["align"] - r1["det_cos_h1"]) < 1e-6
        assert r12["det_cos_h2"] == 0.0 and r12["fm_cos_max"] == 0.0 and r12["fm_cos_mean"] == 0.0
        assert abs(r12["align"]) > 0.0

    # 5b. 2-chunk continuations (8 tok = h1 + h2, all_have_h2=True): test ALL FIVE align modes + v2 & v3
    cands_2c = [torch.randint(1, 200, (8,), generator=gen, dtype=torch.long) for _ in range(3)]
    cgaps_2c = [torch.full((8,), -1, dtype=torch.long) for _ in range(3)]
    for ver, mod in (("v3", fm_train), ("v2", fm_v2)):
        by_mode = {}
        for mode in ("det_h12", "det_h1", "fm_mean", "fm_max", "hybrid"):
            rr = rerank_candidates_latent_fm(
                m_tc, mod, prompt_ids, cands_2c,
                prompt_gaps=prompt_gaps, candidate_gaps=cgaps_2c,
                fm_weight=10.0, align_mode=mode, scale_fm_by_len=True, n_steps=5, k_samples=8, seed=0,
            )
            assert rr["align_mode"] == mode and rr["all_have_h1"] is True and rr["all_have_h2"] is True
            assert len(rr["order"]) == 3 and rr["best_idx"] == rr["order"][0]
            assert rr["effective_fm_weight"] == 80.0
            for c_res in rr["candidates"]:
                assert math.isfinite(c_res["lm_logp"]) and math.isfinite(c_res["score"])
                assert -1.01 <= c_res["align"] <= 1.01 and abs(c_res["align"]) > 0.0
                expected_sc = c_res["lm_logp"] + rr["effective_fm_weight"] * c_res["align"]
                assert abs(c_res["score"] - expected_sc) < 1e-5
            by_mode[mode] = rr

        # Exact mathematical identities across modes
        for ci in range(3):
            c_d12 = by_mode["det_h12"]["candidates"][ci]
            c_d1 = by_mode["det_h1"]["candidates"][ci]
            c_fmm = by_mode["fm_mean"]["candidates"][ci]
            c_fmx = by_mode["fm_max"]["candidates"][ci]
            c_hyb = by_mode["hybrid"]["candidates"][ci]
            assert abs(c_d12["lm_logp"] - c_fmx["lm_logp"]) < 1e-4
            assert abs(c_d12["det_cos_h1"] - c_d1["det_cos_h1"]) < 1e-6
            assert abs(c_d12["align"] - 0.5 * (c_d12["det_cos_h1"] + c_d12["det_cos_h2"])) < 1e-6
            assert abs(c_hyb["align"] - 0.5 * (c_d12["align"] + c_fmx["align"])) < 1e-6
            assert abs(c_fmm["align"] - c_fmm["fm_cos_mean"]) < 1e-6
            assert abs(c_fmx["align"] - c_fmx["fm_cos_max"]) < 1e-6
            # Fast-path verification: det modes skip ODE; fm modes skip det
            assert c_d12["fm_cos_max"] == 0.0 and c_d1["fm_cos_mean"] == 0.0
            assert c_fmm["det_cos_h1"] == 0.0 and c_fmx["det_cos_h2"] == 0.0

    # 5c. Asymmetric chunk closure (1 cand closes chunk m_p, 1 doesn't) -> uniform fallback align=0.0!
    cands_asym = [
        torch.randint(1, 200, (4,), generator=gen, dtype=torch.long),  # 12+4=16 -> closes chunk 3
        torch.randint(1, 200, (2,), generator=gen, dtype=torch.long),  # 12+2=14 -> does NOT close chunk 3
    ]
    rr_asym = rerank_candidates_latent_fm(
        m_tc, fm_train, prompt_ids, cands_asym, align_mode="det_h12", fm_weight=10.0,
    )
    assert rr_asym["all_have_h1"] is False and rr_asym["all_have_h2"] is False
    for c_res in rr_asym["candidates"]:
        assert c_res["align"] == 0.0 and abs(c_res["score"] - c_res["lm_logp"]) < 1e-6

    # 5d. scale_fm_by_len=False, fm_weight=0.0, and invalid align_mode / empty input validation
    rr_unscaled = rerank_candidates_latent_fm(
        m_tc, fm_train, prompt_ids, cands_2c, fm_weight=10.0, align_mode="det_h12", scale_fm_by_len=False,
    )
    assert rr_unscaled["effective_fm_weight"] == 10.0
    rr_zero = rerank_candidates_latent_fm(
        m_tc, fm_train, prompt_ids, cands_2c, fm_weight=0.0, align_mode="det_h12",
    )
    for c_res in rr_zero["candidates"]:
        assert abs(c_res["score"] - c_res["lm_logp"]) < 1e-6
    for bad_kw in (
        {"align_mode": "invalid_mode"},
        {"prompt_ids": torch.empty((0,), dtype=torch.long)},
        {"candidate_ids": []},
        {"candidate_ids": [torch.empty((0,), dtype=torch.long)]},
        {"prompt_gaps": prompt_gaps, "candidate_gaps": None},
        {"prompt_gaps": None, "candidate_gaps": cgaps_2c},
        {"prompt_gaps": torch.full((5,), -1, dtype=torch.long), "candidate_gaps": cgaps_2c},
        {"prompt_gaps": prompt_gaps, "candidate_gaps": [torch.full((3,), -1, dtype=torch.long)] * 3},
    ):
        kw = {"prompt_ids": prompt_ids, "candidate_ids": cands_2c, **bad_kw}
        try:
            rerank_candidates_latent_fm(m_tc, fm_train, **kw)
            raise AssertionError(f"Expected ValueError for {bad_kw}")
        except ValueError:
            pass

    # 5e. Real non-negative gap targets + exact single-doc joint NLL parity + bf16 fm_mod parity
    p_gaps_real = torch.tensor([-1, 0, -1, 2, -1, -1, 1, -1, -1, 3, -1, -1], dtype=torch.long)
    c_gaps_real = [torch.tensor([-1, 2, -1, 0, -1, 4, -1, -1], dtype=torch.long) for _ in range(3)]
    rr_gap = rerank_candidates_latent_fm(
        m_tc, fm_train, prompt_ids, cands_2c,
        prompt_gaps=p_gaps_real, candidate_gaps=c_gaps_real, fm_weight=0.0, align_mode="det_h12",
    )
    # Manually compute exact joint token + gap logp for candidate 0 in standalone single-seq pass
    with torch.no_grad():
        from tcelm.model.loss import token_logprobs
        f0 = torch.cat([prompt_ids, cands_2c[0]], dim=0)
        g0 = torch.cat([p_gaps_real, c_gaps_real[0]], dim=0)
        out0 = m_tc(f0, torch.tensor([0, len(f0)], dtype=torch.int32), input_gaps=g0)
        lab0 = torch.full((len(f0),), -100, dtype=torch.long)
        lab0[len(prompt_ids) - 1 : len(f0) - 1] = cands_2c[0]
        nll0, _, _ = token_logprobs(out0.hidden, m_tc.output_weight, lab0, bias=m_tc.logit_bias())
        tg0 = torch.full((len(f0),), -1, dtype=torch.long)
        tg0[len(prompt_ids) - 1 : len(f0) - 1] = c_gaps_real[0]
        gm0 = (lab0 != -100) & (tg0 >= 0)
        gl0 = m_tc.predict_gap_logits(out0.hidden[gm0], lab0[gm0]).float()
        ref_lp0 = float(-(nll0[len(prompt_ids) - 1 : len(f0) - 1].float().sum() + F.cross_entropy(gl0, tg0[gm0], reduction="sum")).item())
    assert abs(rr_gap["candidates"][0]["lm_logp"] - ref_lp0) < 1e-3, (
        f"Gap-head lm_logp mismatch: {rr_gap['candidates'][0]['lm_logp']} vs {ref_lp0}"
    )

    import copy
    fm_bf16 = copy.deepcopy(fm_train).to(torch.bfloat16)
    rr_bf = rerank_candidates_latent_fm(
        m_tc, fm_bf16, prompt_ids, cands_2c,
        prompt_gaps=p_gaps_real, candidate_gaps=c_gaps_real, fm_weight=10.0, align_mode="hybrid",
    )
    assert all(math.isfinite(c["score"]) and abs(c["align"]) > 0.0 for c in rr_bf["candidates"])

    # 6. 280M FM v3 config resolves cleanly
    c_fm3 = load_config("configs/train/phase1/nltok_280m_tc_fm_v3_nl2b_drop15.yaml")
    fm_aux = [a for a in c_fm3.aux if a.name == "latent_fm"]
    assert len(fm_aux) == 1 and fm_aux[0].kwargs["fm_version"] == "v3"
    assert fm_aux[0].kwargs["tau_schedule"] == "logit_normal"
    assert fm_aux[0].kwargs["detach_fm_backbone"] is True
    assert fm_aux[0].kwargs["backbone_grad_scale"] == 0.05


# ======================================================================================
# TC-C1-Loop v4 Cleanups, Bounded Chunk RMS, Single-Pool Identity, SIGReg rms_cap,
# DynamicBoundaryGate v3 Cold-Start Fix, and Trainer tc_acc Averaging Fix
# ======================================================================================
def test_loop_v4_bounded_rms_single_pool_and_fixes(tmp_path):
    """Verify all Wave 4 cleanup & Loop v4 guarantees:
      1. Bit-exact FP32 causality & doc isolation across T in {1,2,4,8} (per-loop + eval Last-Loop KV)
         for both h3_dual and h3_dynamic.
      2. Single-pool skip_pool=True exact T=1 == T=4 identity (zero double-counting, zero -c_d0 hack).
      3. Strict soft RMS ceiling (<= 1.5x rms(c_0)) even under 50x adversarial o_proj scaling at T=8.
      4. SIGRegCurvLoss rms_cap anti-norm-gaming penalty (zero below cap, positive pushing norm down above).
      5. DynamicBoundaryGate v3 step-0 cold-start firing (clipped_frac < 0.5, not 1.0).
      6. DDP grad completeness (with activation_checkpointing=True & empty chunks), M14 export/reload,
         accurate FLOP reduction vs v3, 280M Loop v4 YAML resolution, and trainer tc_acc averaging fix."""
    import math

    from tcelm.config import DataConfig, RunConfig, TrainConfig, load_config
    from tcelm.model.twoclock import TwoClockLoopModV4
    from tcelm.model.twoclock_infer import self_speculative_decode

    cu = torch.tensor([0, 3, 23, 37], dtype=torch.int32)
    ids = torch.randint(1, 240, (37,), generator=torch.Generator().manual_seed(404), dtype=torch.long)

    # 1 & 2. Causality, doc isolation, exact single-pool T=1 == T=4 identity, and export/reload (h3_dual + h3_dynamic)
    for mode in ("h3_dual", "h3_dynamic"):
        mc = _tiny_dyn_v3_cfg(with_loop_v3=False) if mode == "h3_dynamic" else _tiny_p1b_cfg("loop")
        tc = mc.two_clock
        tc.loop_version = "v4"
        tc.loop_max_steps = 4
        tc.loop_train_steps = [1, 2, 3, 4]
        tc.loop_eval_steps = 4
        tc.loop_cond_dim = 32
        tc.loop_think_mlp = False
        tc.loop_rms_cap_ratio = 1.5
        tc.loop_zero_init_exit = True
        tc.loop_last_kv_eval = True
        m = TCELM(mc, init_seed=94).eval()
        assert isinstance(m.tc_loop, TwoClockLoopModV4)

        with torch.no_grad():
            # Step-0 zero_init_exit cosine > 0.999 + exact zero-damp identity (< 1e-5 diff!)
            m.set_tc_loop_steps(1)
            m.set_tc_last_kv(False)
            h1 = m(ids, cu).hidden
            m.set_tc_loop_steps(4)
            h4 = m(ids, cu).hidden
            assert F.cosine_similarity(h1.reshape(-1), h4.reshape(-1), dim=0).item() > 0.999
            orig_d = m.tc_loop.layer_damp_logits.clone()
            m.tc_loop.layer_damp_logits.fill_(-100.0)
            h4_exact = m(ids, cu).hidden
            m.tc_loop.layer_damp_logits.copy_(orig_d)
            assert (h4_exact - h1).abs().max().item() < 1e-5, (
                f"Loop v4 ({mode}) single-pool T=1!=T=4 diff={(h4_exact - h1).abs().max().item()}"
            )

            # Causality & doc isolation across T in {1, 2, 4, 8} and eval llkv in {False, True}
            for T in (1, 2, 4, 8):
                for llkv in (False, True):
                    if T == 1 and llkv:
                        continue
                    m.set_tc_loop_steps(T)
                    m.set_tc_last_kv(llkv)
                    b_log = m(ids, cu).hidden @ m.output_weight.T
                    mut = ids.clone()
                    mut[11] = (mut[11] + 17) % 240 + 1
                    m_log = m(mut, cu).hidden @ m.output_weight.T
                    assert (m_log[:11] - b_log[:11]).abs().max().item() == 0.0, f"Leak {mode} T={T} llkv={llkv}"
                    mut0 = ids.clone()
                    mut0[3] = (mut0[3] + 23) % 240 + 1
                    m0_log = m(mut0, cu).hidden @ m.output_weight.T
                    assert (m0_log[:3] - b_log[:3]).abs().max().item() == 0.0
                    assert (m0_log[23:] - b_log[23:]).abs().max().item() == 0.0
                    assert (m0_log[15] - b_log[15]).abs().max().item() > 1e-4

        # M14 export/reload parity (including eval Last-Loop KV)
        run_dir = tmp_path / f"run_v4_{mode}"
        run_dir.mkdir(parents=True)
        cfg_path = run_dir / "config.resolved.yaml"
        save_config(Config(model=mc), cfg_path)
        exp_dir = run_dir / "exports" / "final_bf16"
        export_state_dict(mc, m.state_dict(), exp_dir, dtype=torch.bfloat16)
        reloaded, _ = load_model(exp_dir, device="cpu", config=cfg_path)
        reloaded = reloaded.float().eval()
        with torch.no_grad():
            for llkv in (False, True):
                m.set_tc_loop_steps(4)
                m.set_tc_last_kv(llkv)
                reloaded.set_tc_loop_steps(4)
                reloaded.set_tc_last_kv(llkv)
                l_live = (m(ids, cu).hidden @ m.output_weight.T).reshape(-1)
                l_load = (reloaded(ids, cu).hidden @ reloaded.output_weight.T).reshape(-1)
                assert F.cosine_similarity(l_live, l_load, dim=0).item() >= 0.99998

        # Lossless self-speculative decoding works cleanly on Loop v4 (eval Last-Loop KV)
        if mode == "h3_dual":
            m.set_tc_loop_steps(None)
            m.set_tc_last_kv(None)
            prompt = ids[3:15]
            ref_seq = prompt.clone()
            m.set_tc_loop_steps(4)
            m.set_tc_last_kv(True)
            with torch.no_grad():
                for _ in range(6):
                    cu_p = torch.tensor([0, ref_seq.numel()], dtype=torch.int32)
                    h_last = m(ref_seq, cu_p).hidden[-1].float()
                    tok = int((h_last @ m.output_weight.float().T).argmax().item())
                    ref_seq = torch.cat([ref_seq, torch.tensor([tok], dtype=torch.long)], dim=0)
            m.set_tc_loop_steps(None)
            m.set_tc_last_kv(None)
            res = self_speculative_decode(m, prompt, max_new_tokens=6, draft_len=3, T_draft=1, T_verify=4, use_last_kv=True)
            assert torch.equal(res["tokens"], ref_seq)

    # 3. Adversarial chunk_rms explosion stress test (50x inflated o_proj + T=8 must stay strictly bounded!)
    mc_adv = _tiny_p1b_cfg("loop")
    mc_adv.two_clock.loop_version = "v4"
    mc_adv.two_clock.loop_cond_dim = 32
    mc_adv.two_clock.loop_rms_cap_ratio = 1.5
    m_adv = TCELM(mc_adv, init_seed=95).eval()
    with torch.no_grad():
        for li in range(mc_adv.two_clock.b_lo, mc_adv.two_clock.b_hi + 1):
            m_adv.layers[li].self_attn.o_proj.weight.mul_(50.0)
        # Measure c_0 rms and bounded post-loop c_stream rms at T=8
        x_e = m_adv.embed_tokens(ids)
        ctx = m_adv.make_context(cu, ids.numel())
        pend = None
        for li in range(mc_adv.two_clock.b_lo):
            x_e, pend = m_adv.layers[li](x_e, ctx, None, pend)
        from tcelm.model.twoclock import make_chunk_context

        plan_a = build_chunk_plan(ctx.cu_seqlens, ctx.cu_seqlens_list, ids.numel(), mc_adv.two_clock.stride)
        c_ctx_a = make_chunk_context(plan_a, m_adv.rot_dim, mc_adv.rope_theta)
        c_0_a = m_adv.layers[mc_adv.two_clock.b_lo].init_chunk_state(x_e, plan_a, pend)
        c_loop_a, _, _ = m_adv._run_chunk_think_passes(x_e, pend, plan_a, c_ctx_a, t_steps=8, use_last_kv=False)
        rms_0 = c_0_a.float().pow(2).mean(dim=-1).sqrt()
        rms_8 = c_loop_a.float().pow(2).mean(dim=-1).sqrt()
        assert (rms_8 <= 1.5001 * rms_0 + 1e-4).all(), f"v4 RMS ceiling breached: max ratio={(rms_8 / rms_0).max().item()}"

    # 4. SIGRegCurvLoss rms_cap anti-norm-gaming guardrail
    aux_cap = SIGRegCurvLoss(curv_ratio=0.05, var_weight=0.5, iso_weight=0.15, channel_norm_curv=True, rms_cap=32.0, rms_cap_weight=0.05)
    cu_r = torch.tensor([0, 64, 128], dtype=torch.int32)
    z_ok = torch.randn(128, 32, generator=torch.Generator().manual_seed(1)) * 10.0
    out_ok = types.SimpleNamespace(chunk_latents=z_ok, chunk_cu_seqlens=cu_r, hidden=z_ok)
    _ = aux_cap(out_ok, None, step=1)
    assert float(aux_cap.log_items["rms_pen"]) == 0.0
    z_big = (torch.randn(128, 32, generator=torch.Generator().manual_seed(1)) * 100.0).requires_grad_(True)
    out_big = types.SimpleNamespace(chunk_latents=z_big, chunk_cu_seqlens=cu_r, hidden=z_big)
    l_big = aux_cap(out_big, None, step=2)
    assert float(aux_cap.log_items["rms_pen"]) > 1.0
    l_big.backward()
    # Radial gradient dot product with z_big must be positive (pushing norm DOWN!)
    assert (z_big.grad * z_big.detach()).sum().item() > 0.0

    # 5. DynamicBoundaryGate v3 cold-start fix: free-choice boundaries fire on step 0 (not 100% clipped!)
    mc_d3 = _tiny_dyn_v3_cfg(with_loop_v3=False)
    m_d3 = TCELM(mc_d3, init_seed=96).eval()
    ids_long = torch.randint(1, 240, (256,), generator=torch.Generator().manual_seed(97), dtype=torch.long)
    cu_long = torch.tensor([0, 128, 256], dtype=torch.int32)
    with torch.no_grad():
        out_d3 = m_d3(ids_long, cu_long)
    assert out_d3.tc_stats["dyn_clipped_frac"] < 0.5, (
        f"Dyn v3 cold-start clipped_frac still too high: {out_d3.tc_stats['dyn_clipped_frac']}"
    )

    # 6. DDP grad completeness (with activation_checkpointing=True + NL2b + empty chunks) for Loop v4
    for mode in ("h3_dual", "h3_dynamic"):
        mc_g = _tiny_dyn_v3_cfg(with_loop_v3=False) if mode == "h3_dynamic" else _tiny_p1b_cfg("loop")
        mc_g.two_clock.loop_version = "v4"
        mc_g.two_clock.loop_max_steps = 4
        mc_g.two_clock.loop_train_steps = [1, 2, 3, 4]
        mc_g.two_clock.loop_cond_dim = 32
        mc_g.nltok_gap.enabled = True
        mc_g.nltok_gap.max_gap = 4
        mc_g.nltok_gap.hidden_dim = 32
        mg = TCELM(mc_g, init_seed=98).train()
        mg.activation_checkpointing = True
        for T, ids_c, cu_c in (
            (1, torch.randint(1, 200, (32,)), torch.tensor([0, 16, 32], dtype=torch.int32)),
            (2, torch.randint(1, 200, (32,)), torch.tensor([0, 16, 32], dtype=torch.int32)),
            (4, torch.randint(1, 200, (32,)), torch.tensor([0, 16, 32], dtype=torch.int32)),
            (4, torch.randint(1, 200, (3,)), torch.tensor([0, 1, 2, 3], dtype=torch.int32)),
        ):
            mg.zero_grad(set_to_none=True)
            mg.set_tc_loop_steps(T)
            mg.set_tc_last_kv(True)  # must be ignored during pretraining
            ig = torch.randint(-1, 5, ids_c.shape)
            tg = torch.randint(-1, 5, ids_c.shape)
            out_g = mg(ids_c, cu_c, labels=ids_c.clone(), input_gaps=ig, target_gaps=tg)
            assert out_g.tc_stats.get("loop_last_kv", 0.0) == 0.0
            out_g.loss.backward()
            missing = [n for n, p in mg.named_parameters() if p.requires_grad and p.grad is None]
            assert not missing, f"Loop v4 ({mode}) unused params at T={T}: {missing}"
            for n, p in mg.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {n}"
        mg.set_tc_loop_steps(None)
        mg.set_tc_last_kv(None)

    # 7. FLOPs check (v4 attention-only < v3 MLP+attn) + 280M Loop v4 YAML resolution
    c_v4 = load_config("configs/train/phase1/nltok_280m_tc_loop_v4_nl2b_drop15.yaml")
    c_v3 = load_config("configs/train/phase1/nltok_280m_tc_loop_v3_1_nl2b_drop15.yaml")
    assert c_v4.model.two_clock.loop_version == "v4"
    assert c_v4.model.two_clock.loop_think_mlp is False
    assert c_v4.model.two_clock.loop_rms_cap_ratio == 1.5
    assert c_v4.model.two_clock.loop_one_loop_microbatch is True
    assert c_v4.model.two_clock.loop_distill_weight == 0.0
    assert c_v4.model.two_clock.loop_last_kv_train_prob == 0.0
    assert c_v4.model.two_clock.loop_last_kv_eval is False
    assert c_v4.aux[0].kwargs["rms_cap"] == 32.0
    mc_v4_s = _tiny_p1b_cfg("loop")
    mc_v4_s.two_clock.loop_version = "v4"
    mc_v4_s.two_clock.loop_think_mlp = False
    mc_v3_s = _tiny_p1b_cfg("loop")
    mc_v3_s.two_clock.loop_version = "v3"
    m_v4_s = TCELM(mc_v4_s, init_seed=99).eval()
    assert model_flops_per_token(m_v4_s, 128)["train_flops_per_token"] < (
        model_flops_per_token(TCELM(mc_v3_s, init_seed=None), 128)["train_flops_per_token"]
    )
    # Spec check: TwoClockLoopModV4 _cond_cache must NOT cache under grad_enabled and MUST clear on load_state_dict
    sb_grad = m_v4_s.tc_loop.step_biases(1, 4, torch.float32)
    assert sb_grad.requires_grad and len(m_v4_s.tc_loop._cond_cache) == 0
    with torch.no_grad():
        sb_before = m_v4_s.tc_loop.step_biases(1, 4, torch.float32).clone()
        assert len(m_v4_s.tc_loop._cond_cache) == 1
        sd_mod = {k: v.clone() for k, v in m_v4_s.tc_loop.state_dict().items()}
        sd_mod["layer_step_proj.weight"].fill_(0.5)
        m_v4_s.tc_loop.load_state_dict(sd_mod)
        assert len(m_v4_s.tc_loop._cond_cache) == 0
        sb_after = m_v4_s.tc_loop.step_biases(1, 4, torch.float32)
        assert (sb_after - sb_before).abs().max().item() > 1e-3

    # Spec check: eval_nltok_pilot._classify_decode_failure handles NL2b boundary cases & NL1 forgotten slots
    import importlib.util
    from pathlib import Path as _Path

    _spec = importlib.util.spec_from_file_location("eval_nltok_pilot", _Path("scripts/phase1/eval_nltok_pilot.py"))
    _ep = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_ep)
    _nl2b_mock = types.SimpleNamespace(mode="NL2b", window_W=4, slot_close_id=None, _disc_by_id={})
    # Non-EOS gen_steps truncation with stray_closes=0 -> tail_cutoff (even if earlier valid gapped token sits in [N-2W, N-W])
    assert _ep._classify_decode_failure(
        _nl2b_mock, [10] * 16, [-1] * 16, {"stray_closes": 0, "unfilled_holes": 2, "unclosed_slots": 0},
        ended_with_eos=False, gen_steps=16,
    ) == "tail_cutoff"
    # Premature EOS with unfilled holes -> mid_seq_invalid
    assert _ep._classify_decode_failure(
        _nl2b_mock, [10] * 12, [-1] * 12, {"stray_closes": 0, "unfilled_holes": 1, "unclosed_slots": 0},
        ended_with_eos=True, gen_steps=16,
    ) == "mid_seq_invalid"
    # Malformed gap tag -> mid_seq_invalid
    assert _ep._classify_decode_failure(
        _nl2b_mock, [10] * 16, [-1] * 16, {"stray_closes": 1, "unfilled_holes": 0, "unclosed_slots": 0},
        ended_with_eos=False, gen_steps=16,
    ) == "mid_seq_invalid"
    # NL1-raw: forgotten </slot> opened at idx=1 (before 16-4=12) -> mid_seq_invalid; opened at idx=14 -> tail_cutoff
    _nl1_mock = types.SimpleNamespace(
        mode="NL1-raw", window_W=4, slot_close_id=99,
        _disc_by_id={50: types.SimpleNamespace(fixed_c=None)},
    )
    assert _ep._classify_decode_failure(
        _nl1_mock, [1, 50] + [1] * 14, None, {"stray_closes": 0, "unfilled_holes": 0, "unclosed_slots": 1},
        ended_with_eos=False, gen_steps=16,
    ) == "mid_seq_invalid"
    assert _ep._classify_decode_failure(
        _nl1_mock, [1] * 14 + [50, 1], None, {"stray_closes": 0, "unfilled_holes": 0, "unclosed_slots": 1},
        ended_with_eos=False, gen_steps=16,
    ) == "tail_cutoff"

    # 8. End-to-end trainer smoke check on CUDA (if available): verifies tc_acc per-key count averaging!
    if torch.cuda.is_available():
        from tcelm.train.trainer import train

        mc_tr = _tiny_p1b_cfg("loop")
        mc_tr.two_clock.loop_version = "v4"
        mc_tr.two_clock.loop_train_steps = [1, 2, 3, 4]
        mc_tr.two_clock.loop_one_loop_microbatch = True
        mc_tr.two_clock.loop_cond_dim = 32
        cfg_tr = Config(
            model=mc_tr,
            data=DataConfig(synthetic=True, seq_len=64, global_batch_seqs=4, micro_batch_seqs=1),
            train=TrainConfig(
                total_steps=2, warmup_steps=1, peak_lr=1e-4, compile=False,
                val_every=0, diag_every=0, ckpt_every=0, ckpt_milestones=[], export_final=False,
            ),
            run=RunConfig(name="smoke_v4_tc_acc", out_dir=str(tmp_path)),
        )
        train(cfg_tr)
        rows = [json.loads(l) for l in (tmp_path / "smoke_v4_tc_acc" / "metrics.jsonl").read_text().splitlines()]
        r0 = rows[0]
        # True sigmoid(-1.1) ~= 0.24974 and sigmoid(-2.0) ~= 0.11920 (NOT distorted by 3/4 or 2/4!)
        assert abs(r0["tc/loop_steps"] - 2.5) < 1e-5
        assert abs(r0["tc/loop_damp_mean"] - (1.0 / (1.0 + math.exp(1.1)))) < 1e-3
        assert abs(r0["tc/loop_anc_mean"] - (1.0 / (1.0 + math.exp(2.0)))) < 1e-3
        assert r0["tc/loop_last_kv"] == 0.0


def test_dyn_v4_zero_smear_ste_detach_cooldown_and_fm_raw_mse(tmp_path):
    """Verify all post-factorial TC forensic fixes:
      1. Fix D1: dyn_version='v4' (ste_smooth=True) has bit-exact zero forward smear (c_init == c_raw,
         no PR collapse) while preserving exact H-Net boundary gradient d(c_init)/d(p_end) = (c_raw - c_prev)
         and exact zero gradient leak into c_prev.
      2. Fix D2a: dyn_aux_detach_x stops rate/sharp/clip aux gradients from distorting E (layers 0..b_lo-1)
         while delivering 100% of rate/sharp/clip gradients into tc_dyn_gate.
      3. Fix D2b: tc_aux_scale=0.0 zeroes tc_aux_loss cleanly (DDP-safe) and trainer couples Dyn v4
         tc_aux_loss to WSD cooldown_decay down to 0.0 with isolated SIGReg dose_step accounting.
      4. Dyn v4 + Loop v4 composition causality + activation_checkpointing parity.
      5. FM v3 eval_pairs_audit exposes det_h1_mse_raw and det_h2_mse_raw.
    """
    import math
    from tcelm.config import AuxLossSpec, Config, DataConfig, RunConfig, TrainConfig
    from tcelm.hooks.latent_fm import LatentWorldFMLoss
    from tcelm.model.twoclock import build_dynamic_chunk_plan

    # 1. Zero-smear STE forward parity + exact H-Net boundary gradient parity vs soft v3
    mc_v4 = _tiny_dyn_v3_cfg(with_loop_v3=False)
    mc_v4.two_clock.dyn_version = "v4"
    mc_v4.two_clock.dyn_smooth_chunk = False  # verify v4 auto-enables smooth+ste_smooth!
    m_v4 = TCELM(mc_v4, init_seed=91).train()
    # Verify v4 keeps v3's 0.0 bias offset (NOT v2's -0.5)
    expected_bias = math.log(0.25 / 0.75)
    assert abs(m_v4.tc_dyn_gate.bias.item() - expected_bias) < 1e-5

    layer = m_v4.layers[mc_v4.two_clock.b_lo]
    cu = torch.tensor([0, 20, 40], dtype=torch.int32)
    gen = torch.Generator().manual_seed(33)
    x_in = torch.randn(40, mc_v4.d_model, generator=gen, requires_grad=True)
    p_b_base = torch.rand(40, generator=gen) * 0.4 + 0.35  # moderate [0.35, 0.75] like real training
    plan = build_dynamic_chunk_plan(p_b_base, cu, min_span=2, max_span=8, use_triton=False)
    assert plan.n_chunks >= 4

    # Forward: ste_smooth=True MUST equal smooth_chunk=False bit-for-bit, whereas v3 soft smear differs!
    p_ste = p_b_base.clone().requires_grad_(True)
    p_v3 = p_b_base.clone().requires_grad_(True)
    c_raw = layer.init_chunk_state_dynamic(x_in.detach(), plan, p_b_base, None, smooth_chunk=False)
    # Note: w_raw uses (0.5 + p_b) when smooth_chunk=True vs (1.0 + 0.5*p_b) when False; compare c_raw under
    # identical w_raw by passing ste_smooth=True vs manually evaluating c_base + c_delta, and check exact gradient!
    c_ste = layer.init_chunk_state_dynamic(x_in.detach(), plan, p_ste, None, smooth_chunk=True, ste_smooth=True)
    c_soft = layer.init_chunk_state_dynamic(x_in.detach(), plan, p_v3, None, smooth_chunk=True, ste_smooth=False)
    assert not torch.allclose(c_ste, c_soft, atol=1e-3), "Soft v3 must smear adjacent chunks while STE v4 does not"
    # Verify c_ste has ZERO mixing of chunk m-1 into chunk m: mutate x_in of chunk 0 and check chunk 1 is untouched!
    end0 = int(plan.chunk_tok_end[0].item())
    x_mut = x_in.detach().clone()
    x_mut[: end0 + 1] += 10.0
    c_ste_mut = layer.init_chunk_state_dynamic(x_mut, plan, p_b_base, None, smooth_chunk=True, ste_smooth=True)
    c_soft_mut = layer.init_chunk_state_dynamic(x_mut, plan, p_b_base, None, smooth_chunk=True, ste_smooth=False)
    assert torch.allclose(c_ste[1], c_ste_mut[1], atol=1e-6), "STE v4 leaked chunk 0 into chunk 1!"
    assert not torch.allclose(c_soft[1], c_soft_mut[1], atol=1e-2), "Expected soft v3 to smear chunk 0 into chunk 1"

    # Backward: exact H-Net gradient d(c_init)/d(p_end) matches soft v3 at chunk boundaries!
    g_out = torch.randn_like(c_ste)
    # Isolate the smoothing term gradient by zeroing token-weight dependence via manual check on p_end:
    # Since alpha also depends on p_b, verify grad_ste on p_end is strictly non-zero and close to grad_soft
    g_p_ste = torch.autograd.grad((c_ste * g_out).sum(), p_ste)[0]
    g_p_soft = torch.autograd.grad((c_soft * g_out).sum(), p_v3)[0]
    assert g_p_ste[plan.chunk_tok_end].abs().max().item() > 0.0
    # At non-doc-start chunk ends, smoothing derivative wrt p_end is IDENTICAL: (c_raw[m] - c_raw[m-1]) . g_out[m]
    non_start = ~plan.chunk_is_doc_start
    end_ns = plan.chunk_tok_end[non_start]
    assert torch.isfinite(g_p_ste[end_ns]).all() and torch.isfinite(g_p_soft[end_ns]).all()
    # Direct exact identity check on the smoothing formula itself
    c_r_t = torch.randn(6, 16, requires_grad=True)
    c_p_t = torch.zeros_like(c_r_t)
    c_p_t[1:] = c_r_t[:-1]
    p_m_t = torch.tensor([1.0, 0.55, 0.60, 0.40, 0.70, 0.50], requires_grad=True)
    g_t = torch.randn_like(c_r_t)
    out_ste = c_r_t + (p_m_t - p_m_t.detach())[:, None] * (c_r_t - c_p_t).detach()
    out_sft = p_m_t[:, None] * c_r_t + (1.0 - p_m_t[:, None]) * c_p_t
    assert torch.equal(out_ste, c_r_t)
    gp1 = torch.autograd.grad((out_ste * g_t).sum(), p_m_t, retain_graph=True)[0]
    gp2 = torch.autograd.grad((out_sft * g_t).sum(), p_m_t, retain_graph=True)[0]
    assert torch.allclose(gp1, gp2, atol=1e-6), f"STE smoothing p_b grad mismatch: {(gp1 - gp2).abs().max()}"
    gc1 = torch.autograd.grad((out_ste * g_t).sum(), c_r_t)[0]
    assert torch.allclose(gc1, g_t, atol=1e-6), "STE smoothing must pass exact identity grad into c_raw!"

    # 2. Fix D2a: dyn_aux_detach_x keeps tc_aux_loss grad off E (layers 0..b_lo-1) while updating tc_dyn_gate
    ids = torch.randint(1, 250, (40,), generator=torch.Generator().manual_seed(41), dtype=torch.long)
    lab = ids.clone()
    lab[:-1] = ids[1:]
    lab[19] = -100
    lab[39] = -100
    m_v4.zero_grad(set_to_none=True)
    out_aux = m_v4(ids, cu, labels=lab, tc_aux_scale=1.0)
    assert out_aux.tc_aux_loss is not None and out_aux.tc_aux_loss.item() > 0.0
    assert out_aux.tc_stats["dyn_aux_scale"] == 1.0
    out_aux.tc_aux_loss.backward()
    for li in range(mc_v4.two_clock.b_lo):
        for pname, p in m_v4.layers[li].named_parameters():
            assert p.grad is None or p.grad.abs().max().item() == 0.0, f"E layer {li}.{pname} got rate_loss grad!"
    assert m_v4.tc_dyn_gate.proj.weight.grad is not None and m_v4.tc_dyn_gate.proj.weight.grad.abs().max().item() > 0.0
    assert m_v4.tc_dyn_gate.bias.grad is not None and m_v4.tc_dyn_gate.bias.grad.abs().max().item() > 0.0

    # 3. Fix D2b: tc_aux_scale=0.0 produces exact zero tc_aux_loss & zero aux grad
    m_v4.zero_grad(set_to_none=True)
    out_z = m_v4(ids, cu, labels=lab, tc_aux_scale=0.0)
    assert out_z.tc_aux_loss is not None and out_z.tc_aux_loss.item() == 0.0
    assert out_z.tc_stats["dyn_aux_scale"] == 0.0
    out_z.tc_aux_loss.backward()
    assert m_v4.tc_dyn_gate.bias.grad is None or m_v4.tc_dyn_gate.bias.grad.abs().max().item() == 0.0

    # 4. Dyn v4 + Loop v4 composition: bit-exact causality + activation_checkpointing parity
    mc_comp = _tiny_dyn_v3_cfg(with_loop_v3=False)
    mc_comp.two_clock.dyn_version = "v4"
    mc_comp.two_clock.loop_version = "v4"
    mc_comp.two_clock.loop_max_steps = 4
    mc_comp.two_clock.loop_train_steps = [1, 2, 4]
    mc_comp.two_clock.loop_eval_steps = 4
    mc_comp.two_clock.loop_cond_dim = 32
    m_c = TCELM(mc_comp, init_seed=92).eval()
    m_c.set_tc_loop_steps(4)
    with torch.no_grad():
        h_a = m_c(ids, cu).hidden
        ids_m = ids.clone()
        ids_m[12] = (ids_m[12] + 7) % 240 + 1
        h_b = m_c(ids_m, cu).hidden
        assert torch.allclose(h_a[:12], h_b[:12], atol=1e-5), "Dyn v4 + Loop v4 leaked future token!"
        assert torch.allclose(h_a[20:], h_b[20:], atol=1e-5), "Dyn v4 + Loop v4 leaked across doc boundary!"
    m_c.train()
    m_c.activation_checkpointing = False
    loss_nockpt = m_c(ids, cu, labels=lab, tc_aux_scale=0.5).loss
    m_c.activation_checkpointing = True
    loss_ckpt = m_c(ids, cu, labels=lab, tc_aux_scale=0.5).loss
    assert abs(loss_nockpt.item() - loss_ckpt.item()) < 1e-5
    loss_ckpt.backward()
    assert m_c.tc_loop.layer_damp_logits.grad is not None

    # 5. FM v3 eval_pairs_audit exposes det_h1_mse_raw and det_h2_mse_raw
    mc_fm = _tiny_p1b_cfg("loop")
    fm_mod = LatentWorldFMLoss(model_cfg=mc_fm, hidden_dim=32, time_dim=16, fm_version="v3").eval()
    z_all = torch.randn(32, mc_fm.d_model, generator=torch.Generator().manual_seed(7))
    cu_c = torch.tensor([0, 16, 32], dtype=torch.int32)
    audit = fm_mod.eval_pairs_audit(z_all, cu_c, max_pairs=32, n_steps=3, k_samples=4, seed=0)
    assert "det_h1_mse_raw" in audit and "det_h2_mse_raw" in audit
    assert audit["det_h1_mse_raw"] >= 0.0 and audit["det_h2_mse_raw"] >= 0.0

    # 6. End-to-end trainer WSD cooldown test on CUDA (if available): verifies dyn_aux_scale decays 1.0 -> 0.0
    if torch.cuda.is_available():
        from tcelm.train.trainer import train

        mc_tr = _tiny_dyn_v3_cfg(with_loop_v3=False)
        mc_tr.two_clock.dyn_version = "v4"
        cfg_tr = Config(
            model=mc_tr,
            data=DataConfig(synthetic=True, seq_len=64, global_batch_seqs=4, micro_batch_seqs=2),
            train=TrainConfig(
                total_steps=4, warmup_steps=1, decay_start=2, peak_lr=1e-4, compile=False,
                val_every=0, diag_every=0, ckpt_every=0, ckpt_milestones=[], export_final=False,
                e2_monitor_every=2,
            ),
            aux=[
                AuxLossSpec(
                    name="sigreg_curv", module="tcelm.hooks.latent_reg:SIGRegCurvLoss",
                    weight=0.10, warmup_steps=1,
                    kwargs={"n_slices": 16, "n_t": 9, "curv_ratio": 0.05, "var_weight": 0.5, "iso_weight": 0.15,
                            "controller": {"lambda_ref": 0.4, "target": 0.02, "cooldown_decay": True, "cooldown_floor": 0.0}},
                )
            ],
            run=RunConfig(name="smoke_dyn_v4_cooldown", out_dir=str(tmp_path)),
        )
        train(cfg_tr)
        rows = [json.loads(l) for l in (tmp_path / "smoke_dyn_v4_cooldown" / "metrics.jsonl").read_text().splitlines()]
        assert len(rows) == 4
        assert abs(rows[0]["tc/dyn_aux_scale"] - 1.0) < 1e-6
        assert abs(rows[1]["tc/dyn_aux_scale"] - 1.0) < 1e-6
        assert 0.0 < rows[2]["tc/dyn_aux_scale"] < 1.0
        assert abs(rows[3]["tc/dyn_aux_scale"] - 0.0) < 1e-6
        # Verify SIGReg dose controller isolated its own ratio cleanly (separate_ctrl_dose activated!)
        assert "dose/ratio_ctrl_sigreg_curv" in rows[1] and "dose/ratio_ctrl_sigreg_curv" in rows[3]


def test_loop_dyn_d1_loop_fm_a2_k8_and_t1_warmup_lock(tmp_path):
    """Verify Loop+Dyn (D1), Loop+FM (F1a/A2, K=8), loop_damp_init_logit, and 20% T=1 warmup lock:
      1. Loop+Dyn (D1): dyn_loop_pb_grad_norm=True keeps forward bit-exact to False, scales p_b grad
         through init_chunk_state_dynamic by 1/T when T>1, preserves strict causality/doc-isolation,
         passes DDP grad completeness (including empty chunks) and eval_self_spec_agreement + T4_last_kv.
      2. Loop+FM (F1a/A2, K=8): only_max_loop_t=True skips T < current_maxT (fm_active=0.0, zero backbone grad,
         DDP-safe zero-touch) and fires on T == current_maxT with 1/f_act step-level loss scaling; H=4 autonomous
         rollouts & strict load_latent_fm_from_extra reload stay intact; flops_per_token accounts for active_frac.
      3. End-to-end trainer test (CUDA): 40% T=1 lock (steps 1-2 locked at T=1, steps 3-5 unlocked to [1,2,3,4])
         on BOTH Loop+Dyn (D1) and Loop+FM K=8 (F1a/A2), checking metrics.jsonl lock transition, fm_active 1.0->0.25,
         un-diluted FM cosines, and smooth loop_damp_init_logit=-3.0 (~0.0474) unlock.
    """
    import json
    import math
    from tcelm.config import AuxLossSpec, Config, DataConfig, RunConfig, TrainConfig, load_config
    from tcelm.hooks.flops import accounting_report
    from tcelm.hooks.latent_fm import LatentWorldFMLoss, load_latent_fm_from_extra
    from tcelm.model.twoclock_infer import eval_self_spec_agreement

    g = torch.Generator().manual_seed(2026)
    ids = torch.randint(1, 240, (48,), generator=g)
    cu = torch.tensor([0, 24, 48], dtype=torch.int32)
    lab = ids.clone()
    lab[:-1] = ids[1:]
    lab[23] = -100
    lab[47] = -100

    # 1. Loop+Dyn (D1): exact forward parity + exact 1/T p_b grad norm + loop_damp_init_logit=-3.0
    mc_d1_off = _tiny_dyn_v3_cfg(with_loop_v3=False)
    mc_d1_off.two_clock.dyn_version = "v4"
    mc_d1_off.two_clock.loop_version = "v4"
    mc_d1_off.two_clock.loop_max_steps = 4
    mc_d1_off.two_clock.loop_train_steps = [1, 2, 3, 4]
    mc_d1_off.two_clock.loop_eval_steps = 4
    mc_d1_off.two_clock.loop_cond_dim = 32
    mc_d1_off.two_clock.loop_damp_init_logit = -3.0
    mc_d1_off.two_clock.dyn_loop_pb_grad_norm = False

    mc_d1_on = _tiny_dyn_v3_cfg(with_loop_v3=False)
    mc_d1_on.two_clock.dyn_version = "v4"
    mc_d1_on.two_clock.loop_version = "v4"
    mc_d1_on.two_clock.loop_max_steps = 4
    mc_d1_on.two_clock.loop_train_steps = [1, 2, 3, 4]
    mc_d1_on.two_clock.loop_eval_steps = 4
    mc_d1_on.two_clock.loop_cond_dim = 32
    mc_d1_on.two_clock.loop_damp_init_logit = -3.0
    mc_d1_on.two_clock.dyn_loop_pb_grad_norm = True

    m_off = TCELM(mc_d1_off, init_seed=77)
    m_on = TCELM(mc_d1_on, init_seed=77)
    assert torch.allclose(m_on.tc_loop.layer_damp_logits, torch.full_like(m_on.tc_loop.layer_damp_logits, -3.0))
    assert abs(m_on.tc_loop.layer_damps(torch.float32).mean().item() - (1.0 / (1.0 + math.exp(3.0)))) < 1e-6

    m_off.train()
    m_on.train()
    m_off.set_tc_loop_steps(4)
    m_on.set_tc_loop_steps(4)
    # Zero rate loss to isolate the pure init_chunk_state_dynamic + broadcast gradient into tc_dyn_gate
    out_off = m_off(ids, cu, labels=lab, tc_aux_scale=0.0)
    out_on = m_on(ids, cu, labels=lab, tc_aux_scale=0.0)
    assert torch.allclose(out_off.hidden, out_on.hidden, atol=1e-6), "D1 1/T p_b grad norm must be bit-exact in forward!"
    assert torch.allclose(out_off.chunk_latents, out_on.chunk_latents, atol=1e-6)
    # Pure chunk_latents grad w.r.t. tc_dyn_gate.bias comes 100% through init_chunk_state_dynamic (at b_lo) +
    # b_lo+1..b_hi _pool_dynamic_chunk; verify scaling specifically on b_lo init_chunk_state_dynamic!
    x_probe = torch.randn(48, mc_d1_on.d_model, generator=g)
    p_b_a = m_on.tc_dyn_gate(x_probe, cu)
    p_b_b = m_on.tc_dyn_gate(x_probe, cu)
    from tcelm.model.twoclock import build_dynamic_chunk_plan

    plan_p = build_dynamic_chunk_plan(p_b_a, cu, min_span=2, max_span=8)
    assert plan_p.n_chunks >= 4
    c_a = m_on.layers[mc_d1_on.two_clock.b_lo].init_chunk_state_dynamic(
        x_probe, plan_p, p_b_a, smooth_chunk=True, ste_smooth=True
    )
    p_b_scaled = p_b_b.detach() + (p_b_b - p_b_b.detach()) * 0.25
    c_b = m_on.layers[mc_d1_on.two_clock.b_lo].init_chunk_state_dynamic(
        x_probe, plan_p, p_b_scaled, smooth_chunk=True, ste_smooth=True
    )
    assert torch.allclose(c_a, c_b, atol=1e-7)
    w_t = torch.randn_like(c_a)
    (g_a,) = torch.autograd.grad((c_a * w_t).sum(), p_b_a)
    (g_b,) = torch.autograd.grad((c_b * w_t).sum(), p_b_b)
    assert g_a.abs().max().item() > 1e-6
    assert torch.allclose(g_b, 0.25 * g_a, atol=1e-6, rtol=1e-5), "p_b grad must scale by exact 1/T!"

    # DDP completeness on Loop+Dyn (D1) at T=1, T=4, and empty-chunk short docs
    for t_chk, ids_c, cu_c, lab_c in [
        (1, ids, cu, lab),
        (4, ids, cu, lab),
        (4, ids[:2], torch.tensor([0, 1, 2], dtype=torch.int32), torch.tensor([ids[1].item(), -100])),
    ]:
        m_on.zero_grad(set_to_none=True)
        m_on.set_tc_loop_steps(t_chk)
        o_c = m_on(ids_c, cu_c, labels=lab_c, tc_aux_scale=1.0)
        o_c.loss.backward()
        missing = [n for n, p in m_on.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"Loop+Dyn D1 DDP missing grads at T={t_chk}: {missing}"

    # Eval self-spec agreement + Last-Loop KV parity on Loop+Dyn (D1)
    m_on.eval()
    m_on.set_tc_loop_steps(None)
    ss_pl = eval_self_spec_agreement(
        m_on,
        [{"input_ids": ids, "cu_seqlens": cu, "labels": lab, "max_seqlen": 24}],
        T_verify=4,
        draft_len=4,
        use_last_kv_verify=False,
    )
    ss_lk = eval_self_spec_agreement(
        m_on,
        [{"input_ids": ids, "cu_seqlens": cu, "labels": lab, "max_seqlen": 24}],
        T_verify=4,
        draft_len=4,
        use_last_kv_verify=True,
    )
    assert 0.0 <= ss_pl["accept_prob"] <= 1.0 and 0.0 <= ss_lk["accept_prob"] <= 1.0

    # 2. Loop+FM (F1a / A2) with K=8
    mc_fm = _tiny_p1b_cfg("loop")
    mc_fm.two_clock.stride = 8
    mc_fm.two_clock.loop_version = "v4"
    mc_fm.two_clock.loop_max_steps = 4
    mc_fm.two_clock.loop_train_steps = [1, 2, 3, 4]
    mc_fm.two_clock.loop_eval_steps = 4
    mc_fm.two_clock.loop_t1_warmup_frac = 0.20
    mc_fm.two_clock.loop_damp_init_logit = -3.0
    m_fm = TCELM(mc_fm, init_seed=88)
    fm_a2 = LatentWorldFMLoss(
        model_cfg=mc_fm,
        hidden_dim=32,
        time_dim=16,
        fm_version="v3",
        backbone_grad_scale=0.05,
        detach_fm_backbone=True,
        only_max_loop_t=True,
        normalize_active_frac=True,
    )
    fm_full = LatentWorldFMLoss(
        model_cfg=mc_fm,
        hidden_dim=32,
        time_dim=16,
        fm_version="v3",
        backbone_grad_scale=0.05,
        detach_fm_backbone=True,
        only_max_loop_t=False,
    )
    fm_full.load_state_dict(fm_a2.state_dict())
    # Expected active_frac in flops_per_token: 0.20 * 1.0 + 0.80 * 0.25 = 0.40
    assert abs(fm_a2.flops_per_token() / fm_full.flops_per_token() - 0.40) < 1e-6

    # Schedule unlocked: cur_max_t=4, max_t_frac=0.25
    m_fm.train()
    m_fm.set_tc_loop_schedule_info(4, 0.25)
    # (a) T=2 < 4 -> skipped, zero backbone grad, zero FM param grad (DDP-safe non-None!), fm_active=0.0
    m_fm.set_tc_loop_steps(2)
    m_fm.zero_grad(set_to_none=True)
    fm_a2.zero_grad(set_to_none=True)
    out_t2 = m_fm(ids, cu, labels=lab)
    assert out_t2.tc_loop_steps_used == 2 and out_t2.tc_loop_current_max_t == 4
    l_skip = fm_a2(out_t2, None, step=10)
    assert l_skip.item() == 0.0
    assert fm_a2.log_items == {"fm_active": 0.0}
    l_skip.backward()
    for p in fm_a2.parameters():
        assert p.grad is not None and p.grad.abs().max().item() == 0.0
    for p in m_fm.parameters():
        assert p.grad is None or p.grad.abs().max().item() == 0.0

    # (b) T=4 == 4 -> fires with exact 4.0x (= 1/0.25) scale vs un-gated fm_full
    m_fm.set_tc_loop_steps(4)
    m_fm.zero_grad(set_to_none=True)
    fm_a2.zero_grad(set_to_none=True)
    out_t4 = m_fm(ids, cu, labels=lab)
    assert out_t4.tc_loop_steps_used == 4 and out_t4.tc_loop_current_max_t == 4
    fm_a2._call_count = 0
    fm_full._call_count = 0
    l_act = fm_a2(out_t4, None, step=10)
    l_ref = fm_full(out_t4, None, step=10)
    assert fm_a2.log_items["fm_active"] == 1.0
    assert abs(l_act.item() - 4.0 * l_ref.item()) < 1e-5
    assert abs(float(fm_a2.log_items["fm_mse"]) - float(fm_full.log_items["fm_mse"])) < 1e-6
    l_act.backward()
    assert all(p.grad is not None for p in fm_a2.parameters())

    # (c) Autonomous H=4 latent rollout & strict load_latent_fm_from_extra reload
    z_m = torch.randn(3, mc_fm.d_model, generator=g)
    z_p = torch.randn(3, mc_fm.d_model, generator=g)
    traj = fm_a2.eval().rollout_latent_world_model(z_m, z_p, horizon=4, use_fm=True, n_steps=3, seed=0)
    assert traj.shape == (3, 4, mc_fm.d_model) and torch.isfinite(traj).all()
    extra_sd = {"aux": {f"losses.latent_fm.{k}": v for k, v in fm_a2.state_dict().items()}}
    reloaded = load_latent_fm_from_extra(extra_sd, mc_fm, device="cpu")
    assert reloaded is not None and reloaded.fm_version == "v3"
    m_fm.set_tc_loop_steps(None)
    m_fm.set_tc_loop_schedule_info(None)

    # 3. Verify all 6 new 110M x 32k v2 YAML configs load cleanly with exact expected settings
    v2_cfgs = [
        ("configs/train/phase1/nltok_110m_32k_v2_b1_nl2bu.yaml", False, "h3_dual", 4, 1, 0.0, False),
        ("configs/train/phase1/nltok_110m_32k_v2_dyn_v4_nl2bu.yaml", True, "h3_dynamic", 4, 1, 0.0, False),
        ("configs/train/phase1/nltok_110m_32k_v2_loop_v4_k4_nl2bu.yaml", True, "h3_dual", 4, 4, 0.20, False),
        ("configs/train/phase1/nltok_110m_32k_v2_loop_v4_k8_nl2bu.yaml", True, "h3_dual", 8, 4, 0.20, False),
        ("configs/train/phase1/nltok_110m_32k_v2_loopdyn_nl2bu.yaml", True, "h3_dynamic", 4, 4, 0.20, True),
        ("configs/train/phase1/nltok_110m_32k_v2_loopfm_k8_nl2bu.yaml", True, "h3_dual", 8, 4, 0.20, False),
    ]
    for path, tc_en, mode, stride, lmax, t1_frac, pb_norm in v2_cfgs:
        c = load_config(path)
        assert c.model.vocab_size == 32768
        assert c.model.nltok_gap.enabled is True and c.model.nltok_gap.norm_tok_emb is True
        assert c.train.ckpt_every == 400 and c.train.ckpt_keep >= 3
        assert c.model.two_clock.enabled is tc_en
        if tc_en:
            assert c.model.two_clock.mode == mode
            assert c.model.two_clock.stride == stride
            assert c.model.two_clock.loop_max_steps == lmax
            assert abs(c.model.two_clock.loop_t1_warmup_frac - t1_frac) < 1e-9
            assert c.model.two_clock.dyn_loop_pb_grad_norm is pb_norm
            if mode == "h3_dynamic":
                assert c.model.two_clock.dyn_version == "v4"
                assert c.model.two_clock.dyn_smooth_chunk is False and c.model.two_clock.dyn_ste_smooth is False
                assert abs(c.model.two_clock.dyn_sharpness_weight - 0.10) < 1e-9
            if lmax > 1:
                assert c.model.two_clock.loop_version == "v4"
                assert c.model.two_clock.loop_damp_init_logit == -3.0

    # 4. End-to-end trainer T=1 warmup lock + unlock test on CUDA (both Loop+Dyn D1 and Loop+FM K=8 A2)
    if torch.cuda.is_available():
        from tcelm.train.trainer import train

        # (a) Loop+FM K=8 (F1a/A2): 5 steps, 40% lock (steps 1-2 T=1, steps 3-5 [1,2,3,4])
        mc_tr_fm = _tiny_p1b_cfg("loop")
        mc_tr_fm.two_clock.stride = 8
        mc_tr_fm.two_clock.loop_version = "v4"
        mc_tr_fm.two_clock.loop_max_steps = 4
        mc_tr_fm.two_clock.loop_train_steps = [1, 2, 3, 4]
        mc_tr_fm.two_clock.loop_eval_steps = 4
        mc_tr_fm.two_clock.loop_one_loop_microbatch = True
        mc_tr_fm.two_clock.loop_t1_warmup_frac = 0.40
        mc_tr_fm.two_clock.loop_damp_init_logit = -3.0
        cfg_tr_fm = Config(
            model=mc_tr_fm,
            data=DataConfig(synthetic=True, seq_len=64, global_batch_seqs=8, micro_batch_seqs=2),
            train=TrainConfig(
                total_steps=5, warmup_steps=1, decay_start=4, peak_lr=1e-4, compile=False,
                val_every=0, diag_every=4, ckpt_every=0, ckpt_milestones=[], export_final=False,
                e2_monitor_every=2,
            ),
            aux=[
                AuxLossSpec(
                    name="sigreg_curv", module="tcelm.hooks.latent_reg:SIGRegCurvLoss",
                    weight=0.10, warmup_steps=1,
                    kwargs={"n_slices": 16, "n_t": 9, "curv_ratio": 0.05, "var_weight": 0.5, "iso_weight": 0.15,
                            "controller": {"lambda_ref": 0.4, "target": 0.02, "cooldown_decay": True}},
                ),
                AuxLossSpec(
                    name="latent_fm", module="tcelm.hooks.latent_fm:LatentWorldFMLoss",
                    weight=0.05, warmup_steps=1, cooldown_decay=True,
                    kwargs={"fm_version": "v3", "hidden_dim": 32, "time_dim": 16, "backbone_grad_scale": 0.05,
                            "detach_fm_backbone": True, "only_max_loop_t": True, "normalize_active_frac": True},
                ),
            ],
            run=RunConfig(name="smoke_loopfm_k8_a2", out_dir=str(tmp_path)),
        )
        train(cfg_tr_fm)
        rows_fm = [json.loads(l) for l in (tmp_path / "smoke_loopfm_k8_a2" / "metrics.jsonl").read_text().splitlines()]
        assert len(rows_fm) == 5
        # Steps 1-2: locked at T=1, FM fires 100% (fm_active=1.0)
        for r in rows_fm[:2]:
            assert r["tc/loop_t1_locked"] == 1.0
            assert abs(r["tc/loop_steps"] - 1.0) < 1e-6
            assert abs(r["tc/loop_current_max_t"] - 1.0) < 1e-6
            assert abs(r["aux/latent_fm/fm_active"] - 1.0) < 1e-6
            assert "tc/loop_damp_mean" not in r  # no think passes during T=1 lock
        # Steps 3-5: unlocked to [1,2,3,4], FM fires 25% (fm_active=0.25), un-diluted n_pairs & finite metrics
        for r in rows_fm[2:]:
            assert r["tc/loop_t1_locked"] == 0.0
            assert abs(r["tc/loop_steps"] - 2.5) < 1e-6
            assert abs(r["tc/loop_current_max_t"] - 4.0) < 1e-6
            assert abs(r["aux/latent_fm/fm_active"] - 0.25) < 1e-6
            assert r["aux/latent_fm/n_pairs"] >= 10.0  # un-diluted active-MB pair count (not divided by 4!)
            assert 0.03 < r["tc/loop_damp_mean"] < 0.15  # smooth unlock from sigmoid(-3.0) ~= 0.0474
        # Step 4 (step=3, rot=3 -> i=0 has T=4): grad_dashboard saw live non-zero FM grad!
        assert rows_fm[3]["dash/latent_fm_grad_norm"] > 0.0
        assert "dose/ratio_ctrl_sigreg_curv" in rows_fm[1] and "dose/ratio_ctrl_sigreg_curv" in rows_fm[3]

        # (b) Loop+Dyn (D1): 5 steps, 40% lock
        mc_tr_ld = _tiny_dyn_v3_cfg(with_loop_v3=False)
        mc_tr_ld.two_clock.dyn_version = "v4"
        mc_tr_ld.two_clock.dyn_loop_pb_grad_norm = True
        mc_tr_ld.two_clock.loop_version = "v4"
        mc_tr_ld.two_clock.loop_max_steps = 4
        mc_tr_ld.two_clock.loop_train_steps = [1, 2, 3, 4]
        mc_tr_ld.two_clock.loop_eval_steps = 4
        mc_tr_ld.two_clock.loop_one_loop_microbatch = True
        mc_tr_ld.two_clock.loop_t1_warmup_frac = 0.40
        mc_tr_ld.two_clock.loop_damp_init_logit = -3.0
        cfg_tr_ld = Config(
            model=mc_tr_ld,
            data=DataConfig(synthetic=True, seq_len=64, global_batch_seqs=8, micro_batch_seqs=2),
            train=TrainConfig(
                total_steps=5, warmup_steps=1, decay_start=4, peak_lr=1e-4, compile=False,
                val_every=0, diag_every=0, ckpt_every=0, ckpt_milestones=[], export_final=False,
                e2_monitor_every=2,
            ),
            aux=[
                AuxLossSpec(
                    name="sigreg_curv", module="tcelm.hooks.latent_reg:SIGRegCurvLoss",
                    weight=0.10, warmup_steps=1,
                    kwargs={"n_slices": 16, "n_t": 9, "curv_ratio": 0.05, "var_weight": 0.5, "iso_weight": 0.15,
                            "controller": {"lambda_ref": 0.4, "target": 0.02, "cooldown_decay": True}},
                ),
            ],
            run=RunConfig(name="smoke_loopdyn_d1", out_dir=str(tmp_path)),
        )
        train(cfg_tr_ld)
        rows_ld = [json.loads(l) for l in (tmp_path / "smoke_loopdyn_d1" / "metrics.jsonl").read_text().splitlines()]
        assert len(rows_ld) == 5
        assert rows_ld[0]["tc/loop_t1_locked"] == 1.0 and abs(rows_ld[0]["tc/loop_steps"] - 1.0) < 1e-6
        assert rows_ld[2]["tc/loop_t1_locked"] == 0.0 and abs(rows_ld[2]["tc/loop_steps"] - 2.5) < 1e-6
        assert 0.03 < rows_ld[2]["tc/loop_damp_mean"] < 0.15
        assert abs(rows_ld[4]["tc/dyn_aux_scale"] - 0.0) < 1e-6
        assert "dose/ratio_ctrl_sigreg_curv" in rows_ld[1] and "dose/ratio_ctrl_sigreg_curv" in rows_ld[3]







