"""Unit tests for Track 1 S2 Soft Staging, StageAdapter, optimizer remapping, and HF export/reload."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from tcelm.config import Config, ModelConfig, SoftStagingConfig, StageAdapterConfig, TrainConfig, save_config
from tcelm.eval.export_hf import export_state_dict
from tcelm.eval.run import load_model
from tcelm.hooks.flops import staged_flops_factor
from tcelm.model.model import TCELM
from tcelm.train import checkpoint as C
from tcelm.train.optim import apply_hard_freeze, build_optimizer, load_optimizer_state_remapped, param_groups, \
    staged_wsd_lr


def _tiny_cfg(stage_adapter: bool = False, soft_staging: SoftStagingConfig | None = None) -> Config:
    mc = ModelConfig(
        vocab_size=256, d_model=64, n_layers=8, layer_pattern=["linear", "linear", "linear", "full"],
        ffn_dim=128, n_heads=4, n_kv_heads=2, head_dim=16,
        dn_num_k_heads=4, dn_num_v_heads=4, dn_head_k_dim=16, dn_head_v_dim=16,
        attn_backend="sdpa_math", dn_backend="naive", conv_backend="torch", gated_norm_backend="torch",
        stage_adapter=StageAdapterConfig(enabled=stage_adapter, layer=2),
    )
    tc = TrainConfig(
        total_steps=20, warmup_steps=4, decay_start=10, peak_lr=1e-2, weight_decay=0.1,
        compile=False, soft_staging=soft_staging or SoftStagingConfig(),
    )
    return Config(model=mc, train=tc)


def _sample_batch(vocab=256, n=32):
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(1, vocab, (n,), generator=g)
    lab = torch.randint(1, vocab, (n,), generator=g)
    cu = torch.tensor([0, n // 2, n], dtype=torch.int32)
    return ids, cu, lab


def test_disabled_is_bit_identical_to_baseline():
    cfg = _tiny_cfg(stage_adapter=False)
    m1 = TCELM(cfg.model, init_seed=0)
    m2 = TCELM(cfg.model, init_seed=0)
    assert m1.stage_adapter is None
    assert m1._frozen_bottom_layers == 0
    groups = param_groups(m1, cfg.train.weight_decay)
    assert [g["name"] for g in groups] == ["decay", "no_decay"]
    assert all("lr_scale" not in g for g in groups)
    ids, cu, lab = _sample_batch()
    o1 = m1(ids, cu, labels=lab)
    o2 = m2(ids, cu, labels=lab)
    assert torch.equal(o1.hidden, o2.hidden)
    assert torch.equal(o1.ce, o2.ce)


def test_stage_adapter_exact_identity_at_step0_and_learns():
    cfg_base = _tiny_cfg(stage_adapter=False)
    cfg_ad = _tiny_cfg(stage_adapter=True)
    m_base = TCELM(cfg_base.model, init_seed=0)
    m_ad = TCELM(cfg_ad.model, init_seed=0)
    assert m_ad.stage_adapter is not None
    # Base parameters must be bit-identical (stage_adapter consumes no base RNG)
    for n, p in m_base.named_parameters():
        assert torch.equal(p, dict(m_ad.named_parameters())[n]), n
    ids, cu, lab = _sample_batch()
    o_base = m_base(ids, cu, labels=lab)
    o_ad = m_ad(ids, cu, labels=lab)
    assert torch.equal(o_base.hidden, o_ad.hidden)
    assert torch.equal(o_base.ce, o_ad.ce)
    # Backward gives nonzero gradient to stage_adapter.proj.weight
    o_ad.loss.backward()
    assert m_ad.stage_adapter.proj.weight.grad is not None
    assert m_ad.stage_adapter.proj.weight.grad.abs().max().item() > 0.0


def test_hard_freeze_zero_drift_and_embed_updates():
    ss = SoftStagingConfig(enabled=True, freeze_layers=2, start_step=0, bottom_lr_scale=0.0)
    cfg = _tiny_cfg(stage_adapter=True, soft_staging=ss)
    model = TCELM(cfg.model, init_seed=0)
    frozen_names = apply_hard_freeze(model, 2)
    assert len(frozen_names) > 0 and model._frozen_bottom_layers == 2
    assert model.embed_tokens.weight.requires_grad
    opt = build_optimizer(model, cfg.train)
    assert all(not g["name"].startswith("bot_") for g in opt.param_groups)

    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    ids, cu, lab = _sample_batch()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(ids, cu, labels=lab)
        out.loss.backward()
        for li in range(2):
            for p in model.layers[li].parameters():
                assert p.grad is None
        opt.step()

    # Frozen bottom layers: exact zero drift (no grad AND no weight decay)
    for li in range(2):
        for n, p in model.layers[li].named_parameters():
            assert torch.equal(p, before[f"layers.{li}.{n}"]), f"frozen param drifted: layers.{li}.{n}"
    # Top layers, adapter, and tied embed_tokens (via lm_head): MUST have updated
    assert not torch.equal(model.embed_tokens.weight, before["embed_tokens.weight"])
    assert not torch.equal(model.stage_adapter.proj.weight, before["stage_adapter.proj.weight"])
    assert not torch.equal(model.layers[2].mlp.down_proj.weight, before["layers.2.mlp.down_proj.weight"])


def test_optimizer_remap_and_fresh_optim_resume(tmp_path: Path):
    # Train a 2-group parent model for 2 steps so AdamW exp_avg/exp_avg_sq are populated
    cfg_parent = _tiny_cfg(stage_adapter=False)
    parent = TCELM(cfg_parent.model, init_seed=0)
    opt_parent = build_optimizer(parent, cfg_parent.train)
    ids, cu, lab = _sample_batch()
    for _ in range(2):
        opt_parent.zero_grad(set_to_none=True)
        parent(ids, cu, labels=lab).loss.backward()
        opt_parent.step()

    ckpt = C.save_checkpoint(tmp_path / "parent", 2, parent, opt_parent, {"tokens": 64, "next_logical_seq": 2})

    # Child 1: hard-freeze + stage_adapter, remapping intact parent optim.pt
    ss1 = SoftStagingConfig(enabled=True, freeze_layers=2, start_step=2, bottom_lr_scale=0.0)
    cfg1 = _tiny_cfg(stage_adapter=True, soft_staging=ss1)
    c1 = TCELM(cfg1.model, init_seed=1)
    apply_hard_freeze(c1, 2)
    opt1 = build_optimizer(c1, cfg1.train)
    st1 = C.load_checkpoint(
        ckpt, c1, opt1, allow_missing_model_prefixes=("stage_adapter.",),
        optim_loader=lambda opt, osd: load_optimizer_state_remapped(opt, osd, c1, cfg1.train),
    )
    assert st1["_optim_loaded"] is True and st1["_optim_remapped"] is True
    # Top param AdamW state must equal parent's state exactly
    p_top_parent = parent.layers[3].mlp.down_proj.weight
    p_top_c1 = c1.layers[3].mlp.down_proj.weight
    assert torch.equal(opt_parent.state[p_top_parent]["exp_avg"], opt1.state[p_top_c1]["exp_avg"])
    assert torch.equal(opt_parent.state[p_top_parent]["exp_avg_sq"], opt1.state[p_top_c1]["exp_avg_sq"])
    # New stage_adapter starts with fresh state
    assert c1.stage_adapter.proj.weight not in opt1.state

    # Child 2: soft staging (bottom_lr_scale=0.1), all params remapped into 4 groups
    ss2 = SoftStagingConfig(enabled=True, freeze_layers=2, start_step=2, bottom_lr_scale=0.1)
    cfg2 = _tiny_cfg(stage_adapter=False, soft_staging=ss2)
    c2 = TCELM(cfg2.model, init_seed=2)
    opt2 = build_optimizer(c2, cfg2.train)
    st2 = C.load_checkpoint(
        ckpt, c2, opt2,
        optim_loader=lambda opt, osd: load_optimizer_state_remapped(opt, osd, c2, cfg2.train),
    )
    assert st2["_optim_loaded"] is True and st2["_optim_remapped"] is True
    assert torch.equal(opt_parent.state[parent.layers[0].mlp.down_proj.weight]["exp_avg"],
                       opt2.state[c2.layers[0].mlp.down_proj.weight]["exp_avg"])

    # Child 3: stripped optim.pt (D-092) + allow_fresh_optim=True
    (ckpt / "optim.pt").unlink()
    ss3 = SoftStagingConfig(enabled=True, freeze_layers=2, start_step=2, bottom_lr_scale=0.0,
                            allow_fresh_optim=True, rewarm_steps=4)
    cfg3 = _tiny_cfg(stage_adapter=True, soft_staging=ss3)
    c3 = TCELM(cfg3.model, init_seed=3)
    apply_hard_freeze(c3, 2)
    opt3 = build_optimizer(c3, cfg3.train)
    st3 = C.load_checkpoint(
        ckpt, c3, opt3, allow_missing_optim=True, allow_missing_model_prefixes=("stage_adapter.",),
        optim_loader=lambda opt, osd: load_optimizer_state_remapped(opt, osd, c3, cfg3.train),
    )
    assert st3["_optim_loaded"] is False
    assert torch.equal(c3.layers[0].mlp.down_proj.weight, parent.layers[0].mlp.down_proj.weight)


def test_staged_wsd_lr_schedule():
    # Branch at 1907, 25-step rewarm -> peak at 1932, 1-sqrt decay to 0.0 at 2384
    lr1 = staged_wsd_lr(1908, 4e-3, 500, 1907, 2384, branch_step=1907, rewarm_steps=25)
    lr_peak = staged_wsd_lr(1932, 4e-3, 500, 1907, 2384, branch_step=1907, rewarm_steps=25)
    lr_mid = staged_wsd_lr(2158, 4e-3, 500, 1907, 2384, branch_step=1907, rewarm_steps=25)
    lr_end = staged_wsd_lr(2384, 4e-3, 500, 1907, 2384, branch_step=1907, rewarm_steps=25)
    assert math.isclose(lr1, 4e-3 / 25, rel_tol=1e-9)
    assert math.isclose(lr_peak, 4e-3, rel_tol=1e-9)
    assert 0.0 < lr_mid < 4e-3
    assert math.isclose(lr_end, 0.0, abs_tol=1e-12)


def test_export_hf_and_reload_stage_adapter(tmp_path: Path):
    cfg = _tiny_cfg(stage_adapter=True)
    model = TCELM(cfg.model, init_seed=0)
    with torch.no_grad():
        model.stage_adapter.proj.weight.normal_(0.0, 0.05)
    run_dir = tmp_path / "run_ad"
    run_dir.mkdir()
    save_config(cfg, run_dir / "config.resolved.yaml")
    exp_dir = run_dir / "exports" / "final"
    export_state_dict(cfg.model, model.state_dict(), exp_dir, dtype=torch.bfloat16)
    meta = json.loads((exp_dir / "tcelm_export.json").read_text())
    assert meta["hf_complete"] is False
    assert (exp_dir / "tcelm_extra.safetensors").exists()

    reloaded, _ = load_model(exp_dir, device="cpu")
    ids, cu, _ = _sample_batch()
    model.eval()
    with torch.no_grad():
        h_live = model(ids, cu).hidden.float()
        h_rel = reloaded(ids, cu).hidden.float()
        log_live = (h_live @ model.output_weight.float().T).reshape(-1)
        log_rel = (h_rel @ reloaded.output_weight.float().T).reshape(-1)
        cos = F.cosine_similarity(log_live[None], log_rel[None]).item()
    assert cos >= 0.99998, f"reload cosine {cos}"


def test_staged_flops_factor():
    cfg = _tiny_cfg(stage_adapter=False)
    model = TCELM(cfg.model, init_seed=0)
    f = staged_flops_factor(model, seq_len=1024, freeze_layers=2)
    assert 0.15 < f["fwd_frozen_share"] < 0.30
    assert 0.80 < f["train_flop_factor"] < 0.92
