"""A-track A-1 context register (docs/prereg/A_track.md §3): the scan against a naive loop, parameter count, the
no-memory control, and (GPU) that the model at init equals the baseline (W_out = 0) and gradients reach the module."""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from tcelm.config import ContextRegisterConfig
from tcelm.model.model import ContextRegister

ROOT = Path(__file__).resolve().parents[1]


def naive(mod, x, cu, half_lives):
    xn = F.rms_norm(x, (x.shape[-1],))
    r = mod.w_in(xn)
    starts = set(cu[:-1].tolist())
    m = torch.zeros_like(r)
    for gi, h in enumerate(half_lives):
        gam = mod.gammas[gi].item()
        sl = slice(gi * mod.gd, (gi + 1) * mod.gd)
        for t in range(x.shape[0]):
            m[t, sl] = r[t, sl] if t in starts else gam * m[t - 1, sl] + (1 - gam) * r[t, sl]
    return torch.sigmoid(mod.gate(xn)) * mod.w_out(m)


@pytest.mark.parametrize("no_memory", [False, True])
def test_register_matches_naive_loop(no_memory):
    torch.manual_seed(0)
    cfg = ContextRegisterConfig(enabled=True, no_memory=no_memory)
    mod = ContextRegister(64, cfg)
    mod.init(torch.Generator().manual_seed(1), 0.02)
    torch.nn.init.normal_(mod.w_out.weight, std=0.05)  # non-zero so the output is informative
    x = torch.randn(300, 64) * 3
    cu = torch.tensor([0, 40, 41, 170, 300], dtype=torch.int32)
    out = mod(x, cu)
    ref = naive(mod, x, cu, cfg.half_lives)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)
    if no_memory:  # the register is just the current projected state
        xn = F.rms_norm(x, (64,))
        assert torch.allclose(out, torch.sigmoid(mod.gate(xn)) * mod.w_out(mod.w_in(xn)), atol=1e-5)


def test_parameter_count_and_init():
    mod = ContextRegister(1024, ContextRegisterConfig(enabled=True))
    n = sum(p.numel() for p in mod.parameters())
    assert n == 384 * 1024 * 2 + 1024 + 1  # 787,457 (pre-registered ~0.79M)
    mod.init(torch.Generator().manual_seed(0), 0.02)
    assert float(mod.w_out.weight.abs().sum()) == 0.0
    assert abs(mod.gammas[0].item() - 2 ** (-1 / 16)) < 1e-7 and abs(mod.gammas[-1].item() - 2 ** (-1 / 512)) < 1e-7


@pytest.mark.gpu
def test_model_with_register_equals_baseline_at_init_and_trains():
    from tcelm.config import load_config
    from tcelm.model.model import TCELM
    from tcelm.utils import tensor_fingerprint

    tiny = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=8", "model.n_heads=4", "model.n_kv_heads=2",
            "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
            "model.dn_head_v_dim=64"]
    base = TCELM(load_config(str(ROOT / "configs/train/baseline.yaml"), tiny).model, init_seed=0).cuda()
    mc = load_config(str(ROOT / "configs/train/baseline.yaml"),
                     tiny + ["model.context_register.enabled=true", "model.context_register.read_layer=4"]).model
    reg = TCELM(mc, init_seed=0).cuda()
    shared = lambda m: tensor_fingerprint(sorted((k, v) for k, v in m.state_dict().items() if not k.startswith("ctx_register")))
    assert shared(base) == shared(reg)  # the register's own RNG stream leaves the base init unchanged
    ids = torch.randint(0, 1000, (2 * 128,), device="cuda")
    cu = torch.tensor([0, 50, 128, 256], dtype=torch.int32, device="cuda")
    lab = torch.randint(0, 1000, (256,), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = base(ids, cu, labels=lab, max_seqlen=128)
        b = reg(ids, cu, labels=lab, max_seqlen=128)
    assert torch.equal(a.hidden, b.hidden)  # W_out = 0: identical at init
    b.loss.backward()
    assert reg.ctx_register.w_out.weight.grad.abs().sum() > 0  # gradient reaches W_out (the others follow once it moves)


def test_export_roundtrip_keeps_register_and_mtp(tmp_path):
    """The HF export keeps modules outside the Qwen3.5 layout in tcelm_extra.safetensors, our loader restores them,
    and the export is marked hf_complete = false when the register is present."""
    import json

    from tcelm.config import load_config, save_config
    from tcelm.eval.export_hf import export_state_dict
    from tcelm.eval.run import load_model
    from tcelm.model.model import TCELM

    over = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=8", "model.n_heads=4", "model.n_kv_heads=2",
            "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
            "model.dn_head_v_dim=64", "model.context_register.enabled=true", "model.context_register.read_layer=4",
            "model.mtp.enabled=true"]
    cfg = load_config(str(ROOT / "configs/train/baseline.yaml"), over)
    m = TCELM(cfg.model, init_seed=0)
    torch.nn.init.normal_(m.ctx_register.w_out.weight, std=0.05)
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    out = export_state_dict(cfg.model, sd, tmp_path / "exp")
    meta = json.loads((out / "tcelm_export.json").read_text())
    assert meta["hf_complete"] is False and (out / "tcelm_extra.safetensors").exists()
    save_config(cfg, str(tmp_path / "config.resolved.yaml"))
    m2, _ = load_model(out, device="cpu", config=tmp_path / "config.resolved.yaml")
    sd2 = m2.state_dict()
    for k, v in sd.items():
        assert torch.equal(v.to(torch.bfloat16), sd2[k].to(torch.bfloat16)), k  # every tensor, incl. register and MTP
