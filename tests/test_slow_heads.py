"""A-track A-2 protected slow DeltaNet heads (H6, docs/prereg/A_track.md §5): the constants reach the recurrence
(g = -ln 2 / 256 exactly, beta = 0.1 * sigmoid(b)), the other heads are untouched, the constrained heads' A_log /
dt_bias / in_proj_a rows get no gradient, the parameter count is the baseline's, and the export is hf_complete = false."""
import json
import math
from pathlib import Path

import torch

from tcelm.config import load_config, save_config
from tcelm.model.model import GatedDeltaNet, TCELM, dn_gates_f

ROOT = Path(__file__).resolve().parents[1]
TINY = ["model.d_model=128", "model.ffn_dim=256", "model.n_layers=4", "model.n_heads=2", "model.n_kv_heads=1",
        "model.head_dim=64", "model.dn_num_k_heads=8", "model.dn_num_v_heads=8", "model.dn_head_k_dim=16",
        "model.dn_head_v_dim=16", "model.dn_backend=naive", "model.conv_backend=torch",
        "model.gated_norm_backend=torch", "model.attn_backend=sdpa"]


def _cfg(slow: bool):
    over = TINY + (["model.slow_heads.enabled=true"] if slow else [])
    return load_config(str(ROOT / "configs/train/baseline.yaml"), over)


def _capture(layer: GatedDeltaNet):
    seen = {}
    gdr = layer.gdr

    def rec(q, k, v, g, beta, cu):
        seen["g"], seen["beta"] = g.detach().clone(), beta.detach().clone()
        return gdr(q, k, v, g, beta, cu)
    layer.gdr = rec
    return seen


def _run_layer(cfg, x, cu):
    torch.manual_seed(0)
    m = TCELM(cfg.model, init_seed=0)
    layer = next(mod for mod in m.modules() if isinstance(mod, GatedDeltaNet))
    seen = _capture(layer)
    ids = torch.randint(0, cfg.model.vocab_size, (x,))
    out = m(ids, cu, labels=ids.clone())
    return m, layer, seen, out


def test_constants_reach_the_recurrence_and_other_heads_unchanged():
    cu = torch.tensor([0, 37, 96], dtype=torch.int32)
    _, lb, base, _ = _run_layer(_cfg(False), 96, cu)
    _, ls, slow, _ = _run_layer(_cfg(True), 96, cu)
    heads = [6, 7]
    other = [h for h in range(8) if h not in heads]
    assert torch.equal(slow["g"][:, other], base["g"][:, other])
    assert torch.equal(slow["beta"][:, other], base["beta"][:, other])
    assert torch.all(slow["g"][:, heads] == -math.log(2.0) / 256)
    assert torch.allclose(slow["beta"][:, heads], 0.1 * base["beta"][:, heads])
    assert float(slow["beta"][:, heads].max()) <= 0.1
    # half-life of the constrained heads: exactly 256 tokens
    assert abs(math.exp(float(slow["g"][0, 6])) ** 256 - 0.5) < 1e-5


def test_constrained_rows_get_no_gradient_and_parameter_count_unchanged():
    cu = torch.tensor([0, 37, 96], dtype=torch.int32)
    mb, _, _, _ = _run_layer(_cfg(False), 96, cu)
    m, layer, _, out = _run_layer(_cfg(True), 96, cu)
    assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in mb.parameters())
    out.loss.backward()
    heads, other = [6, 7], [0, 1, 2, 3, 4, 5]
    assert torch.all(layer.A_log.grad[heads] == 0) and torch.all(layer.dt_bias.grad[heads] == 0)
    assert layer.A_log.grad[other].abs().sum() > 0
    ga = layer.in_proj_a.weight.grad
    assert torch.all(ga[heads] == 0) and ga[other].abs().sum() > 0
    gb = layer.in_proj_b.weight.grad
    assert gb[heads].abs().sum() > 0      # the write strength's input projection still trains
    assert "slow_mask" not in m.state_dict()  # non-persistent: checkpoints are the baseline's layout


def test_export_marks_not_hf_complete_and_loader_reapplies(tmp_path):
    from tcelm.eval.export_hf import export_state_dict
    from tcelm.eval.run import load_model

    cfg = _cfg(True)
    m = TCELM(cfg.model, init_seed=0)
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    out = export_state_dict(cfg.model, sd, tmp_path / "exp")
    assert json.loads((out / "tcelm_export.json").read_text())["hf_complete"] is False
    save_config(cfg, str(tmp_path / "config.resolved.yaml"))
    m2, _ = load_model(out, device="cpu", config=tmp_path / "config.resolved.yaml")
    layers = [mod for mod in m2.modules() if isinstance(mod, GatedDeltaNet)]
    assert layers and all(l.slow is not None and l.slow_mask[[6, 7]].all() for l in layers)


def test_baseline_unchanged_without_slow_heads():
    cfg = _cfg(False)
    m = TCELM(cfg.model, init_seed=0)
    assert all(l.slow is None for l in m.modules() if isinstance(l, GatedDeltaNet))
    g, beta = dn_gates_f(torch.zeros(3, 8), torch.zeros(3, 8), torch.zeros(8), torch.zeros(8))
    assert g.shape == beta.shape == (3, 8)
