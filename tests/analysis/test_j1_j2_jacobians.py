"""Add-on tests J1 (Hutchinson Frobenius estimator vs the exact Jacobian norm) and J2 (influence pipeline on a toy
linear recurrence with known decay), docs/TASK_E1_addons_E2_prep.md §3.6."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tcelm.analysis import jacobians as JC

ROOT = Path(__file__).resolve().parents[2]
TINY = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=4", "model.n_heads=4", "model.n_kv_heads=2",
        "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
        "model.dn_head_v_dim=64"]


@pytest.mark.gpu
def test_j2_influence_pipeline_toy_recurrence():
    a, L, d = 0.9, 300, 32
    W = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(0)))[0].cuda()  # orthogonal mixing

    def fn(e):  # h_t = a h_{t-1} + W e_t  ->  dh_t/de_{t-k} = a^k W, |.|_F^2 = a^{2k} d
        hs, h = [], torch.zeros(e.shape[0], d, device=e.device)
        for t in range(e.shape[1]):
            h = a * h + e[:, t] @ W.T
            hs.append(h)
        return {1: torch.stack(hs, 1)}

    e0 = torch.randn(L, d, device="cuda")
    dist = [0, 1, 2, 4, 8, 16, 32, 64]
    out = JC.influence_from_fn(fn, e0, [256, 299], dist, R=8, layers=[1])[1]
    norm = out / out[:, :1]
    expect = np.array([a ** (2 * k) for k in dist])
    assert np.allclose(norm, expect[None], rtol=0.05), (norm, expect)
    summ = JC.summarize_curves(out, dist)
    assert summ["half_influence_distance"] is not None and 2 < summ["half_influence_distance"] < 8  # 0.81^k = 0.5 near k = 3.3


@pytest.mark.gpu
@pytest.mark.slow
def test_j1_hutchinson_matches_exact_norm():
    os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
    from tcelm.config import load_config
    from tcelm.model.model import TCELM, set_compile

    set_compile(False)
    cfg = load_config(str(ROOT / "configs/train/baseline.yaml"), TINY + ["model.attn_backend=sdpa_math"])
    model = TCELM(cfg.model, init_seed=0).cuda().float().eval()
    L, t = 48, 40
    tok = torch.randint(1, 49152, (L,), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        e0 = model.embed_tokens(tok.cuda()).float()
    fn = JC.model_fn(model, tok, [4], autocast=False)
    dist = [0, 1, 4, 16]
    est = JC.influence_from_fn(fn, e0, [t], dist, R=64, seed=3, layers=[4])[4][0]
    # exact: rows of d h_t / d e via one backward pass per output dimension
    e = e0[None].clone().requires_grad_(True)
    h = fn(e)[4][0, t]
    exact = np.zeros(len(dist))
    for i in range(h.shape[0]):
        (g,) = torch.autograd.grad(h[i], e, retain_graph=True)
        for j, k in enumerate(dist):
            exact[j] += float(g[0, t - k].pow(2).sum())
    rel = np.abs(est - exact) / exact
    assert (rel < 0.05).all(), (est, exact, rel)
