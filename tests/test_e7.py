"""E7 phase B tests (docs/TASK_spark_queue_E4_E7_R1.md §4.5): InfoNCE on a toy set with a known optimum; the
trajectory features use E2's projection code; the running-mean and N11 algebra; frozen layers stay frozen and the
proposal model is untouched by training a copy."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from tcelm.e7 import energy as E

ROOT = Path(__file__).resolve().parents[1]


def test_info_nce_toy_known_optimum():
    torch.manual_seed(0)
    # uniform scores: loss = log K; with a mask, log(#valid)
    assert math.isclose(float(E.info_nce(torch.zeros(4, 8))), math.log(8), rel_tol=1e-6)
    m = torch.ones(4, 8, dtype=torch.bool)
    m[:, 5:] = False
    assert math.isclose(float(E.info_nce(torch.zeros(4, 8), m)), math.log(5), rel_tol=1e-6)
    # free scores: the optimum ranks the gold first and drives the loss to 0
    s = torch.zeros(16, 8, requires_grad=True)
    opt = torch.optim.SGD([s], lr=1.0)
    losses = []
    for _ in range(300):
        opt.zero_grad()
        loss = E.info_nce(s)
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.1 and all(b < a for a, b in zip(losses, losses[1:])) and bool((s.argmax(1) == 0).all())
    # masked-out candidates get no gradient
    s2 = torch.zeros(2, 8, requires_grad=True)
    E.info_nce(s2, m[:2]).backward()
    assert float(s2.grad[:, 5:].abs().sum()) == 0.0


def test_features_use_e2_projection():
    """z = P(RMSNorm(h) - mu) through E2's own FutureStateLoss methods, with E2's screen seed and an orthonormal P."""
    import yaml

    seeds = {yaml.safe_load(p.read_text())["aux"][0]["kwargs"]["proj_seed"] for p in (ROOT / "configs/train/e2").glob("run[1-7].yaml")
             if "proj_seed" in p.read_text()}
    assert seeds == {E.PROJ_SEED}
    mu = torch.randn(1024) * 0.1
    fs = E.e2_projector(mu=mu)
    h = torch.randn(3, 20, 1024) * 50
    P = fs.proj.weight
    assert torch.allclose(P @ P.T, torch.eye(256), atol=1e-5)
    assert torch.allclose(E.project(fs, h), (F.rms_norm(h, (1024,)) - mu) @ P.T, atol=1e-4)
    from tcelm.e2.future_state import FutureStateLoss
    from types import SimpleNamespace

    ref = FutureStateLoss(SimpleNamespace(d_model=1024, n_layers=28), source_layer=24, proj_dim=256, horizons=[1],
                          predictor_width=8, source_norm=True, center=True, proj_init="orthonormal",
                          proj_seed=E.PROJ_SEED, proj_trainable=False)
    assert torch.equal(ref.proj.weight, P)


def test_running_mean_weights_and_feature_shapes():
    z = torch.randn(2, E.CTX, 8)
    m = z[:, 0].clone()
    for t in range(1, E.CTX):
        m = E.GAMMA * m + (1 - E.GAMMA) * z[:, t]
    w = E.rm_weights(E.CTX, device="cpu")
    assert torch.allclose(torch.einsum("t,btk->bk", w, z), m, atol=1e-5)
    # a synthetic prep: identity-like maps, features finite and of the declared size
    d = 1024
    fs = E.e2_projector(mu=torch.zeros(d))
    U = torch.linalg.qr(torch.randn(d, 256))[0]
    prep = {"r4_shift": torch.zeros(d), "r4_T": U, "r4_pinv": U.T, "A1": 0.9 * torch.eye(256),
            "B8": torch.eye(256), "rm_w": w}
    t = torch.arange(E.BLK, dtype=torch.float64)
    prep["rm_w_blk"] = ((1 - E.GAMMA) * E.GAMMA ** (E.BLK - 1 - t)).float()
    h = torch.randn(3, E.SEQ, d) * 10
    f = E.v2_features(h, fs, prep)
    assert f.shape == (3, E.N_FEAT) and torch.isfinite(f).all()
    # m_271 from the closed form equals continuing the recursion over the block
    zz = E.project(fs, h)
    m = zz[:, 0].clone()
    for t_ in range(1, E.SEQ):
        m = E.GAMMA * m + (1 - E.GAMMA) * zz[:, t_]
    m255 = torch.einsum("t,btk->bk", w, zz[:, :E.CTX])
    m271 = E.GAMMA ** E.BLK * m255 + torch.einsum("t,btk->bk", prep["rm_w_blk"], zz[:, E.CTX:])
    assert torch.allclose(m271, m, atol=1e-4)
    assert torch.allclose(f[:, -1], (m271 - m255).norm(dim=-1), atol=1e-4)


def test_ranking_and_two_way():
    import numpy as np

    owner = np.array([0, 0, 0, 1, 1, 1])
    kind = np.array(["gold", "t1", "t6", "gold", "t1", "t6"])
    s = np.array([2.0, 1.0, 3.0, 0.0, 1.0, -1.0])
    ids, first, rr = E.ranking(owner, kind, s, neg_kinds=("t1",))
    assert first.tolist() == [1.0, 0.0] and rr.tolist() == [1.0, 0.5]
    ids, acc = E.two_way(owner, kind, s, "t6")
    assert acc.tolist() == [0.0, 1.0]
    assert math.isclose(E.auroc(np.array([2.0, 3.0]), np.array([1.0, 0.0])), 1.0)


@pytest.mark.gpu
def test_frozen_layers_stay_frozen_and_original_untouched():
    from tcelm.config import load_config
    from tcelm.model.model import TCELM
    from tcelm.utils import model_fingerprint

    tiny = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=4", "model.n_heads=4", "model.n_kv_heads=2",
            "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
            "model.dn_head_v_dim=64"]
    cfg = load_config(str(ROOT / "configs/train/baseline.yaml"), tiny)
    original = TCELM(cfg.model, init_seed=0).cuda()
    fp_orig = model_fingerprint(original)
    model = copy.deepcopy(original)
    params = E.freeze_for_energy(model, first_trainable=2)
    assert {id(p) for p in params} == {id(p) for l in model.layers[2:] for p in l.parameters()}
    fp_frozen = E.frozen_fingerprint(model)
    head = E.EnergyHead(256, 0).cuda()
    opt = torch.optim.AdamW([{"params": params, "lr": 1e-3}, {"params": head.parameters(), "lr": 1e-3}])
    ids = torch.randint(0, 1000, (4 * 32,), device="cuda")
    cu = torch.arange(0, 4 * 32 + 1, 32, dtype=torch.int32, device="cuda")
    before = [p.detach().clone() for p in params]
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(ids, cu, max_seqlen=32).hidden.view(4, 32, -1)[:, -1]
        loss = E.info_nce(-head(h).view(2, 2))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert E.frozen_fingerprint(model) == fp_frozen
    assert any(not torch.equal(a, b) for a, b in zip(before, params))
    assert model_fingerprint(original) == fp_orig
