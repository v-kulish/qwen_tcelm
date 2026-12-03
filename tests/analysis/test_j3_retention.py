"""Add-on test J3 (docs/TASK_E1_addons_E2_prep.md §3.6): the gates captured from the layer drive the naive recurrence
to the layer's fla kernel output within T1's BF16 tolerance; the retention recurrence equals explicit M_t products."""
from pathlib import Path

import pytest
import torch

from tcelm.analysis import retention as R

ROOT = Path(__file__).resolve().parents[2]
TINY = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=4", "model.n_heads=4", "model.n_kv_heads=2",
        "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
        "model.dn_head_v_dim=64"]


@pytest.mark.gpu
def test_j3_captured_gates_reproduce_kernel():
    from tcelm.config import load_config
    from tcelm.model import kernels as K
    from tcelm.model.model import TCELM, set_compile

    set_compile(False)
    cfg = load_config(str(ROOT / "configs/train/baseline.yaml"), TINY)
    model = TCELM(cfg.model, init_seed=0).cuda().eval()
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, 49152, (2 * 128,), generator=g).cuda()
    cu = torch.tensor([0, 128, 256], dtype=torch.int32, device="cuda")
    with torch.no_grad(), R.capture_gates(model) as store, torch.autocast("cuda", dtype=torch.bfloat16):
        model(ids, cu, max_seqlen=128)
    assert len(store) == 3  # layers 1-3 are DeltaNet, layer 4 attention
    for li, q, k, v, gg, beta, cuu in store:
        o_fla = K.gdr_fla(q, k, v, gg, beta, cuu).float()
        o_naive = K.gdr_naive(q, k, v, gg, beta, cuu).float()
        rel = (o_fla - o_naive).norm() / o_naive.norm()
        assert rel < 1e-2, (li, float(rel))  # T1 BF16 tolerance


def test_retention_recurrence_matches_explicit_products():
    g = torch.Generator().manual_seed(1)
    B, L, H, D = 2, 30, 3, 16
    k = R.normalize_keys(torch.randn(B, L, H, D, generator=g))
    alpha = torch.rand(B, L, H, generator=g) * 0.2 + 0.8
    beta = torch.rand(B, L, H, generator=g)
    curves = R.retention_curves(k, alpha, beta, [5], L)
    r, dec = curves[5]
    for b in range(B):
        for h in range(H):
            u = k[b, 5, h].double()
            pa = 1.0
            for i, t in enumerate(range(6, L)):
                kt = k[b, t, h].double()
                M = alpha[b, t, h].double() * (torch.eye(D, dtype=torch.float64) - beta[b, t, h].double() * torch.outer(kt, kt))
                u = M @ u
                pa *= float(alpha[b, t, h])
                assert abs(float(u.norm()) - float(r[b, h, i])) < 1e-5
                assert abs(pa - float(dec[b, h, i])) < 1e-5
    nh, cen, n = R.half_life(torch.tensor([[0.9, 0.7, 0.45, 0.3], [0.9, 0.8, 0.7, 0.6]]))
    assert nh.tolist() == [3, 5] and cen.tolist() == [False, True] and n == 4
