"""R2-A targets (P1, master plan v2): the parallel scan and the block-residual targets against naive loops."""
import torch
import torch.nn.functional as F

from tcelm.e2.residual_target import block_residual_targets, doc_running_mean, linear_scan


def naive_rm(y, cu, gamma):
    m = torch.zeros_like(y)
    starts = set(cu[:-1].tolist())
    for t in range(y.shape[0]):
        m[t] = y[t] if t in starts else gamma * m[t - 1] + (1 - gamma) * y[t]
    return m


def rand_cu(n, g):
    cuts = sorted(set(torch.randint(1, n, (12,), generator=g).tolist()))
    return torch.tensor([0] + cuts + [n], dtype=torch.int32)


def test_linear_scan_matches_loop():
    g = torch.Generator().manual_seed(0)
    for n in (5, 64, 130, 4500):
        a = torch.rand(n, generator=g) * 0.99
        a[torch.randint(0, n, (max(1, n // 50),), generator=g)] = 0.0
        u = torch.randn(n, 7, generator=g)
        ref = torch.zeros(n, 7)
        prev = torch.zeros(7)
        for t in range(n):
            prev = a[t] * prev + u[t]
            ref[t] = prev
        assert torch.allclose(linear_scan(a, u), ref, atol=1e-4, rtol=1e-4), n


def test_doc_running_mean_matches_loop():
    g = torch.Generator().manual_seed(1)
    for n in (100, 4096 + 37):
        y, cu = torch.randn(n, 16, generator=g), rand_cu(n, g)
        assert torch.allclose(doc_running_mean(y, cu, 0.95), naive_rm(y, cu, 0.95), atol=1e-4, rtol=1e-4)


def test_block_targets_and_masks():
    g = torch.Generator().manual_seed(2)
    n, B = 700, 16
    y, cu = torch.randn(n, 8, generator=g), rand_cu(n, g)
    idx, tgt, m = block_residual_targets(y, cu, B, 0.95)
    rm = naive_rm(y, cu, 0.95)
    doc = torch.zeros(n, dtype=torch.long)
    for i in range(len(cu) - 1):
        doc[cu[i]:cu[i + 1]] = i
    want = [t for t in range(n - B) if doc[t] == doc[t + B]]
    assert idx.tolist() == want  # the whole block t+1..t+16 lies in t's document
    ref = torch.stack([F.normalize(y[t + 1:t + B + 1].mean(0) - rm[t], dim=0) for t in want])
    assert torch.allclose(tgt, ref, atol=1e-4)


def test_controller_state_in_module_and_checkpoint():
    from types import SimpleNamespace

    from tcelm.e2.residual_target import ResidualBlockLoss

    kw = dict(source_layer=2, proj_dim=16, predictor_width=32, source_norm=True, center=True, proj_init="orthonormal",
              proj_trainable=False, controller={"lambda_ref": 0.0952, "target": 0.110})
    cfg = SimpleNamespace(d_model=64, n_layers=4)
    m = ResidualBlockLoss(cfg, **kw)
    assert abs(float(m.ctrl_lam) - 0.0952 / 4) < 1e-12
    r = 1.6  # dose per unit lambda (run 3's global backbone ratio at step 1,907)
    for _ in range(15):
        rec = m.dose_update(float(m.ctrl_lam) * r)
    assert abs(float(m.ctrl_lam) * r / 0.110 - 1) < 0.1 and rec["ctrl/outside_band"] == 0.0
    m2 = ResidualBlockLoss(cfg, **kw)
    m2.load_state_dict(m.state_dict())  # checkpoint round trip
    assert float(m2.ctrl_lam) == float(m.ctrl_lam) and float(m2.ctrl_rbar) == float(m.ctrl_rbar)
