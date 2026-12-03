"""Add-on tests J4-J6 (docs/TASK_E1_addons_E2_prep.md §3.6) and recovery of a known linear dynamics by X3."""
import json

import numpy as np
import pytest
import torch

from tcelm.analysis import dynamics as D


def test_j4_rotational_share():
    g = torch.Generator().manual_seed(0)
    M = torch.randn(256, 256, generator=g, dtype=torch.float64)
    S, A = (M + M.T) / 2, (M - M.T) / 2
    assert D.rotational_share(S) < 1e-12 and abs(D.rotational_share(A) - 1) < 1e-12
    rs = [D.rotational_share(torch.randn(256, 256, generator=g, dtype=torch.float64)) for _ in range(20)]
    assert abs(np.mean(rs) - 0.7071) < 0.02
    q, _ = torch.linalg.qr(torch.randn(256, 256, generator=g, dtype=torch.float64))
    assert abs(D.rotational_share(q @ M @ q.T) - D.rotational_share(M)) < 1e-12  # orthogonal change of coordinates
    T = torch.eye(256, dtype=torch.float64) + 0.5 * torch.randn(256, 256, generator=g, dtype=torch.float64) / 16
    changed = abs(D.rotational_share(T @ S @ torch.linalg.inv(T)) - D.rotational_share(S))
    assert changed > 1e-3  # documented: a non-orthogonal coordinate change does not preserve symmetry


def test_j5_running_mean_causal():
    g = torch.Generator().manual_seed(1)
    z = torch.randn(2, 40, 8, generator=g)
    m = D.running_mean(z, [0.5, 0.9])
    z2 = z.clone()
    z2[:, 25:] += 10.0  # perturb later tokens
    m2 = D.running_mean(z2, [0.5, 0.9])
    assert torch.equal(m[:, :25], m2[:, :25]) and not torch.equal(m[:, 25:], m2[:, 25:])
    ref = z[:, 0]  # explicit recurrence check, gamma = 0.9
    for t in range(1, 40):
        ref = 0.9 * ref + 0.1 * z[:, t]
    assert torch.allclose(m[:, -1, 1], ref, atol=1e-5)


def _synthetic_cache(tmp_path, A_true, n_docs=400, L=64):
    """A fake dyn cache with z_{t+1} = A z_t + noise in R4 coordinates, one layer (TL = [4])."""
    g = torch.Generator().manual_seed(2)
    d = A_true.shape[0]
    z = torch.zeros(n_docs, L, d, dtype=torch.float64)
    z[:, 0] = torch.randn(n_docs, d, generator=g, dtype=torch.float64)
    for t in range(1, L):
        z[:, t] = z[:, t - 1] @ A_true.T + 0.3 * torch.randn(n_docs, d, generator=g, dtype=torch.float64)
    out = tmp_path / "cache" / "toy" / "dyn"
    out.mkdir(parents=True)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n_docs)
    splits = {"train": perm[:240], "val": perm[240:300], "test": perm[300:]}
    for s, docs in splits.items():
        ts = np.tile(np.arange(1, L - 17), len(docs))
        dd = np.repeat(docs, L - 18)
        Z = np.stack([z[dd, ts + k].numpy() for k in D.OFFSETS], 1)[:, None]  # [n, 1, 6, d]
        zz = np.zeros((len(dd), 1, 6, 256), np.float16)
        zz[..., :d] = Z
        np.save(out / f"z_{s}.npy", zz)
        np.save(out / f"doc_{s}.npy", dd)
    cfg = {"cache_dir": str(tmp_path / "cache"), "probes": {"f3_target_layers": [4], "l2": [1e-4, 1e-3]},
           "samples": {"bootstrap": 50}, "e1_seed": 7}
    tfs = {4: {"eigvals": torch.ones(256, dtype=torch.float64)}}
    return cfg, tfs


@pytest.mark.gpu
def test_x3_recovers_known_dynamics_and_j6_determinism(tmp_path):
    g = torch.Generator().manual_seed(3)
    d = 256
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    # a stable linear field with a known mix of symmetric and rotational parts
    S = q @ torch.diag(torch.linspace(0.3, 0.95, d, dtype=torch.float64)) @ q.T
    R = torch.randn(d, d, generator=g, dtype=torch.float64)
    R = 0.15 * (R - R.T) / d ** 0.5
    A_true = S + R
    cfg, tfs = _synthetic_cache(tmp_path, A_true)
    r1 = D.fit_x3(cfg, "toy", tfs, n_boot=20)
    r2 = D.fit_x3(cfg, "toy", tfs, n_boot=20)
    rho_true = D.rotational_share(A_true - torch.eye(d, dtype=torch.float64))
    est = r1["layers"][4]["whitened"]["rho"]
    assert abs(est - rho_true) < 0.02, (est, rho_true)  # also the E2 monitor test (TASK §4.3)
    assert r1["layers"][4]["whitened"]["control_shuffled"]["rho"] != est
    assert abs(r1["layers"][4]["whitened"]["rho"] - r2["layers"][4]["whitened"]["rho"]) < 1e-6  # J6
    assert json.dumps(r1["layers"][4]["whitened"]["eig_A1"]) == json.dumps(r2["layers"][4]["whitened"]["eig_A1"])
