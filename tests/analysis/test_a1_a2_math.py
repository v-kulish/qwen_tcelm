"""E1 analysis tests A1 (effective rank / participation ratio) and A2 (Procrustes / CKA), TASK_P6_E1 §8.3, plus
the streaming moments, eta^2 and representation transforms they rely on. CPU, FP64."""
import math

import torch

from tcelm.analysis.representations import affine, cov_in, fit_layer
from tcelm.analysis.stability import knn_overlap, linear_cka, procrustes, random_rotation, ridge_r2
from tcelm.analysis.stats import Moments, eigh_desc, erank_from_eigs, eta_squared, participation_ratio

torch.manual_seed(0)


def _moments(x, bs=4096):
    m = Moments(x.shape[1], device="cpu")
    for i in range(0, len(x), bs):
        m.add(x[i:i + bs])
    return m


def test_a1_isotropic_rank_r():
    n, d, r = 50_000, 256, 32
    q, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    x = torch.randn(n, r, dtype=torch.float64) @ q[:, :r].T * 3.0 + 5.0  # isotropic in an r-dim subspace, offset
    lam, _ = eigh_desc(_moments(x.float()).cov())
    assert abs(erank_from_eigs(lam) - r) / r < 0.05, erank_from_eigs(lam)
    assert abs(participation_ratio(lam) - r) / r < 0.05, participation_ratio(lam)


def test_a1_known_spectrum():
    lam = torch.tensor([4.0, 1, 1, 1, 1], dtype=torch.float64)
    s = torch.tensor([2.0, 1, 1, 1, 1], dtype=torch.float64) / 6
    assert abs(erank_from_eigs(lam) - math.exp(-(s * s.log()).sum().item())) < 1e-12
    assert abs(participation_ratio(lam) - 64 / 20) < 1e-12
    # from data with that spectrum (n large): within 2%
    x = torch.randn(200_000, 5, dtype=torch.float64) * lam.sqrt()
    lam_hat, _ = eigh_desc(_moments(x).cov())
    assert abs(erank_from_eigs(lam_hat) / erank_from_eigs(lam) - 1) < 0.02
    assert abs(participation_ratio(lam_hat) / participation_ratio(lam) - 1) < 0.02


def test_moments_match_direct():
    x = torch.randn(20_000, 64, dtype=torch.float64) * torch.linspace(0.1, 10, 64) + 1000.0
    m = _moments(x.float())
    xd = x.float().double()
    assert torch.allclose(m.mean(), xd.mean(0), rtol=0, atol=1e-6)
    assert torch.allclose(m.cov(), torch.cov(xd.T, correction=0), rtol=1e-5, atol=1e-5)


def test_a2_procrustes_recovers_rotation():
    x = torch.randn(50_000, 256, dtype=torch.float64)
    r0 = random_rotation(256, seed=1)
    p = procrustes(x, x @ r0, 25_000)
    assert p["residual_heldout"] < 1e-6, p


def test_a2_cka_invariances_and_independence():
    x = torch.randn(50_000, 1024, dtype=torch.float64)
    r0 = random_rotation(1024, seed=2)
    assert abs(linear_cka(x, x @ r0) - 1) < 1e-9
    assert abs(linear_cka(x, 3.7 * x) - 1) < 1e-9
    y = torch.randn(50_000, 1024, dtype=torch.float64)
    assert linear_cka(x, y) < 0.05
    assert procrustes(x, y, 25_000)["residual_heldout"] > 1.5
    assert ridge_r2(x, x @ r0, 25_000) > 0.999
    assert knn_overlap(x[:5000], (x @ r0)[:5000], n_query=200) == 1.0


def test_eta_squared_groups():
    g = torch.randint(0, 50, (100_000,))
    centers = torch.randn(50, 32, dtype=torch.float64) * 2.0
    x = centers[g] + torch.randn(100_000, 32, dtype=torch.float64)  # between var 4, within var 1 per dim
    sums = torch.zeros(50, 32, dtype=torch.float64).index_add_(0, g, x)
    cnt = torch.bincount(g, minlength=50)
    m = _moments(x)
    expect = 1 - 1 / (1 + float(centers.var(0, unbiased=False).mean()))
    assert abs(eta_squared(sums, cnt, m) - expect) < 0.02
    t = random_rotation(32, seed=3)[:, :8]  # projections keep eta^2 for isotropic within-noise (approximately)
    assert 0 < eta_squared(sums, cnt, m, t) < 1


def test_representation_transforms():
    x = (torch.randn(40_000, 64, dtype=torch.float64) * torch.linspace(0.5, 20, 64)) @ random_rotation(64, 4) + 3.0
    m = _moments(x)
    tf = fit_layer(m, rand_seed=0, r5_dim=16)
    c = m.cov()
    lam = tf["eigvals"]
    w_eig, _ = eigh_desc(cov_in(tf, "R3", c))  # ZCA: eigenvalues lambda / (lambda + eps)
    assert torch.allclose(w_eig, (lam / (lam + tf["eps"])).sort(descending=True).values, atol=1e-9)
    assert torch.allclose(torch.diagonal(cov_in(tf, "R4", c)), torch.ones(64, dtype=torch.float64), atol=1e-9)
    p = cov_in(tf, "R2-128", c)  # PCA keeps the top eigenvalues (all 64 here)
    assert torch.allclose(torch.diagonal(p), lam[:p.shape[0]], atol=1e-8)
    shift1, t1 = affine(tf, "R1")
    assert torch.allclose(((x - shift1) @ t1).mean(0), torch.zeros(64, dtype=torch.float64), atol=1e-6)
    assert affine(tf, "R5")[1].shape == (64, 16)
