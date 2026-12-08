"""CPU tests for tcelm.analysis.kernel (docs/prereg/kernel_checks.md, "Tests")."""
import math

import numpy as np
import pytest
import torch

from tcelm.analysis import kernel as K


def _moments(X, Y, splits, dtype=torch.float64):
    sx, sy = X[splits["train"]][:50].mean(0), Y[splits["train"]][:50].mean(0)
    out = {}
    for s, ix in splits.items():
        m = K.SplitMoments(X.shape[1], Y.shape[1], sx, sy, device="cpu", dtype=dtype)
        for c in range(0, len(ix), 333):  # several chunks
            m.add(X[ix[c:c + 333]], Y[ix[c:c + 333]])
        out[s] = m
    return out


def _splits(n_tr, n_va, n_te):
    a = np.arange(n_tr + n_va + n_te)
    return {"train": a[:n_tr], "val": a[n_tr:n_tr + n_va], "test": a[n_tr + n_va:]}


def test_moment_ridge_matches_direct():
    g = torch.Generator().manual_seed(0)
    n, p, q = 1500, 12, 6
    X = torch.randn(n, p, generator=g, dtype=torch.float64) * torch.linspace(0.1, 5, p, dtype=torch.float64) + 3.0
    Y = X[:, :4] @ torch.randn(4, q, generator=g, dtype=torch.float64) + torch.randn(n, q, generator=g,
                                                                                     dtype=torch.float64) + 7.0
    sp = _splits(900, 300, 300)
    m = _moments(X, Y, sp)
    cols = torch.tensor([0, 2, 3, 5, 7, 9, 11])
    groups = {"a": torch.arange(0, 3), "b": torch.arange(3, 6)}
    res = K.ridge_path(m["train"], m["val"], m["test"], cols, groups)
    xtr, ytr = X[sp["train"]][:, cols], Y[sp["train"]]
    mu, sd, ym = xtr.mean(0), xtr.std(0, unbiased=False), ytr.mean(0)
    Z = (xtr - mu) / sd
    for j, lam in enumerate(K.LAM_REL):
        B = torch.linalg.solve(Z.T @ Z + lam * len(xtr) * torch.eye(len(cols), dtype=torch.float64), Z.T @ (ytr - ym))
        for s in ("val", "test"):
            xs, ys = X[sp[s]][:, cols], Y[sp[s]]
            pred = ym + ((xs - mu) / sd) @ B
            for gname, ix in groups.items():
                sse = ((ys[:, ix] - pred[:, ix]) ** 2).sum()
                sst = ((ys[:, ix] - ys[:, ix].mean(0)) ** 2).sum()
                assert res[gname][f"{s}_path"][j] == pytest.approx(float(1 - sse / sst), abs=1e-9)


def _krr_path(Ktr, Kva, Kte, ytr, yva, yte, lams, scale):
    """Centered kernel ridge (= ridge with an intercept on centered features) from kernel blocks; lambda = lam * scale.
    Returns [(val R^2, test R^2)] per lambda."""
    n = len(Ktr)
    col = Ktr.mean(0)
    Kc = Ktr - col[None, :] - col[:, None] + col.mean()
    ym = ytr.mean(0)

    def cen(Ks):
        return Ks - Ks.mean(1, keepdim=True) - col[None, :] + col.mean()

    def r2(y, p):
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
    out = []
    for lam in lams:
        alpha = torch.linalg.solve(Kc + lam * scale(Kc) * torch.eye(n, dtype=Kc.dtype), ytr - ym)
        out.append((r2(yva, ym + cen(Kva) @ alpha), r2(yte, ym + cen(Kte) @ alpha)))
    return out


def _toy(d, noise, seed, n=3500):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=torch.float64)
    U = X @ (torch.randn(d, 3, generator=g, dtype=torch.float64) / d ** 0.5)
    Y = torch.stack([torch.sin(2 * U[:, 0]) + U[:, 1] * U[:, 2], torch.tanh(2 * U[:, 1]), U[:, 2] ** 2], 1)
    return X, Y + noise * torch.randn(n, 3, generator=g, dtype=torch.float64)


def test_ridge_path_on_rff_equals_dual_form():
    """ridge_path (moments, primal, one scale for the RFF block) = centered kernel ridge with K = Phi Phi^T, for every
    lambda: lambda_rel * n on the scaled features is lambda_rel * tr(Kc) / D on the raw features."""
    X, Y = _toy(16, 0.5, 0)
    sp = _splits(2000, 500, 1000)
    D = 1024
    W, b = K.rff_params(16, D)
    F = K.rff(X.float(), W, b, K.median_pairwise_distance(X[sp["train"]].float())).double()
    m = _moments(F, Y, sp)
    res = K.ridge_path(m["train"], m["val"], m["test"], torch.arange(D), {"y": torch.arange(3)},
                       blocks=[torch.arange(D)])
    Ft = {s: F[ix] for s, ix in sp.items()}
    dual = _krr_path(Ft["train"] @ Ft["train"].T, Ft["val"] @ Ft["train"].T, Ft["test"] @ Ft["train"].T,
                     Y[sp["train"]], Y[sp["val"]], Y[sp["test"]], K.LAM_REL,
                     lambda Kc: float(torch.trace(Kc)) / (D * len(Kc)) * len(Kc))
    for j in range(len(K.LAM_REL)):
        assert res["y"]["val_path"][j] == pytest.approx(dual[j][0], abs=1e-6)
        assert res["y"]["test_path"][j] == pytest.approx(dual[j][1], abs=1e-6)


def test_rff_ridge_converges_to_exact_kernel_ridge():
    """RFF kernel ridge with D = 65,536 reproduces the exact RBF kernel ridge on a 2,000-point sample within 0.01 test
    R^2 (lambda chosen by validation on the same grid in both). Toy convergence for the record (prereg amendment 1):
    at D = 4,096 the gap is 0.002-0.04 for d <= 32 and 0.23 at d = 64 (n = 2,000 < D, where kernel noise matters)."""
    X, Y = _toy(32, 0.5, 0)
    tr, va, te = slice(0, 2000), slice(2000, 2500), slice(2500, 3500)
    sigma = K.median_pairwise_distance(X[tr].float())

    def k(a, b):
        return torch.exp(-torch.cdist(a, b) ** 2 / (2 * sigma ** 2))
    lams = list(np.logspace(-6, 1, 22))
    scale = lambda Kc: float(torch.trace(Kc)) / len(Kc)
    pick = lambda path: max(path, key=lambda e: e[0])[1]
    exact = pick(_krr_path(k(X[tr], X[tr]), k(X[va], X[tr]), k(X[te], X[tr]), Y[tr], Y[va], Y[te], lams, scale))
    D, step = 65536, 8192
    W, b = K.rff_params(32, D)
    Ks = [torch.zeros(2000, 2000, dtype=torch.float64), torch.zeros(500, 2000, dtype=torch.float64),
          torch.zeros(1000, 2000, dtype=torch.float64)]
    for c in range(0, D, step):
        F = K.rff(X.float(), W[:, c:c + step], b[c:c + step], sigma).double() * (step / D) ** 0.5
        for Kb, s in zip(Ks, (tr, va, te)):
            Kb += F[s] @ F[tr].T
    rff_r2 = pick(_krr_path(*Ks, Y[tr], Y[va], Y[te], lams, scale))
    assert exact > 0.5
    assert abs(rff_r2 - exact) < 0.01


def test_rff_kernel_approximation():
    W, b = K.rff_params(4, 8192)
    z = torch.randn(50, 4)
    f = K.rff(z, W, b, 1.5)
    exact = torch.exp(-torch.cdist(z, z) ** 2 / (2 * 1.5 ** 2))
    assert (f @ f.T - exact).abs().max() < 0.06


def test_ema_matches_naive_loop():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(3, 40, 7, generator=g, dtype=torch.float64)
    for gamma in (0.5, 0.95):
        assert torch.allclose(K.ema(x, gamma), K.ema_naive(x, gamma), atol=1e-12)
    W, b = K.rff_params(7, 64)
    phi = K.rff(x.float(), W, b, 2.0).double()
    assert torch.allclose(K.ema(phi, 0.95), K.ema_naive(phi, 0.95), atol=1e-12)


def test_derangement():
    for n in (2, 3, 300, 1200):
        pi = K.derangement(n)
        assert sorted(pi.tolist()) == list(range(n))
        assert (pi != np.arange(n)).all()


def test_median_pairwise_distance():
    z = torch.randn(301, 5)
    d = torch.cdist(z.double(), z.double())
    iu = torch.triu_indices(301, 301, 1)
    v = np.sort(d[iu[0], iu[1]].numpy())
    assert K.median_pairwise_distance(z) == pytest.approx(float(v[(len(v) + 1) // 2 - 1]), rel=1e-5)


def test_bures_identical_and_closed_forms():
    g = torch.Generator().manual_seed(3)
    A = torch.randn(5, 5, generator=g, dtype=torch.float64)
    S = A @ A.T + 0.1 * torch.eye(5, dtype=torch.float64)
    assert abs(K.bures2(S, S)) < 1e-9
    mu = torch.randn(5, generator=g, dtype=torch.float64)
    r = K.bw2(mu, S, mu, S)
    assert abs(r["bw2"]) < 1e-9 and r["mean"] == 0
    # commuting (diagonal) 2-D: sum (sqrt a - sqrt b)^2
    S1, S2 = torch.diag(torch.tensor([2.0, 0.5], dtype=torch.float64)), torch.diag(torch.tensor([1.0, 3.0],
                                                                                                dtype=torch.float64))
    expect = (math.sqrt(2) - 1) ** 2 + (math.sqrt(0.5) - math.sqrt(3)) ** 2
    assert K.bures2(S1, S2) == pytest.approx(expect, abs=1e-12)
    # non-commuting 2-D: tr sqrt(M) = sqrt(tr M + 2 sqrt(det M)) for 2x2 PSD M, with M ~ S1 S2 (same spectrum)
    S1 = torch.tensor([[2.0, 0.7], [0.7, 1.0]], dtype=torch.float64)
    S2 = torch.tensor([[1.0, -0.4], [-0.4, 0.8]], dtype=torch.float64)
    trs = math.sqrt(float(torch.trace(S1 @ S2)) + 2 * math.sqrt(float(torch.det(S1) * torch.det(S2))))
    expect = float(torch.trace(S1) + torch.trace(S2)) - 2 * trs
    assert K.bures2(S1, S2) == pytest.approx(expect, abs=1e-12)
    # symmetric
    assert K.bures2(S2, S1) == pytest.approx(K.bures2(S1, S2), abs=1e-12)
    # mean term and share
    r = K.bw2(torch.zeros(2), S1, torch.tensor([1.0, 2.0]), S2)
    assert r["mean"] == pytest.approx(5.0) and r["bw2"] == pytest.approx(5.0 + expect)
    assert r["mean_share"] == pytest.approx(5.0 / (5.0 + expect))


def test_gaussian_fit():
    x = torch.randn(1000, 3, dtype=torch.float64)
    mu, S = K.gaussian_fit(x)
    assert torch.allclose(mu, x.mean(0)) and torch.allclose(S, torch.cov(x.T))


def test_k1_targets():
    from tcelm.analysis import kernel_checks as KC

    g = torch.Generator().manual_seed(4)
    z = torch.randn(3, 512, KC.DZ, generator=g, dtype=torch.float64)
    zs = torch.randn(3, 512, KC.DZ, generator=g, dtype=torch.float64)
    m, ms = K.ema(z, KC.GAMMA), K.ema(zs, KC.GAMMA)
    mu = z.mean(1)
    Y = KC.build_targets(z, m, mu, zs, ms).reshape(3, KC.T1 - KC.T0, len(KC.GROUPS), KC.DZ)
    gi = {g_: i for i, g_ in enumerate(KC.GROUPS)}
    for d in (0, 2):
        for j, t in ((0, KC.T0), (100, KC.T0 + 100), (KC.T1 - KC.T0 - 1, KC.T1 - 1)):
            for k in KC.HZ:
                assert torch.allclose(Y[d, j, gi[f"raw{k}"]], z[d, t + k])
                assert torch.allclose(Y[d, j, gi[f"shuf_raw{k}"]], zs[d, t + k])
            for k in KC.RES_K:
                assert torch.allclose(Y[d, j, gi[f"res{k}"]], z[d, t + k] - mu[d])
            assert torch.allclose(Y[d, j, gi["block"]], z[d, t + 1:t + 17].mean(0) - m[d, t], atol=1e-10)
            assert torch.allclose(Y[d, j, gi["shuf_block"]], zs[d, t + 1:t + 17].mean(0) - ms[d, t], atol=1e-10)
    assert KC.T1 - 1 + 16 == 511


def test_k2_parts_and_samples():
    from tcelm.analysis import kernel_checks as KC

    g = torch.Generator().manual_seed(5)
    blk = torch.randn(4, 16, KC.DZ, generator=g)
    ctx = torch.randn(4, KC.DZ, generator=g)
    p = KC._parts(blk, ctx)
    assert p["full"].shape == (64, KC.DZ) and p["slow"].shape == (4, KC.DZ) and p["fast"].shape == (64, KC.DZ)
    assert torch.allclose(p["slow"][1], blk[1].mean(0) - ctx[1])
    assert torch.allclose(p["fast"][16:32] + blk[1].mean(0), blk[1], atol=1e-6)
    # samples: first T4 / held-out row per context; contexts without either are dropped
    owner = torch.tensor([7, 7, 7, 3, 3, 3, 3, 9, 9])
    kind = ["gold", "t4", "t4", "gold", "heldout", "t4", "heldout", "gold", "t4"]
    st = {"test": {"owner": owner, "kind": kind, "block": torch.arange(9.0)[:, None, None].expand(9, 16, KC.DZ),
                   "ctx": torch.arange(9.0)[:, None].expand(9, KC.DZ)},
          "ood": {"block": torch.zeros(2, 16, KC.DZ), "ctx": torch.zeros(2, KC.DZ)}}
    S = KC._k2_samples(st)
    assert S["n_contexts"] == 1  # only context 3 has gold, T4 and held-out
    assert float(S["gold"][0, 0, 0]) == 3 and float(S["t4"][0, 0, 0]) == 5 and float(S["heldout"][0, 0, 0]) == 4
    assert float(S["ctx"][0, 0]) == 3 and S["all_t4"].shape[0] == 4


def test_k2_excess():
    from tcelm.analysis import kernel_checks as KC

    rng = np.random.default_rng(0)
    boots = []
    for _ in range(400):
        fl = 4.0 + rng.normal(0, 0.1)  # shared upward bias in every replicate
        row = {}
        for part in KC.K2_PARTS:
            row[part] = {"floor": {"bw2": fl}, "t4": {"bw2": fl + 0.2 + rng.normal(0, 0.01)},
                         "heldout": {"bw2": fl + rng.normal(0, 0.01)}, "ood": {"bw2": 3 * fl}}
        boots.append(row)
    e = KC.k2_excess(boots)["full"]
    assert abs(e["t4"]["excess_mean"] - 0.2) < 0.005 and e["t4"]["excess_ci"][0] > 0.15
    assert e["heldout"]["excess_ci"][0] < 0 < e["heldout"]["excess_ci"][1]
    assert abs(e["ood"]["ratio_ci"][0] - 3) < 1e-9 and abs(e["ood"]["ratio_ci"][1] - 3) < 1e-9
    assert e["t4"]["share_excess_le0"] == 0.0 and e["t4"]["bw2_ci"][0] > 3.9


def test_k1p_targets_and_gamma():
    from tcelm.analysis import kernel as K
    from tcelm.analysis import kernel_checks as KC

    g = torch.Generator().manual_seed(11)
    z_all = torch.randn(5, 512, KC.DZ, generator=g)
    m95 = K.ema(z_all, KC.GAMMA)
    mu = z_all.mean(1)
    docs, partners = np.array([0, 2, 3]), np.array([2, 3, 0])
    Y = KC._k1p_targets(z_all, m95, mu, docs, partners)
    assert Y.shape == (3 * (KC.T1 - KC.T0), len(KC.K1P_GROUPS) * KC.DZ)
    for j, grp in enumerate(KC.K1P_GROUPS):
        rows = KC.target_rows(z_all, m95, mu, docs, partners, grp)
        assert torch.allclose(rows, Y[:, j * KC.DZ:(j + 1) * KC.DZ], atol=1e-5), grp
    # residual e_{t+4} of document 2 at t = T0; block target equals K-1's
    r4 = KC.K1P_GROUPS.index("res4")
    n = KC.T1 - KC.T0
    assert torch.allclose(Y[n, r4 * KC.DZ:(r4 + 1) * KC.DZ], z_all[2, KC.T0 + 4] - mu[2], atol=1e-5)
    y1 = KC.build_targets(z_all[docs], m95[docs], mu[docs], z_all[partners], m95[partners])
    bj, bk = KC.GROUPS.index("block"), KC.K1P_GROUPS.index("block")
    assert torch.allclose(y1[:, bj * KC.DZ:(bj + 1) * KC.DZ], Y[:, bk * KC.DZ:(bk + 1) * KC.DZ], atol=1e-5)
    # shuffled residual comes from the partner document
    s4 = KC.K1P_GROUPS.index("shuf_res4")
    assert torch.allclose(Y[0, s4 * KC.DZ:(s4 + 1) * KC.DZ], z_all[2, KC.T0 + 4] - mu[2], atol=1e-5)
    # gamma choice: best validation value, ties to N7's order, shuffled targets inherit
    val = {gm: {t: 0.1 for t in KC.K1P_REAL} for gm in KC.N7_GAMMAS}
    val[0.8]["res4"] = 0.3
    ch = KC.choose_gamma(val)
    assert ch["res4"] == 0.8 and ch["shuf_res4"] == 0.8 and ch["res1"] == KC.N7_GAMMAS[0]


def test_mlp_fit_readout():
    from tcelm.analysis import kernel_checks as KC

    g = torch.Generator().manual_seed(3)
    n = 3000
    x = torch.randn(n, 6, generator=g)
    y = torch.stack([torch.sin(2 * x[:, 0]), x[:, 1] * x[:, 2], x[:, 3] ** 2 - 1], 1)
    y = y + 0.1 * torch.randn(n, 3, generator=g)
    y = (y - y[:2000].mean(0)) / y[:2000].std()
    sp = [slice(0, 2000), slice(2000, 2500), slice(2500, 3000)]
    kw = dict(width=64, lr=3e-3, bs=256, max_epochs=40, patience=5)
    r = KC.mlp_fit(x[sp[0]], y[sp[0]], x[sp[1]], y[sp[1]], x[sp[2]], y[sp[2]], **kw)
    # linear least squares on the same split, for reference
    A = torch.cat([x[sp[0]], torch.ones(2000, 1)], 1)
    B = torch.linalg.lstsq(A, y[sp[0]]).solution
    lin = KC._r2(lambda u: torch.cat([u, torch.ones(u.shape[0], 1)], 1) @ B, x[sp[2]], y[sp[2]])
    assert lin < 0.1 and r["test_r2"] > lin + 0.4
    assert len(r["restarts"]) == 3 and r["val_r2"] == max(q["val_r2"] for q in r["restarts"])
    assert all(q["best_epoch"] < q["epochs_run"] for q in r["restarts"])
    r2 = KC.mlp_fit(x[sp[0]], y[sp[0]], x[sp[1]], y[sp[1]], x[sp[2]], y[sp[2]], **kw)
    assert abs(r2["test_r2"] - r["test_r2"]) < 1e-6  # deterministic restarts
    noise = torch.randn(n, 3, generator=g)
    rn = KC.mlp_fit(x[sp[0]], noise[sp[0]], x[sp[1]], noise[sp[1]], x[sp[2]], noise[sp[2]], **kw)
    assert rn["test_r2"] < 0.02
    # block standardization: train-centred, unit mean column variance per block
    (a, b_), = KC._block_std([x[:2000] * 5 + 1], [[x[2000:] * 5 + 1]])
    assert torch.allclose(a.mean(0), torch.zeros(6), atol=1e-5) and abs(float(a.var(0).mean()) - 1) < 1e-4
