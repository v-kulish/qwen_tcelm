"""Kernel and Bures-Wasserstein tools for the kernel checks (docs/prereg/kernel_checks.md).

  rff_params / rff        random Fourier features of the RBF kernel exp(-|z - z'|^2 / (2 sigma^2))
  ema / ema_naive         causal EMA over positions (x_0, then gamma x_{t-1} + (1 - gamma) x_t), reset per sequence
  derangement             a fixed permutation of documents without fixed points, within one split
  SplitMoments            streaming sufficient statistics (n, sum x, sum x x^T, sum y, sum x y^T, sum y^2) of one split
  ridge_path              ridge with intercept and unit-SD feature columns, lambda by validation, from moments only
  gaussian_fit / bw2      Gaussian fits and BW^2 = |mu1 - mu2|^2 + Bures^2(S1, S2), split into its two terms
"""
from __future__ import annotations

import math

import numpy as np
import torch

RFF_SEED = 20261207
LAM_REL = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


# ===================================================================================== features
def rff_params(d: int, D: int, seed: int = RFF_SEED, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """W [d, D] ~ N(0, 1), b [D] ~ U[0, 2 pi), from a fixed CPU generator (the same draw on every device)."""
    g = torch.Generator().manual_seed(seed * 1000 + D)
    W = torch.randn(d, D, generator=g, dtype=torch.float64)
    b = torch.rand(D, generator=g, dtype=torch.float64) * (2 * math.pi)
    return W.to(device, torch.float32), b.to(device, torch.float32)


def rff(z: torch.Tensor, W: torch.Tensor, b: torch.Tensor, sigma: float) -> torch.Tensor:
    """phi(z) = sqrt(2 / D) cos(W^T z / sigma + b); phi(z) . phi(z') ~ exp(-|z - z'|^2 / (2 sigma^2))."""
    return math.sqrt(2.0 / W.shape[1]) * torch.cos(z @ (W / sigma) + b)


def ema_matrix(L: int, gamma: float, device="cpu", dtype=torch.float32) -> torch.Tensor:
    """M [L, L] with (M x)_t = sum_s M[t, s] x_s = the causal EMA: x_0 at t = 0, gamma x_{t-1} + (1 - gamma) x_t."""
    t = torch.arange(L, dtype=torch.float64)
    expo = (t[:, None] - t[None, :])
    M = torch.where(expo >= 0, (1 - gamma) * gamma ** expo.clamp(min=0), torch.zeros(()))
    M[:, 0] = gamma ** t  # the first element carries weight gamma^t (x_bar_0 = x_0)
    return M.to(device, dtype)


def ema(x: torch.Tensor, gamma: float, M: torch.Tensor | None = None) -> torch.Tensor:
    """x [B, L, F] -> causal EMA over L (each row its own sequence)."""
    if M is None:
        M = ema_matrix(x.shape[1], gamma, x.device, x.dtype)
    return torch.einsum("ts,bsf->btf", M, x)


def ema_naive(x: torch.Tensor, gamma: float) -> torch.Tensor:
    m = torch.empty_like(x)
    m[:, 0] = x[:, 0]
    for t in range(1, x.shape[1]):
        m[:, t] = gamma * m[:, t - 1] + (1 - gamma) * x[:, t]
    return m


def derangement(n: int, seed: int = RFF_SEED) -> np.ndarray:
    """pi [n] with pi[i] != i: a seeded random cycle (p[j] -> p[j + 1])."""
    p = np.random.default_rng(seed).permutation(n)
    pi = np.empty(n, dtype=np.int64)
    pi[p] = np.roll(p, -1)
    return pi


def median_pairwise_distance(z: torch.Tensor) -> float:
    """Exact median of |z_i - z_j| over i < j (z [n, d], n up to ~20k on the GPU)."""
    n = z.shape[0]
    zz = z.double()
    sq = (zz * zz).sum(1)
    d2 = (sq[:, None] + sq[None, :] - 2 * zz @ zz.T).clamp(min=0)
    iu = torch.triu_indices(n, n, 1, device=z.device)
    v = d2[iu[0], iu[1]].float()
    del d2
    k = (v.numel() + 1) // 2
    return float(torch.kthvalue(v.cpu(), k).values.sqrt())


# ===================================================================================== ridge from moments
class SplitMoments:
    """Sufficient statistics of one split around fixed shifts (sx [p], sy [q]; the same for every split).
    Per-chunk products in FP32 on the chunk's device (TF32 off), accumulated in FP64."""

    def __init__(self, p: int, q: int, shift_x: torch.Tensor, shift_y: torch.Tensor, device="cuda",
                 dtype=torch.float32):
        self.n, self.dtype = 0, dtype
        self.sx, self.sy = shift_x.to(device, dtype), shift_y.to(device, dtype)
        self.Sx = torch.zeros(p, dtype=torch.float64, device=device)
        self.Sy = torch.zeros(q, dtype=torch.float64, device=device)
        self.Sxx = torch.zeros(p, p, dtype=torch.float64, device=device)
        self.Sxy = torch.zeros(p, q, dtype=torch.float64, device=device)
        self.Syy = torch.zeros(q, dtype=torch.float64, device=device)

    @torch.no_grad()
    def add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        x = x.to(self.dtype) - self.sx
        y = y.to(self.dtype) - self.sy
        self.n += x.shape[0]
        self.Sx += x.sum(0).double()
        self.Sy += y.sum(0).double()
        self.Sxx += (x.T @ x).double()
        self.Sxy += (x.T @ y).double()
        self.Syy += (y * y).sum(0).double()


def _centered(m: SplitMoments, cols, xbar, ybar):
    """Around the train means (xbar, ybar; shifted coordinates): A = sum a a^T, R = sum a c^T, cc = sum c^2 per target,
    sst = sum (y - own mean)^2 per target, with a = x - xbar, c = y - ybar."""
    n = m.n
    Sx = m.Sx[cols]
    Sxx = m.Sxx[cols][:, cols]
    Sxy = m.Sxy[cols]
    A = Sxx - torch.outer(xbar, Sx) - torch.outer(Sx, xbar) + n * torch.outer(xbar, xbar)
    R = Sxy - torch.outer(xbar, m.Sy) - torch.outer(Sx, ybar) + n * torch.outer(xbar, ybar)
    cc = m.Syy - 2 * ybar * m.Sy + n * ybar ** 2
    sst = m.Syy - m.Sy ** 2 / n
    return A, R, cc, sst


def ridge_path(tr: SplitMoments, va: SplitMoments, te: SplitMoments, cols, groups: dict,
               lam_rel=LAM_REL, device=None, blocks=None) -> dict:
    """Ridge of every target column on the feature columns `cols` (index tensor), with an intercept (train means).
    Scaling: `blocks` (list of index tensors into `cols`) gives each block one factor, to unit mean column variance on
    train (keeps the geometry inside a block, e.g. the RFF kernel); blocks=None scales every column to unit train SD.
    lambda = lam_rel * mean eigenvalue of the scaled train Gram matrix (= the train row count). R^2 per target group (name -> target column index tensor), variance-weighted over its
    columns: 1 - sum SSE / sum SST, SST about the split's own mean. lam_rel chosen per group by validation R^2.
    Returns {group: {"lam_rel", "val_r2", "test_r2", "val_path": [...], "test_path": [...]}}."""
    device = device or tr.Sxx.device
    cols = torch.as_tensor(cols, device=tr.Sxx.device)
    n = tr.n
    xbar = tr.Sx[cols] / n
    ybar = tr.Sy / n
    A_tr, R_tr, _, _ = _centered(tr, cols, xbar, ybar)
    var = (A_tr.diagonal() / n).clamp(min=1e-30)
    if blocks is not None:
        var = var.clone()
        for bl in blocks:
            bl = torch.as_tensor(bl, device=var.device)
            var[bl] = var[bl].mean()
    dinv = var.rsqrt()
    G = (A_tr * dinv[:, None] * dinv[None, :]).to(device)
    Rs = (R_tr * dinv[:, None]).to(device)
    ev_mean = float(G.diagonal().mean())  # = n for standardized columns
    stats = {}
    for name, m in (("val", va), ("test", te)):
        A, R, cc, sst = _centered(m, cols, xbar, ybar)
        stats[name] = ((A * dinv[:, None] * dinv[None, :]).to(device), (R * dinv[:, None]).to(device),
                       cc.to(device), sst.to(device))
    gi = {g: torch.as_tensor(ix, device=device) for g, ix in groups.items()}
    paths = {g: {"val": [], "test": []} for g in groups}
    eye = torch.eye(G.shape[0], dtype=G.dtype, device=device)
    for lam in lam_rel:
        L = torch.linalg.cholesky(G + lam * ev_mean * eye)
        B = torch.cholesky_solve(Rs, L)  # standardized coefficients [p, q]
        for name in ("val", "test"):
            A, R, cc, sst = stats[name]
            sse = cc - 2 * (B * R).sum(0) + ((A @ B) * B).sum(0)
            for g, ix in gi.items():
                paths[g][name].append(float(1 - sse[ix].sum() / sst[ix].sum()))
        del L, B
    out = {}
    for g in groups:
        j = int(np.argmax(paths[g]["val"]))
        out[g] = {"lam_rel": lam_rel[j], "val_r2": paths[g]["val"][j], "test_r2": paths[g]["test"][j],
                  "val_path": paths[g]["val"], "test_path": paths[g]["test"]}
    return out


# ===================================================================================== Bures-Wasserstein
def gaussian_fit(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [n, d] -> (mean [d], covariance [d, d], ddof 1), FP64."""
    x = x.double()
    mu = x.mean(0)
    c = x - mu
    return mu, c.T @ c / (x.shape[0] - 1)


def sqrtm_psd(S: torch.Tensor) -> torch.Tensor:
    ev, U = torch.linalg.eigh(S.double())
    return (U * ev.clamp(min=0).sqrt()) @ U.T


def bures2(S1: torch.Tensor, S2: torch.Tensor) -> float:
    """tr S1 + tr S2 - 2 tr((S1^1/2 S2 S1^1/2)^1/2), eigenvalues clamped at 0."""
    r = sqrtm_psd(S1)
    M = r @ S2.double() @ r
    ev = torch.linalg.eigvalsh((M + M.T) / 2).clamp(min=0)
    return float(torch.trace(S1.double()) + torch.trace(S2.double()) - 2 * ev.sqrt().sum())


def bw2(mu1, S1, mu2, S2) -> dict:
    mean = float(((mu1.double() - mu2.double()) ** 2).sum())
    bur = bures2(S1, S2)
    tot = mean + bur
    return {"bw2": tot, "mean": mean, "bures": bur, "mean_share": mean / tot if tot > 0 else float("nan")}
