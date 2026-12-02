"""Cross-model comparisons on a fixed anchor sample (TASK_P6_E1 §7.4): linear CKA, orthogonal Procrustes,
ridge R^2 and 10-nearest-neighbour overlap. X, Y: [n, d] states of the same positions in two models (or layers)."""
from __future__ import annotations

import torch


def _center(x):
    x = x.double()
    return x - x.mean(0, keepdim=True)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Kornblith et al. 2019, linear kernel, centered features: ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F)."""
    x, y = _center(x), _center(y)
    xy = (y.T @ x).pow(2).sum()
    return float(xy / ((x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()))


def _unit(x):
    x = _center(x)
    return x / x.norm()


def procrustes(x: torch.Tensor, y: torch.Tensor, n_fit: int) -> dict:
    """Center each model's states, scale to unit Frobenius norm (each split separately), fit R = argmin ||XR - Y||
    on the first n_fit rows (R = U V^T from the SVD of X^T Y), report the normalized held-out residual
    ||XR - Y||_F^2 (0 = identical up to rotation, 2 = orthogonal / unrelated in the worst case)."""
    xf, yf, xt, yt = _unit(x[:n_fit]), _unit(y[:n_fit]), _unit(x[n_fit:]), _unit(y[n_fit:])
    u, _, vh = torch.linalg.svd(xf.T @ yf, full_matrices=False)
    r = u @ vh
    return {"residual_fit": float((xf @ r - yf).pow(2).sum()), "residual_heldout": float((xt @ r - yt).pow(2).sum())}


def ridge_r2(x: torch.Tensor, y: torch.Tensor, n_fit: int, lam_rel: float = 1e-3) -> float:
    """Unconstrained linear map X -> Y (ridge, lambda = lam_rel * mean eigenvalue of X^T X), held-out R^2."""
    xf, yf = x[:n_fit].double(), y[:n_fit].double()
    mx, my = xf.mean(0), yf.mean(0)
    xf, yf = xf - mx, yf - my
    g = xf.T @ xf
    lam = lam_rel * float(torch.trace(g)) / g.shape[0]
    b = torch.linalg.solve(g + lam * torch.eye(g.shape[0], dtype=g.dtype, device=g.device), xf.T @ yf)
    xt, yt = x[n_fit:].double() - mx, y[n_fit:].double() - my
    res = (yt - xt @ b).pow(2).sum()
    tot = (yt - yt.mean(0)).pow(2).sum()
    return float(1 - res / tot)


def knn_overlap(x: torch.Tensor, y: torch.Tensor, n_query: int = 2000, k: int = 10, seed: int = 0) -> float:
    """Mean overlap of the cosine k-NN sets (within all rows, excluding the query itself) between two models."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randperm(x.shape[0], generator=g)[:n_query].to(x.device)

    def nn(z):
        z = torch.nn.functional.normalize(z.float(), dim=1)
        s = z[q] @ z.T
        s[torch.arange(len(q), device=z.device), q] = -2.0
        return s.topk(k, dim=1).indices

    a, b = nn(x), nn(y)
    inter = (a.unsqueeze(2) == b.unsqueeze(1)).any(2).sum(1).double()
    return float((inter / k).mean())


def compare(x: torch.Tensor, y: torch.Tensor, n_fit: int | None = None, knn: bool = True) -> dict:
    n_fit = n_fit or x.shape[0] // 2
    out = {"cka": linear_cka(x, y), **procrustes(x, y, n_fit), "ridge_r2": ridge_r2(x, y, n_fit)}
    if knn:
        out["knn10_overlap"] = knn_overlap(x, y)
    return out


def random_rotation(d: int, seed: int = 0, device="cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).to(device)
