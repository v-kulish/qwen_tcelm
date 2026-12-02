"""Cross-model comparisons on a fixed anchor sample (TASK_P6_E1 §7.4): linear CKA, orthogonal Procrustes,
ridge R^2 and 10-nearest-neighbour overlap. X, Y: [n, d] states of the same positions in two models (or layers)."""
from __future__ import annotations

import torch


def _f(x):
    """FP64 inputs stay FP64 (tests, A2); anything else is computed in FP32."""
    return x if x.dtype == torch.float64 else x.float()


def _center(x):
    x = _f(x)
    return x - x.mean(0, keepdim=True)


def _gram(a, b):
    """a^T b in FP32 (TF32 off; large n), returned as FP64."""
    return (a.T @ b).double()


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Kornblith et al. 2019, linear kernel, centered features: ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F)."""
    x, y = _center(x), _center(y)
    xy = _gram(y, x).pow(2).sum()
    return float(xy / (_gram(x, x).pow(2).sum().sqrt() * _gram(y, y).pow(2).sum().sqrt()))


def _unit(x):
    x = _center(x)
    return x / x.norm()


def procrustes(x: torch.Tensor, y: torch.Tensor, n_fit: int) -> dict:
    """Center each model's states, scale to unit Frobenius norm (each split separately), fit R = argmin ||XR - Y||
    on the first n_fit rows (R = U V^T from the SVD of X^T Y), report the normalized held-out residual
    ||XR - Y||_F^2 (0 = identical up to rotation, 2 = orthogonal / unrelated in the worst case)."""
    xf, yf, xt, yt = _unit(x[:n_fit]), _unit(y[:n_fit]), _unit(x[n_fit:]), _unit(y[n_fit:])
    u, _, vh = torch.linalg.svd(_gram(xf, yf).cpu(), full_matrices=False)  # small FP64 work on the CPU
    r = (u @ vh).to(xf.device, xf.dtype)
    return {"residual_fit": float((xf @ r - yf).double().pow(2).sum()),
            "residual_heldout": float((xt @ r - yt).double().pow(2).sum())}


def ridge_r2(x: torch.Tensor, y: torch.Tensor, n_fit: int, lam_rel: float = 1e-3) -> float:
    """Unconstrained linear map X -> Y (ridge, lambda = lam_rel * mean eigenvalue of X^T X), held-out R^2."""
    xf, yf = _f(x[:n_fit]), _f(y[:n_fit])
    mx, my = xf.mean(0), yf.mean(0)
    xf, yf = xf - mx, yf - my
    g = _gram(xf, xf).cpu()
    lam = lam_rel * float(torch.trace(g)) / g.shape[0]
    b = torch.linalg.solve(g + lam * torch.eye(g.shape[0], dtype=g.dtype), _gram(xf, yf).cpu()).to(xf.device)
    xt, yt = _f(x[n_fit:]) - mx, _f(y[n_fit:]) - my
    res = (yt - xt @ b.to(xt.dtype)).double().pow(2).sum()
    tot = (yt - yt.mean(0)).double().pow(2).sum()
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


# ------------------------------------------------------------------------------------------- model pairs
STAB_REPS = ["R1", "R2-128", "R2-256", "R2-512", "R3", "R4"]


def _rep_states(tfs, A, l, rep, device="cuda"):
    from tcelm.analysis.representations import affine

    shift, T = affine(tfs[l], rep, device, torch.float32)
    return (A[:, l].to(device).float() - shift) @ T


def compare_models(cfg: dict, a: str, b: str, reps=STAB_REPS, layers=None, knn: bool = True) -> dict:
    """Per layer and representation (each model with its own fitted transforms), on the shared anchor positions."""
    from tcelm.analysis.core import model_dir

    da, db = model_dir(cfg, a), model_dir(cfg, b)
    ta, tb = torch.load(da / "transforms.pt", weights_only=False), torch.load(db / "transforms.pt", weights_only=False)
    Aa, Ab = torch.load(da / "anchors.pt"), torch.load(db / "anchors.pt")
    assert torch.equal(Aa["anchor_pos"], Ab["anchor_pos"]), "anchor positions differ"
    n_fit = Aa["anchors"].shape[0] // 2
    out = {}
    for l in (layers if layers is not None else range(Aa["anchors"].shape[1])):
        out[l] = {rep: compare(_rep_states(ta, Aa["anchors"], l, rep), _rep_states(tb, Ab["anchors"], l, rep),
                               n_fit, knn=knn) for rep in reps}
    return out


def self_controls(cfg: dict, a: str, reps=("R1",), layers=None) -> dict:
    """A model vs a random orthogonal rotation of itself (CKA ~ 1, Procrustes ~ 0, by construction)."""
    from tcelm.analysis.core import model_dir

    d = model_dir(cfg, a)
    tf, A = torch.load(d / "transforms.pt", weights_only=False), torch.load(d / "anchors.pt")
    n_fit = A["anchors"].shape[0] // 2
    out = {}
    for l in (layers if layers is not None else range(A["anchors"].shape[1])):
        out[l] = {}
        for rep in reps:
            x = _rep_states(tf, A["anchors"], l, rep)
            r = random_rotation(x.shape[1], seed=l, device=x.device).float()
            out[l][rep] = compare(x, x @ r, n_fit, knn=False)
    return out


def layer_heatmap(cfg: dict, a: str, b: str, rep: str = "R1", n: int = 10000) -> list:
    """Linear CKA between every layer of model a and every layer of model b (first n anchors)."""
    from tcelm.analysis.core import model_dir

    da, db = model_dir(cfg, a), model_dir(cfg, b)
    ta, tb = torch.load(da / "transforms.pt", weights_only=False), torch.load(db / "transforms.pt", weights_only=False)
    Aa, Ab = torch.load(da / "anchors.pt")["anchors"][:n], torch.load(db / "anchors.pt")["anchors"][:n]
    NL = Aa.shape[1]
    xs = [_center(_rep_states(ta, Aa, i, rep)) for i in range(NL)]
    ys = [_center(_rep_states(tb, Ab, j, rep)) for j in range(NL)]
    nx = [float(_gram(x, x).pow(2).sum().sqrt()) for x in xs]
    ny = [float(_gram(y, y).pow(2).sum().sqrt()) for y in ys]
    return [[float(_gram(ys[j], xs[i]).pow(2).sum()) / (nx[i] * ny[j]) for j in range(NL)] for i in range(NL)]
