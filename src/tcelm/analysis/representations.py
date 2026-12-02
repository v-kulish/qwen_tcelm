"""Training-free state representations R0-R5 (TASK_P6_E1 §7.1), fitted on the fit half of probe_id.

Every representation is affine: x_r = (x - shift) @ T, so covariances map as T^T C T and group sums map with T.
  R0 raw (shift 0, T = I)          R1 mean-centered (T = I)
  R2-k PCA, k in {128, 256, 512}   R3 ZCA whitening, W = U (L + eps I)^(-1/2) U^T, eps = 1e-3 * mean eigenvalue
  R4 whitened PCA-256              R5 random Gaussian projection of R1 to 256 dims (fixed seed; control)
R6 (context-free baseline b_l(w)) is a lookup table, not a transform: R1-R4 are applied to b with the same fit.
"""
from __future__ import annotations

import torch

from tcelm.analysis.stats import Moments, eigh_desc

REPS = ["R0", "R1", "R2-128", "R2-256", "R2-512", "R3", "R4", "R5"]


def fit_layer(mom: Moments, rand_seed: int, eps_rel: float = 1e-3, r5_dim: int = 256) -> dict:
    lam, vec = eigh_desc(mom.cov())
    g = torch.Generator().manual_seed(rand_seed)
    r5 = torch.randn(lam.numel(), r5_dim, generator=g, dtype=torch.float64) / r5_dim ** 0.5
    return {"mean": mom.mean().double().cpu(), "eigvals": lam.cpu(), "eigvecs": vec.cpu(),
            "eps": float(eps_rel * lam.mean()), "r5": r5}


def affine(tf: dict, rep: str, device="cpu", dtype=torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    """(shift, T) such that x_rep = (x - shift) @ T."""
    mu, lam, U = tf["mean"], tf["eigvals"], tf["eigvecs"]
    d = mu.numel()
    if rep == "R0":
        shift, T = torch.zeros(d, dtype=torch.float64), torch.eye(d, dtype=torch.float64)
    elif rep == "R1":
        shift, T = mu, torch.eye(d, dtype=torch.float64)
    elif rep.startswith("R2-"):
        k = int(rep.split("-")[1])
        shift, T = mu, U[:, :k]
    elif rep == "R3":
        shift, T = mu, (U * (lam + tf["eps"]).rsqrt()) @ U.T
    elif rep == "R4":
        k = 256
        shift, T = mu, U[:, :k] * lam[:k].clamp(min=1e-12 * float(lam[0])).rsqrt()
    elif rep == "R5":
        shift, T = mu, tf["r5"]
    else:
        raise ValueError(rep)
    return shift.to(device, dtype), T.to(device, dtype)


def rep_dim(rep: str, d: int = 1024) -> int:
    return {"R2-128": 128, "R2-256": 256, "R2-512": 512, "R4": 256, "R5": 256}.get(rep, d)


def cov_in(tf: dict, rep: str, cov: torch.Tensor) -> torch.Tensor:
    """Covariance of the representation, given the raw covariance (shift does not matter)."""
    _, T = affine(tf, rep, cov.device)
    return T.T @ cov.double() @ T


def second_moment_in(tf: dict, rep: str, mom: Moments) -> torch.Tensor:
    """E[x_r x_r^T] (uncentered), e.g. for R0's spectrum; equals the covariance for centered representations when
    `mom` is the fit set (and close to it on held-out data)."""
    shift, T = affine(tf, rep, "cpu")
    mu = mom.mean().cpu().double() - shift
    m2 = mom.cov().cpu().double() + torch.outer(mu, mu)
    return T.T @ m2 @ T
