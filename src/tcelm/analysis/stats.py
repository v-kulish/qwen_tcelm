"""Statistics helpers for E1: streaming moments, spectra, bootstrap confidence intervals.

Conventions (TASK_P6_E1 §7): statistics accumulate in FP32 on the GPU; covariances and eigendecompositions are
finalized in FP64. Streaming second moments are accumulated around a fixed shift (the first batch's mean), which
removes most of the cancellation in E[xx^T] - mu mu^T when the mean is large relative to the spread.
"""
from __future__ import annotations

import numpy as np
import torch


class Moments:
    """Streaming mean and covariance of row vectors (one accumulator per layer, any width)."""

    def __init__(self, d: int, device="cuda"):
        self.d, self.device = d, device
        self.n = 0
        self.shift = None
        self.s1 = torch.zeros(d, dtype=torch.float64, device=device)
        self.s2 = torch.zeros(d, d, dtype=torch.float64, device=device)

    @torch.no_grad()
    def add(self, x: torch.Tensor) -> None:
        if x.shape[0] == 0:
            return
        if self.shift is None:
            self.shift = x.float().mean(0).detach()
        y = x.float() - self.shift
        self.n += y.shape[0]
        self.s1 += y.sum(0).double()
        if y.is_cuda:
            # GPU: split-BF16 product ("bf16x3"): y = hi + lo with hi, lo BF16; y^T y ~ hi^T hi + hi^T lo + lo^T hi,
            # three tensor-core GEMMs with FP32 accumulation, ~FP32 accuracy; FP64 accumulation across batches
            hi = y.to(torch.bfloat16)
            lo = (y - hi.float()).to(torch.bfloat16)
            g = torch.mm(hi.T, hi, out_dtype=torch.float32)
            c = torch.mm(hi.T, lo, out_dtype=torch.float32)
            self.s2 += (g + c + c.T).double()
        else:
            self.s2 += (y.T @ y).double()

    def raw_sums(self) -> tuple[int, torch.Tensor, torch.Tensor]:
        """(n, sum x, sum x x^T) in FP64 (uncentered)."""
        mu = self.mean()
        return self.n, self.n * mu, self.n * (self.cov() + torch.outer(mu, mu))

    def mean(self) -> torch.Tensor:
        return self.shift.double() + self.s1 / self.n

    def cov(self) -> torch.Tensor:
        m = self.s1 / self.n
        return self.s2 / self.n - torch.outer(m, m)

    def second_moment(self) -> torch.Tensor:
        """E[x x^T] (uncentered), for the raw representation R0."""
        c, mu = self.cov(), self.mean()
        return c + torch.outer(mu, mu)

    def state(self) -> dict:
        return {"n": self.n, "shift": self.shift.cpu(), "s1": self.s1.cpu(), "s2": self.s2.cpu()}


def eigh_desc(c: torch.Tensor):
    """Eigenvalues (descending, clipped at 0) and eigenvectors of a symmetric matrix, in FP64."""
    w, v = torch.linalg.eigh(c.double())
    w, v = w.flip(0), v.flip(1)
    return w.clamp(min=0), v


def erank_from_eigs(lam: torch.Tensor) -> float:
    """Effective rank (Roy & Vetterli 2007) from covariance eigenvalues: singular values of the centered data
    matrix are proportional to sqrt(eigenvalues); p_i = s_i / sum s_j; erank = exp(-sum p_i log p_i)."""
    s = lam.double().clamp(min=0).sqrt()
    p = s / s.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def participation_ratio(lam: torch.Tensor) -> float:
    lam = lam.double().clamp(min=0)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def spectrum_summary(lam: torch.Tensor) -> dict:
    lam = lam.double().clamp(min=0)
    tot = float(lam.sum())
    d = lam.numel()
    er, pr = erank_from_eigs(lam), participation_ratio(lam)
    return {"dim": d, "erank": er, "erank_frac": er / d, "pr": pr, "pr_frac": pr / d,
            "top1_share": float(lam[0] / tot) if tot > 0 else 0.0,
            "top10_share": float(lam[:10].sum() / tot) if tot > 0 else 0.0}


def variance_summary(var: torch.Tensor, outlier_factor: float = 100.0) -> dict:
    v = var.double().clamp(min=0).cpu().numpy()
    med = float(np.median(v))
    out = np.flatnonzero(v > outlier_factor * med) if med > 0 else np.zeros(0, dtype=int)
    return {"median": med, "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "p99": float(np.percentile(v, 99)), "max": float(v.max()), "n_outlier_dims": int(len(out)),
            "outlier_dims": [int(i) for i in out]}


def bootstrap_ci(per_doc_sum: np.ndarray, per_doc_count: np.ndarray, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> dict:
    """Ratio estimate sum/count with a percentile bootstrap CI over documents."""
    per_doc_sum, per_doc_count = np.asarray(per_doc_sum, float), np.asarray(per_doc_count, float)
    est = per_doc_sum.sum() / max(per_doc_count.sum(), 1e-300)
    rng = np.random.default_rng(seed)
    nd = len(per_doc_sum)
    idx = rng.integers(0, nd, size=(n_boot, nd))
    bs = per_doc_sum[idx].sum(1) / np.maximum(per_doc_count[idx].sum(1), 1e-300)
    lo, hi = np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"est": float(est), "lo": float(lo), "hi": float(hi), "n_docs": int(nd), "n_boot": int(n_boot)}


def bootstrap_stat(per_doc_items: list, stat, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Generic bootstrap over documents: per_doc_items[i] is whatever `stat` needs for document i; `stat` maps a
    list of documents' items to a number."""
    rng = np.random.default_rng(seed)
    nd = len(per_doc_items)
    est = stat(per_doc_items)
    bs = [stat([per_doc_items[j] for j in rng.integers(0, nd, size=nd)]) for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"est": float(est), "lo": float(lo), "hi": float(hi), "n_docs": int(nd), "n_boot": int(n_boot)}


def eta_squared(type_sums: torch.Tensor, type_counts: torch.Tensor, mom: "Moments",
                transform: torch.Tensor | None = None) -> float:
    """Share of variance explained by a grouping (e.g. token type), eta^2 = SS_between / SS_total, from per-group
    sum vectors. `mom` must be accumulated over exactly the positions counted in `type_sums` (only groups with
    enough occurrences). `transform` (d x k) maps raw vectors to a representation; it is linear, so group sums
    map with it, and any centering cancels (eta^2 is shift invariant)."""
    S, n = type_sums.double(), type_counts.double()
    keep = n > 0
    S, n = S[keep], n[keep]
    N = mom.n
    mu, cov = mom.mean(), mom.cov()
    if transform is not None:
        T = transform.double()
        S, mu, cov = S @ T, mu @ T, T.T @ cov @ T
    ss_tot = N * float(torch.trace(cov))
    ss_between = float(((S ** 2).sum(1) / n).sum() - N * (mu ** 2).sum())
    return ss_between / ss_tot if ss_tot > 0 else float("nan")


def half_sample_ci(items: list, stat, n_rep: int = 200, seed: int = 0, alpha: float = 0.05) -> dict:
    """CI over documents for statistics that are not per-position means (e.g. mAP, a mean over labels of ranking
    metrics): resampling with replacement duplicates positions and biases them. Half-sampling without replacement
    (Efron) gives the right spread for such statistics: CI = est + percentiles of (stat(half) - stat(half-mean))."""
    rng = np.random.default_rng(seed)
    nd = len(items)
    est = stat(items)
    hs = np.array([stat([items[j] for j in rng.choice(nd, size=nd // 2, replace=False)]) for _ in range(n_rep)])
    dev = hs - hs.mean()
    lo, hi = np.percentile(dev, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"est": float(est), "lo": float(est + lo), "hi": float(est + hi), "n_docs": int(nd), "n_rep": int(n_rep),
            "method": "half-sampling without replacement"}
