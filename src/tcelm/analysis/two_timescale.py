"""N7 (TASK_roadmap_2026-12-04 §2.4): direct test of the two-timescale picture, in the X3 coordinates (whitened
PCA-256, R4, of E1's transforms), on all 512 positions of the probe_id documents (doc splits = the E1 probe split).

  python -m tcelm.analysis.two_timescale <model>    -> analysis_cache/e1/<model>/two_timescale.json

Per layer in {4, 8, 12, 16, 20, 24, 28}:
  oracle context  mu_doc = mean of z over the document's 512 positions (non-causal; analysis only); e_t = z_t - mu_doc
  (a) variance share: between-document sum |mu_doc - mu_all|^2 vs within-document sum |e_t|^2 (share of the total)
  (b) autocorrelation of e at lags 1, 2, 4, 8, 16, 32, 64: mean over positions of <e_t, e_{t+lag}> / mean |e_t|^2
  (c) X3 on e (pairs within documents, train docs, lambda by val R^2 as X3): rho(A1 - I), rho(A1), Markov
      |A_k - A1^k| / |A_k| for k = 2, 4, 8, 16; the same fit on z for comparison
  (d) eigenvalue populations of A1 (for z and e): real slow (|Im| <= 0.05) and complex (|Im| > 0.05): counts and
      |lambda| ranges (min / median / max)
  (e) lookahead on residual targets: ridge R^2 on test docs for target e_{t+k} (k = 1, 4, 8, 16) from z_t, from the
      causal running mean m_t of z (gamma chosen on val from X2's grid), and from [z_t ; m_t]; positions t >= 32
  S-d (master plan v2 §5, added before N7 ran): the document source (FineWeb-Edu vs Cosmopedia) decoded from mu_doc,
      m_t, e_t and z_t at positions 8 / 32 / 128 / 511 (logistic probes, test accuracy)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis import extract as X
from tcelm.analysis.dynamics import rotational_share
from tcelm.analysis.representations import affine

LAYERS = [4, 8, 12, 16, 20, 24, 28]
LAGS = [1, 2, 4, 8, 16, 32, 64]
HZ = [1, 2, 4, 8, 16]
GAMMAS = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99]
LAMS = [1e-4, 1e-3, 1e-2, 1e-1]


def ridge(x, y, xv, yv):
    """Closed-form ridge (lambda_abs = lam * mean eig(X^T X)), lambda by val R^2 (as X3). Returns (B, val R^2)."""
    G = (x.T @ x).double()
    ev, U = torch.linalg.eigh(G)
    UtXtY = U.T @ (x.T @ y).double()
    best = None
    for lam in LAMS:
        B = (U @ (UtXtY / (ev[:, None] + lam * float(ev.mean())))).float()
        p = xv @ B
        r2 = float(1 - ((yv - p) ** 2).sum() / ((yv - yv.mean(0)) ** 2).sum())
        if best is None or r2 > best[1]:
            best = (B, r2)
    return best


def r2(B, x, y):
    p = x @ B
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def eig_pops(A):
    ev = torch.linalg.eigvals(A.double().cpu()).numpy()
    real = ev[np.abs(ev.imag) <= 0.05]
    cplx = ev[np.abs(ev.imag) > 0.05]
    stat = lambda v: [float(np.abs(v).min()), float(np.median(np.abs(v))), float(np.abs(v).max())] if len(v) else None
    return {"n_real_slow": int(len(real)), "n_complex": int(len(cplx)), "abs_real": stat(real), "abs_complex": stat(cplx)}


def running_mean(z, g):
    """z [D, L, k] -> causal m [D, L, k] (m_0 = z_0)."""
    m = torch.empty_like(z)
    m[:, 0] = z[:, 0]
    for t in range(1, z.shape[1]):
        m[:, t] = g * m[:, t - 1] + (1 - g) * z[:, t]
    return m


def pairs(a, b, k, t0=0):
    """Flatten (a_t, b_{t+k}) over documents and positions t0 <= t < L - k."""
    L = a.shape[1]
    return a[:, t0:L - k].reshape(-1, a.shape[-1]), b[:, t0 + k:].reshape(-1, b.shape[-1])


def layer_metrics(z: torch.Tensor, idx: dict, x2_raw: bool = False) -> dict:
    """(a)-(e) for one layer. z [D, L, k] (float32), idx {train, val, test} document indices (tensors on z's device).
    x2_raw: also the X2-type lookahead on the raw target z_{t+k} (from m_t vs from [z_t ; m_t]; N10)."""
    mu = z.mean(1, keepdim=True)
    e = z - mu
    between = float(((mu - z.mean((0, 1), keepdim=True)) ** 2).sum() * z.shape[1])
    within = float((e ** 2).sum())
    ent = {"variance_share_context": between / (between + within)}
    var_e = float((e ** 2).sum(-1).mean())
    ent["residual_autocorr"] = {str(k): float((e[:, :-k] * e[:, k:]).sum(-1).mean() / var_e) for k in LAGS}
    eye = torch.eye(z.shape[-1], device=z.device)
    for name, w in (("z", z), ("e", e)):
        tr, va = w[idx["train"]], w[idx["val"]]
        A = {}
        for k in HZ:
            x, y = pairs(tr, tr, k)
            xv, yv = pairs(va, va, k)
            B, _ = ridge(x, y, xv, yv)
            A[k] = B.T
        J = A[1] - eye
        ent[f"x3_{name}"] = {"rho_J": rotational_share(J), "rho_A1": rotational_share(A[1]),
                             "markov": {str(k): float((A[k] - torch.linalg.matrix_power(A[1], k)).norm() / A[k].norm())
                                        for k in HZ[1:]},
                             "eigen": eig_pops(A[1])}
    # (e) lookahead on residual targets from z_t, from m_t, from [z_t ; m_t] (positions t >= 32)
    targets = (("residual", e), ("raw", z)) if x2_raw else (("residual", e),)
    for tname, tgt in targets:
        look, best_g = {}, {}
        for k in (1, 4, 8, 16):
            out_k = {}
            ytr, yva, yte = (pairs(tgt[idx[s]], tgt[idx[s]], k, 32)[1] for s in ("train", "val", "test"))
            xs = {s: pairs(z[idx[s]], z[idx[s]], k, 32)[0] for s in ("train", "val", "test")}
            Bz, _ = ridge(xs["train"], ytr, xs["val"], yva)
            out_k["from_state"] = r2(Bz, xs["test"], yte)
            best = None
            for g in GAMMAS:
                m = {s: pairs(running_mean(z[idx[s]], g), z[idx[s]], k, 32)[0] for s in ("train", "val", "test")}
                Bm, sc = ridge(m["train"], ytr, m["val"], yva)
                if best is None or sc > best[1]:
                    best = (g, sc, Bm, m)
            g, _, Bm, m = best
            best_g[str(k)] = g
            out_k["from_running_mean"] = r2(Bm, m["test"], yte)
            xc = {s: torch.cat([xs[s], m[s]], 1) for s in ("train", "val", "test")}
            Bc, _ = ridge(xc["train"], ytr, xc["val"], yva)
            out_k["from_state_and_mean"] = r2(Bc, xc["test"], yte)
            out_k["increment_state_beyond_mean"] = out_k["from_state_and_mean"] - out_k["from_running_mean"]
            look[str(k)] = out_k
        if tname == "residual":
            ent["lookahead_residual_R2"], ent["gamma"] = look, best_g
        else:
            ent["lookahead_raw_R2"], ent["gamma_raw"] = look, best_g
    return ent


def layer_metrics_x1(z: torch.Tensor, idx: dict) -> tuple[dict, dict]:
    """X1 (reduced, D-062 Q4): (a) the mu_doc variance share and (e) the k = 1 lookahead on the residual target only,
    computed exactly as layer_metrics computes them (same operations in the same order, so the same numbers; checked in
    tests/analysis/test_x1_cross_model.py), plus per-document values for paired / bootstrap intervals:
      between [D], within [D]: per-document terms of the variance share (share = sum between / sum (between + within));
      sse_state / sse_mean / sse_both / sst [n_test, L - 33]: per test document and position t (32 <= t < L - 1) the
      squared error of each ridge prediction of e_{t+1} and |e_{t+1} - mean|^2 (pooled test mean), summed over
      coordinates; R^2 = 1 - sum sse / sum sst, increment = (sum sse_mean - sum sse_both) / sum sst.
    Returns (entry with layer_metrics' keys variance_share_context, lookahead_residual_R2 {"1": ...}, gamma {"1": ...},
    per-document arrays as float32 numpy)."""
    mu = z.mean(1, keepdim=True)
    e = z - mu
    between = float(((mu - z.mean((0, 1), keepdim=True)) ** 2).sum() * z.shape[1])
    within = float((e ** 2).sum())
    ent = {"variance_share_context": between / (between + within)}
    pd = {"between": (((mu - z.mean((0, 1), keepdim=True)) ** 2).sum((1, 2)) * z.shape[1]).double(),
          "within": (e ** 2).sum((1, 2)).double()}
    k = 1
    out_k = {}
    ytr, yva, yte = (pairs(e[idx[s]], e[idx[s]], k, 32)[1] for s in ("train", "val", "test"))
    xs = {s: pairs(z[idx[s]], z[idx[s]], k, 32)[0] for s in ("train", "val", "test")}
    Bz, _ = ridge(xs["train"], ytr, xs["val"], yva)
    out_k["from_state"] = r2(Bz, xs["test"], yte)
    best = None
    for g in GAMMAS:
        m = {s: pairs(running_mean(z[idx[s]], g), z[idx[s]], k, 32)[0] for s in ("train", "val", "test")}
        Bm, sc = ridge(m["train"], ytr, m["val"], yva)
        if best is None or sc > best[1]:
            best = (g, sc, Bm, m)
    g, _, Bm, m = best
    out_k["from_running_mean"] = r2(Bm, m["test"], yte)
    xc = {s: torch.cat([xs[s], m[s]], 1) for s in ("train", "val", "test")}
    Bc, _ = ridge(xc["train"], ytr, xc["val"], yva)
    out_k["from_state_and_mean"] = r2(Bc, xc["test"], yte)
    out_k["increment_state_beyond_mean"] = out_k["from_state_and_mean"] - out_k["from_running_mean"]
    ent["lookahead_residual_R2"], ent["gamma"] = {"1": out_k}, {"1": g}
    shape = (len(idx["test"]), -1)  # pairs() flattens document-major
    sse = lambda B, x: ((yte - x @ B) ** 2).sum(-1).reshape(shape).double()
    pd.update({"sse_state": sse(Bz, xs["test"]), "sse_mean": sse(Bm, m["test"]), "sse_both": sse(Bc, xc["test"]),
               "sst": ((yte - yte.mean(0)) ** 2).sum(-1).reshape(shape).double()})
    return ent, {k: v.float().cpu().numpy() for k, v in pd.items()}


def _logreg_acc(xtr, ytr, xva, yva, xte, yte, lams=(1e-3, 1e-2, 1e-1, 1.0)) -> float:
    """L2 logistic regression on standardized features (train stats), lambda by val accuracy; test accuracy."""
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True).clamp(min=1e-6)
    xtr, xva, xte = (xtr - mu) / sd, (xva - mu) / sd, (xte - mu) / sd
    best = None
    for lam in lams:
        w = torch.zeros(xtr.shape[1], device=xtr.device, requires_grad=True)
        b = torch.zeros((), device=xtr.device, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(xtr @ w + b, ytr) + lam * w.pow(2).mean()
            loss.backward()
            return loss

        with torch.enable_grad():
            opt.step(closure)
        with torch.no_grad():
            va = float(((xva @ w + b > 0).float() == yva).float().mean())
            te = float(((xte @ w + b > 0).float() == yte).float().mean())
        if best is None or va > best[0]:
            best = (va, te)
    return best[1]


SD_POS = [8, 32, 128, 511]


def source_probe(z: torch.Tensor, y: torch.Tensor, idx: dict) -> dict:
    """S-d (master plan v2 §5): decode the document source (FineWeb-Edu = 1 vs Cosmopedia = 0) from the slow component
    (mu_doc, oracle; m_t, causal running mean, gamma 0.95) vs the residual e_t = z_t - mu_doc and the state z_t, at
    positions SD_POS. Logistic probes on train documents, lambda by val, test accuracy (chance 0.5)."""
    mu = z.mean(1)
    m = running_mean(z, 0.95)
    sets = lambda f: [f[idx[s]] for s in ("train", "val", "test")]
    ys = [y[idx[s]].float() for s in ("train", "val", "test")]
    out = {"mu_doc": _logreg_acc(*[t for pair in zip(sets(mu), ys) for t in pair])}
    for name, f in (("m_t", lambda t: m[:, t]), ("e_t", lambda t: z[:, t] - mu), ("z_t", lambda t: z[:, t])):
        out[name] = {str(t): _logreg_acc(*[q for pair in zip(sets(f(t)), ys) for q in pair]) for t in SD_POS}
    return out


@torch.no_grad()
def run(cfg: dict, model_id: str) -> dict:
    t0 = time.time()
    root = Path(cfg["cache_dir"]) / model_id
    tfs = torch.load(root / "transforms.pt", weights_only=False)
    model = X.load_model(cfg, model_id)
    ps = X.probe_sets(cfg)
    toks = ps["pid_tokens"]
    split = np.asarray(ps["pid_probe_split"]).astype(str)
    Z = {l: [] for l in LAYERS}
    r4 = {l: [t.to("cuda", torch.float32) for t in affine(tfs[l], "R4", "cuda")] for l in LAYERS}
    for s in range(0, len(toks), 32):
        h = X.forward_states(model, torch.from_numpy(toks[s:s + 32].astype(np.int64)), layers=LAYERS).float()
        for i, l in enumerate(LAYERS):
            shift, T = r4[l]
            Z[l].append(((h[:, :, i] - shift) @ T).half())
    del model
    torch.cuda.empty_cache()
    res = {"model": model_id, "layers": {}, "n_docs": {s: int((split == s).sum()) for s in ("train", "val", "test")}}
    idx = {s: torch.as_tensor(np.flatnonzero(split == s), device="cuda") for s in ("train", "val", "test")}
    src = torch.as_tensor((np.asarray(ps["pid_src"]).astype(str) == "val_fwe").astype(np.int64), device="cuda")
    for l in LAYERS:
        zl = torch.cat(Z[l]).float()
        ent = layer_metrics(zl, idx)
        ent["source_probe"] = source_probe(zl, src, idx)  # S-d
        del zl
        res["layers"][str(l)] = ent
        print(model_id, l, {k: (round(v, 3) if isinstance(v, float) else None) for k, v in ent.items()}, flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    return res


if __name__ == "__main__":
    cfg = X.load_cfg()
    m = sys.argv[1]
    out = Path(cfg["cache_dir"]) / m / "two_timescale.json"
    if os.environ.get("N7_LAYERS"):  # EJ secondary measures (D-063 / D-066): other layers, own output file
        LAYERS[:] = [int(x) for x in os.environ["N7_LAYERS"].split(",")]
        out = out.with_name(f"two_timescale_L{'-'.join(map(str, LAYERS))}.json")
    if out.exists():
        print(f"skip {m}")
    else:
        from tcelm.utils import env_fingerprint

        r = run(cfg, m)
        r["provenance"] = env_fingerprint()
        out.write_text(json.dumps(r, indent=1))
