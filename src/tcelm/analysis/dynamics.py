"""E1 dynamics add-ons X1-X3 (docs/TASK_E1_addons_E2_prep.md §3.1-3.3).

One extraction pass per model at the E1 probe positions (tcelm.analysis.probes.sample_positions, same seeds), for the
F3 target layers TL (layer 28 is one of them, so the F3 inputs are covered):
  feats_<split>.npy  [n, |TL|, d]   raw states at t (BF16 bits) - F3 inputs (standardized at fit time)
  z_<split>.npy      [n, |TL|, 6, 256] whitened PCA-256 (R4) coordinates at t + {0,1,2,4,8,16} (float16, no L2 norm)
  rm_<split>.npy     [n, |TL|, 6, 256] causal running means of R4 at t, gamma in GAMMAS (X2 models only)
The F3 targets of E1 are the L2-normalized PCA-256 coordinates; PCA-256 = R4 * sqrt(lambda_1..256), so they follow
exactly from z. The running mean is m_0 = s_0, m_t = gamma m_{t-1} + (1 - gamma) s_t (weights sum to 1, so it commutes
with the affine R4 map); it is computed over the full document from position 0.

X1 F3 (E1 definition) on any model. X2 running-mean baselines. X3 linear dynamics of the F3 operators in R4
coordinates: ridge A_k (no intercept), eigenvalues of A_1, rotational share rho of J = A_1 - I, Markov consistency,
slow-context share; controls: shuffled pairs, random Gaussian matrices, raw (unwhitened PCA-256) coordinates, s0_init.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from tcelm.analysis import extract as X
from tcelm.analysis.probes import OFFSETS, SPLITS, sample_positions
from tcelm.analysis.representations import affine
from tcelm.analysis.stats import bootstrap_ci

GAMMAS = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99]
HORIZONS = [1, 2, 4, 8, 16]


def dyn_dir(cfg, model_id) -> Path:
    return Path(cfg["cache_dir"]) / model_id / "dyn"


def running_mean(z: torch.Tensor, gammas) -> torch.Tensor:
    """z [b, L, k] (one document per row, from position 0) -> m [b, L, len(gammas), k], causal (test J5)."""
    g = torch.tensor(gammas, device=z.device, dtype=torch.float32)[None, :, None]  # [1, G, 1]
    m = z[:, 0, None, :].float().expand(-1, len(gammas), -1).clone()
    out = torch.empty(z.shape[0], z.shape[1], len(gammas), z.shape[2], device=z.device)
    out[:, 0] = m
    for t in range(1, z.shape[1]):
        m = g * m + (1 - g) * z[:, t, None, :].float()
        out[:, t] = m
    return out


@torch.no_grad()
def extract(cfg: dict, model_id: str, model, tfs, ps: dict, with_rm: bool, batch_docs: int = 32) -> Path:
    out = dyn_dir(cfg, model_id)
    out.mkdir(parents=True, exist_ok=True)
    pos = sample_positions(cfg, ps)
    TL = cfg["probes"]["f3_target_layers"]
    r4 = {l: [t.to("cuda", torch.float32) for t in affine(tfs[l], "R4", "cuda")] for l in TL}
    d = tfs[0]["mean"].numel()
    for split in SPLITS:
        docs, ts = pos[split]
        toks = ps["ood_tokens"] if split == "ood" else ps["pid_tokens"]
        n = len(docs)
        F = np.lib.format.open_memmap(out / f"feats_{split}.npy", mode="w+", dtype=np.uint16, shape=(n, len(TL), d))
        Z = np.lib.format.open_memmap(out / f"z_{split}.npy", mode="w+", dtype=np.float16,
                                      shape=(n, len(TL), len(OFFSETS), 256))
        R = (np.lib.format.open_memmap(out / f"rm_{split}.npy", mode="w+", dtype=np.float16,
                                       shape=(n, len(TL), len(GAMMAS), 256)) if with_rm else None)
        np.save(out / f"doc_{split}.npy", docs)
        np.save(out / f"t_{split}.npy", ts)
        ud = np.unique(docs)
        for s in range(0, len(ud), batch_docs):
            sel = ud[s:s + batch_docs]
            S = X.forward_states(model, torch.from_numpy(toks[sel].astype(np.int64)), layers=TL)  # [b, L, |TL|, d]
            row_of = {dd: i for i, dd in enumerate(sel)}
            m = np.flatnonzero(np.isin(docs, sel))
            r = torch.tensor([row_of[dd] for dd in docs[m]], device="cuda")
            t = torch.from_numpy(ts[m]).cuda()
            F[m] = S[r, t].view(torch.int16).cpu().numpy().view(np.uint16)
            for li, l in enumerate(TL):
                mu, T = r4[l]
                zl = (S[:, :, li].float() - mu) @ T  # [b, L, 256]
                Z[m, li] = torch.stack([zl[r, t + k] for k in OFFSETS], 1).half().cpu().numpy()
                if with_rm:
                    R[m, li] = running_mean(zl, GAMMAS)[r, t].half().cpu().numpy()
            del S
        F.flush(), Z.flush()
        if with_rm:
            R.flush()
    json.dump({"target_layers": TL, "offsets": OFFSETS, "gammas": GAMMAS if with_rm else None,
               "n": {s: int(len(pos[s][0])) for s in SPLITS}}, open(out / "meta.json", "w"))
    return out


# ===================================================================================== helpers
def _load(out, name, split, li=None, oi=None):
    a = np.load(out / f"{name}_{split}.npy", mmap_mode="r")
    if name == "feats":
        x = np.ascontiguousarray(a[:, li]).view(np.int16)
        return torch.from_numpy(x).view(torch.bfloat16).cuda().float()
    sub = a[:, li] if oi is None else a[:, li, oi]
    return torch.from_numpy(np.ascontiguousarray(sub)).cuda().float()


def _standardize(xtr, *others):
    mu, sd = xtr.mean(0), xtr.std(0).clamp(min=1e-6)
    return [(x - mu) / sd for x in (xtr, *others)]


def ridge_fit(x, y, lams_rel, xv=None, yv=None, score="cos"):
    """Closed-form ridge (no intercept; inputs centered/standardized by the caller), lambda_abs = lam * mean eig(X^T X),
    chosen on (xv, yv) by mean cosine ('cos') or R^2 ('r2'). Returns (B [din, dout] on GPU, lam, val score)."""
    G = (x.T @ x).double().cpu()
    ev, U = torch.linalg.eigh(G)
    UtXtY = U.T @ (x.T @ y).double().cpu()
    best = None
    for lam in lams_rel:
        B = (U @ (UtXtY / (ev[:, None] + lam * float(ev.mean())))).float().cuda()
        if xv is None:
            return B, lam, None
        p = xv @ B
        sc = float(Fn.cosine_similarity(p, yv, dim=-1).mean()) if score == "cos" else \
            float(1 - ((yv - p) ** 2).sum() / ((yv - yv.mean(0)) ** 2).sum())
        if best is None or sc > best[2]:
            best = (B, lam, sc)
    return best


def rotational_share(J: torch.Tensor) -> float:
    """rho = ||(J - J^T)/2||_F / ||J||_F (0 symmetric / gradient-like, 1 antisymmetric, ~0.707 random Gaussian)."""
    J = J.double()
    return float(((J - J.T) / 2).norm() / J.norm())


def doc_bootstrap_ci(per_doc_vals: np.ndarray, doc: np.ndarray, cfg) -> dict:
    ud, inv = np.unique(doc, return_inverse=True)
    return bootstrap_ci(np.bincount(inv, per_doc_vals), np.bincount(inv), cfg["samples"]["bootstrap"], cfg["e1_seed"])


def pca_from_r4(z: torch.Tensor, lam_sqrt: torch.Tensor) -> torch.Tensor:
    """R4 -> L2-normalized PCA-256 (the E1 F3 target coordinates)."""
    return Fn.normalize(z * lam_sqrt, dim=-1)


# ===================================================================================== X1: F3
def fit_x1(cfg: dict, model_id: str, tfs) -> dict:
    out = dyn_dir(cfg, model_id)
    TL = cfg["probes"]["f3_target_layers"]
    lams = cfg["probes"]["l2"]
    doc_test = np.load(out / "doc_test.npy")
    res = {}
    li28 = TL.index(28)
    x28 = _standardize(*[_load(out, "feats", s, li28) for s in SPLITS])
    for li, tl in enumerate(TL):
        lam_sqrt = tfs[tl]["eigvals"][:256].clamp(min=0).sqrt().float().cuda()
        xs = x28 if tl == 28 else _standardize(*[_load(out, "feats", s, li) for s in SPLITS])
        Y0 = {s: pca_from_r4(_load(out, "z", s, li, 0), lam_sqrt) for s in SPLITS}
        res[tl] = {}
        for src, xin in (("inself", xs), ("in28", x28)):
            if src == "in28" and tl == 28:
                continue
            res[tl][src] = {}
            for k in HORIZONS:
                oi = OFFSETS.index(k)
                Yk = {s: pca_from_r4(_load(out, "z", s, li, oi), lam_sqrt) for s in SPLITS}
                B, lam, _ = ridge_fit(xin[0], Yk["train"], lams, xin[1], Yk["val"])
                ct = Fn.cosine_similarity(xin[2] @ B, Yk["test"], dim=-1).double().cpu().numpy()
                cp = Fn.cosine_similarity(Y0["test"], Yk["test"], dim=-1).double().cpu().numpy()
                co = Fn.cosine_similarity(xin[3] @ B, Yk["ood"], dim=-1).double().cpu().numpy()
                cpo = Fn.cosine_similarity(Y0["ood"], Yk["ood"], dim=-1).double().cpu().numpy()
                res[tl][src][k] = {"lam": lam, "test_cos": float(ct.mean()), "copy_cos": float(cp.mean()),
                                   "gain": doc_bootstrap_ci(ct - cp, doc_test, cfg), "ood_cos": float(co.mean()),
                                   "ood_copy_cos": float(cpo.mean())}
    return res


# ===================================================================================== X2: running-mean baselines
def fit_x2(cfg: dict, model_id: str, tfs) -> dict:
    out = dyn_dir(cfg, model_id)
    TL = cfg["probes"]["f3_target_layers"]
    lams = cfg["probes"]["l2"]
    doc_test = np.load(out / "doc_test.npy")
    res = {}
    sp3 = ("train", "val", "test")
    for li, tl in enumerate(TL):
        lam_sqrt = tfs[tl]["eigvals"][:256].clamp(min=0).sqrt().float().cuda()
        xs = _standardize(*[_load(out, "feats", s, li) for s in sp3])
        rm = {s: _load(out, "rm", s, li) for s in sp3}  # [n, G, 256] (R4 coordinates)
        res[tl] = {}
        for k in HORIZONS:
            oi = OFFSETS.index(k)
            Yk = {s: pca_from_r4(_load(out, "z", s, li, oi), lam_sqrt) for s in sp3}
            e = {}
            # (1) running-mean copy: cos(m_t, s_{t+k}) in the target coordinates; gamma by val
            v1 = [float(Fn.cosine_similarity(pca_from_r4(rm["val"][:, g], lam_sqrt), Yk["val"], dim=-1).mean())
                  for g in range(len(GAMMAS))]
            g1 = int(np.argmax(v1))
            c1 = Fn.cosine_similarity(pca_from_r4(rm["test"][:, g1], lam_sqrt), Yk["test"], dim=-1).double().cpu().numpy()
            e["rm_copy"] = {"gamma": GAMMAS[g1], "test_cos": float(c1.mean())}
            # (2) ridge from m_t; (4) ridge from [s_t ; m_t]; gamma by val for each
            best2 = best4 = None
            for g in range(len(GAMMAS)):
                ms = _standardize(rm["train"][:, g], rm["val"][:, g], rm["test"][:, g])
                B2, lam2, v2 = ridge_fit(ms[0], Yk["train"], lams, ms[1], Yk["val"])
                if best2 is None or v2 > best2[0]:
                    best2 = (v2, g, lam2, Fn.cosine_similarity(ms[2] @ B2, Yk["test"], dim=-1).double().cpu().numpy())
                cat = [torch.cat([a, b], 1) for a, b in zip(xs, ms)]
                B4, lam4, v4 = ridge_fit(cat[0], Yk["train"], lams, cat[1], Yk["val"])
                if best4 is None or v4 > best4[0]:
                    best4 = (v4, g, lam4, Fn.cosine_similarity(cat[2] @ B4, Yk["test"], dim=-1).double().cpu().numpy())
            # (3) ridge from s_t (F3)
            B3, lam3, _ = ridge_fit(xs[0], Yk["train"], lams, xs[1], Yk["val"])
            c3 = Fn.cosine_similarity(xs[2] @ B3, Yk["test"], dim=-1).double().cpu().numpy()
            c2, c4 = best2[3], best4[3]
            e["rm_ridge"] = {"gamma": GAMMAS[best2[1]], "lam": best2[2], "test_cos": float(c2.mean())}
            e["state_ridge_F3"] = {"lam": lam3, "test_cos": float(c3.mean())}
            e["state_plus_rm_ridge"] = {"gamma": GAMMAS[best4[1]], "lam": best4[2], "test_cos": float(c4.mean())}
            base = c1 if c1.mean() >= c2.mean() else c2
            e["F3_gain_over_running_mean"] = doc_bootstrap_ci(c3 - base, doc_test, cfg)
            e["increment_state_beyond_rm"] = doc_bootstrap_ci(c4 - c2, doc_test, cfg)
            res[tl][k] = e
    return res


# ===================================================================================== X3: linear dynamics
def _eig_summary(A: torch.Tensor) -> dict:
    w = torch.linalg.eigvals(A.double().cpu())
    a = w.abs().numpy()
    return {"abs_quantiles": {q: float(np.quantile(a, q)) for q in (0.1, 0.5, 0.9, 0.99)},
            "frac_abs_gt_0.9": float((a > 0.9).mean()), "frac_imag_gt_0.05": float((w.imag.abs().numpy() > 0.05).mean()),
            "top5_abs": [float(x) for x in np.sort(a)[::-1][:5]]}


def _fit_A(z0, zk, lams, z0v, zkv):
    B, lam, _ = ridge_fit(z0, zk, lams, z0v, zkv, score="r2")
    return B.T, lam  # z_{t+k} ~ A z_t  with  A = B^T


def fit_x3(cfg: dict, model_id: str, tfs, n_boot: int = 200) -> dict:
    out = dyn_dir(cfg, model_id)
    TL = cfg["probes"]["f3_target_layers"]
    lams = cfg["probes"]["l2"]
    doc = {s: np.load(out / f"doc_{s}.npy") for s in ("train", "val", "test")}
    rng = X.rng_for(cfg["e1_seed"], f"x3/{model_id}")
    res = {}
    for li, tl in enumerate(TL):
        lam_sqrt = tfs[tl]["eigvals"][:256].clamp(min=0).sqrt().float().cuda()
        Z = {s: {k: _load(out, "z", s, li, OFFSETS.index(k)) for k in [0] + HORIZONS} for s in ("train", "val", "test")}
        ent = {"whitened": {}, "raw_pca256": {}}
        for coords in ("whitened", "raw_pca256"):
            f = (lambda z: z) if coords == "whitened" else (lambda z: z * lam_sqrt)
            A = {}
            for k in HORIZONS:
                A[k], lam = _fit_A(f(Z["train"][0]), f(Z["train"][k]), lams, f(Z["val"][0]), f(Z["val"][k]))
            J = A[1] - torch.eye(256, device="cuda")
            e = {"rho": rotational_share(J), "rho_A1": rotational_share(A[1]), "eig_A1": _eig_summary(A[1]),
                 "markov": {k: float((A[k] - torch.linalg.matrix_power(A[1], k)).norm() / A[k].norm())
                            for k in HORIZONS[1:]}}
            if coords == "whitened":
                # CI of rho over training documents by half-sampling without replacement (a ridge operator is not a
                # per-position mean: resampling with replacement duplicates positions and biases it, cf. D-036)
                ud = np.unique(doc["train"])
                rows = {u: np.flatnonzero(doc["train"] == u) for u in ud}
                rhos, rhos_a = [], []
                for _ in range(n_boot):
                    idx = torch.from_numpy(np.concatenate([rows[u] for u in rng.choice(ud, size=len(ud) // 2,
                                                                                        replace=False)])).cuda()
                    B, _, _ = ridge_fit(Z["train"][0][idx], Z["train"][1][idx], [lam])
                    rhos.append(rotational_share(B.T - torch.eye(256, device="cuda")))
                    rhos_a.append(rotational_share(B.T))
                dev, dev_a = np.array(rhos) - np.mean(rhos), np.array(rhos_a) - np.mean(rhos_a)
                e["rho_ci95"] = [e["rho"] + float(np.percentile(dev, 2.5)), e["rho"] + float(np.percentile(dev, 97.5))]
                e["rho_A1_ci95"] = [e["rho_A1"] + float(np.percentile(dev_a, 2.5)),
                                    e["rho_A1"] + float(np.percentile(dev_a, 97.5))]
                e["rho_ci_method"] = "half-sampling of training documents without replacement"
                # control (a): shuffled pairs (z_t with z_{t+1} of another document)
                perm = rng.permutation(len(doc["train"]))
                same = doc["train"][perm] == doc["train"]
                perm[same] = np.roll(perm[same], 1)
                As, _ = _fit_A(Z["train"][0], Z["train"][1][torch.from_numpy(perm).cuda()], lams, Z["val"][0], Z["val"][1])
                e["control_shuffled"] = {"rho": rotational_share(As - torch.eye(256, device="cuda")),
                                         "rho_A1": rotational_share(As), "eig_A1": _eig_summary(As)}
                e["band"] = ("gradient-like" if e["rho_ci95"][1] <= 0.35 else
                             "rotational" if e["rho_ci95"][0] >= 0.6 else "mixed")
                e["band_ci_excludes_shuffled"] = not (e["rho_ci95"][0] <= e["control_shuffled"]["rho"] <= e["rho_ci95"][1])
                # slow-context share of F3 (k = 8, 16): persistent eigen-subspace of A_1 (|lambda| > 0.9)
                w, V = torch.linalg.eig(A[1].double().cpu())
                slow = w.abs() > 0.9
                Vinv = torch.linalg.inv(V)
                share = {}
                for k in (8, 16):
                    zt = Z["test"][0].double().cpu().to(torch.complex128)
                    c = zt @ Vinv.T  # coefficients in the eigenbasis
                    z_slow = (c * slow.to(c.dtype)) @ V.T
                    z_fast = zt - z_slow
                    yk = pca_from_r4(Z["test"][k], lam_sqrt)
                    y0 = pca_from_r4(Z["test"][0], lam_sqrt)
                    cp = Fn.cosine_similarity(y0, yk, dim=-1)

                    def gain(zin):
                        p = (zin.real.float().cuda() @ A[k].T) * lam_sqrt
                        return float((Fn.cosine_similarity(p, yk, dim=-1) - cp).mean())

                    g_all = gain(zt)
                    if int(slow.sum()) == 0:  # no persistent modes: the split is undefined (not a zero gain)
                        share[k] = {"gain_full": g_all, "gain_slow_subspace": None, "gain_complement": g_all,
                                    "n_persistent_modes": 0, "slow_share": None}
                        continue
                    g_slow, g_fast = gain(z_slow), gain(z_fast)
                    share[k] = {"gain_full": g_all, "gain_slow_subspace": g_slow, "gain_complement": g_fast,
                                "n_persistent_modes": int(slow.sum()),
                                "slow_share": g_slow / g_all if g_all > 0 else None}
                e["slow_context_share"] = share
            ent[coords] = e
        res[tl] = ent
    g = torch.Generator().manual_seed(cfg["e1_seed"])
    rand = [rotational_share(torch.randn(256, 256, generator=g, dtype=torch.float64)) for _ in range(20)]
    return {"layers": res, "control_random_gaussian_rho": {"mean": float(np.mean(rand)), "sd": float(np.std(rand))},
            "x3_ci": "half-sampling v2"}


def run(cfg: dict, model_id: str, x2: bool, x3: bool, keep: bool, redo_x3: bool = False) -> dict:
    """Extract (if needed) and fit X1 (always), X2 / X3 (as requested) for one model -> <cache>/<model>/dynamics.json."""
    t0 = time.time()
    root = Path(cfg["cache_dir"]) / model_id
    tfs = torch.load(root / "transforms.pt", weights_only=False)
    out = dyn_dir(cfg, model_id)
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else None
    if meta is None or (x2 and not meta.get("gammas")):
        model = X.load_model(cfg, model_id)
        extract(cfg, model_id, model, tfs, X.probe_sets(cfg), with_rm=x2)
        del model
        torch.cuda.empty_cache()
    path = root / "dynamics.json"
    res = json.loads(path.read_text()) if path.exists() else {"model": model_id}
    torch.backends.cuda.matmul.allow_tf32 = False
    if "x1_f3" not in res:
        res["x1_f3"] = fit_x1(cfg, model_id, tfs)
    if x2 and "x2_running_mean" not in res:
        res["x2_running_mean"] = fit_x2(cfg, model_id, tfs)
    if x3 and redo_x3:
        res.pop("x3_linear_dynamics", None)
    if x3 and "x3_linear_dynamics" not in res:
        res["x3_linear_dynamics"] = fit_x3(cfg, model_id, tfs)
    from tcelm.utils import atomic_write_json, env_fingerprint

    res["seconds_last"] = round(time.time() - t0, 1)
    res["provenance"] = env_fingerprint()
    atomic_write_json(path, res)
    if not keep:
        import shutil

        shutil.rmtree(out)
    return res
