"""Kernel checks K-1 / K-1b, K-2 and K-3 (docs/prereg/kernel_checks.md; TASK_kernel_checks_2026-12-07).

  python -m tcelm.analysis.kernel_checks k1 <model> <layers>    -> analysis_cache/kernel/<model>/k1_L<l>.json
  python -m tcelm.analysis.kernel_checks k2                      -> analysis_cache/kernel/k2/{states_L<l>.pt, k2.json}
  python -m tcelm.analysis.kernel_checks k3 <depth|train>        -> analysis_cache/kernel/k3_<part>.json
  python -m tcelm.analysis.kernel_checks k1p <model> <layers>   -> analysis_cache/kernel/<model>/k1p_L<l>.json (amd. 3)
  python -m tcelm.analysis.kernel_checks k3m <m1,m2,...>         -> analysis_cache/kernel/k3_depth_<model>.json (amd. 3)
  python -m tcelm.analysis.kernel_checks k1plin <model> <layers> -> analysis_cache/kernel/<model>/k1p_lin_L<l>.json (amd. 4)

K-1 (per model and layer): whitened PCA-256 refitted on the probe_id train documents (positions t >= 1); positions
32 <= t <= 495; one pass per (sigma, D) accumulates the moments of X = [z_t | m_t | phi(z_t) | muphi_t] against every
target (raw z_{t+k}, the R2-A block target, A1's residual target, and the shuffled-document controls); readouts by
tcelm.analysis.kernel.ridge_path. sigma in {0.5, 1, 2} x the median pairwise distance (D = 4,096, chosen by validation
R^2 of [phi; muphi] averaged over the raw targets), then the chosen sigma at D = 8,192 (stability).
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
from tcelm.analysis import kernel as K

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

GAMMA = 0.95
N7_GAMMAS = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99]
T0, T1 = 32, 496  # positions t in [T0, T1): t + 16 <= 511
HZ = [1, 2, 4, 8, 16]
RES_K = [1, 4, 8, 16]
SIGMA_MULT = [0.5, 1.0, 2.0]
D_MAIN, D_CHECK = 4096, 8192
STAB_TOL = 0.002
SPLITS = ("train", "val", "test")
DZ = 256


def out_root(cfg) -> Path:
    return Path(cfg["cache_dir"]).parent / "kernel"


# ===================================================================================== K-1 coordinates
@torch.no_grad()
def k1_coords(cfg: dict, model_id: str, layers: list[int]) -> dict:
    """z [2000, 512, 256] (FP16, CPU) per layer: R4 refitted on the train documents' states (t >= 1). Cached."""
    from tcelm.analysis.representations import affine, fit_layer
    from tcelm.analysis.stats import Moments

    root = out_root(cfg) / model_id
    root.mkdir(parents=True, exist_ok=True)
    paths = {l: root / f"z_L{l}.pt" for l in layers}
    if all(p.exists() for p in paths.values()):
        return {l: torch.load(p, weights_only=True) for l, p in paths.items()}
    ps = X.probe_sets(cfg)
    toks = ps["pid_tokens"]
    split = np.asarray(ps["pid_probe_split"]).astype(str)
    tr_idx = np.flatnonzero(split == "train")
    model = X.load_model(cfg, model_id)
    d = model.cfg.d_model
    mom = {l: Moments(d) for l in layers}
    for _, tok in X.doc_batches(toks, tr_idx, 32):
        h = X.forward_states(model, tok, layers=layers)[:, 1:]
        for i, l in enumerate(layers):
            mom[l].add(h[:, :, i].reshape(-1, d))
    fits = {l: fit_layer(mom[l], rand_seed=0) for l in layers}
    r4 = {l: [t.to("cuda", torch.float32) for t in affine(fits[l], "R4", "cuda")] for l in layers}
    Z = {l: [] for l in layers}
    for s in range(0, len(toks), 32):
        h = X.forward_states(model, torch.from_numpy(toks[s:s + 32].astype(np.int64)), layers=layers).float()
        for i, l in enumerate(layers):
            shift, T = r4[l]
            Z[l].append(((h[:, :, i] - shift) @ T).half().cpu())
    del model
    torch.cuda.empty_cache()
    out = {}
    for l in layers:
        out[l] = torch.cat(Z[l])
        torch.save(out[l], paths[l])
        lam = fits[l]["eigvals"]
        (root / f"r4_L{l}.json").write_text(json.dumps({
            "n_train_docs": int(len(tr_idx)), "positions": "t >= 1", "eig_top": float(lam[0]),
            "eig_256": float(lam[255]), "var_share_256": float(lam[:256].sum() / lam.sum())}))
    return out


# ===================================================================================== K-1 targets and moments
def target_groups() -> list[str]:
    g = [f"raw{k}" for k in HZ] + ["block"] + [f"res{k}" for k in RES_K]
    return g + [f"shuf_raw{k}" for k in HZ] + ["shuf_block"]


GROUPS = target_groups()


def build_targets(z: torch.Tensor, m: torch.Tensor, mu_doc: torch.Tensor, zs: torch.Tensor, ms: torch.Tensor):
    """z, m [b, 512, 256] of the chunk's documents, mu_doc [b, 256], zs / ms the same of the shuffled partners.
    Returns Y [b * (T1 - T0), 16 * 256] in GROUPS order (document-major rows)."""
    t = torch.arange(T0, T1, device=z.device)
    cs = torch.cumsum(z, 1)
    css = torch.cumsum(zs, 1)
    blk = (cs[:, t + 16] - cs[:, t]) / 16 - m[:, t]
    blks = (css[:, t + 16] - css[:, t]) / 16 - ms[:, t]
    parts = [z[:, t + k] for k in HZ] + [blk] + [z[:, t + k] - mu_doc[:, None] for k in RES_K]
    parts += [zs[:, t + k] for k in HZ] + [blks]
    return torch.cat(parts, -1).reshape(-1, len(GROUPS) * DZ)


def k1_pass(z_all: torch.Tensor, m_all: torch.Tensor, idx: dict, pi: dict, sigma: float, D: int,
            batch_docs: int = 32) -> dict:
    """One pass: SplitMoments per split of X = [z | m | phi | muphi] (p = 512 + 2D) against build_targets."""
    W, b = K.rff_params(DZ, D, device="cuda")
    M = K.ema_matrix(z_all.shape[1], GAMMA, "cuda")
    p, q = 2 * DZ + 2 * D, len(GROUPS) * DZ
    moms, shift = {}, None
    mu_doc_all = z_all.mean(1)
    for s in SPLITS:
        docs = idx[s]
        for c in range(0, len(docs), batch_docs):
            d = docs[c:c + batch_docs]
            ds = pi[s][c:c + batch_docs]
            z, m = z_all[d], m_all[d]
            phi = K.rff(z, W, b, sigma)
            mphi = K.ema(phi, GAMMA, M)
            sl = slice(T0, T1)
            Xc = torch.cat([z[:, sl], m[:, sl], phi[:, sl], mphi[:, sl]], -1).reshape(-1, p)
            del phi, mphi
            Yc = build_targets(z, m, mu_doc_all[d], z_all[ds], m_all[ds])
            if shift is None:
                shift = (Xc.mean(0), Yc.mean(0))
                moms = {sp: K.SplitMoments(p, q, shift[0], shift[1]) for sp in SPLITS}
            moms[s].add(Xc, Yc)
            del Xc, Yc
    return moms


def feature_sets(D: int) -> dict:
    """name -> list of blocks (column index tensors of X = [z | m | phi | muphi]); each block gets one scale factor."""
    z = torch.arange(0, DZ)
    m = torch.arange(DZ, 2 * DZ)
    phi = torch.arange(2 * DZ, 2 * DZ + D)
    mphi = torch.arange(2 * DZ + D, 2 * DZ + 2 * D)
    return {"m": [m], "z": [z], "zm": [z, m], "mphi": [mphi], "phi": [phi], "phimphi": [phi, mphi],
            "zmmphi": [z, m, mphi]}


def _cols_blocks(blocks: list) -> tuple[torch.Tensor, list]:
    cols = torch.cat(blocks)
    off = np.cumsum([0] + [len(b) for b in blocks])
    return cols, [torch.arange(off[i], off[i + 1]) for i in range(len(blocks))]


def k1_eval(moms: dict, D: int) -> dict:
    groups = {g: torch.arange(i * DZ, (i + 1) * DZ) for i, g in enumerate(GROUPS)}
    res = {}
    for name, blocks in feature_sets(D).items():
        cols, rel = _cols_blocks(blocks)
        res[name] = K.ridge_path(moms["train"], moms["val"], moms["test"], cols, groups, blocks=rel)
    return res


def increments(res: dict) -> dict:
    """Delta_lin, Delta_ker and G per target group (test R^2)."""
    r = lambda s, g: res[s][g]["test_r2"]
    out = {}
    for g in GROUPS:
        out[g] = {"d_lin": r("zm", g) - r("m", g), "d_ker": r("phimphi", g) - r("mphi", g),
                  "G": r("zmmphi", g) - r("zm", g)}
    return out


def sel_score(res: dict) -> float:
    """sigma choice: validation R^2 of [phi; muphi], mean over the raw targets."""
    return float(np.mean([res["phimphi"][f"raw{k}"]["val_r2"] for k in HZ]))


def k1_linear_grid(z_all: torch.Tensor, idx: dict, batch_docs: int = 64) -> dict:
    """Descriptive: Delta_lin with gamma chosen on validation from N7's grid (by the m_gamma-only readout)."""
    Ms = [K.ema_matrix(z_all.shape[1], g, "cuda") for g in N7_GAMMAS]
    p = DZ * (1 + len(N7_GAMMAS))
    tg = [f"raw{k}" for k in HZ] + ["block"] + [f"res{k}" for k in RES_K]
    q = len(tg) * DZ
    mu_doc_all = z_all.mean(1)
    moms, shift = {}, None
    for s in SPLITS:
        docs = idx[s]
        for c in range(0, len(docs), batch_docs):
            d = docs[c:c + batch_docs]
            z = z_all[d]
            ms = [K.ema(z, g, M) for g, M in zip(N7_GAMMAS, Ms)]
            m95 = ms[N7_GAMMAS.index(GAMMA)]
            Xc = torch.cat([z[:, T0:T1]] + [mm[:, T0:T1] for mm in ms], -1).reshape(-1, p)
            Yc = build_targets(z, m95, mu_doc_all[d], z, m95)[:, :q]
            if shift is None:
                shift = (Xc.mean(0), Yc.mean(0))
                moms = {sp: K.SplitMoments(p, q, shift[0], shift[1]) for sp in SPLITS}
            moms[s].add(Xc, Yc)
    groups = {g: torch.arange(i * DZ, (i + 1) * DZ) for i, g in enumerate(tg)}
    zc = torch.arange(DZ)
    per_g = {}
    for j, g in enumerate(N7_GAMMAS):
        mc = torch.arange(DZ * (1 + j), DZ * (2 + j))
        cols, rel = _cols_blocks([zc, mc])
        per_g[g] = {"m": K.ridge_path(moms["train"], moms["val"], moms["test"], mc, groups, blocks=[torch.arange(DZ)]),
                    "zm": K.ridge_path(moms["train"], moms["val"], moms["test"], cols, groups, blocks=rel)}
    out = {}
    for t in tg:
        gbest = max(N7_GAMMAS, key=lambda g: per_g[g]["m"][t]["val_r2"])
        out[t] = {"gamma": gbest, "r2_m": per_g[gbest]["m"][t]["test_r2"], "r2_zm": per_g[gbest]["zm"][t]["test_r2"],
                  "d_lin": per_g[gbest]["zm"][t]["test_r2"] - per_g[gbest]["m"][t]["test_r2"]}
    return out


def _slim(res: dict) -> dict:
    return {s: {g: {k: v for k, v in e.items()} for g, e in gr.items()} for s, gr in res.items()}


@torch.no_grad()
def k1_layer(cfg: dict, model_id: str, layer: int, z16: torch.Tensor) -> dict:
    t0 = time.time()
    ps = X.probe_sets(cfg)
    split = np.asarray(ps["pid_probe_split"]).astype(str)
    idx = {s: np.flatnonzero(split == s) for s in SPLITS}
    pi = {s: idx[s][K.derangement(len(idx[s]), seed=K.RFF_SEED + i)] for i, s in enumerate(SPLITS)}
    z_all = z16.to("cuda", torch.float32)
    m_all = K.ema(z_all, GAMMA)
    g = torch.Generator().manual_seed(K.RFF_SEED)
    tr = idx["train"]
    rows = torch.randint(0, len(tr), (20000,), generator=g)
    pos = torch.randint(T0, T1, (20000,), generator=g)
    sample = z_all[torch.as_tensor(tr)[rows], pos]
    sig_med = K.median_pairwise_distance(sample)
    out = {"model": model_id, "layer": layer, "sigma_med": sig_med, "D_main": D_MAIN, "D_check": D_CHECK,
           "positions": [T0, T1 - 1], "n_docs": {s: int(len(idx[s])) for s in SPLITS}, "by_sigma": {}}
    best = None
    for mult in SIGMA_MULT:
        ts = time.time()
        res = k1_eval(k1_pass(z_all, m_all, idx, pi, mult * sig_med, D_MAIN), D_MAIN)
        sc = sel_score(res)
        out["by_sigma"][str(mult)] = {"sigma": mult * sig_med, "sel_val_r2": sc, "readouts": _slim(res),
                                      "increments": increments(res), "seconds": round(time.time() - ts, 1)}
        print(f"{model_id} L{layer} sigma x{mult}: sel {sc:.4f} "
              f"d_ker4 {increments(res)['raw4']['d_ker']:+.4f} d_lin4 {increments(res)['raw4']['d_lin']:+.4f} "
              f"({time.time() - ts:.0f} s)", flush=True)
        if best is None or sc > best[0]:
            best = (sc, mult, res)
    _, mult, res4 = best
    out["sigma_mult"] = mult
    ts = time.time()
    res8 = k1_eval(k1_pass(z_all, m_all, idx, pi, mult * sig_med, D_CHECK), D_CHECK)
    inc4, inc8 = increments(res4), increments(res8)
    tg = [f"raw{k}" for k in HZ] + ["block"]
    change = max(abs(inc8[t][key] - inc4[t][key]) for t in tg for key in ("d_ker", "G"))
    out["check"] = {"readouts": _slim(res8), "increments": inc8, "max_change": change,
                    "converged": bool(change < STAB_TOL), "seconds": round(time.time() - ts, 1)}
    final_res, final_inc = (res4, inc4) if change < STAB_TOL else (res8, inc8)
    out["final"] = {"D": D_MAIN if change < STAB_TOL else D_CHECK, "increments": final_inc,
                    "r2": {s: {g: final_res[s][g]["test_r2"] for g in GROUPS} for s in final_res}}
    out["shuffle_control"] = {g: final_res["phimphi"][g]["test_r2"] for g in GROUPS if g.startswith("shuf_")}
    out["shuffle_ok"] = bool(max(out["shuffle_control"].values()) < 0.005)
    out["linear_gamma_grid"] = k1_linear_grid(z_all, idx)
    out["seconds"] = round(time.time() - t0, 1)
    print(f"{model_id} L{layer}: D {out['final']['D']} change {change:.4f} shuffle max "
          f"{max(out['shuffle_control'].values()):.4f} ({out['seconds']:.0f} s)", flush=True)
    return out


def k1(cfg: dict, model_id: str, layers: list[int]) -> None:
    from tcelm.utils import env_fingerprint

    root = out_root(cfg) / model_id
    todo = [l for l in layers if not (root / f"k1_L{l}.json").exists()]
    if not todo:
        return print(f"skip {model_id} {layers}")
    Z = k1_coords(cfg, model_id, layers)
    for l in todo:
        r = k1_layer(cfg, model_id, l, Z[l])
        r["provenance"] = env_fingerprint()
        (root / f"k1_L{l}.json").write_text(json.dumps(r, indent=1))
        torch.cuda.empty_cache()


# ===================================================================================== K-1' (amendment 3)
K1P_RES = [1, 4, 8]
K1P_GROUPS = [f"res{k}" for k in K1P_RES] + ["block"] + [f"shuf_res{k}" for k in K1P_RES] + ["shuf_block"]
K1P_REAL = K1P_GROUPS[:4]
K1P_D = 8192
MLP_WIDTH, MLP_LR, MLP_BS, MLP_EPOCHS, MLP_PATIENCE, MLP_SEEDS = 1024, 1e-3, 4096, 30, 3, (0, 1, 2)


def build_targets_p(z, mu_doc, m95, zs, mu_docs, m95s) -> torch.Tensor:
    """K-1' targets in K1P_GROUPS order: residual e_{t+k} = z_{t+k} - mu_doc (k in K1P_RES), the block target
    mean(z_{t+1..t+16}) - m95_t, and the same for the shuffled partners (zs, mu_docs, m95s).
    z, m95 [b, 512, 256], mu_doc [b, 256] -> [b * (T1 - T0), 8 * 256] (document-major rows)."""
    t = torch.arange(T0, T1, device=z.device)
    cs, css = torch.cumsum(z, 1), torch.cumsum(zs, 1)
    blk = (cs[:, t + 16] - cs[:, t]) / 16 - m95[:, t]
    blks = (css[:, t + 16] - css[:, t]) / 16 - m95s[:, t]
    parts = [z[:, t + k] - mu_doc[:, None] for k in K1P_RES] + [blk]
    parts += [zs[:, t + k] - mu_docs[:, None] for k in K1P_RES] + [blks]
    return torch.cat(parts, -1).reshape(-1, len(K1P_GROUPS) * DZ)


def _k1p_targets(z_all, m95_all, mu_doc_all, docs, partners):
    return build_targets_p(z_all[docs], mu_doc_all[docs], m95_all[docs], z_all[partners], mu_doc_all[partners],
                           m95_all[partners])


def choose_gamma(val_r2: dict, targets=K1P_REAL) -> dict:
    """val_r2: {gamma: {target: validation R^2 of the history-only readout}} -> {target: gamma}, ties to the first
    gamma in N7's order; every shuffled target takes its real target's gamma."""
    out = {t: max(N7_GAMMAS, key=lambda g: (val_r2[g][t], -N7_GAMMAS.index(g))) for t in targets}
    out.update({f"shuf_{t}": out[t] for t in targets})
    return out


def k1p_linear(z_all, m95_all, mu_doc_all, idx, pi, batch_docs=64) -> dict:
    """(i) Linear: one pass with X = [z | m_gamma for N7's grid]; gamma_lin per target by the m-only validation R^2."""
    Ms = {g: K.ema_matrix(z_all.shape[1], g, "cuda") for g in N7_GAMMAS}
    p, q = DZ * (1 + len(N7_GAMMAS)), len(K1P_GROUPS) * DZ
    moms, shift = {}, None
    for s in SPLITS:
        for c in range(0, len(idx[s]), batch_docs):
            d, ds = idx[s][c:c + batch_docs], pi[s][c:c + batch_docs]
            z = z_all[d]
            Xc = torch.cat([z[:, T0:T1]] + [K.ema(z, g, Ms[g])[:, T0:T1] for g in N7_GAMMAS], -1).reshape(-1, p)
            Yc = _k1p_targets(z_all, m95_all, mu_doc_all, d, ds)
            if shift is None:
                shift = (Xc.mean(0), Yc.mean(0))
                moms = {sp: K.SplitMoments(p, q, shift[0], shift[1]) for sp in SPLITS}
            moms[s].add(Xc, Yc)
    groups = {g: torch.arange(i * DZ, (i + 1) * DZ) for i, g in enumerate(K1P_GROUPS)}
    zc = torch.arange(DZ)
    per_g = {}
    for j, g in enumerate(N7_GAMMAS):
        mc = torch.arange(DZ * (1 + j), DZ * (2 + j))
        cols, rel = _cols_blocks([zc, mc])
        per_g[g] = {"m": K.ridge_path(moms["train"], moms["val"], moms["test"], mc, groups, blocks=[torch.arange(DZ)]),
                    "zm": K.ridge_path(moms["train"], moms["val"], moms["test"], cols, groups, blocks=rel)}
    gam = choose_gamma({g: {t: per_g[g]["m"][t]["val_r2"] for t in K1P_REAL} for g in N7_GAMMAS})
    out = {"gamma": gam, "by_gamma_val_m": {str(g): {t: per_g[g]["m"][t]["val_r2"] for t in K1P_REAL} for g in N7_GAMMAS}}
    out["r2"] = {t: {"m": per_g[gam[t]]["m"][t]["test_r2"], "zm": per_g[gam[t]]["zm"][t]["test_r2"]} for t in K1P_GROUPS}
    out["d_lin"] = {t: out["r2"][t]["zm"] - out["r2"][t]["m"] for t in K1P_GROUPS}
    out["by_gamma_test"] = {str(g): {t: {"m": per_g[g]["m"][t]["test_r2"], "zm": per_g[g]["zm"][t]["test_r2"]}
                                     for t in K1P_GROUPS} for g in N7_GAMMAS}  # amendment 4 (descriptive)
    return out


def k1p_rff(z_all, m95_all, mu_doc_all, idx, pi, sigma: float, batch_docs=32) -> dict:
    """(ii) RFF, D = 8,192 at K-1's sigma. Selection pass (train, val): one SplitMoments per gamma of X = muphi_gamma;
    gamma_ker per target by the muphi-only validation R^2. Then one pass per distinct chosen gamma with
    X = [phi | muphi_gamma] on all splits; readouts muphi and [phi; muphi]."""
    W, b = K.rff_params(DZ, K1P_D, device="cuda")
    Ms = {g: K.ema_matrix(z_all.shape[1], g, "cuda") for g in N7_GAMMAS}
    q = len(K1P_GROUPS) * DZ
    groups = {g: torch.arange(i * DZ, (i + 1) * DZ) for i, g in enumerate(K1P_GROUPS)}
    real = {g: groups[g] for g in K1P_REAL}
    sel, shift = {}, {}
    for s in ("train", "val"):
        for c in range(0, len(idx[s]), batch_docs):
            d, ds = idx[s][c:c + batch_docs], pi[s][c:c + batch_docs]
            phi = K.rff(z_all[d], W, b, sigma)
            Yc = _k1p_targets(z_all, m95_all, mu_doc_all, d, ds)
            for g in N7_GAMMAS:
                Xc = K.ema(phi, g, Ms[g])[:, T0:T1].reshape(-1, K1P_D)
                if g not in sel:
                    shift[g] = (Xc.mean(0), Yc.mean(0))
                    sel[g] = {sp: K.SplitMoments(K1P_D, q, *shift[g]) for sp in ("train", "val")}
                sel[g][s].add(Xc, Yc)
                del Xc
            del phi
    val = {}
    allc = torch.arange(K1P_D)
    for g in N7_GAMMAS:
        r = K.ridge_path(sel[g]["train"], sel[g]["val"], sel[g]["val"], allc, real, blocks=[allc])
        val[g] = {t: r[t]["val_r2"] for t in K1P_REAL}
        del sel[g]
        torch.cuda.empty_cache()
    gam = choose_gamma(val)
    out = {"sigma": sigma, "D": K1P_D, "gamma": gam, "by_gamma_val_mphi": {str(g): val[g] for g in N7_GAMMAS},
           "r2": {}, "lam_rel": {}}
    for g in sorted({gam[t] for t in K1P_REAL}):
        moms, sh = {}, None
        for s in SPLITS:
            for c in range(0, len(idx[s]), batch_docs):
                d, ds = idx[s][c:c + batch_docs], pi[s][c:c + batch_docs]
                phi = K.rff(z_all[d], W, b, sigma)
                Xc = torch.cat([phi[:, T0:T1], K.ema(phi, g, Ms[g])[:, T0:T1]], -1).reshape(-1, 2 * K1P_D)
                del phi
                Yc = _k1p_targets(z_all, m95_all, mu_doc_all, d, ds)
                if sh is None:
                    sh = (Xc.mean(0), Yc.mean(0))
                    moms = {sp: K.SplitMoments(2 * K1P_D, q, *sh) for sp in SPLITS}
                moms[s].add(Xc, Yc)
                del Xc
        mine = [t for t in K1P_GROUPS if gam[t] == g]
        gsel = {t: groups[t] for t in mine}
        phic, mphic = torch.arange(K1P_D), torch.arange(K1P_D, 2 * K1P_D)
        r_m = K.ridge_path(moms["train"], moms["val"], moms["test"], mphic, gsel, blocks=[torch.arange(K1P_D)])
        cols, rel = _cols_blocks([phic, mphic])
        r_f = K.ridge_path(moms["train"], moms["val"], moms["test"], cols, gsel, blocks=rel)
        for t in mine:
            out["r2"][t] = {"mphi": r_m[t]["test_r2"], "phimphi": r_f[t]["test_r2"]}
            out["lam_rel"][t] = {"mphi": r_m[t]["lam_rel"], "phimphi": r_f[t]["lam_rel"]}
        del moms
        torch.cuda.empty_cache()
    out["d_rff"] = {t: out["r2"][t]["phimphi"] - out["r2"][t]["mphi"] for t in K1P_GROUPS}
    return out


def _r2(pred_fn, X: torch.Tensor, Y: torch.Tensor, bs: int = 32768) -> float:
    """Variance-weighted R^2 = 1 - sum SSE / sum SST, SST about this split's own mean (float64 sums)."""
    sse = 0.0
    for i in range(0, X.shape[0], bs):
        sse += float(((pred_fn(X[i:i + bs]) - Y[i:i + bs]).double() ** 2).sum())
    sst = float(((Y.double() - Y.double().mean(0)) ** 2).sum())
    return 1.0 - sse / sst


def mlp_fit(Xtr, Ytr, Xva, Yva, Xte, Yte, seeds=MLP_SEEDS, width=MLP_WIDTH, lr=MLP_LR, bs=MLP_BS,
            max_epochs=MLP_EPOCHS, patience=MLP_PATIENCE) -> dict:
    """(iii) One-hidden-layer GELU MLP readout (amendment 3): AdamW, MSE summed over output dimensions, early stopping on
    validation R^2 (patience), best-validation weights; restarts over `seeds`, the best on validation reported.
    Inputs and targets are used as given (standardize / centre them first). Returns test R^2 and every restart."""
    import copy

    import torch.nn as nn

    dev = Xtr.device
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        runs = []
        for seed in seeds:
            torch.manual_seed(seed)
            gen = torch.Generator(device=dev).manual_seed(seed)
            net = nn.Sequential(nn.Linear(Xtr.shape[1], width), nn.GELU(), nn.Linear(width, Ytr.shape[1])).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
            best_v, best_state, best_ep, bad, ep = -float("inf"), None, -1, 0, 0
            for ep in range(max_epochs):
                net.train()
                perm = torch.randperm(Xtr.shape[0], device=dev, generator=gen)
                for i in range(0, Xtr.shape[0], bs):
                    bi = perm[i:i + bs]
                    loss = ((net(Xtr[bi]) - Ytr[bi]) ** 2).sum(1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v = _r2(net, Xva, Yva)
                if v > best_v:
                    best_v, best_state, best_ep, bad = v, copy.deepcopy(net.state_dict()), ep, 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
            net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                te = _r2(net, Xte, Yte)
            runs.append({"seed": seed, "val_r2": best_v, "test_r2": te, "best_epoch": best_ep, "epochs_run": ep + 1})
            del net, opt, best_state
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    best = max(runs, key=lambda r: r["val_r2"])
    return {"val_r2": best["val_r2"], "test_r2": best["test_r2"], "seed": best["seed"], "restarts": runs}


def _block_std(blocks_tr: list, blocks_other: list) -> list:
    """Centre every block on its train column means and scale it by one factor to unit mean column variance (train)."""
    out = []
    for tr_b, others in zip(blocks_tr, blocks_other):
        mu = tr_b.mean(0)
        sc = float(tr_b.var(0).mean().sqrt())
        out.append([(x - mu) / sc for x in [tr_b] + others])
    return out


def target_rows(z_all, m95_all, mu_doc_all, docs, partners, group: str) -> torch.Tensor:
    """One K-1' target group's rows [len(docs) * (T1 - T0), 256]; the same values as its build_targets_p columns."""
    shuf = group.startswith("shuf_")
    base = group[5:] if shuf else group
    d = partners if shuf else docs
    z = z_all[d]
    t = torch.arange(T0, T1, device=z.device)
    if base == "block":
        cs = torch.cumsum(z, 1)
        y = (cs[:, t + 16] - cs[:, t]) / 16 - m95_all[d][:, t]
    else:
        y = z[:, t + int(base[3:])] - mu_doc_all[d][:, None]
    return y.reshape(-1, DZ)


def k1p_mlp(z_all, m95_all, mu_doc_all, idx, pi, gamma_lin: dict) -> dict:
    """(iii) MLP readouts per target: [z; m_gamma_lin] and m_gamma_lin alone; the shuffled target with [z; m]."""
    rows = lambda a, s: a[idx[s]][:, T0:T1].reshape(-1, a.shape[-1])
    with torch.no_grad():
        zs_ = _block_std([rows(z_all, "train")], [[rows(z_all, "val"), rows(z_all, "test")]])[0]
    out = {"r2": {}, "restarts": {}}
    for g in sorted({gamma_lin[t] for t in K1P_REAL}):
        with torch.no_grad():
            m_all = K.ema(z_all, g)
            mm_ = _block_std([rows(m_all, "train")], [[rows(m_all, "val"), rows(m_all, "test")]])[0]
            del m_all
            full = [torch.cat([a, b_], 1) for a, b_ in zip(zs_, mm_)]
        for t in [t for t in K1P_REAL if gamma_lin[t] == g]:
            for tt in (t, f"shuf_{t}"):
                with torch.no_grad():
                    ys = [target_rows(z_all, m95_all, mu_doc_all, idx[s], pi[s], tt) for s in SPLITS]
                    mu, sc = ys[0].mean(0), float(ys[0].var(0).mean().sqrt())
                    ys = [(y - mu) / sc for y in ys]
                fits = {"zm": mlp_fit(full[0], ys[0], full[1], ys[1], full[2], ys[2])}
                if not tt.startswith("shuf_"):
                    fits["m"] = mlp_fit(mm_[0], ys[0], mm_[1], ys[1], mm_[2], ys[2])
                out["r2"][tt] = {k: v["test_r2"] for k, v in fits.items()}
                out["restarts"][tt] = {k: v["restarts"] for k, v in fits.items()}
                del ys
        del mm_, full
        torch.cuda.empty_cache()
    out["d_mlp"] = {t: out["r2"][t]["zm"] - out["r2"][t]["m"] for t in K1P_REAL}
    return out


def k1p_layer(cfg: dict, model_id: str, layer: int, z16: torch.Tensor) -> dict:
    t0 = time.time()
    ps = X.probe_sets(cfg)
    split = np.asarray(ps["pid_probe_split"]).astype(str)
    idx = {s: np.flatnonzero(split == s) for s in SPLITS}
    pi = {s: idx[s][K.derangement(len(idx[s]), seed=K.RFF_SEED + i)] for i, s in enumerate(SPLITS)}
    k1r = json.loads((out_root(cfg) / model_id / f"k1_L{layer}.json").read_text())
    sigma = k1r["sigma_med"] * k1r["sigma_mult"]
    with torch.no_grad():
        z_all = z16.to("cuda", torch.float32)
        m95_all = K.ema(z_all, GAMMA)
        mu_doc_all = z_all.mean(1)
        out = {"model": model_id, "layer": layer, "positions": [T0, T1 - 1], "sigma": sigma,
               "sigma_mult": k1r["sigma_mult"], "n_docs": {s: int(len(idx[s])) for s in SPLITS}}
        ts = time.time()
        out["linear"] = k1p_linear(z_all, m95_all, mu_doc_all, idx, pi)
        out["linear"]["seconds"] = round(time.time() - ts, 1)
        ts = time.time()
        out["rff"] = k1p_rff(z_all, m95_all, mu_doc_all, idx, pi, sigma)
        out["rff"]["seconds"] = round(time.time() - ts, 1)
        torch.cuda.empty_cache()
    ts = time.time()
    out["mlp"] = k1p_mlp(z_all, m95_all, mu_doc_all, idx, pi, out["linear"]["gamma"])
    out["mlp"]["seconds"] = round(time.time() - ts, 1)
    out["increments"] = {t: {"d_lin": out["linear"]["d_lin"][t], "d_rff": out["rff"]["d_rff"][t],
                             "d_mlp": out["mlp"]["d_mlp"][t]} for t in K1P_REAL}
    out["shuffle_control"] = {"rff": {t: out["rff"]["r2"][t]["phimphi"] for t in K1P_GROUPS if t.startswith("shuf_")},
                              "mlp": {t: out["mlp"]["r2"][t]["zm"] for t in K1P_GROUPS if t.startswith("shuf_")}}
    out["shuffle_ok"] = bool(max(max(v.values()) for v in out["shuffle_control"].values()) < 0.005)
    out["seconds"] = round(time.time() - t0, 1)
    inc = out["increments"]
    print(f"{model_id} L{layer}: " + " ".join(f"{t} lin {inc[t]['d_lin']:+.4f} rff {inc[t]['d_rff']:+.4f} "
                                             f"mlp {inc[t]['d_mlp']:+.4f}" for t in ("res4", "res8"))
          + f" | shuffle ok {out['shuffle_ok']} ({out['seconds']:.0f} s)", flush=True)
    return out


def k1p(cfg: dict, model_id: str, layers: list[int]) -> None:
    from tcelm.utils import env_fingerprint

    root = out_root(cfg) / model_id
    todo = [l for l in layers if not (root / f"k1p_L{l}.json").exists()]
    if not todo:
        return print(f"skip k1p {model_id} {layers}")
    Z = k1_coords(cfg, model_id, todo)
    for l in todo:
        r = k1p_layer(cfg, model_id, l, Z[l])
        r["provenance"] = env_fingerprint()
        (root / f"k1p_L{l}.json").write_text(json.dumps(r, indent=1))
        torch.cuda.empty_cache()
        if not r["shuffle_ok"]:
            raise SystemExit(f"K-1' shuffled control failed at {model_id} L{l}: stop (amendment 3)")

def k1p_lin(cfg: dict, model_id: str, layers: list[int]) -> None:
    """Amendment 4 (post hoc, descriptive): K-1''s linear pass alone, keeping every gamma's test R^2."""
    from tcelm.utils import env_fingerprint

    root = out_root(cfg) / model_id
    todo = [l for l in layers if not (root / f"k1p_lin_L{l}.json").exists()]
    if not todo:
        return print(f"skip k1plin {model_id} {layers}")
    Z = k1_coords(cfg, model_id, todo)
    ps = X.probe_sets(cfg)
    split = np.asarray(ps["pid_probe_split"]).astype(str)
    idx = {s: np.flatnonzero(split == s) for s in SPLITS}
    pi = {s: idx[s][K.derangement(len(idx[s]), seed=K.RFF_SEED + i)] for i, s in enumerate(SPLITS)}
    for l in todo:
        t0 = time.time()
        with torch.no_grad():
            z_all = Z[l].to("cuda", torch.float32)
            r = k1p_linear(z_all, K.ema(z_all, GAMMA), z_all.mean(1), idx, pi)
        r.update(model=model_id, layer=l, seconds=round(time.time() - t0, 1), provenance=env_fingerprint())
        (root / f"k1p_lin_L{l}.json").write_text(json.dumps(r, indent=1))
        print(f"{model_id} L{l}: " + " ".join(f"res8@{g} {v['res8']['zm'] - v['res8']['m']:+.5f}"
                                             for g, v in r["by_gamma_test"].items()), flush=True)
        del z_all
        torch.cuda.empty_cache()


# ===================================================================================== K-2
K2_LAYERS = [4, 8, 12, 16, 20, 24, 28]
K2_N = 2000          # contexts per side in every comparison
K2_REPS = 20         # disjoint A / B draws for the point estimates
K2_BOOT = 500        # bootstrap replicates for the CIs
K2_PARTS = ("full", "slow", "fast")
K2_COMPS = ("floor", "t4", "heldout", "ood")


@torch.no_grad()
def k2_states(cfg: dict) -> None:
    """s0_10B_d states of context + block (E7's forward) at K2_LAYERS, in whitened PCA-256 fitted on the gold block
    states of E7's train split. Saves per layer {split: {owner, kind, block [n, 16, 256] FP16, ctx [n, 256]}}."""
    from tcelm.analysis.representations import affine, fit_layer
    from tcelm.analysis.stats import Moments
    from tcelm.e7 import energy as E

    root = out_root(cfg) / "k2"
    root.mkdir(parents=True, exist_ok=True)
    if all((root / f"states_L{l}.pt").exists() for l in K2_LAYERS):
        return print("skip k2 states")
    t0 = time.time()
    toks, sp = E.pool()
    gold = np.load(E.D / "candidates.npz")["gold"]
    model = X.load_model(cfg, E.PROPOSAL)
    d = model.cfg.d_model
    B = 128

    def run(owner, block, fn):
        for s in range(0, len(owner), B):
            o = E.forward(model, E.sequences(toks, owner[s:s + B], block[s:s + B]), layers=K2_LAYERS)
            n = len(owner[s:s + B])
            fn(s, {l: o.hidden_layers[l].float().view(n, E.SEQ, d) for l in K2_LAYERS})

    tr = np.flatnonzero(sp == "train")
    mom = {l: Moments(d) for l in K2_LAYERS}
    run(tr, gold[tr], lambda s, H: [mom[l].add(H[l][:, E.CTX:].reshape(-1, d)) for l in K2_LAYERS])
    r4 = {}
    for l in K2_LAYERS:
        f = fit_layer(mom[l], rand_seed=0)
        r4[l] = [t.to("cuda", torch.float32) for t in affine(f, "R4", "cuda")]
    print(f"k2 fit on {len(tr)} train gold blocks ({time.time() - t0:.0f} s)", flush=True)
    sets = {}
    cl = E.candidate_list("test")
    keep = np.isin(cl["kind"], ["gold", "t4", "heldout"])
    sets["test"] = {"owner": cl["owner"][keep], "kind": cl["kind"][keep], "block": cl["block"][keep]}
    ood = np.flatnonzero(sp == "ood")
    sets["ood"] = {"owner": ood, "kind": np.array(["gold"] * len(ood)), "block": gold[ood]}
    res = {l: {} for l in K2_LAYERS}
    for name, st in sets.items():
        n = len(st["owner"])
        blk = {l: torch.empty(n, E.BLK, DZ, dtype=torch.float16) for l in K2_LAYERS}
        ctx = {l: torch.empty(n, DZ, dtype=torch.float32) for l in K2_LAYERS}

        def keep_states(s, H):
            for l in K2_LAYERS:
                shift, T = r4[l]
                h = H[l]
                blk[l][s:s + h.shape[0]] = ((h[:, E.CTX:] - shift) @ T).half().cpu()
                ctx[l][s:s + h.shape[0]] = ((h[:, 1:E.CTX].mean(1) - shift) @ T).cpu()
        run(st["owner"], st["block"], keep_states)
        for l in K2_LAYERS:
            res[l][name] = {"owner": torch.as_tensor(st["owner"]), "kind": list(st["kind"]), "block": blk[l],
                            "ctx": ctx[l]}
        print(f"k2 states {name}: {n} sequences ({time.time() - t0:.0f} s)", flush=True)
    for l in K2_LAYERS:
        torch.save(res[l], root / f"states_L{l}.pt")


def _k2_samples(st: dict) -> dict:
    """Per test context (sorted owners): gold, first T4, first held-out block [16, 256] and the context mean; OOD gold."""
    owner, kind = st["test"]["owner"].numpy(), np.asarray(st["test"]["kind"])
    ctxs = np.unique(owner[kind == "gold"])
    first = {}
    for k in ("gold", "t4", "heldout"):
        rows = np.flatnonzero(kind == k)
        o, i = np.unique(owner[rows], return_index=True)
        first[k] = dict(zip(o.tolist(), rows[i].tolist()))
    ok = [c for c in ctxs if c in first["t4"] and c in first["heldout"]]
    sel = {k: torch.as_tensor([first[k][c] for c in ok]) for k in ("gold", "t4", "heldout")}
    out = {k: st["test"]["block"][ix].float() for k, ix in sel.items()}
    out["ctx"] = st["test"]["ctx"][sel["gold"]]
    out["ood"] = st["ood"]["block"].float()
    out["ood_ctx"] = st["ood"]["ctx"]
    out["all_t4"] = st["test"]["block"][torch.as_tensor(np.flatnonzero(kind == "t4"))].float()
    out["all_heldout"] = st["test"]["block"][torch.as_tensor(np.flatnonzero(kind == "heldout"))].float()
    out["all_t4_ctx"] = st["test"]["ctx"][torch.as_tensor(np.flatnonzero(kind == "t4"))]
    out["all_heldout_ctx"] = st["test"]["ctx"][torch.as_tensor(np.flatnonzero(kind == "heldout"))]
    out["n_contexts"] = len(ok)
    return out


def _parts(blk: torch.Tensor, ctx: torch.Tensor) -> dict:
    """blk [n, 16, 256], ctx [n, 256] -> rows per part: full [n*16], slow [n] (block mean - context mean), fast [n*16]."""
    bm = blk.mean(1)
    return {"full": blk.reshape(-1, blk.shape[-1]), "slow": bm - ctx, "fast": (blk - bm[:, None]).reshape(-1, blk.shape[-1])}


def _fit(x: torch.Tensor):
    return K.gaussian_fit(x.to("cuda"))


def _bw_from_fits(fa, fb) -> dict:
    return K.bw2(fa[0].cpu(), fa[1].cpu(), fb[0].cpu(), fb[1].cpu())


def k2_compare(S: dict, A: np.ndarray, B: np.ndarray, O: np.ndarray) -> dict:
    """One replicate: gold(A) vs gold(B) / T4(B) / held-out(B) / OOD gold(O), per part."""
    pa = _parts(S["gold"][A], S["ctx"][A])
    others = {"floor": _parts(S["gold"][B], S["ctx"][B]), "t4": _parts(S["t4"][B], S["ctx"][B]),
              "heldout": _parts(S["heldout"][B], S["ctx"][B]), "ood": _parts(S["ood"][O], S["ood_ctx"][O])}
    out = {}
    for part in K2_PARTS:
        fa = _fit(pa[part])
        out[part] = {c: _bw_from_fits(fa, _fit(others[c][part])) for c in K2_COMPS}
    return out


def k2_layer(st: dict) -> dict:
    S = _k2_samples(st)
    n, n_ood = S["n_contexts"], S["ood"].shape[0]
    reps = []
    for r in range(K2_REPS):
        p = np.random.default_rng(r).permutation(n)
        reps.append(k2_compare(S, p[:K2_N], p[K2_N:2 * K2_N], np.arange(n_ood)[:K2_N]))
    boots = []
    for bi in range(K2_BOOT):
        rng = np.random.default_rng(10_000 + bi)
        p = rng.permutation(n)
        A, B = p[:K2_N], p[K2_N:2 * K2_N]
        boots.append(k2_compare(S, rng.choice(A, K2_N), rng.choice(B, K2_N), rng.choice(n_ood, K2_N)))
    keys = ("bw2", "mean", "bures", "mean_share")
    out = {"n_contexts": n, "n_ood": n_ood, "parts": {}}
    for part in K2_PARTS:
        out["parts"][part] = {}
        for c in K2_COMPS:
            e = {k: float(np.mean([x[part][c][k] for x in reps])) for k in keys}
            e["ci"] = {k: [float(v) for v in np.percentile([x[part][c][k] for x in boots], [2.5, 97.5])] for k in keys}
            out["parts"][part][c] = e
        fl = out["parts"][part]["floor"]["bw2"]
        for c in ("t4", "heldout", "ood"):
            out["parts"][part][c]["ratio_to_floor"] = out["parts"][part][c]["bw2"] / fl
    # descriptive: all generated samples vs all gold blocks (no matched floor)
    allg = _parts(S["gold"], S["ctx"])
    desc = {}
    for c, (b, cx) in {"t4": (S["all_t4"], S["all_t4_ctx"]), "heldout": (S["all_heldout"], S["all_heldout_ctx"]),
                       "ood": (S["ood"], S["ood_ctx"])}.items():
        pb = _parts(b, cx)
        desc[c] = {part: _bw_from_fits(_fit(allg[part]), _fit(pb[part])) for part in K2_PARTS}
        desc[c]["n"] = int(b.shape[0])
    out["all_samples"] = desc
    return out


def k2(cfg: dict) -> None:
    from tcelm.utils import env_fingerprint

    root = out_root(cfg) / "k2"
    if (root / "k2.json").exists():
        return print("skip k2")
    k2_states(cfg)
    res = {"layers": {}, "design": {"n_per_side": K2_N, "reps": K2_REPS, "boot": K2_BOOT}}
    for l in K2_LAYERS:
        t0 = time.time()
        res["layers"][str(l)] = k2_layer(torch.load(root / f"states_L{l}.pt", weights_only=False))
        e = res["layers"][str(l)]["parts"]["full"]
        print(f"k2 L{l}: floor {e['floor']['bw2']:.3f} t4 x{e['t4']['ratio_to_floor']:.2f} "
              f"heldout x{e['heldout']['ratio_to_floor']:.2f} ood x{e['ood']['ratio_to_floor']:.2f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    res["provenance"] = env_fingerprint()
    (root / "k2.json").write_text(json.dumps(res, indent=1))


def k2_excess(boots: list) -> dict:
    """Prereg amendment 2 (post hoc, descriptive): per part and comparison, the bootstrap distribution of the excess over
    the split-half floor within each replicate (BW² - floor BW², and the ratio), which cancels most of the upward bias
    that with-replacement resampling (duplicate contexts) adds to every BW²; plus the replicate percentiles of the raw
    BW², which must equal k2.json's CIs (same seeds, same draws)."""
    pct = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    out = {}
    for part in K2_PARTS:
        fl = np.array([x[part]["floor"]["bw2"] for x in boots])
        out[part] = {"floor_boot_mean": float(fl.mean()), "floor_bw2_ci": pct(fl)}
        for c in ("t4", "heldout", "ood"):
            v = np.array([x[part][c]["bw2"] for x in boots])
            out[part][c] = {"bw2_ci": pct(v), "excess_mean": float((v - fl).mean()), "excess_ci": pct(v - fl),
                            "ratio_ci": pct(v / fl), "share_excess_le0": float(np.mean(v - fl <= 0))}
    return out


def k2_boot(cfg: dict) -> None:
    """Amendment 2: re-run K-2's bootstrap with the same seeds and draws, keeping per-replicate excesses."""
    from tcelm.utils import env_fingerprint

    root = out_root(cfg) / "k2"
    path = root / "k2_excess.json"
    if path.exists():
        return print("skip k2 excess")
    res = {"layers": {}, "design": {"n_per_side": K2_N, "boot": K2_BOOT, "seeds": "10000 + replicate (as k2)"}}
    for l in K2_LAYERS:
        t0 = time.time()
        S = _k2_samples(torch.load(root / f"states_L{l}.pt", weights_only=False))
        n, n_ood = S["n_contexts"], S["ood"].shape[0]
        boots = []
        for bi in range(K2_BOOT):
            rng = np.random.default_rng(10_000 + bi)
            p = rng.permutation(n)
            A, B = p[:K2_N], p[K2_N:2 * K2_N]
            boots.append(k2_compare(S, rng.choice(A, K2_N), rng.choice(B, K2_N), rng.choice(n_ood, K2_N)))
        res["layers"][str(l)] = k2_excess(boots)
        e = res["layers"][str(l)]["full"]
        print(f"k2 excess L{l}: t4 {e['t4']['excess_ci']} heldout {e['heldout']['excess_ci']} "
              f"({time.time() - t0:.0f} s)", flush=True)
    res["provenance"] = env_fingerprint()
    path.write_text(json.dumps(res, indent=1))


# ===================================================================================== K-3
K3_DEPTH_MODELS = ["s0_2.5B_d", "s0_10B_d"]
K3_TRAIN_LAYERS = [16, 24, 28]
K3_TRAIN_GROUPS = {"trunk": ["s0_2.0B_s", "s0_4.0B_s", "s0_8.0B_s"], "decayed": ["s0_2.5B_d", "s0_5B_d", "s0_10B_d"]}


@torch.no_grad()
def k3_moments(cfg: dict, model_id: str, layers: list[int]) -> dict:
    """Moments of RMS-normalized residual states h / rms(h) (raw 1,024-d basis), probe_id, positions t >= 1, for two
    fixed document halves A / B (seed 20261207). Returns {layer: {"A": (n, mean, cov), "B": ..., "all": ...}}."""
    from tcelm.analysis.stats import Moments

    ps = X.probe_sets(cfg)
    toks = ps["pid_tokens"]
    half = np.zeros(len(toks), dtype=bool)
    half[np.random.default_rng(K.RFF_SEED).permutation(len(toks))[:len(toks) // 2]] = True
    model = X.load_model(cfg, model_id)
    d = model.cfg.d_model
    mom = {l: {"A": Moments(d), "B": Moments(d)} for l in layers}
    for s in range(0, len(toks), 32):
        h = X.forward_states(model, torch.from_numpy(toks[s:s + 32].astype(np.int64)), layers=layers)[:, 1:].float()
        h = h * h.pow(2).mean(-1, keepdim=True).clamp(min=1e-12).rsqrt()
        hA = torch.as_tensor(half[s:s + 32], device=h.device)
        for i, l in enumerate(layers):
            mom[l]["A"].add(h[hA, :, i].reshape(-1, d))
            mom[l]["B"].add(h[~hA, :, i].reshape(-1, d))
    del model
    torch.cuda.empty_cache()
    out = {}
    for l in layers:
        e = {}
        for k in ("A", "B"):
            e[k] = (mom[l][k].n, mom[l][k].mean().cpu(), mom[l][k].cov().cpu())
        nA, mA, cA = e["A"]
        nB, mB, cB = e["B"]
        n = nA + nB
        mu = (nA * mA + nB * mB) / n
        cov = (nA * (cA + torch.outer(mA - mu, mA - mu)) + nB * (cB + torch.outer(mB - mu, mB - mu))) / n
        e["all"] = (n, mu, cov)
        out[l] = e
    return out


def k3(cfg: dict, part: str) -> None:
    from tcelm.utils import env_fingerprint

    root = out_root(cfg)
    path = root / f"k3_{part}.json"
    if path.exists():
        return print(f"skip {path}")
    res = {"part": part, "states": "h / rms(h), raw 1,024-d basis; probe_id, t >= 1; floor = document halves"}
    if part == "depth":
        layers = list(range(X.N_LAYERS))
        for m in K3_DEPTH_MODELS:
            mo = k3_moments(cfg, m, layers)
            res[m] = {"adjacent": {f"{l}-{l + 1}": K.bw2(mo[l]["all"][1], mo[l]["all"][2], mo[l + 1]["all"][1],
                                                         mo[l + 1]["all"][2]) for l in layers[:-1]},
                      "floor": {str(l): K.bw2(mo[l]["A"][1], mo[l]["A"][2], mo[l]["B"][1], mo[l]["B"][2])
                                for l in layers},
                      "trace_cov": {str(l): float(torch.trace(mo[l]["all"][2])) for l in layers}}
            print(m, {k: round(v["bw2"], 4) for k, v in res[m]["adjacent"].items()}, flush=True)
    elif part == "train":
        mo = {m: k3_moments(cfg, m, K3_TRAIN_LAYERS) for g in K3_TRAIN_GROUPS.values() for m in g}
        for g, ms in K3_TRAIN_GROUPS.items():
            res[g] = {}
            for l in K3_TRAIN_LAYERS:
                e = {}
                for i in range(len(ms)):
                    for j in range(i + 1, len(ms)):
                        a, b = mo[ms[i]][l]["all"], mo[ms[j]][l]["all"]
                        e[f"{ms[i]}|{ms[j]}"] = K.bw2(a[1], a[2], b[1], b[2])
                e["floor"] = {m: K.bw2(mo[m][l]["A"][1], mo[m][l]["A"][2], mo[m][l]["B"][1], mo[m][l]["B"][2])
                              for m in ms}
                res[g][str(l)] = e
            print(g, json.dumps(res[g])[:400], flush=True)
    else:
        raise SystemExit(f"unknown k3 part {part}")
    res["provenance"] = env_fingerprint()
    path.write_text(json.dumps(res, indent=1))


def k3_models(cfg: dict, models: list[str]) -> None:
    """Amendment 3: K-3's depth profile per model -> k3_depth_<model>.json: adjacent-layer BW² (mean / Bures terms),
    the split-half floor, tr Sigma, and the mean direction's share of the state norm sqrt(1 - tr Sigma / d)."""
    from tcelm.utils import env_fingerprint

    root = out_root(cfg)
    layers = list(range(X.N_LAYERS))
    for m in models:
        path = root / f"k3_depth_{m}.json"
        if path.exists():
            print(f"skip {path}")
            continue
        t0 = time.time()
        mo = k3_moments(cfg, m, layers)
        d = mo[0]["all"][2].shape[0]
        tr = {l: float(torch.trace(mo[l]["all"][2])) for l in layers}
        res = {"model": m, "states": "h / rms(h), raw basis; probe_id, t >= 1; floor = document halves", "d": d,
               "adjacent": {f"{l}-{l + 1}": K.bw2(mo[l]["all"][1], mo[l]["all"][2], mo[l + 1]["all"][1],
                                                  mo[l + 1]["all"][2]) for l in layers[:-1]},
               "floor": {str(l): K.bw2(mo[l]["A"][1], mo[l]["A"][2], mo[l]["B"][1], mo[l]["B"][2]) for l in layers},
               "trace_cov": {str(l): tr[l] for l in layers},
               "mean_norm_share": {str(l): float(max(0.0, 1 - tr[l] / d) ** 0.5) for l in layers},
               "seconds": round(time.time() - t0, 1), "provenance": env_fingerprint()}
        path.write_text(json.dumps(res, indent=1))
        print(m, "final step", round(res["adjacent"]["27-28"]["bw2"], 3), "mean share",
              round(res["adjacent"]["27-28"]["mean_share"], 3), "norm share L28",
              round(res["mean_norm_share"]["28"], 3), f"({res['seconds']:.0f} s)", flush=True)


if __name__ == "__main__":
    cfg = X.load_cfg()
    cmd = sys.argv[1]
    if cmd == "k1":
        k1(cfg, sys.argv[2], [int(x) for x in sys.argv[3].split(",")])
    elif cmd == "k2":
        k2(cfg)
    elif cmd == "k2boot":
        k2_boot(cfg)
    elif cmd == "k3":
        k3(cfg, sys.argv[2])
    elif cmd == "k1p":
        k1p(cfg, sys.argv[2], [int(x) for x in sys.argv[3].split(",")])
    elif cmd == "k1plin":
        k1p_lin(cfg, sys.argv[2], [int(x) for x in sys.argv[3].split(",")])
    elif cmd == "k3m":
        k3_models(cfg, sys.argv[2].split(","))
    else:
        raise SystemExit(f"unknown stage {cmd}")
