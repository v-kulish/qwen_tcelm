"""Anisotropy (§7.2), contextuality and displacement (§7.3), from the core-pass caches of one model."""
from __future__ import annotations

import numpy as np
import torch

from tcelm.analysis import extract as X
from tcelm.analysis.representations import affine
from tcelm.analysis.stats import bootstrap_ci

REPS_CTX = ["R0", "R1"]


def _apply(tf, rep, x):
    shift, T = affine(tf, rep, x.device, torch.float32)
    return (x.float() - shift) @ T


def random_pairs(doc: np.ndarray, n: int, seed: int, tag: str):
    """n random position pairs from different documents (indices into the anchor array)."""
    rng = X.rng_for(seed, tag)
    i = rng.integers(0, len(doc), size=2 * n)
    j = rng.integers(0, len(doc), size=2 * n)
    ok = doc[i] != doc[j]
    return i[ok][:n], j[ok][:n]


def anisotropy(cfg, tfs, anchors: dict, tag: str) -> dict:
    """Mean cosine of random pairs from different documents, per layer, R0 and R1; CI over documents of the
    first element of each pair."""
    A, doc = anchors["anchors"], anchors["anchor_doc"].numpy()
    i, j = random_pairs(doc, cfg["samples"]["anisotropy_pairs"], cfg["e1_seed"], f"anisotropy/{tag}")
    out = {}
    for l in range(A.shape[1]):
        xi, xj = A[i, l].cuda(), A[j, l].cuda()
        out[l] = {}
        for rep in REPS_CTX:
            c = torch.nn.functional.cosine_similarity(_apply(tfs[l], rep, xi), _apply(tfs[l], rep, xj), dim=-1)
            c = c.double().cpu().numpy()
            sums = np.bincount(doc[i], weights=c, minlength=doc.max() + 1)
            cnts = np.bincount(doc[i], minlength=doc.max() + 1)
            out[l][rep] = bootstrap_ci(sums[cnts > 0], cnts[cnts > 0], cfg["samples"]["bootstrap"], cfg["e1_seed"])
    return out


def within_across(cfg, tfs, anchors: dict, doc_sums: torch.Tensor, n_per_doc: int) -> dict:
    """cos(state, own document's mean without the state itself) vs mean cos(state, other documents' means)."""
    A, doc = anchors["anchors"], anchors["anchor_doc"].numpy()
    out = {}
    nd = doc_sums.shape[0]
    dg = torch.from_numpy(doc).cuda()
    for l in range(A.shape[1]):
        x = A[:, l].cuda().float()
        ds = doc_sums[:, l].cuda()
        own = (ds[dg] - x) / (n_per_doc - 1)
        means = ds / n_per_doc
        out[l] = {}
        for rep in REPS_CTX:
            xr, ownr, mr = _apply(tfs[l], rep, x), _apply(tfs[l], rep, own), _apply(tfs[l], rep, means)
            w = torch.nn.functional.cosine_similarity(xr, ownr, dim=-1)
            xn, mn = torch.nn.functional.normalize(xr, dim=-1), torch.nn.functional.normalize(mr, dim=-1)
            allc = xn @ mn.T  # [n_anchor, n_docs]
            other = (allc.sum(1) - allc[torch.arange(len(dg), device="cuda"), dg]) / (nd - 1)
            w, other = w.double().cpu().numpy(), other.double().cpu().numpy()
            cnt = np.bincount(doc, minlength=nd)
            ok = cnt > 0
            out[l][rep] = {"within": bootstrap_ci(np.bincount(doc, w, nd)[ok], cnt[ok], cfg["samples"]["bootstrap"],
                                                  cfg["e1_seed"]),
                           "across": bootstrap_ci(np.bincount(doc, other, nd)[ok], cnt[ok],
                                                  cfg["samples"]["bootstrap"], cfg["e1_seed"]),
                           "difference": bootstrap_ci(np.bincount(doc, w - other, nd)[ok], cnt[ok],
                                                      cfg["samples"]["bootstrap"], cfg["e1_seed"])}
    return out


def self_similarity(cfg, tfs, ss: dict, aniso: dict) -> dict:
    """Ethayarajh (2019): mean pairwise cosine among a type's occurrences minus the anisotropy baseline (same
    representation and layer), per layer, overall and per training-frequency decile."""
    S, typ, dec = ss["states"], ss["type"].numpy(), ss["decile"].numpy()
    types = np.unique(typ)
    out = {}
    for l in range(S.shape[1]):
        out[l] = {}
        for rep in REPS_CTX:
            z = torch.nn.functional.normalize(_apply(tfs[l], rep, S[:, l].cuda()), dim=-1)
            per_type, per_dec = [], {}
            for t in types:
                idx = torch.from_numpy(np.flatnonzero(typ == t)).cuda()
                if len(idx) < 2:
                    continue
                g = z[idx] @ z[idx].T
                k = len(idx)
                m = float((g.sum() - g.diagonal().sum()) / (k * (k - 1)))
                per_type.append(m)
                per_dec.setdefault(int(dec[typ == t][0]), []).append(m)
            base = aniso[l][rep]["est"]
            out[l][rep] = {"selfsim": float(np.mean(per_type)) - base, "raw_mean_cos": float(np.mean(per_type)),
                           "anisotropy_baseline": base, "n_types": len(per_type),
                           "by_decile": {d: float(np.mean(v)) - base for d, v in sorted(per_dec.items())}}
    return out


def displacement(cfg, scal: dict) -> dict:
    """|delta| / |s| and cos(s, b(x_t)) in R1 and R3, and the Spearman correlation of |delta| with the log training
    frequency of x_t, per layer (from the per-position scalars of the core pass)."""
    from scipy.stats import spearmanr

    disp, tok, doc = scal["disp"], scal["tok"], scal["doc"]
    logf = np.log(np.load(cfg["data"]["unigram"])["all"].astype(np.float64) + 1.0)[tok]
    reps = [str(r) for r in scal["disp_reps"]]
    out = {}
    for l in range(disp.shape[1]):
        out[l] = {}
        for r, rep in enumerate(reps):
            dn = disp[:, l, 3 * r].astype(np.float64)
            sn = disp[:, l, 3 * r + 1].astype(np.float64)
            cs = disp[:, l, 3 * r + 2].astype(np.float64)
            ratio = dn / np.maximum(sn, 1e-12)
            rho = spearmanr(dn, logf).statistic if dn.std() > 0 else float("nan")
            nd = doc.max() + 1
            cnt = np.bincount(doc, minlength=nd)
            out[l][rep] = {"delta_over_s": {"mean": float(ratio.mean()), "median": float(np.median(ratio)),
                                            "p10": float(np.percentile(ratio, 10)),
                                            "p90": float(np.percentile(ratio, 90)),
                                            "ci_mean": bootstrap_ci(np.bincount(doc, ratio, nd), cnt,
                                                                    cfg["samples"]["bootstrap"], cfg["e1_seed"])},
                           "cos_s_b": {"mean": float(np.nanmean(cs)), "median": float(np.nanmedian(cs))},
                           "spearman_delta_logfreq": float(rho)}
    return out
