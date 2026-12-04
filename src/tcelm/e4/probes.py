"""E4 probes (docs/prereg/E4.md §4): linear L2-regularized logistic / softmax probes on standardized features.

  python -m tcelm.e4.probes <model> <family>   -> analysis_cache/e4/<model>/probes_<family>.npz + .json

Representations per unit word: S = s, D = s - b, B = b, ST = [s ; e(x)] (e = b at layer 0), D^f = D with log training
frequency (of the unit's token; for discourse spans the mean over the span's tokens) regressed out of each dimension
(fitted on the train split). Pair units: [r1 * r2 ; |r1 - r2|]. Training sizes 100, 1,000 (5 resamples, seeds 0-4) and
full (capped at 20,000; one fit). Lambda from {1e-4, 1e-3, 1e-2, 1e-1} (loss = mean CE + lambda * |W|^2), chosen on
val by the family metric. Test predictions are stored, so paired bootstrap CIs of differences can be computed later
(scripts/e4_report.py). Metrics: accuracy (wic, coref, ooc), macro-F1 (syntax UPOS, syntax deprel top-20 + other,
discourse).
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path("analysis_cache/e4")
LAYERS = [0, 2, 4, 6, 8, 12, 16, 20, 24, 26, 28]
LAMS = [1e-1, 1e-2, 1e-3, 1e-4]  # strong -> weak (warm start)
REPS = ["S", "D", "B", "ST", "Df"]
METRIC = {"wic": "acc", "coref": "acc", "ooc": "acc", "syntax": "f1", "syntax_dep": "f1", "discourse": "f1"}


def macro_f1(y, p, C):
    f = []
    for c in range(C):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        if tp + fn == 0:
            continue
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def score(y, p, C, kind):
    return float((y == p).mean()) if kind == "acc" else macro_f1(y, p, C)


def fit_predict(Xtr, ytr, Xva, yva, Xte, C, kind, iters=60):
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp(min=1e-6)
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], C, device="cuda", requires_grad=True)
    b = torch.zeros(C, device="cuda", requires_grad=True)
    best = None
    for lam in LAMS:
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(Xtr @ W + b, ytr) + lam * W.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            pv = (Xva @ W + b).argmax(1).cpu().numpy()
            sc = score(yva.cpu().numpy(), pv, C, kind)
            if best is None or sc > best[0]:
                best = (sc, lam, (Xte @ W + b).argmax(1).cpu().numpy())
    return best


def build(F, rep, li, kind, data_ex, logf, fdir=None):
    S, B = F["S"][:, :, li].astype(np.float32), F["B"][:, :, li].astype(np.float32)
    if rep == "S":
        R = S
    elif rep in ("D", "Df"):
        R = S - B
    elif rep == "B":
        R = B
    else:  # ST
        R = np.concatenate([S, F["B"][:, :, 0].astype(np.float32)], -1)
    if rep == "Df":  # logf is float64: keep the features float32 like the other representations
        R = (R - fdir[0][None, None] - logf[:, :, None] * fdir[1][None, None]).astype(np.float32)
    if kind == "pair":
        return np.concatenate([R[:, 0] * R[:, 1], np.abs(R[:, 0] - R[:, 1])], -1)
    return R[:, 0]


def run(model_id: str, family: str):
    t0 = time.time()
    feats = pickle.load(open(OUT / model_id / "feats.pkl", "rb"))
    data = pickle.load(open(OUT / "data.pkl", "rb"))
    counts = np.load("data/unigram_counts.npz")["all"].astype(np.float64)
    lf = np.log1p(counts)
    targets = [family] if family != "syntax" else ["syntax", "syntax_dep"]
    base = "syntax" if family.startswith("syntax") else family
    F = feats[base]
    exs = data[base]
    kind = "pair" if base in ("wic", "coref") else "word"
    # unit log-frequency [n, pos]: the unit token's; for discourse spans the mean over the span
    if base == "discourse":
        logf = np.array([[lf[np.asarray(e["seqs"][0])[e["span"]]].mean()] for e in exs])
    else:
        logf = np.where(F["tok"] >= 0, lf[np.clip(F["tok"], 0, None)], 0.0)
    split = F["split"]
    res, preds = {}, {}
    for tgt in targets:
        if tgt == "syntax_dep":
            lab = F["label2"]
            top = [k for k, _ in sorted({l: (lab == l).sum() for l in set(lab)}.items(), key=lambda x: -x[1])[:20]]
            y_all = np.array([top.index(l) if l in top else 20 for l in lab])
        elif base == "syntax":
            names = sorted(set(F["y"]))
            y_all = np.array([names.index(l) for l in F["y"]])
        else:
            y_all = F["y"].astype(np.int64)
        C = int(y_all.max()) + 1
        tr, va, te = (np.flatnonzero(split == s) for s in ("train", "val", "test"))
        tr = tr[:20000]
        ycuda = torch.as_tensor(y_all, device="cuda")
        for li, layer in enumerate(LAYERS):
            fdir = None
            for rep in REPS:
                if rep == "Df":
                    D = (F["S"][:, :, li] - F["B"][:, :, li]).astype(np.float64)
                    trw = D[tr].reshape(-1, D.shape[-1]); lw = logf[tr].reshape(-1)
                    A = np.stack([np.ones_like(lw), lw], 1)
                    coef, *_ = np.linalg.lstsq(A, trw, rcond=None)  # per-dimension D ~ a + c * log f (train)
                    fdir = (coef[0].astype(np.float32), coef[1].astype(np.float32))
                Xall = torch.as_tensor(build(F, rep, li, kind, exs, logf, fdir), device="cuda", dtype=torch.float32)
                for size in (100, 1000, 20000):
                    nres = 5 if size < 20000 else 1
                    for r in range(nres):
                        rng = np.random.default_rng(r)
                        sub = tr if size >= len(tr) else rng.choice(tr, size, replace=False)
                        sc, lam, pte = fit_predict(Xall[sub], ycuda[sub], Xall[va], ycuda[va], Xall[te], C, METRIC[tgt])
                        key = f"{tgt}|{rep}|{layer}|{size}|{r}"
                        res[key] = {"val": sc, "lam": lam, "test": score(y_all[te], pte, C, METRIC[tgt])}
                        preds[key] = pte.astype(np.int16)
                # shuffled-label sanity (full size, S)
                if rep == "S":
                    perm = np.random.default_rng(9).permutation(tr)
                    sc, lam, pte = fit_predict(Xall[tr], ycuda[perm], Xall[va], ycuda[va], Xall[te], C, METRIC[tgt])
                    res[f"{tgt}|S_shuffled|{layer}|full|0"] = {"val": sc, "lam": lam, "test": score(y_all[te], pte, C, METRIC[tgt])}
            print(f"{model_id} {tgt} layer {layer}: {time.time() - t0:.0f} s", flush=True)
        preds[f"{tgt}|y_test"] = y_all[te].astype(np.int16)
    np.savez_compressed(OUT / model_id / f"probes_{family}.npz", **preds)
    (OUT / model_id / f"probes_{family}.json").write_text(json.dumps({"model": model_id, "family": family, "results": res,
                                                                       "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
