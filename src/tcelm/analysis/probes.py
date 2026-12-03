"""Predictive-content probes (TASK_P6_E1 §7.7).

Data: positions t (1 <= t, t + 16 < 512) sampled from probe-train / probe-val / probe-test documents of probe_id
(120k / 30k / 50k) and 50k from probe_ood (transfer). Features: the states of all 29 layers at t (BF16 cache),
standardized with probe-train statistics; layer 0 (the embedding output) is the embedding-only control.
  F1-k  the token at t+k (k in 1, 2, 4, 8, 16) over the 2,000 most frequent training tokens + OTHER: softmax
        regression; test cross-entropy (nats) and top-1 accuracy
  F2    bag of words of t+1..t+16 over the 2,000 most frequent tokens: multi-label logistic regression; mAP and
        micro-AUROC
  F3-k  linear future-state predictability: ridge from the state at t (input: layer 28, or the target layer itself)
        to the target layer's state at t+k (L2-normalized PCA-256 of the target layer, fitted on the fit half);
        mean cosine on probe-test; gain = cosine - copy baseline mean cos(target_t, target_{t+k})
L2 strength from {1e-4, 1e-3, 1e-2, 1e-1} chosen on probe-val. Controls: unigram baseline, embedding-only probe
(context gain = score - layer-0 score), s0_init features (a separate model), shuffled labels (must land at baseline).
F1/F2 are trained with TF32 matmuls (relative comparisons between layers and models; recorded in DECISIONS).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from tcelm.analysis import extract as X
from tcelm.analysis.representations import affine
from tcelm.analysis.stats import bootstrap_ci, half_sample_ci

OFFSETS = [0, 1, 2, 4, 8, 16]
SPLITS = ["train", "val", "test", "ood"]


# ===================================================================================== positions and caches
def sample_positions(cfg: dict, ps: dict) -> dict:
    L = ps["pid_tokens"].shape[1]
    tmax = L - 17  # t + 16 < L
    n = cfg["samples"]["probe_positions"]
    out = {}
    for split in SPLITS:
        if split == "ood":
            docs = np.arange(len(ps["ood_doc"]))
        else:
            docs = np.flatnonzero(ps["pid_probe_split"] == split)
        allpos = len(docs) * tmax
        pick = np.sort(X.rng_for(cfg["e1_seed"], f"probe_pos/{split}").choice(allpos, size=n[split], replace=False))
        out[split] = (docs[pick // tmax], 1 + pick % tmax)
    return out


def feature_dir(cfg, model_id) -> Path:
    return Path(cfg["cache_dir"]) / model_id / "probe"


@torch.no_grad()
def extract(cfg: dict, model_id: str, model, tfs, ps: dict, batch_docs: int = 32) -> Path:
    """Writes feats_<split>.npy ([n, 29, d] BF16 as uint16), f3_<split>.npy ([n, n_target_layers, len(OFFSETS), 256]
    float16), tok_<split>.npy ([n, 17] tokens at t..t+16), doc_<split>.npy."""
    out = feature_dir(cfg, model_id)
    out.mkdir(parents=True, exist_ok=True)
    pos = sample_positions(cfg, ps)
    TL = cfg["probes"]["f3_target_layers"]
    pca = {l: [t.to("cuda", torch.float32) for t in affine(tfs[l], "R2-256", "cuda")] for l in TL}
    d = tfs[0]["mean"].numel()
    for split in SPLITS:
        docs, ts = pos[split]
        toks = ps["ood_tokens"] if split == "ood" else ps["pid_tokens"]
        n = len(docs)
        F = np.lib.format.open_memmap(out / f"feats_{split}.npy", mode="w+", dtype=np.uint16, shape=(n, X.N_LAYERS, d))
        T3 = np.lib.format.open_memmap(out / f"f3_{split}.npy", mode="w+", dtype=np.float16,
                                       shape=(n, len(TL), len(OFFSETS), 256))
        tok = np.stack([toks[docs, ts + k] for k in range(17)], 1).astype(np.int32)
        np.save(out / f"tok_{split}.npy", tok)
        np.save(out / f"doc_{split}.npy", docs)
        ud = np.unique(docs)
        for s in range(0, len(ud), batch_docs):
            sel = ud[s:s + batch_docs]
            S = X.forward_states(model, torch.from_numpy(toks[sel].astype(np.int64)))  # [b, L, NL, d]
            row_of = {dd: i for i, dd in enumerate(sel)}
            m = np.flatnonzero(np.isin(docs, sel))
            r = torch.tensor([row_of[dd] for dd in docs[m]], device="cuda")
            t = torch.from_numpy(ts[m]).cuda()
            F[m] = S[r, t].view(torch.int16).cpu().numpy().view(np.uint16)
            for li, l in enumerate(TL):
                mu, P = pca[l]
                for oi, k in enumerate(OFFSETS):
                    z = (S[r, t + k, l].float() - mu) @ P
                    T3[m, li, oi] = Fn.normalize(z, dim=-1).half().cpu().numpy()
            del S
        F.flush()
        T3.flush()
    json.dump({"n": {s: int(len(pos[s][0])) for s in SPLITS}, "target_layers": TL, "offsets": OFFSETS},
              open(out / "meta.json", "w"))
    return out


def _feats(out: Path, split: str, layer: int) -> torch.Tensor:
    F = np.load(out / f"feats_{split}.npy", mmap_mode="r")
    x = torch.from_numpy(np.ascontiguousarray(F[:, layer]).view(np.int16)).view(torch.bfloat16)
    return x.cuda().float()


# ===================================================================================== probe fitting
def _standardize(xtr, *others):
    mu, sd = xtr.mean(0), xtr.std(0).clamp(min=1e-6)
    return [(x - mu) / sd for x in (xtr, *others)]


def fit_linear(x, y, loss: str, lam: float, n_out: int, iters: int = 100, init=None):
    """Full-batch L-BFGS on the GPU: loss 'ce' (softmax regression, y class ids) or 'bce' (multi-label, y multi-hot)."""
    d = x.shape[1]
    W = (init[0].clone() if init else torch.zeros(d, n_out, device="cuda")).requires_grad_(True)
    b = (init[1].clone() if init else torch.zeros(n_out, device="cuda")).requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = x @ W + b
        lo = Fn.cross_entropy(z, y) if loss == "ce" else Fn.binary_cross_entropy_with_logits(z, y)
        lo = lo + lam * (W * W).sum()
        lo.backward()
        return lo

    opt.step(closure)
    return W.detach(), b.detach()


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-column AP (columns without positives -> NaN)."""
    o = scores.argsort(0, descending=True)
    l = labels.gather(0, o).float()
    tp = l.cumsum(0)
    prec = tp / torch.arange(1, l.shape[0] + 1, device=l.device)[:, None]
    npos = l.sum(0)
    ap = (prec * l).sum(0) / npos
    ap[npos == 0] = float("nan")
    return ap


def micro_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    s, y = scores.reshape(-1), labels.reshape(-1).float()
    o = s.argsort()
    r = torch.empty_like(s, dtype=torch.float64)
    r[o] = torch.arange(1, len(s) + 1, device=s.device, dtype=torch.float64)
    npos = y.sum().double()
    nneg = len(y) - npos
    return float(((r * y.double()).sum() - npos * (npos + 1) / 2) / (npos * nneg))


def run(cfg: dict, model_id: str, layers=None, shuffled_layer: int = 14, only_f2: bool = False,
        only_f3: bool = False) -> dict:
    """Train and evaluate F1, F2, F3 from the cached features of one model; writes <cache>/<model>/probes.json."""
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    out = feature_dir(cfg, model_id)
    pc = cfg["probes"]
    layers = list(range(X.N_LAYERS)) if layers is None else layers
    tok = {s: np.load(out / f"tok_{s}.npy") for s in SPLITS}
    doc = {s: np.load(out / f"doc_{s}.npy") for s in SPLITS}
    counts = np.load(cfg["data"]["unigram"])["all"].astype(np.float64)
    top = np.argsort(-counts, kind="stable")[: pc["vocab_top"]]
    cls = np.full(len(counts), pc["vocab_top"], np.int64)
    cls[top] = np.arange(pc["vocab_top"])
    n_cls = pc["vocab_top"] + 1
    p_cls = np.bincount(cls, weights=counts, minlength=n_cls) / counts.sum()

    def f1_targets(s, k):
        return torch.from_numpy(cls[tok[s][:, k]]).cuda()

    def f2_targets(s):
        y = torch.zeros(len(tok[s]), pc["vocab_top"], device="cuda")
        c = torch.from_numpy(cls[tok[s][:, 1:17]]).cuda()
        m = c < pc["vocab_top"]
        rows = torch.arange(len(c), device="cuda")[:, None].expand_as(c)
        y[rows[m], c[m]] = 1.0
        return y

    res = {"model": model_id, "f1": {}, "f2": {}, "f3": {}, "baselines": {}, "controls": {}}
    # baselines
    for k in pc["f1_horizons"]:
        yt = cls[tok["test"][:, k]]
        res["baselines"][f"f1_k{k}_unigram_ce"] = float(-np.log(p_cls[yt]).mean())
        res["baselines"][f"f1_k{k}_unigram_acc"] = float((yt == np.argmax(p_cls)).mean())
    Y2 = {s: f2_targets(s) for s in ("train", "val", "test", "ood")}
    prev = Y2["train"].mean(0)
    const = prev[None].expand_as(Y2["test"])
    res["baselines"]["f2_unigram_map"] = float(np.nanmean(average_precision(const + 1e-9 * torch.rand_like(const),
                                                                            Y2["test"]).cpu().numpy()))
    res["baselines"]["f2_unigram_micro_auroc"] = micro_auroc(const, Y2["test"])

    def f2_eval(W, b, x, y, docs_split=None):
        sc = x @ W + b
        ap = average_precision(sc, y).cpu().numpy()
        return {"map": float(np.nanmean(ap)), "micro_auroc": micro_auroc(sc, y)}, sc

    dt_test = doc["test"]
    ud_test = np.unique(dt_test)
    rows_test = [np.flatnonzero(dt_test == u) for u in ud_test]
    Yt_gpu = Y2["test"]

    def map_of(sc, idx):  # FP32 scores on the GPU (FP16 storage made ranking ties and biased AP)
        it = torch.from_numpy(idx).cuda()
        return float(np.nanmean(average_precision(sc[it], Yt_gpu[it]).cpu().numpy()))

    sc0, f2_weights = None, {}
    for l in ([] if only_f3 else layers):
        xtr, xva, xte, xood = _standardize(*[_feats(out, s, l) for s in SPLITS])
        # ---- F1
        res["f1"][l] = {}
        for k in ([] if only_f2 else pc["f1_horizons"]):
            ytr, yva, yte, yood = (f1_targets(s, k) for s in SPLITS)
            best, init = None, None
            for lam in sorted(pc["l2"], reverse=True):  # warm start from strong to weak regularization
                W, b = fit_linear(xtr, ytr, "ce", lam, n_cls, init=init)
                init = (W, b)
                va = float(Fn.cross_entropy(xva @ W + b, yva))
                if best is None or va < best[0]:
                    best = (va, lam, W, b)
            _, lam, W, b = best
            zt, zo = xte @ W + b, xood @ W + b
            res["f1"][l][k] = {"lam": lam, "val_ce": best[0], "test_ce": float(Fn.cross_entropy(zt, yte)),
                               "test_acc": float((zt.argmax(1) == yte).float().mean()),
                               "ood_ce": float(Fn.cross_entropy(zo, yood)),
                               "ood_acc": float((zo.argmax(1) == yood).float().mean())}
        # ---- F2
        best, init = None, None
        for lam in sorted(pc["l2"], reverse=True):
            W, b = fit_linear(xtr, Y2["train"], "bce", lam, pc["vocab_top"], init=init)
            init = (W, b)
            m, _ = f2_eval(W, b, xva, Y2["val"])
            if best is None or m["map"] > best[0]:
                best = (m["map"], lam, W, b)
        _, lam, W, b = best
        mt, sc = f2_eval(W, b, xte, Y2["test"])
        mo, _ = f2_eval(W, b, xood, Y2["ood"])
        res["f2"][l] = {"lam": lam, "val_map": best[0], "test": mt, "ood": mo}
        f2_weights[l] = (W.cpu(), b.cpu())
        if l == 0:
            sc0 = sc
        elif sc0 is not None:  # context gain over the embedding-only probe, CI over test documents (half-sampling)
            res["f2"][l]["context_gain_map"] = half_sample_ci(
                rows_test, lambda its, sc=sc: map_of(sc, np.concatenate(its)) - map_of(sc0, np.concatenate(its)),
                n_rep=200, seed=cfg["e1_seed"])
        del sc
        # ---- shuffled-label sanity at one layer
        if l == shuffled_layer and not only_f2:
            g = torch.Generator(device="cuda").manual_seed(cfg["e1_seed"])
            perm = torch.randperm(len(xtr), device="cuda", generator=g)
            k = pc["f1_horizons"][0]
            W, b = fit_linear(xtr, f1_targets("train", k)[perm], "ce", max(pc["l2"]), n_cls)
            res["controls"]["f1_shuffled"] = {"layer": l, "k": k,
                                              "test_ce": float(Fn.cross_entropy(xte @ W + b, f1_targets("test", k))),
                                              "unigram_ce": res["baselines"][f"f1_k{k}_unigram_ce"]}
            W, b = fit_linear(xtr, Y2["train"][perm], "bce", max(pc["l2"]), pc["vocab_top"])
            res["controls"]["f2_shuffled"] = {"layer": l, "test_map": f2_eval(W, b, xte, Y2["test"])[0]["map"],
                                              "unigram_map": res["baselines"]["f2_unigram_map"]}
        del xtr, xva, xte, xood
        print(f"[{model_id}] probes F1/F2 layer {l} ({time.time() - t0:.0f}s)", flush=True)
    # ---- F3 (closed-form ridge)
    TL, KS = pc["f3_target_layers"], pc["f3_horizons"]
    T3 = {s: np.load(out / f"f3_{s}.npy", mmap_mode="r") for s in SPLITS}
    inputs = sorted(set(TL) | {28})
    for src in ([] if only_f2 else inputs):
        if src not in layers:
            continue
        xs = _standardize(*[_feats(out, s, src) for s in SPLITS])
        G = (xs[0].T @ xs[0]).double().cpu()
        ev, U = torch.linalg.eigh(G)
        for li, tl in enumerate(TL):
            if src not in (28, tl):
                continue
            key = f"in{'28' if src == 28 else 'self'}"
            if src == 28 and tl == 28:
                key = "in28"  # identical to "self" for the last layer
            for oi, k in enumerate(OFFSETS):
                if k == 0 or k not in KS:
                    continue
                Ys = {s: torch.from_numpy(np.ascontiguousarray(T3[s][:, li, oi])).cuda().float() for s in SPLITS}
                Y0 = {s: torch.from_numpy(np.ascontiguousarray(T3[s][:, li, 0])).cuda().float() for s in SPLITS}
                XtY = (xs[0].T @ Ys["train"]).double().cpu()
                UtXtY = U.T @ XtY
                best = None
                for lam in pc["l2"]:
                    lam_abs = lam * float(ev.mean())  # = n * lam for standardized features (mean-loss L2)
                    B = (U @ (UtXtY / (ev[:, None] + lam_abs))).float().cuda()
                    cv = float(Fn.cosine_similarity(xs[1] @ B, Ys["val"], dim=-1).mean())
                    if best is None or cv > best[0]:
                        best = (cv, lam, B)
                _, lam, B = best
                ct = Fn.cosine_similarity(xs[2] @ B, Ys["test"], dim=-1).double().cpu().numpy()
                cp = Fn.cosine_similarity(Y0["test"], Ys["test"], dim=-1).double().cpu().numpy()
                co = Fn.cosine_similarity(xs[3] @ B, Ys["ood"], dim=-1).double().cpu().numpy()
                cpo = Fn.cosine_similarity(Y0["ood"], Ys["ood"], dim=-1).double().cpu().numpy()
                dt = doc["test"]
                ud, inv = np.unique(dt, return_inverse=True)
                cnt = np.bincount(inv)
                gain = bootstrap_ci(np.bincount(inv, ct - cp), cnt, cfg["samples"]["bootstrap"], cfg["e1_seed"])
                res["f3"].setdefault(tl, {}).setdefault(key, {})[k] = {
                    "lam": lam, "test_cos": float(ct.mean()), "copy_cos": float(cp.mean()), "gain": gain,
                    "ood_cos": float(co.mean()), "ood_copy_cos": float(cpo.mean())}
        del xs
        print(f"[{model_id}] probes F3 input layer {src} ({time.time() - t0:.0f}s)", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    from tcelm.utils import atomic_write_json, env_fingerprint

    if f2_weights:
        torch.save(f2_weights, Path(cfg["cache_dir"]) / model_id / "probes_f2_weights.pt")
    res["provenance"] = env_fingerprint()
    out_json = Path(cfg["cache_dir"]) / model_id / "probes.json"
    if only_f3:  # F3 only (E1 add-on X1, S4): written to f3.json; probes.json, if any, is left as it is
        out_json = Path(cfg["cache_dir"]) / model_id / "f3.json"
        res = {"model": model_id, "f3": res["f3"], "seconds": res["seconds"], "provenance": res["provenance"]}
    elif only_f2 and out_json.exists():  # replace only the F2 results (context-gain fix, D-036)
        old_res = json.loads(out_json.read_text())
        old_res["f2"], old_res["baselines"]["f2_unigram_map"] = res["f2"], res["baselines"]["f2_unigram_map"]
        old_res["f2_recomputed"] = {"seconds": res["seconds"], "provenance": res["provenance"]}
        res = old_res
    atomic_write_json(out_json, res)
    return res
