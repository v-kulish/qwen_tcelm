"""E1 add-on X5: influence-vs-distance curves and depth Jacobians (docs/TASK_E1_addons_E2_prep.md §3.5).

Influence: I(l, k) = E |d h^l_t / d e_{t-k}|_F^2, normalized by k = 0, with e the embedding output (layer-0 state).
Hutchinson estimator: Rademacher u in R^d; one backward pass of u^T h^l_t gives d(u^T h^l_t)/d e_{t'} for every t' <= t,
and |J_{t,t'}|_F^2 ~ mean_r |g^(r)_{t'}|^2. The document is replicated R x |targets| times in one batch (each copy has
its own (target, u)), so one backward pass per layer gives all estimates; the embedding output is made a gradient leaf
by a forward hook on embed_tokens. BF16 autocast forward/backward (FP32 accumulation); checked against an FP32 run on a
few documents (FP32 path: model cast to float32, attention sdpa_math, fla in FP32 with IEEE dots).

Depth Jacobian: D(l) = E |(d h^l_t / d h^{l-1}_t - I) u| for random unit u (the same-position block: how much layer l
transforms its own token's state), in FP32. The fla / FlashAttention kernels have no forward-mode AD, so J u is taken by
central differences (h^{l-1}_t +- eps u, eps = 1e-3 |h^{l-1}_t|) through layer l alone, on the sequence truncated at t
(by causality nothing after t affects h^l_t).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from tcelm.analysis import extract as X

DISTANCES = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
TARGETS = [256, 384, 511]


# ===================================================================================== influence (generic)
def influence_from_fn(fn, e0: torch.Tensor, targets, distances, R: int = 8, seed: int = 0, layers=None) -> dict:
    """fn(e [B, L, d], requires grad) -> {layer: h [B, L, d]}. e0 [L, d] the document's embeddings. Returns
    {layer: array [len(targets), len(distances)] of E|J|_F^2 (Hutchinson, mean over R probes)}."""
    L, d = e0.shape
    B = len(targets) * R
    g = torch.Generator(device=e0.device).manual_seed(seed)
    u = (torch.randint(0, 2, (B, d), generator=g, device=e0.device) * 2 - 1).float()
    tgt = torch.tensor([t for t in targets for _ in range(R)], device=e0.device)
    e = e0[None].expand(B, L, d).clone().requires_grad_(True)
    hs = fn(e)
    out = {}
    lays = sorted(hs) if layers is None else layers
    rows = torch.arange(B, device=e0.device)
    for li, l in enumerate(lays):
        s = (hs[l][rows, tgt].float() * u).sum()
        (gr,) = torch.autograd.grad(s, e, retain_graph=li < len(lays) - 1)
        vals = torch.stack([gr[rows, (tgt - k).clamp(min=0)].float().pow(2).sum(-1) for k in distances], -1)  # [B, K]
        vals[(tgt[:, None] - torch.tensor(distances, device=e0.device)[None]) < 0] = float("nan")
        out[l] = vals.reshape(len(targets), R, len(distances)).mean(1).detach().cpu().numpy()
    return out


def model_fn(model, tokens: torch.Tensor, layers, autocast: bool = True):
    """fn for influence_from_fn on our model: e replaces the embedding output (forward hook)."""
    L = tokens.shape[0]

    def fn(e):
        B = e.shape[0]
        ids = tokens[None].expand(B, L).reshape(-1).cuda()
        cu = torch.arange(0, B * L + 1, L, dtype=torch.int32, device="cuda")
        h = model.embed_tokens.register_forward_hook(lambda m, i, o: e.reshape(B * L, -1).to(o.dtype))
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                out = model(ids, cu, max_seqlen=L, return_hidden_layers=list(layers))
        finally:
            h.remove()
        return {l: out.hidden_layers[l].reshape(B, L, -1) for l in layers}

    return fn


def to_fp32_reference(model):
    """FP32 path: float32 weights, attention sdpa_math, fla gated delta rule in FP32 (IEEE dots via env, D-003)."""
    from tcelm.model import kernels as K
    from tcelm.model.model import GatedAttention

    os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
    model = model.float()
    for layer in model.layers:
        if isinstance(layer.mixer, GatedAttention):
            layer.mixer.attn_fn = K.ATTN_BACKENDS["sdpa_math"]
    return model


def summarize_curves(curves: np.ndarray, distances) -> dict:
    """curves [n, K] (raw E|J|^2 per document/target) -> normalized mean curve and half-influence distance."""
    norm = curves / curves[:, :1]
    mean = np.nanmean(norm, 0)
    below = np.flatnonzero(mean < 0.5)
    half = None
    if len(below):
        i = below[0]
        if i == 0:
            half = 0.0
        else:  # log-linear interpolation between grid points (distance axis log2(1 + k))
            x0, x1 = np.log2(1 + distances[i - 1]), np.log2(1 + distances[i])
            y0, y1 = mean[i - 1], mean[i]
            half = float(2 ** (x0 + (y0 - 0.5) / (y0 - y1) * (x1 - x0)) - 1)
    return {"normalized_mean": [float(x) for x in mean], "half_influence_distance": half,
            "censored": half is None, "n": int(curves.shape[0])}


def influence(cfg: dict, model_id: str, n_id: int = 64, n_ood: int = 32, R: int = 8, check_docs: int = 4) -> dict:
    t0 = time.time()
    model = X.load_model(cfg, model_id)
    ps = X.probe_sets(cfg)
    rng = X.rng_for(cfg["e1_seed"], "x5/docs")
    eval_idx = np.flatnonzero(ps["pid_fit_eval"] == "eval")
    sets = {"probe_id": (ps["pid_tokens"], np.sort(rng.choice(eval_idx, n_id, replace=False))),
            "probe_ood": (ps["ood_tokens"], np.sort(rng.choice(len(ps["ood_tokens"]), n_ood, replace=False)))}
    layers = list(range(1, X.N_LAYERS))
    res = {"model": model_id, "distances": DISTANCES, "targets": TARGETS, "R": R, "sets": {}}
    raw = {}
    for name, (toks, idx) in sets.items():
        acc = {l: [] for l in layers}
        for j, di in enumerate(idx):
            tok = torch.from_numpy(toks[di].astype(np.int64))
            with torch.no_grad():
                e0 = model.embed_tokens(tok.cuda()).float()
            cur = influence_from_fn(model_fn(model, tok, layers), e0, TARGETS, DISTANCES, R, seed=int(di), layers=layers)
            for l in layers:
                acc[l].append(cur[l])
        raw[name] = acc
        res["sets"][name] = {l: summarize_curves(np.concatenate(acc[l]), DISTANCES) for l in layers}
        # per target position (256 / 384 / 511): does the far uptick track the distance to the document start? (N9)
        res.setdefault("sets_by_target", {})[name] = {
            l: {str(t): summarize_curves(np.stack(acc[l])[:, j], DISTANCES) for j, t in enumerate(TARGETS)} for l in layers}
        # raw per-document curves [docs, layers, targets, distances] (run_stage saves them as <stage>_per_doc.npz)
        per_doc = res.setdefault("_per_doc", {"layers": np.asarray(layers)})
        per_doc[f"{name}__curves"] = np.stack([np.stack(acc[l]) for l in layers], 1).astype(np.float32)
        per_doc[f"{name}__docs"] = np.asarray(idx)
    # BF16 vs FP32 check on a few documents (normalized curves within 5%)
    ref = to_fp32_reference(X.load_model(cfg, model_id))
    diffs = []
    toks, idx = sets["probe_id"]
    for di in idx[:check_docs]:
        tok = torch.from_numpy(toks[di].astype(np.int64))
        with torch.no_grad():
            e0 = ref.embed_tokens(tok.cuda()).float()
        f32 = influence_from_fn(model_fn(ref, tok, layers, autocast=False), e0, TARGETS, DISTANCES, R, seed=int(di),
                                layers=layers)
        b16 = influence_from_fn(model_fn(model, tok, layers), model.embed_tokens(tok.cuda()).float().detach(), TARGETS,
                                DISTANCES, R, seed=int(di), layers=layers)
        for l in layers:
            a, b = f32[l] / f32[l][:, :1], b16[l] / b16[l][:, :1]
            ok = np.isfinite(a) & np.isfinite(b) & (a > 0.05)  # relative comparison where the curve is resolvable
            diffs.append(float(np.nanmax(np.abs(b[ok] - a[ok]) / a[ok])) if ok.any() else 0.0)
    res["bf16_vs_fp32"] = {"docs": check_docs, "max_rel_diff_normalized": float(np.max(diffs)),
                           "median_rel_diff_normalized": float(np.median(diffs)), "within_5pct": bool(np.max(diffs) <= 0.05)}
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ===================================================================================== depth Jacobians
@torch.no_grad()
def depth_jacobian(cfg: dict, model_id: str, n_docs: int = 32, n_pos: int = 4, n_probe: int = 8) -> dict:
    t0 = time.time()
    model = to_fp32_reference(X.load_model(cfg, model_id))
    ps = X.probe_sets(cfg)
    rng = X.rng_for(cfg["e1_seed"], "x5/depth")
    eval_idx = np.flatnonzero(ps["pid_fit_eval"] == "eval")
    docs = np.sort(rng.choice(eval_idx, n_docs, replace=False))
    L = ps["pid_tokens"].shape[1]
    vals = {l: [] for l in range(1, X.N_LAYERS)}
    for di in docs:
        tok = torch.from_numpy(ps["pid_tokens"][di].astype(np.int64)).cuda()
        cu = torch.tensor([0, L], dtype=torch.int32, device="cuda")
        out = model(tok, cu, max_seqlen=L, return_hidden_layers=list(range(X.N_LAYERS)))
        H = {l: out.hidden_layers[l].float() for l in range(X.N_LAYERS)}
        positions = np.sort(rng.choice(np.arange(16, L), n_pos, replace=False))
        g = torch.Generator(device="cuda").manual_seed(int(di))
        for t in positions:
            n = int(t) + 1
            for l in range(1, X.N_LAYERS):
                layer = model.layers[l - 1]
                h_in = H[l - 1][:n]
                u = torch.randn(n_probe, h_in.shape[1], generator=g, device="cuda")
                u = u / u.norm(dim=1, keepdim=True)
                eps = 1e-3 * float(h_in[-1].norm())
                xb = h_in[None].repeat(2 * n_probe, 1, 1)
                xb[:n_probe, -1] += eps * u
                xb[n_probe:, -1] -= eps * u
                B = 2 * n_probe
                cub = torch.arange(0, B * n + 1, n, dtype=torch.int32, device="cuda")
                ctx = model.make_context(cub, B * n, max_seqlen=n)
                xr, mlp = layer(xb.reshape(B * n, -1), ctx, None, None)
                y = (xr + mlp).reshape(B, n, -1)[:, -1]
                Ju = (y[:n_probe] - y[n_probe:]) / (2 * eps)
                vals[l].append(((Ju - u).norm(dim=1)).cpu())
    from tcelm.analysis.stats import bootstrap_ci

    res = {"model": model_id, "n_docs": n_docs, "n_pos": n_pos, "n_probe": n_probe, "layers": {}}
    for l, v in vals.items():
        x = torch.cat(v).double().numpy()
        per_doc = x.reshape(n_docs, -1)
        res["layers"][l] = {"D": float(x.mean()), "ci95": bootstrap_ci(per_doc.sum(1), np.full(n_docs, per_doc.shape[1]),
                                                                       1000, cfg["e1_seed"]),
                            "type": "attention" if l in cfg["attention_layers"] else "deltanet"}
    res["seconds"] = round(time.time() - t0, 1)
    return res
