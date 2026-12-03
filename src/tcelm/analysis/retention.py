"""E1 add-on X4: DeltaNet exact memory retention (docs/TASK_E1_addons_E2_prep.md §3.4).

Exact gates: the inputs of each GatedDeltaNet layer's kernel call (q, k, v, g, beta) are captured by wrapping the
layer's `gdr` function, so they are the model's own values (in_proj, causal conv, split, dn_gates_f):
  g = -exp(A_log) * softplus(a + dt_bias),  alpha = exp(g),  beta = sigmoid(b)       (dn_gates_f)
  keys L2-normalized in the kernel: k / sqrt(|k|^2 + 1e-6)                          (fla use_qk_l2norm_in_kernel)
  state update (fla chunk_gated_delta_rule == kernels.gdr_naive, T1):  S <- alpha (I - beta k k^T) S + beta k v^T
So the key-side transition is M_t = alpha_t (I - beta_t k_t k_t^T) (symmetric), and a write made at t0 has key-side
retention r(t0, n) = |M_{t0+n} ... M_{t0+1} k_{t0}|  (= |k^T M_{t0+1} ... M_{t0+n}| since each M_t is symmetric).
Half-life n_half = min n with r < 0.5, censored ("> n") if not reached before the document's 512th token. The
decay-only retention is prod alpha (forgetting by decay alone, without overwriting by the delta rule).
Test J3 (tests/analysis/test_j3_retention.py): the naive recurrence driven by the captured gates reproduces the
layer's fla kernel output within T1's BF16 tolerance.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np
import torch

from tcelm.analysis import extract as X

T0S = [16, 64, 128]


@contextmanager
def capture_gates(model):
    """Collects (layer index, q, k, v, g, beta) at every GatedDeltaNet kernel call of the forward passes inside."""
    from tcelm.model.model import GatedDeltaNet

    store, saved = [], []
    for li, layer in enumerate(model.layers):
        mixer = layer.mixer
        if isinstance(mixer, GatedDeltaNet):
            orig = mixer.gdr

            def wrapped(q, k, v, g, beta, cu, *a, _orig=orig, _li=li + 1, **kw):
                store.append((_li, q.detach(), k.detach(), v.detach(), g.detach(), beta.detach(), cu.detach()))
                return _orig(q, k, v, g, beta, cu, *a, **kw)

            saved.append((mixer, orig))
            mixer.gdr = wrapped
    try:
        yield store
    finally:
        for mixer, orig in saved:
            mixer.gdr = orig


def normalize_keys(k):
    k = k.float()
    return k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)


@torch.no_grad()
def retention_curves(k, alpha, beta, t0s, L):
    """k [B, L, H, D] normalized keys, alpha/beta [B, L, H] -> dict t0 -> (r [B, H, L-1-t0], decay-only [B, H, L-1-t0])."""
    out = {}
    for t0 in t0s:
        u = k[:, t0].clone()  # [B, H, D]
        rs, ds = [], []
        dec = torch.ones(u.shape[:2], device=u.device)
        for t in range(t0 + 1, L):
            kt, a, b = k[:, t], alpha[:, t], beta[:, t]
            u = a[..., None] * (u - b[..., None] * kt * (kt * u).sum(-1, keepdim=True))
            dec = dec * a
            rs.append(u.norm(dim=-1))
            ds.append(dec.clone())
        out[t0] = (torch.stack(rs, -1), torch.stack(ds, -1))
    return out


def half_life(r: torch.Tensor):
    """r [..., n] (r at n = 1..N) -> (n_half [...] (first n with r < 0.5), censored mask, N)."""
    below = r < 0.5
    any_ = below.any(-1)
    first = torch.where(any_, below.float().argmax(-1) + 1, torch.full_like(any_, r.shape[-1] + 1, dtype=torch.long))
    return first, ~any_, r.shape[-1]


@torch.no_grad()
def run(cfg: dict, model_id: str, n_id: int = 200, n_ood: int = 100, batch_docs: int = 25) -> dict:
    t0_ = time.time()
    model = X.load_model(cfg, model_id)
    ps = X.probe_sets(cfg)
    rng = X.rng_for(cfg["e1_seed"], "x4/docs")
    sets = {"probe_id": (ps["pid_tokens"], np.sort(rng.choice(len(ps["pid_tokens"]), n_id, replace=False))),
            "probe_ood": (ps["ood_tokens"], np.sort(rng.choice(len(ps["ood_tokens"]), n_ood, replace=False)))}
    L = ps["pid_tokens"].shape[1]
    acc = {}  # (set, layer) -> lists
    for name, (toks, idx) in sets.items():
        for s in range(0, len(idx), batch_docs):
            sel = idx[s:s + batch_docs]
            with capture_gates(model) as store:
                X.forward_states(model, torch.from_numpy(toks[sel].astype(np.int64)), layers=[0])
            for (li, q, k, v, g, beta, cu) in store:
                B = len(sel)
                kk = normalize_keys(k).reshape(B, L, k.shape[1], k.shape[2])
                hv = g.shape[1]
                if kk.shape[2] != hv:
                    kk = kk.repeat_interleave(hv // kk.shape[2], dim=2)
                al = g.float().exp().reshape(B, L, hv)
                be = beta.float().reshape(B, L, hv)
                curves = retention_curves(kk, al, be, T0S, L)
                a = acc.setdefault((name, li), {"nh": [], "cens": [], "nh_dec": [], "cens_dec": [], "alpha": [], "beta": []})
                for t0, (r, dcy) in curves.items():
                    nh, cen, _ = half_life(r)
                    nhd, cend, _ = half_life(dcy)
                    a["nh"].append(nh.cpu()), a["cens"].append(cen.cpu())
                    a["nh_dec"].append(nhd.cpu()), a["cens_dec"].append(cend.cpu())
                a["alpha"].append(al.reshape(-1, hv).cpu()), a["beta"].append(be.reshape(-1, hv).cpu())
    res = {"model": model_id, "t0": T0S, "n_docs": {"probe_id": n_id, "probe_ood": n_ood}, "layers": {}}
    for (name, li), a in sorted(acc.items(), key=lambda x: (x[0][1], x[0][0])):
        nh, cen = torch.cat(a["nh"]).double(), torch.cat(a["cens"])
        nhd, cend = torch.cat(a["nh_dec"]).double(), torch.cat(a["cens_dec"])
        al, be = torch.cat(a["alpha"]).double(), torch.cat(a["beta"]).double()
        heads = []
        for h in range(nh.shape[1]):
            x, c = nh[:, h], cen[:, h]
            xd, cd = nhd[:, h], cend[:, h]
            tau = -1.0 / torch.log(al[:, h].clamp(1e-12, 1 - 1e-12))
            heads.append({
                "n_half_median": float(x.median()), "n_half_iqr": [float(x.quantile(0.25)), float(x.quantile(0.75))],
                "censored_share": float(c.double().mean()),
                "decay_only_n_half_median": float(xd.median()), "decay_only_censored_share": float(cd.double().mean()),
                "alpha_timescale_quantiles": {q: float(tau.quantile(q)) for q in (0.1, 0.5, 0.9)},
                "beta_quantiles": {q: float(be[:, h].quantile(q)) for q in (0.1, 0.5, 0.9)}})
        res["layers"].setdefault(li, {})[name] = heads
    res["seconds"] = round(time.time() - t0_, 1)
    return res
