"""A-track arm-specific measures (docs/prereg/A_track.md §3 H4 context register, §5 H6 protected slow heads).

  python -m tcelm.analysis.a_track <stage> <model_id>    -> analysis_cache/a_track/<model_id>/<stage>.json (+ npz)

Model ids are configs/e1.yaml `models:` entries (the arms a1_h4_2.5B_d, a2_h6_2.5B_d; the baselines s{k}_2.5B_d). Every
stage skips if its output exists and records runtime, peak memory and the environment (tcelm.utils.env_fingerprint).
Per-document values go to <stage>_per_doc.npz next to the JSON (documents in the order of the JSON's doc lists).

Stages
  weights  H4, CPU. The register's weights per half-life group g (64 columns of W_out, 64 rows of W_in): ||W_out[:, g]||_F
           (the pre-registered "W_out norms per group") and its share of ||W_out||_F^2, ||W_in[g]||_F (expected at
           init: init_std * sqrt(64 * d)), the end-to-end map W_out[:, g] W_in[g] (Frobenius and spectral norm), and
           the gate's |w| and b. Read from the export's tcelm_extra.safetensors; no model is built.
  fit      Any model. E1 core pass 1 only (the code and order of tcelm.analysis.core.run's pass 1): per-layer moments
           on the probe_id fit half -> R1-R5 transforms in analysis_cache/e1/<model>/transforms.pt. It is the only
           prerequisite of N7 (python -m tcelm.analysis.two_timescale <model>) and E1 X2 (run_stage dyn <model> x2);
           `run_stage core <model>` writes the same file plus R6 and the eval / OOD passes (~8 min and ~9 GB).
  attn     Any model. Attention mass at distance >= 128 (H4): from the causal softmax P rebuilt from the captured q, k
           (tcelm.analysis.r1_truth, as N8), per attention layer and head, for queries t >= 128:
             far(t) = sum_{s <= t - 128} P[t, s], averaged over t in [128, 512)  (the measure);
           also far without the sink key 0, the sink mass P[t, 0], far by query bin [128, 256) / [256, 512), and the
           mean attention distance sum_s P[t, s] (t - s). Reference: uniform causal attention, mean (t - 127) / (t + 1).
           Documents: probe_id eval half (1,000) and probe_ood (1,000), 512 tokens each.
  gate     H4. The register's gate g_t = sigmoid(w . RMSNorm(x_t) + b) (exact values, hooked on the gate's linear
           layer): mean, quantiles, and by position bin [0, 32), [32, 128), [128, 512), [512, end) (the S-c bins;
           position = index of the input token in its document). The write delta_t = g_t W_out m_t split by half-life
           group, recomputed in FP32 from the register's captured input (checked against the module): mean
           ||c_g,t|| with c_g,t = g_t W_out[:, g] m_g,t, the additive share sum_t <c_g,t, delta_t> / sum_t |delta_t|^2
           (sums to 1 over groups), and |delta_t| / |x_t| (x_t the layer-14 output the register reads).
           Documents: the probe documents above (bins up to 512) and the first 2,000 documents of val_fwe_clean and
           val_web_raw (first 4,096 tokens without the EOS, one sequence each), which fill [512, end).
  x4       Any model. X4 exactly as tcelm.analysis.retention.run (same documents, captured kernel inputs, so the H6
           heads' constant g and capped beta, same recurrence and half-life), with the half-lives also kept per write
           position t0 in {16, 64, 128}; plus the H6 protection check (prereg §5): "the constrained heads' key-side
           median half-life must be >= 64 tokens at t0 in {16, 64, 128}".
             primary reading: X4's own statistic, the median over the writes at the three t0 pooled (probe_id), i.e.
               the n_half_median of retention.json, >= 64 for every constrained head;
             strict reading: the median at each t0 separately >= 64.
           Per head, per layer (all constrained heads pass) and overall (every layer passes). Censoring cannot flip
           the check: a censored write is > 383 tokens (window end at t0 = 128) >= 64. Medians are torch.median (the
           lower middle value for an even count), as in X4.
X2 and X5 reuse existing stages: N7 (python -m tcelm.analysis.two_timescale <model>, after `fit`), E1 X2
(run_stage dyn <model> x2, after `fit`), X5 (run_stage influence_pt <model>). scripts/a_track_report.py compiles all.
"""
from __future__ import annotations

import contextlib
import math
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tcelm.analysis import extract as X
from tcelm.analysis.retention import T0S

ROOT = Path("analysis_cache/a_track")
FAR = 128
QBINS = [(128, 256), (256, 512)]
BINS = [0, 32, 128, 512]  # S-c position bins (tcelm.analysis.doc_bpb.BINS)
BIN_LABELS = ["[0, 32)", "[32, 128)", "[128, 512)", "[512, end)"]
LONG_SETS = ["val_fwe_clean", "val_web_raw"]
N_LONG, LONG_MAX = 2000, 4096
PROTECT_MIN = 64.0
SLOW_HEADS_DEFAULT = (6, 7)
X4_DOCS = {"probe_id": 200, "probe_ood": 100}  # retention.run's defaults (n_id, n_ood): the same documents


def out_dir(model_id: str) -> Path:
    return ROOT / model_id


def _dev(model) -> torch.device:
    return next(model.parameters()).device


def _autocast(model):
    return (torch.autocast("cuda", dtype=torch.bfloat16) if _dev(model).type == "cuda" else contextlib.nullcontext())


def peak_memory() -> dict:
    out = {"peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        out["peak_cuda_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        out["peak_cuda_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
    return out


@torch.no_grad()
def forward_docs(model, toks: torch.Tensor, layers=(0,)) -> torch.Tensor:
    """tokens [B, L], one document per row from position 0 -> states [B, L, len(layers), d]: X.forward_states on CUDA
    (BF16 autocast), the same call in FP32 on CPU (tests)."""
    if _dev(model).type == "cuda":
        return X.forward_states(model, toks, layers=list(layers))
    B, L = toks.shape
    cu = torch.arange(0, B * L + 1, L, dtype=torch.int32)
    out = model(toks.reshape(-1).long(), cu, max_seqlen=L, return_hidden_layers=list(layers))
    return torch.stack([out.hidden_layers[l] for l in layers], 1).reshape(B, L, len(layers), -1)


@torch.no_grad()
def forward_packed(model, seqs: list) -> None:
    """One forward pass over variable-length documents packed with document masking (cu_seqlens)."""
    dev = _dev(model)
    lens = [len(s) for s in seqs]
    ids = torch.from_numpy(np.concatenate(seqs).astype(np.int64)).to(dev)
    cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=dev)
    with _autocast(model):
        model(ids, cu, max_seqlen=max(lens))


def positions(cu: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(position in its sequence, sequence index) of each of n packed tokens."""
    ar = torch.arange(n, device=cu.device)
    seg = torch.searchsorted(cu[1:].long().contiguous(), ar, right=True)
    return ar - cu[seg].long(), seg


def probe_docs(ps: dict) -> dict:
    """{set: (tokens [n, 512], document indices into the set's probe array)} for attn / gate."""
    ev = np.flatnonzero(np.asarray(ps["pid_fit_eval"]).astype(str) == "eval")
    return {"probe_id": (ps["pid_tokens"][ev], ev), "probe_ood": (ps["ood_tokens"], np.arange(len(ps["ood_tokens"])))}


def long_docs(val_dir, name: str, n: int = N_LONG, max_len: int = LONG_MAX) -> tuple[list, np.ndarray]:
    """The first n documents of a validation set, each without its trailing EOS, truncated to max_len tokens
    -> (token arrays, document indices)."""
    from tcelm.data.loader import ValStream

    vs = ValStream(val_dir, name)
    st = np.concatenate([vs.doc_starts, [vs.n_tokens]])
    out, ids = [], []
    for d in range(min(n, len(st) - 1)):
        length = int(st[d + 1] - st[d]) - 1
        if length >= 1:
            out.append(np.asarray(vs.read(int(st[d]), min(length, max_len))).astype(np.int64))
            ids.append(d)
    return out, np.asarray(ids)


def ci(per_doc_sum, per_doc_count, seed: int, n_boot: int = 1000):
    """Token-pooled mean with a document bootstrap CI (tcelm.analysis.stats.bootstrap_ci); None without tokens."""
    from tcelm.analysis.stats import bootstrap_ci

    s, c = np.asarray(per_doc_sum, float), np.asarray(per_doc_count, float)
    keep = c > 0
    return bootstrap_ci(s[keep], c[keep], n_boot, seed) if keep.any() else None


# ===================================================================================== weights (H4, CPU)
def register_weight_stats(sd: dict, half_lives, group_dim: int, init_std: float | None = None) -> dict:
    """W_out / W_in norms per half-life group from the register's state dict (keys ctx_register.*)."""
    Wo = sd["ctx_register.w_out.weight"].double()  # [d, G * gd]: column block g = group g
    Wi = sd["ctx_register.w_in.weight"].double()   # [G * gd, d]: row block g = group g
    d = Wo.shape[0]
    tot = float((Wo ** 2).sum())
    groups = []
    for g, h in enumerate(half_lives):
        sl = slice(g * group_dim, (g + 1) * group_dim)
        wo, wi = Wo[:, sl], Wi[sl]
        E = wo @ wi
        groups.append({"group": g, "half_life": h, "gamma": 2.0 ** (-1.0 / float(h)),
                       "w_out_fro": float(wo.norm()), "w_out_share_sq": float((wo ** 2).sum()) / tot if tot > 0 else None,
                       "w_out_spectral": float(torch.linalg.matrix_norm(wo, 2)), "w_in_fro": float(wi.norm()),
                       "end_to_end_fro": float(E.norm()), "end_to_end_spectral": float(torch.linalg.matrix_norm(E, 2))})
    gw, gb = sd["ctx_register.gate.weight"].double(), sd["ctx_register.gate.bias"].double()
    out = {"groups": groups, "w_out_fro": math.sqrt(tot), "w_in_fro": float(Wi.norm()), "d_model": d,
           "group_dim": group_dim, "gate": {"w_norm": float(gw.norm()), "bias": float(gb.reshape(-1)[0]),
                                            "sigmoid_bias": float(torch.sigmoid(gb.reshape(-1)[0]))}}
    if init_std is not None:
        out["w_in_fro_expected_at_init"] = init_std * math.sqrt(group_dim * d)
        out["w_out_fro_at_init"] = 0.0
    return out


def stage_weights(cfg: dict, model_id: str):
    from safetensors.torch import load_file

    from tcelm.config import load_config

    spec = cfg["models"][model_id]
    mc = load_config(spec["config"]).model
    exp = Path(X.resolve_export(spec))
    if not mc.context_register.enabled:
        raise SystemExit(f"{model_id}: no context register in {spec['config']}")
    sd = load_file(exp / "tcelm_extra.safetensors")
    cr = mc.context_register
    res = register_weight_stats(sd, list(cr.half_lives), int(cr.group_dim), mc.init_std)
    res.update(export=str(exp), read_layer=cr.read_layer, no_memory=cr.no_memory)
    return res, None


# ===================================================================================== fit (E1 core pass 1)
def stage_fit(cfg: dict, model_id: str):
    from tcelm.analysis.representations import fit_layer
    from tcelm.analysis.run_stage import check_cache, update_manifest
    from tcelm.analysis.stats import Moments

    check_cache(cfg, need_gb=1)
    root = Path(cfg["cache_dir"]) / model_id
    ps = X.probe_sets(cfg)
    fit_idx = np.flatnonzero(ps["pid_fit_eval"] == "fit")
    model = X.load_model(cfg, model_id)
    NL, d = X.N_LAYERS, model.cfg.d_model
    mom_fit = [Moments(d) for _ in range(NL)]
    for _, tok in X.doc_batches(ps["pid_tokens"], fit_idx, 32):  # == core.run pass 1 (batch_docs 32, t >= 1)
        S = X.forward_states(model, tok)[:, 1:]
        for l in range(NL):
            mom_fit[l].add(S[:, :, l].reshape(-1, d))
        del S
    tfs = [fit_layer(mom_fit[l], rand_seed=cfg["e1_seed"] * 100 + l) for l in range(NL)]
    root.mkdir(parents=True, exist_ok=True)
    torch.save(tfs, root / "transforms.pt")
    update_manifest(cfg)
    return {"transforms": str(root / "transforms.pt"), "n_fit_docs": int(len(fit_idx)),
            "note": "core.run pass 1 only (no core.json, R6 or eval / OOD passes)"}, None


# ===================================================================================== attention mass by distance
def far_mass_stats(P: torch.Tensor, far: int = FAR, qbins=QBINS) -> dict:
    """P [H, L, L] causal attention probabilities of one document -> {statistic: [H]}, means over queries t in
    [far, L): far mass (keys s <= t - far), the same without key 0, the sink mass P[t, 0], the mean attention distance,
    and the far mass by query bin (bins within L only)."""
    H, L, _ = P.shape
    t = torch.arange(L, device=P.device)
    dist = (t[:, None] - t[None, :]).to(P.dtype)
    farm = (P * (dist >= far)).sum(-1)  # [H, L]
    sink = P[:, :, 0]
    q = slice(far, L)
    out = {"far": farm[:, q].mean(1), "far_excl_sink": (farm - sink)[:, q].mean(1), "sink": sink[:, q].mean(1),
           "mean_distance": (P * dist.clamp(min=0)).sum(-1)[:, q].mean(1)}
    for a, b in qbins:
        if b <= L:
            out[f"far_q{a}_{b}"] = farm[:, a:b].mean(1)
    return out


def uniform_far(L: int, far: int = FAR) -> float:
    """far(t) under uniform causal attention, (t - far + 1) / (t + 1), averaged over t in [far, L)."""
    t = np.arange(far, L, dtype=np.float64)
    return float(np.mean((t - far + 1) / (t + 1)))


@torch.no_grad()
def attention_distance(model, toks: np.ndarray, batch_docs: int = 25, far: int = FAR, qbins=QBINS):
    """-> (attention layers (E1 numbering), {statistic: [n_docs, n_layers, H] float32})."""
    from tcelm.analysis.r1_truth import attn_probs, capture_attention

    L = toks.shape[1]
    scale = model.cfg.head_dim ** -0.5
    acc, layers = {}, None
    for s in range(0, len(toks), batch_docs):
        b = torch.from_numpy(toks[s:s + batch_docs].astype(np.int64))
        with capture_attention(model) as store:
            forward_docs(model, b)
        layers = sorted(store)
        for bi in range(b.shape[0]):
            row = {}
            for l in layers:
                st = store[l]
                P = attn_probs(st["q"], st["k"], st["H"], st["KV"], bi * L, L, scale)
                for k, v in far_mass_stats(P, far, qbins).items():
                    row.setdefault(k, []).append(v.float().cpu())
            for k, v in row.items():
                acc.setdefault(k, []).append(torch.stack(v).numpy())
        del store
    return layers, {k: np.stack(v).astype(np.float32) for k, v in acc.items()}


def summarize_attention(layers, arrays: dict, seed: int, L: int, far: int = FAR) -> dict:
    """Per layer and statistic: head-mean over documents (bootstrap CI over documents) and per-head means."""
    out = {"uniform_far_reference": uniform_far(L, far), "layers": {}}
    for i, l in enumerate(layers):
        e = {}
        for k, a in arrays.items():
            hm = a[:, i].mean(1).astype(np.float64)
            e[k] = {"head_mean": ci(hm, np.ones_like(hm), seed), "per_head": a[:, i].mean(0).astype(float).tolist()}
        out["layers"][str(l)] = e
    return out


def stage_attn(cfg: dict, model_id: str):
    model = X.load_model(cfg, model_id)
    ps = X.probe_sets(cfg)
    res = {"far": FAR, "query_bins": QBINS, "sets": {}}
    per_doc = {}
    for name, (toks, idx) in probe_docs(ps).items():
        layers, arr = attention_distance(model, toks)
        res["sets"][name] = {"n_docs": int(len(toks)), "doc_index": idx.tolist(),
                             **summarize_attention(layers, arr, cfg["e1_seed"], toks.shape[1])}
        per_doc[f"{name}__layers"] = np.asarray(layers)
        for k, v in arr.items():
            per_doc[f"{name}__{k}"] = v
        print(model_id, name, {l: round(res["sets"][name]["layers"][str(l)]["far"]["head_mean"]["est"], 4)
                               for l in layers}, flush=True)
    return res, per_doc


# ===================================================================================== register gate (H4)
@contextmanager
def capture_register(model):
    """Per forward pass: the register's input x [n, d] (the layer-14 output), cu_seqlens, and the exact gate values
    sigmoid(gate(RMSNorm(x))) [n] as the module computes them."""
    reg = model.ctx_register
    if reg is None:
        raise ValueError("model has no context register")
    store = []

    def pre(mod, args):
        store.append({"x": args[0].detach(), "cu": args[1].detach()})

    def gate_out(mod, args, out):
        store[-1]["gate"] = torch.sigmoid(out.detach().float()).reshape(-1)

    h1 = reg.register_forward_pre_hook(pre)
    h2 = reg.gate.register_forward_hook(gate_out)
    try:
        yield store
    finally:
        h1.remove(), h2.remove()


@torch.no_grad()
def register_parts(reg, x: torch.Tensor, cu: torch.Tensor, return_delta: bool = False) -> dict:
    """FP32 recomputation of the register on input x [n, d] (documents by cu): gate [n], per-group write norms
    |c_g| [n, G] with c_g = gate * W_out[:, g] m_g, projections <c_g, delta> [n, G], |delta|^2 [n], |x| [n]."""
    from tcelm.e2.residual_target import linear_scan

    n, d = x.shape
    xf = x.float()
    xn = F.rms_norm(xf, (d,))
    r = xn @ reg.w_in.weight.float().T
    start = torch.zeros(n, dtype=torch.bool, device=x.device)
    start[cu[:-1].long()] = True
    gd, G = reg.gd, reg.groups
    ms = []
    for gi in range(G):
        gam = reg.gammas[gi].float()
        rg = r[:, gi * gd:(gi + 1) * gd]
        a = torch.where(start, torch.zeros_like(start, dtype=torch.float32), gam.expand(n))
        u = torch.where(start[:, None], rg, (1 - gam) * rg)
        ms.append(linear_scan(a, u))
    gate = torch.sigmoid(xn @ reg.gate.weight.float().T + reg.gate.bias.float()).reshape(-1)
    Wo = reg.w_out.weight.float()
    delta = torch.zeros(n, Wo.shape[0], device=x.device)
    for gi in range(G):
        delta += gate[:, None] * (ms[gi] @ Wo[:, gi * gd:(gi + 1) * gd].T)
    norms, proj = [], []
    for gi in range(G):
        c = gate[:, None] * (ms[gi] @ Wo[:, gi * gd:(gi + 1) * gd].T)
        norms.append(c.norm(dim=-1)), proj.append((c * delta).sum(-1))
    out = {"gate": gate, "group_norm": torch.stack(norms, 1), "group_proj": torch.stack(proj, 1),
           "delta_sq": (delta * delta).sum(-1), "x_norm": xf.norm(dim=-1)}
    if return_delta:
        out["delta"] = delta
    return out


@torch.no_grad()
def register_stats(model, seqs: list, batch_tokens: int = 65536) -> tuple[dict, np.ndarray, float]:
    """Per-document accumulators over the documents `seqs` (each its own sequence from position 0):
    n / gate / write_ratio / write_norm [docs, bins], group_norm [docs, bins, G], group_proj [docs, G],
    delta_sq [docs]; plus every exact gate value (float16, for quantiles) and max |exact gate - FP32 gate|."""
    reg = model.ctx_register
    G, nb, nd = reg.groups, len(BINS), len(seqs)
    A = {"n": np.zeros((nd, nb)), "gate": np.zeros((nd, nb)), "write_ratio": np.zeros((nd, nb)),
         "write_norm": np.zeros((nd, nb)), "group_norm": np.zeros((nd, nb, G)), "group_proj": np.zeros((nd, G)),
         "delta_sq": np.zeros(nd)}
    gates, max_diff = [], 0.0
    i = 0
    while i < nd:
        j, ntok = i, 0
        while j < nd and (j == i or ntok + len(seqs[j]) <= batch_tokens):
            ntok += len(seqs[j])
            j += 1
        with capture_register(model) as store:
            forward_packed(model, seqs[i:j])
        (st,) = store
        p = register_parts(reg, st["x"], st["cu"])
        g = st["gate"]
        max_diff = max(max_diff, float((p["gate"] - g).abs().max()))
        n = g.shape[0]
        pos, seg = positions(st["cu"], n)
        b = torch.searchsorted(torch.tensor(BINS, device=pos.device), pos, right=True) - 1
        key = seg * nb + b
        m = j - i

        def bsum(v):  # [n] or [n, k] -> [m, nb] or [m, nb, k]
            shape = (m * nb,) + tuple(v.shape[1:])
            z = torch.zeros(shape, dtype=torch.float64, device=v.device).index_add_(0, key, v.double())
            return z.reshape((m, nb) + tuple(v.shape[1:])).cpu().numpy()

        A["n"][i:j] += bsum(torch.ones_like(g))
        A["gate"][i:j] += bsum(g)
        dn = p["delta_sq"].sqrt()
        A["write_norm"][i:j] += bsum(dn)
        A["write_ratio"][i:j] += bsum(dn / p["x_norm"].clamp(min=1e-12))
        A["group_norm"][i:j] += bsum(p["group_norm"])
        A["group_proj"][i:j] += torch.zeros(m, G, dtype=torch.float64, device=g.device).index_add_(
            0, seg, p["group_proj"].double()).cpu().numpy()
        A["delta_sq"][i:j] += torch.zeros(m, dtype=torch.float64, device=g.device).index_add_(
            0, seg, p["delta_sq"].double()).cpu().numpy()
        gates.append(g.half().cpu())
        i = j
    return A, torch.cat(gates).float().numpy(), max_diff


def summarize_register(A: dict, gates: np.ndarray, half_lives, seed: int) -> dict:
    nb = len(BINS)
    n_all = A["n"].sum(1)

    def by_bin(key):
        return {BIN_LABELS[k]: ci(A[key][:, k], A["n"][:, k], seed) for k in range(nb)}

    dsq = A["delta_sq"].sum()
    groups = []
    for g, h in enumerate(half_lives):
        groups.append({"group": g, "half_life": h,
                       "write_norm_mean": ci(A["group_norm"][:, :, g].sum(1), n_all, seed),
                       "write_norm_by_bin": {BIN_LABELS[k]: ci(A["group_norm"][:, k, g], A["n"][:, k], seed)
                                             for k in range(nb)},
                       "additive_share": float(A["group_proj"][:, g].sum() / dsq) if dsq > 0 else None})
    return {"n_docs": int(len(n_all)), "tokens": int(n_all.sum()),
            "tokens_by_bin": {BIN_LABELS[k]: int(A["n"][:, k].sum()) for k in range(nb)},
            "gate": {"mean": ci(A["gate"].sum(1), n_all, seed), "by_bin": by_bin("gate"),
                     "doc_mean": float(np.mean(A["gate"].sum(1) / np.maximum(n_all, 1))),
                     "quantiles": {str(q): float(np.quantile(gates, q)) for q in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}},
            "write_over_state": {"mean": ci(A["write_ratio"].sum(1), n_all, seed), "by_bin": by_bin("write_ratio")},
            "write_norm": {"mean": ci(A["write_norm"].sum(1), n_all, seed), "by_bin": by_bin("write_norm")},
            "groups": groups}


def stage_gate(cfg: dict, model_id: str):
    from tcelm.config import load_config

    model = X.load_model(cfg, model_id)
    if model.ctx_register is None:
        raise SystemExit(f"{model_id}: no context register")
    hl = list(load_config(cfg["models"][model_id]["config"]).model.context_register.half_lives)
    ps = X.probe_sets(cfg)
    sources = {name: (list(toks.astype(np.int64)), idx) for name, (toks, idx) in probe_docs(ps).items()}
    for name in LONG_SETS:
        sources[name] = long_docs(cfg["data"]["val_dir"], name, N_LONG, LONG_MAX)
    res = {"half_lives": hl, "bins": BIN_LABELS, "long_docs": {"n_first": N_LONG, "max_tokens": LONG_MAX}, "sets": {}}
    per_doc = {}
    for name, (seqs, idx) in sources.items():
        A, gates, diff = register_stats(model, seqs)
        res["sets"][name] = {**summarize_register(A, gates, hl, cfg["e1_seed"]), "max_abs_gate_fp32_vs_module": diff}
        per_doc[f"{name}__doc_index"] = idx
        for k, v in A.items():
            per_doc[f"{name}__{k}"] = v.astype(np.float32)
        print(model_id, name, round(res["sets"][name]["gate"]["mean"]["est"], 4),
              {k: (round(v["est"], 4) if v else None) for k, v in res["sets"][name]["gate"]["by_bin"].items()}, flush=True)
    return res, per_doc


# ===================================================================================== X4 per t0 + protection check (H6)
@torch.no_grad()
def x4_collect(model, sets: dict, batch_docs: int = 25) -> dict:
    """retention.run's measurement, half-lives kept per t0: {(set, layer): {nh, cens, nh_dec, cens_dec: [docs, t0, H];
    alpha, beta: [positions, H]}} for sets {name: (tokens [n, L], document indices)}."""
    from tcelm.analysis import retention as R

    acc = {}
    for name, (toks, idx) in sets.items():
        L = toks.shape[1]
        for s in range(0, len(idx), batch_docs):
            sel = idx[s:s + batch_docs]
            with R.capture_gates(model) as store:
                forward_docs(model, torch.from_numpy(toks[sel].astype(np.int64)))
            for (li, q, k, v, g, beta, cu) in store:
                B = len(sel)
                kk = R.normalize_keys(k).reshape(B, L, k.shape[1], k.shape[2])
                hv = g.shape[1]
                if kk.shape[2] != hv:
                    kk = kk.repeat_interleave(hv // kk.shape[2], dim=2)
                al = g.float().exp().reshape(B, L, hv)
                be = beta.float().reshape(B, L, hv)
                curves = R.retention_curves(kk, al, be, T0S, L)
                a = acc.setdefault((name, li), {"nh": [], "cens": [], "nh_dec": [], "cens_dec": [], "alpha": [], "beta": []})
                cols = {"nh": [], "cens": [], "nh_dec": [], "cens_dec": []}
                for t0 in T0S:
                    r, dcy = curves[t0]
                    nh, cen, _ = R.half_life(r)
                    nhd, cend, _ = R.half_life(dcy)
                    cols["nh"].append(nh), cols["cens"].append(cen), cols["nh_dec"].append(nhd), cols["cens_dec"].append(cend)
                for kname, v in cols.items():
                    a[kname].append(torch.stack(v, 1).cpu())  # [B, t0, H]
                a["alpha"].append(al.reshape(-1, hv).cpu()), a["beta"].append(be.reshape(-1, hv).cpu())
    return {key: {k: torch.cat(v) for k, v in a.items()} for key, a in acc.items()}


def x4_summary(acc: dict) -> dict:
    """{set: {layer: [per-head dict]}} with retention.json's keys (pooled over t0) plus the per-t0 medians."""
    out = {}
    for (name, li), a in sorted(acc.items(), key=lambda x: (x[0][1], x[0][0])):
        nh, cen = a["nh"].double(), a["cens"]
        nhd, cend = a["nh_dec"].double(), a["cens_dec"]
        al, be = a["alpha"].double(), a["beta"].double()
        heads = []
        for h in range(nh.shape[2]):
            x, c = nh[:, :, h].reshape(-1), cen[:, :, h].reshape(-1)
            xd, cd = nhd[:, :, h].reshape(-1), cend[:, :, h].reshape(-1)
            tau = -1.0 / torch.log(al[:, h].clamp(1e-12, 1 - 1e-12))
            heads.append({
                "n_half_median": float(x.median()), "n_half_iqr": [float(x.quantile(0.25)), float(x.quantile(0.75))],
                "censored_share": float(c.double().mean()),
                "decay_only_n_half_median": float(xd.median()), "decay_only_censored_share": float(cd.double().mean()),
                "alpha_timescale_quantiles": {str(q): float(tau.quantile(q)) for q in (0.1, 0.5, 0.9)},
                "beta_quantiles": {str(q): float(be[:, h].quantile(q)) for q in (0.1, 0.5, 0.9)},
                "n_half_median_by_t0": {str(t0): float(nh[:, i, h].median()) for i, t0 in enumerate(T0S)},
                "censored_share_by_t0": {str(t0): float(cen[:, i, h].double().mean()) for i, t0 in enumerate(T0S)},
                "decay_only_n_half_median_by_t0": {str(t0): float(nhd[:, i, h].median()) for i, t0 in enumerate(T0S)}})
        out.setdefault(name, {})[str(li)] = heads
    return out


def protection_check(layers: dict, heads=SLOW_HEADS_DEFAULT, thresh: float = PROTECT_MIN, t0s=T0S) -> dict:
    """H6 check (prereg §5) on one document set. layers: {layer: [per-head dicts with n_half_median and
    n_half_median_by_t0]}. Primary: the pooled-t0 median (X4's statistic) >= thresh for every constrained head of the
    layer; strict: the median at each t0 >= thresh. Overall: every layer passes."""
    per_layer, fail_heads, fail_heads_strict = {}, [], []
    for l, hs in sorted(layers.items(), key=lambda kv: int(kv[0])):
        rows = []
        for h in heads:
            e = hs[h]
            by = {str(t): float(e["n_half_median_by_t0"][str(t)]) for t in t0s}
            r = {"head": int(h), "median_pooled": float(e["n_half_median"]), "median_by_t0": by,
                 "censored_share": e.get("censored_share"),
                 "pass": float(e["n_half_median"]) >= thresh, "pass_each_t0": all(v >= thresh for v in by.values())}
            rows.append(r)
            if not r["pass"]:
                fail_heads.append([int(l), int(h)])
            if not r["pass_each_t0"]:
                fail_heads_strict.append([int(l), int(h)])
        per_layer[str(l)] = {"heads": rows, "pass": all(r["pass"] for r in rows),
                             "pass_strict": all(r["pass_each_t0"] for r in rows),
                             "min_median_pooled": min(r["median_pooled"] for r in rows),
                             "min_median_any_t0": min(min(r["median_by_t0"].values()) for r in rows)}
    ok = bool(per_layer) and all(v["pass"] for v in per_layer.values())
    ok_strict = bool(per_layer) and all(v["pass_strict"] for v in per_layer.values())
    pooled = [r["median_pooled"] for v in per_layer.values() for r in v["heads"]]
    return {"rule": f"median key-side half-life of each constrained head >= {thresh:g} tokens; primary = X4's median over "
                    f"the writes at t0 in {list(t0s)} pooled, strict = the median at each t0",
            "threshold": thresh, "heads": [int(h) for h in heads], "t0": list(t0s), "layers": per_layer,
            "n_layers": len(per_layer), "n_layers_failing": sum(not v["pass"] for v in per_layer.values()),
            "n_layers_failing_strict": sum(not v["pass_strict"] for v in per_layer.values()),
            "failing_heads": fail_heads, "failing_heads_strict": fail_heads_strict,
            "min_median_pooled": min(pooled) if pooled else None,
            "median_of_constrained_medians": float(np.median(pooled)) if pooled else None,
            "pass": ok, "pass_strict": ok_strict, "readings_agree": ok == ok_strict,
            "verdict": "protection held" if ok else "protection failed"}


def stage_x4(cfg: dict, model_id: str):
    from tcelm.config import load_config

    model = X.load_model(cfg, model_id)
    ps = X.probe_sets(cfg)
    rng = X.rng_for(cfg["e1_seed"], "x4/docs")  # retention.run's documents (same draws, same order)
    sets = {"probe_id": (ps["pid_tokens"], np.sort(rng.choice(len(ps["pid_tokens"]), X4_DOCS["probe_id"], replace=False))),
            "probe_ood": (ps["ood_tokens"], np.sort(rng.choice(len(ps["ood_tokens"]), X4_DOCS["probe_ood"], replace=False)))}
    acc = x4_collect(model, sets)
    summ = x4_summary(acc)
    sh = load_config(cfg["models"][model_id]["config"]).model.slow_heads
    heads = tuple(sh.heads) if sh.enabled else SLOW_HEADS_DEFAULT
    res = {"t0": T0S, "n_docs": {k: int(len(v[1])) for k, v in sets.items()},
           "doc_index": {k: v[1].tolist() for k, v in sets.items()},
           "slow_heads": {"enabled": bool(sh.enabled), "heads": [int(h) for h in heads],
                          "half_life": float(sh.half_life), "beta_scale": float(sh.beta_scale)},
           "layers": {name: summ[name] for name in summ},
           "protection": {name: protection_check(summ[name], heads) for name in summ}}
    if not sh.enabled:
        res["protection_note"] = "no slow heads in this model: the check on heads 6, 7 is a reference only"
    per_doc = {f"{name}__L{li}__{k}": a[k].numpy().astype(np.int16 if k.startswith("nh") else bool)
               for (name, li), a in acc.items() for k in ("nh", "cens", "nh_dec", "cens_dec")}
    p = res["protection"]["probe_id"]
    print(model_id, "protection (probe_id):", p["verdict"], "strict:", p["pass_strict"],
          "min pooled median:", p["min_median_pooled"], flush=True)
    return res, per_doc


# ===================================================================================== CLI
STAGES = {"weights": stage_weights, "fit": stage_fit, "attn": stage_attn, "gate": stage_gate, "x4": stage_x4}


def main(argv=None):
    from tcelm.utils import atomic_write_json, env_fingerprint, limit_gpu_memory

    argv = argv or sys.argv[1:]
    if len(argv) != 2 or argv[0] not in STAGES:
        raise SystemExit(__doc__)
    stage, m = argv
    cfg = X.load_cfg()
    if m not in cfg["models"]:
        raise SystemExit(f"unknown model id {m} (configs/e1.yaml models:)")
    done = (Path(cfg["cache_dir"]) / m / "transforms.pt") if stage == "fit" else out_dir(m) / f"{stage}.json"
    if done.exists():
        return print(f"skip {stage} {m}")
    if stage != "weights":
        limit_gpu_memory()
    t0 = time.time()
    res, per_doc = STAGES[stage](cfg, m)
    d = out_dir(m)
    d.mkdir(parents=True, exist_ok=True)
    if per_doc:
        np.savez(d / f"{stage}_per_doc.npz", **per_doc)
        res["per_doc_file"] = f"{stage}_per_doc.npz"
    res = {"model": m, "stage": stage, **res, "seconds": round(time.time() - t0, 1), "memory": peak_memory(),
           "provenance": env_fingerprint()}
    atomic_write_json(d / f"{stage}.json", res)
    print(f"done {stage} {m} ({res['seconds']} s, {res['memory']})", flush=True)


if __name__ == "__main__":
    main()
