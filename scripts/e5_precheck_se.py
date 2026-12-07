"""S-e, the E5 pre-checks (D-066): is there room for an explicit frequency prior logits += beta * log p0(w)?  CPU only.
  CUDA_VISIBLE_DEVICES="" GPU_LOCK=none scripts/memguard.sh .venv/bin/python scripts/e5_precheck_se.py
  -> reports/E5_precheck_Se.json  (the report reports/E5_precheck_Se.md is written by hand from it)
p0 is E5's own prior: log p0 = log((c + 1) / sum(c + 1)), c = data/unigram_counts.npz `all` (10.5B training tokens),
add-1 smoothing as LogitPriorConfig / TCELM.load_unigram_prior. Vocabulary statistics come from $SE_COUNTS if set (a
swe_llm stream's own <train_dir>/unigram_counts.npz, swe integration §1.4), else data/unigram_counts.npz (TCELM).
1. Loss by training-frequency decile (val_fwe, packed protocol; equal-mass deciles of target tokens, 0 = rarest) and
   ECE (val_fwe_small, 15 bins of top-1 confidence), read from the E0 eval outputs reports/eval/s<k>/h100/packed_*.json.
   Not recomputed.
2. Mean final state h_bar (after the final norm = what the tied LM head sees) over 64 documents x 512 tokens (E1
   probe_id, val_fwe documents; also 64 val_cosmo documents), each document its own sequence from position 0.
   z_bar = E h_bar (+ logit bias: none, the baseline has logit_prior disabled). Because the head is linear, z_bar is
   also the mean over positions of the per-position logits, and the mean log-probability of w differs from z_bar_w by a
   constant (the mean log-partition), so its correlation and slope against log p0 are the same. Also reported: the
   log of the marginal (mean over positions of softmax), which is not linear in h.
   Forward on CPU in FP32 (BF16 weight values) with the reference kernels; the gated delta rule runs batched over the
   equal-length documents in transformers' pure-torch chunked form (checked against K.gdr_naive at start).
3. Tied embedding geometry by training-frequency decile of vocabulary types (count >= 1, 10 equal-size groups by
   count, 0 = rarest; the 85 count-0 types are their own group): norm, cosine to the vocabulary mean, nearest
   neighbour (cosine, all 49,152 types), and the count-0 types against their initialization (TCELM.init_weights:
   the first N(0, 0.02^2) draw of torch.Generator().manual_seed(init_seed), rounded to BF16 like an export).
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy import stats

from tcelm.analysis import extract as X
from tcelm.model import kernels as K
from tcelm.model.model import GatedAttention, GatedDeltaNet

OUT = Path("reports/E5_precheck_Se.json")
THREADS = int(os.environ.get("SE_THREADS", "6"))
N_DOCS = 64
SEQ = 512
FWD_BATCH = 16
FWD_MODELS = ["s0_init", "s0_2.5B_d", "s0_5B_d", "s0_10B_d", "s1_2.5B_d", "s2_2.5B_d", "s3_2.5B_d", "s4_2.5B_d"]
COSMO_MODELS = ["s0_2.5B_d", "s0_10B_d"]
EMB_MODELS = FWD_MODELS
EVAL_RUNS = [(k, t) for k in range(5) for t in ("2p5B", "5B", "10B")]
TOK_LABEL = {"2p5B": "2.5B", "5B": "5B", "10B": "10B"}


COUNTS = os.environ.get("SE_COUNTS", "data/unigram_counts.npz")  # vocabulary statistics of the stream

def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def fit(x: np.ndarray, y: np.ndarray) -> dict:
    sl = stats.linregress(x, y)
    return {"n": int(len(x)), "pearson": float(stats.pearsonr(x, y)[0]), "spearman": float(stats.spearmanr(x, y)[0]),
            "slope": float(sl.slope), "slope_se": float(sl.stderr), "intercept": float(sl.intercept)}


# ===================================================================================== check 1
def check1() -> dict:
    res = {"source": "reports/eval/s<k>/h100/packed_<T>.json (E0, packed protocol, H100)", "runs": {}}
    for k, t in EVAL_RUNS:
        p = Path(f"reports/eval/s{k}/h100/packed_{t}.json")
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        fd = d["freq_deciles_val_fwe"]
        b = sorted(fd["buckets"], key=lambda r: r["decile"])
        loss = np.array([r["loss"] for r in b])
        n = np.array([r["n"] for r in b], float)
        tot = (loss * n).sum()
        e = d["ece_val_fwe_small"]
        mean_conf = sum(r["weight"] * r["conf"] for r in e["bins"])
        res["runs"][f"s{k}_{TOK_LABEL[t]}"] = {
            "file": str(p), "ckpt": d["ckpt"], "definition": fd["definition"],
            "val_fwe_loss": d["sets"]["val_fwe"]["loss"],
            "decile_loss": loss.tolist(), "decile_n": n.astype(int).tolist(),
            "decile_freq_min": [r["freq_min"] for r in b], "decile_freq_max": [r["freq_max"] for r in b],
            "decile_share_of_total_nll": (loss * n / tot).tolist(),
            "share_deciles_0_2": float((loss * n)[:3].sum() / tot), "share_deciles_0_4": float((loss * n)[:5].sum() / tot),
            "share_deciles_7_9": float((loss * n)[7:].sum() / tot),
            "decile_mean_check": float(tot / n.sum()),
            "ece": e["ece"], "accuracy": e["accuracy"], "mean_confidence": float(mean_conf),
            "ece_bins": e["bins"],
            "max_bin_gap": float(max(abs(r["conf"] - r["acc"]) for r in e["bins"])),
            "bins_overconfident": int(sum(r["conf"] > r["acc"] for r in e["bins"]))}
    R = res["runs"]
    # seed band at 2.5B and 5B
    for t in ("2.5B", "5B"):
        ks = [f"s{k}_{t}" for k in range(5) if f"s{k}_{t}" in R]
        L = np.array([R[m]["decile_loss"] for m in ks])
        S = np.array([R[m]["decile_share_of_total_nll"] for m in ks])
        res[f"seeds_{t}"] = {"models": ks, "decile_loss_mean": L.mean(0).tolist(), "decile_loss_min": L.min(0).tolist(),
                             "decile_loss_max": L.max(0).tolist(), "decile_loss_sd": L.std(0, ddof=1).tolist() if len(ks) > 1 else None,
                             "decile_share_mean": S.mean(0).tolist(),
                             **{f"{q}_{a}": float(f([R[m][q] for m in ks])) for q in
                                ("val_fwe_loss", "ece", "accuracy", "mean_confidence", "share_deciles_0_2", "share_deciles_7_9")
                                for a, f in (("mean", np.mean), ("min", np.min), ("max", np.max))}}
    # seed 0 across training tokens: where does the loss reduction come from?
    if all(f"s0_{t}" in R for t in ("2.5B", "10B")):
        a, b = np.array(R["s0_2.5B"]["decile_loss"]), np.array(R["s0_10B"]["decile_loss"])
        n = np.array(R["s0_2.5B"]["decile_n"], float)
        dl = (a - b)
        res["s0_2.5B_to_10B"] = {"decile_delta": dl.tolist(), "decile_rel_delta": (dl / a).tolist(),
                                 "share_of_total_reduction": (dl * n / (dl * n).sum()).tolist(),
                                 "total_delta": float((dl * n).sum() / n.sum())}
    # vocabulary types in each mass decile's training-count range (from the s0_2.5B boundaries; same for every run)
    c = np.load(COUNTS)["all"]
    r0 = R["s0_2.5B"]
    lo, hi = r0["decile_freq_min"], r0["decile_freq_max"]
    types = [int(((c >= lo[i]) & ((c < hi[i]) if i < 9 else (c <= hi[i]))).sum()) for i in range(10)]
    res["types_per_mass_decile"] = {"note": "vocabulary types with training count in [freq_min, freq_max) of the "
                                    "val_fwe mass decile (boundary types counted once, in the upper decile)",
                                    "types": types, "types_below_decile0_min": int((c < lo[0]).sum())}
    return res


# ===================================================================================== model on CPU
def _hf_torch_chunk():
    """transformers' pure-torch chunked gated delta rule (Qwen3.5), unwrapped from its hub/FLA dispatch decorator."""
    import inspect

    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    f = inspect.unwrap(torch_chunk_gated_delta_rule)
    assert f.__module__.startswith("transformers."), f.__module__
    return f


_CHUNK = None


def gdr_batched(q, k, v, g, beta, cu_seqlens, scale=None):
    """The gated delta rule for equal-length segments, batched over segments: transformers' pure-torch chunked form
    (chunk 64, FP32, q/k L2-normalized in the kernel, scale Dk^-0.5), which computes K.gdr_naive's recurrence
    (checked by check_gdr and on a 2-document forward)."""
    global _CHUNK
    _CHUNK = _CHUNK or _hf_torch_chunk()
    assert scale is None
    cu = cu_seqlens.tolist()
    L = cu[1] - cu[0]
    assert cu[0] == 0 and all(b - a == L for a, b in zip(cu[:-1], cu[1:])), "equal-length segments only"
    N, B = v.shape[0], v.shape[0] // L
    o, _ = _CHUNK(q.reshape(B, L, *q.shape[1:]), k.reshape(B, L, *k.shape[1:]), v.reshape(B, L, *v.shape[1:]),
                  g.reshape(B, L, -1), beta.reshape(B, L, -1), use_qk_l2norm_in_kernel=True)
    return o.reshape(N, *v.shape[1:]).to(v.dtype)


def cpu_model(e1cfg, mid):
    m = X.load_model(e1cfg, mid, device="cpu")
    for mod in m.modules():
        if isinstance(mod, GatedDeltaNet):
            mod.gdr, mod.conv, mod.norm.fn = gdr_batched, K.causal_conv_torch, K.rms_norm_gated_torch
        if isinstance(mod, GatedAttention):
            assert mod.backend == "sdpa", mod.backend
    return m


def check_gdr():
    """gdr_batched == K.gdr_naive on random inputs (2 segments of 100, i.e. across chunk boundaries)."""
    gen = torch.Generator().manual_seed(0)
    N, H, D = 200, 4, 16
    q, k, v = (torch.randn(N, H, D, generator=gen) for _ in range(3))
    g = -torch.rand(N, H, generator=gen)
    beta = torch.rand(N, H, generator=gen)
    cu = torch.tensor([0, 100, 200], dtype=torch.int32)
    a, b = gdr_batched(q, k, v, g, beta, cu), K.gdr_naive(q, k, v, g, beta, cu)
    return float((a - b).abs().max())


@torch.no_grad()
def forward_stats(model, tokens: np.ndarray) -> dict:
    """Mean final (post-norm) state and logit / marginal statistics over documents x positions."""
    W = model.output_weight.float()
    bias = model.logit_bias()
    V, d = W.shape
    sum_h = torch.zeros(d, dtype=torch.float64)
    sum_h1 = torch.zeros(d, dtype=torch.float64)
    sum_p = torch.zeros(V, dtype=torch.float64)
    sum_lp = torch.zeros(V, dtype=torch.float64)
    sum_var, sum_hnorm, nll, n_tgt, n_pos = 0.0, 0.0, 0.0, 0, 0
    for s in range(0, len(tokens), FWD_BATCH):
        tok = torch.from_numpy(tokens[s:s + FWD_BATCH].astype(np.int64))
        B, L = tok.shape
        ids = tok.reshape(-1)
        cu = torch.arange(0, B * L + 1, L, dtype=torch.int32)
        h = model(ids, cu, max_seqlen=L).hidden.float()
        pos = torch.arange(B * L) % L
        sum_h += h.double().sum(0)
        sum_h1 += h[pos > 0].double().sum(0)
        sum_hnorm += float(h.norm(dim=-1).double().sum())
        n_pos += B * L
        for c in range(0, B * L, 2048):
            hc = h[c:c + 2048]
            z = hc @ W.T
            if bias is not None:
                z = z + bias
            sum_var += float(z.var(-1, unbiased=False).double().sum())
            lp = torch.log_softmax(z, -1)
            sum_lp += lp.sum(0, dtype=torch.float64)
            sum_p += lp.exp().sum(0, dtype=torch.float64)
            ic = torch.arange(c, c + len(hc))
            ok = (ic % L) < L - 1  # target = next token of the same document
            tgt = ids[ic[ok] + 1]
            nll -= float(lp[ok].gather(-1, tgt[:, None]).double().sum())
            n_tgt += int(ok.sum())
        log(f"  docs {s + B}/{len(tokens)}")
    h_bar = (sum_h / n_pos)
    return {"h_bar": h_bar.numpy(), "h_bar_t1": (sum_h1 / (n_pos - len(tokens))).numpy(),
            "mean_lp": (sum_lp / n_pos).numpy(), "log_marginal": np.log((sum_p / n_pos).numpy()),
            "mean_logit_var": sum_var / n_pos, "mean_h_norm": sum_hnorm / n_pos, "nll": nll / n_tgt,
            "n_positions": n_pos, "n_targets": n_tgt, "has_bias": bias is not None}


def check2_one(model, tokens, logp0, seen) -> tuple[dict, dict, np.ndarray]:
    st = forward_stats(model, tokens)
    W = model.output_weight.detach().double().numpy()
    z_bar = W @ st["h_bar"]
    z_bar1 = W @ st["h_bar_t1"]
    out = {"nll_sample": st["nll"], "n_positions": st["n_positions"], "n_targets": st["n_targets"],
           "logit_bias": "none (logit_prior disabled)" if not st["has_bias"] else "included",
           "h_bar_norm": float(np.linalg.norm(st["h_bar"])), "mean_h_norm": st["mean_h_norm"],
           "h_bar_norm_over_mean_h_norm": float(np.linalg.norm(st["h_bar"]) / st["mean_h_norm"]),
           "var_z_bar_over_mean_var_z_t": float(z_bar.var() / st["mean_logit_var"]),
           "z_bar_vs_logp0": {"all": fit(logp0, z_bar), "seen": fit(logp0[seen], z_bar[seen])},
           "z_bar_t1_vs_logp0": {"seen": fit(logp0[seen], z_bar1[seen])},
           "mean_logprob_vs_logp0": {"seen": fit(logp0[seen], st["mean_lp"][seen])},
           "log_marginal_vs_logp0": {"all": fit(logp0, st["log_marginal"]), "seen": fit(logp0[seen], st["log_marginal"][seen])},
           "z_bar_minus_mean_lp_sd": float(np.std(z_bar - st["mean_lp"]))}
    return out, st, z_bar


# ===================================================================================== check 3
def load_emb(e1cfg, mid) -> torch.Tensor:
    exp = X.resolve_export(e1cfg["models"][mid])
    with safe_open(str(Path(exp) / "model.safetensors"), "pt") as f:
        return f.get_tensor("model.embed_tokens.weight").float()


def init_emb(seed: int, shape=None, std=0.02) -> torch.Tensor:
    shape = shape or (len(np.load(COUNTS)["all"]), 1024)  # TCELM: (49152, 1024)
    gen = torch.Generator().manual_seed(seed)  # TCELM.init_weights: the embedding is the generator's first draw
    return (torch.randn(shape, generator=gen) * std).to(torch.bfloat16).float()


def type_groups(c: np.ndarray):
    seen = np.flatnonzero(c > 0)
    order = seen[np.argsort(c[seen], kind="stable")]
    dec = np.array_split(order, 10)
    grp = np.full(len(c), -1)  # -1 = never seen (count 0)
    for i, ids in enumerate(dec):
        grp[ids] = i
    return grp, dec


def nearest(E: torch.Tensor, k: int = 10, chunk: int = 2048):
    En = E / E.norm(dim=1, keepdim=True)
    vals, idx = [], []
    for s in range(0, len(En), chunk):
        S = En[s:s + chunk] @ En.T
        S[torch.arange(len(S)), torch.arange(s, s + len(S))] = -2.0  # exclude self
        v, i = S.topk(k, dim=1)
        vals.append(v)
        idx.append(i)
    return torch.cat(vals).numpy(), torch.cat(idx).numpy()


def check3_one(E: torch.Tensor, E0: torch.Tensor | None, grp: np.ndarray, h_bar: np.ndarray | None) -> dict:
    nrm = E.norm(dim=1).numpy()
    mu = E.mean(0)
    cos_mu = (E @ mu / (E.norm(dim=1) * mu.norm())).numpy()
    nn_v, nn_i = nearest(E)
    g_nn = grp[nn_i]
    out = {"mean_vec_norm": float(mu.norm()), "mean_norm_all": float(nrm.mean()), "groups": {}}
    if h_bar is not None:
        hb = torch.from_numpy(h_bar).float()
        cos_h = (E @ hb / (E.norm(dim=1) * hb.norm())).numpy()
    for gi in [-1] + list(range(10)):
        sel = grp == gi
        name = "never" if gi == -1 else f"d{gi}"
        r = {"n_types": int(sel.sum()), "norm_mean": float(nrm[sel].mean()), "norm_median": float(np.median(nrm[sel])),
             "cos_to_vocab_mean": float(cos_mu[sel].mean()),
             "nn1_cos_mean": float(nn_v[sel, 0].mean()), "nn1_cos_median": float(np.median(nn_v[sel, 0])),
             "nn1_same_group_frac": float((g_nn[sel, 0] == gi).mean()),
             "nn1_in_d0_d1_or_never_frac": float(np.isin(g_nn[sel, 0], [-1, 0, 1]).mean()),
             "nn10_in_d0_d1_or_never_frac": float(np.isin(g_nn[sel], [-1, 0, 1]).mean())}
        if h_bar is not None:
            r["cos_to_h_bar_mean"] = float(cos_h[sel].mean())
        if E0 is not None:
            e, e0 = E[sel], E0[sel]
            dlt = e - e0
            r["cos_to_init_mean"] = float(torch.nn.functional.cosine_similarity(e, e0).mean())
            r["cos_to_init_min"] = float(torch.nn.functional.cosine_similarity(e, e0).min())
            r["norm_ratio_to_init_mean"] = float((e.norm(dim=1) / e0.norm(dim=1)).mean())
            r["delta_rel_norm_mean"] = float((dlt.norm(dim=1) / e0.norm(dim=1)).mean())
            dm = dlt.mean(0)
            r["delta_cos_to_group_mean_delta"] = float(torch.nn.functional.cosine_similarity(dlt, dm[None]).mean())
            # init + a shift shared by the group? coefficient of e on its own init, and cos to init once the group's
            # mean shift is removed
            r["init_coef_mean"] = float(((e * e0).sum(1) / (e0 * e0).sum(1)).mean())
            r["cos_to_init_after_group_shift_mean"] = float(torch.nn.functional.cosine_similarity(e - dm[None], e0).mean())
            r["group_shift_norm"] = float(dm.norm())
            if h_bar is not None:
                r["delta_cos_to_minus_h_bar_mean"] = float(torch.nn.functional.cosine_similarity(dlt, -hb[None]).mean())
        out["groups"][name] = r
    if E0 is not None:  # init reference: same quantities for the init embedding itself
        out["init_norm_mean"] = float(E0.norm(dim=1).mean())
    return out


# ===================================================================================== main
def main():
    torch.set_num_threads(THREADS)
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES=''"
    t0 = time.time()
    e1cfg = X.load_cfg()
    c = np.load(COUNTS)["all"].astype(np.float64)
    logp0 = np.log((c + 1.0) / (c + 1.0).sum())
    seen = c > 0
    grp, dec = type_groups(c)
    res = {"meta": {"date": time.strftime("%Y-%m-%d %H:%M"), "threads": THREADS, "device": "cpu (FP32 compute, BF16 weight values)",
                    "p0": "log((c+1)/sum(c+1)), c = data/unigram_counts.npz['all'] (10.5B training tokens)",
                    "n_types": int(len(c)), "n_never_seen": int((~seen).sum()),
                    "type_decile_count_range": [[int(c[d].min()), int(c[d].max())] for d in dec],
                    "type_decile_logp0_mean": [float(logp0[d].mean()) for d in dec],
                    "type_decile_logp0_centered": [float(logp0[d].mean() - logp0[seen].mean()) for d in dec],
                    "never_seen_logp0_centered": float(logp0[~seen].mean() - logp0[seen].mean())}}
    log("check 1")
    res["check1"] = check1()
    # ------------------------------------------------------------------ check 2
    err = check_gdr()
    log(f"gdr_batched vs gdr_naive max abs diff {err:.2e}")
    assert err < 1e-4
    ps = X.probe_sets(e1cfg)
    rng = X.rng_for(e1cfg["e1_seed"], "e5_se")
    samples = {}
    for src in ("val_fwe", "val_cosmo"):
        idx = np.sort(rng.choice(np.flatnonzero(ps["pid_src"] == src), N_DOCS, replace=False))
        samples[src] = idx
    res["meta"]["sample"] = {src: {"probe_id_rows": idx.tolist(), "val_docs": ps["pid_doc"][idx].tolist()}
                             for src, idx in samples.items()}
    res["meta"]["sample_def"] = (f"{N_DOCS} documents per source from E1 probe_id (first {SEQ} tokens, each document its "
                                 "own sequence from position 0), chosen with rng_for(e1_seed, 'e5_se')")
    res["check2"], hbars = {}, {}
    zbars = {}
    for mid in FWD_MODELS:
        log(f"check 2: {mid}")
        m = cpu_model(e1cfg, mid)
        res["check2"][mid] = {}
        for src in ("val_fwe",) + (("val_cosmo",) if mid in COSMO_MODELS else ()):
            r, st, z = check2_one(m, ps["pid_tokens"][samples[src]], logp0, seen)
            # mean logit by type decile (centered on the seen-type mean): the shape of z_bar(log p0)
            zc = z - z[seen].mean()
            r["z_bar_by_type_decile"] = [float(zc[d].mean()) for d in dec]
            r["z_bar_never_seen_mean"] = float(zc[~seen].mean())
            r["z_bar_never_seen_pct_rank"] = float(stats.percentileofscore(z, z[~seen].mean()))
            r["log_marginal_by_type_decile"] = [float((st["log_marginal"] - st["log_marginal"][seen].mean())[d].mean())
                                                for d in dec]
            res["check2"][mid][src] = r
            if src == "val_fwe":
                hbars[mid], zbars[mid] = st["h_bar"], z
            f = r["z_bar_vs_logp0"]["seen"]
            log(f"  {mid} {src}: nll {r['nll_sample']:.3f}  pearson {f['pearson']:.3f} spearman {f['spearman']:.3f} "
                f"slope {f['slope']:.3f}  marginal slope {r['log_marginal_vs_logp0']['seen']['slope']:.3f}  "
                f"maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
        del m
    # seed agreement of z_bar across the 2.5B seeds (is the mean-logit profile shared?)
    s25 = [f"s{k}_2.5B_d" for k in range(5) if f"s{k}_2.5B_d" in zbars]
    if len(s25) > 1:
        Z = np.stack([zbars[m][seen] for m in s25])
        res["check2"]["seed_agreement_2.5B"] = {
            "models": s25, "pearson_pairs_mean": float(np.mean([np.corrcoef(Z[i], Z[j])[0, 1]
                                                               for i in range(len(Z)) for j in range(i + 1, len(Z))]))}
    # ------------------------------------------------------------------ check 3
    res["check3"] = {}
    E0_local = {}
    for k in range(5):
        E0_local[k] = init_emb(k)
    Ei = load_emb(e1cfg, "s0_init")
    res["meta"]["init_check_s0"] = {"max_abs_diff_local_vs_export": float((E0_local[0] - Ei).abs().max()),
                                    "frac_entries_differ": float((E0_local[0] != Ei).float().mean()),
                                    "note": "local (aarch64) init vs the x86_64 s0_init export, both BF16 (D-035)"}
    for mid in EMB_MODELS:
        log(f"check 3: {mid}")
        E = load_emb(e1cfg, mid)
        seed = int(mid[1])
        r = check3_one(E, None if mid.endswith("init") else E0_local[seed], grp, hbars.get(mid))
        res["check3"][mid] = r
        g = r["groups"]
        log(f"  norm d0 {g['d0']['norm_mean']:.3f} d9 {g['d9']['norm_mean']:.3f} never {g['never']['norm_mean']:.3f}; "
            f"nn1 d0 {g['d0']['nn1_cos_mean']:.3f} same {g['d0']['nn1_same_group_frac']:.2f}; "
            f"never cos_init {g['never'].get('cos_to_init_mean', float('nan')):.3f}")
    # never-seen token strings (for the record)
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(Path(X.resolve_export(e1cfg["models"]["s0_2.5B_d"])) / "tokenizer.json"))
    res["meta"]["never_seen_tokens"] = [[int(i), tk.id_to_token(int(i))] for i in np.flatnonzero(~seen)]
    res["meta"]["seconds"] = round(time.time() - t0, 1)
    res["meta"]["maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    OUT.write_text(json.dumps(res, indent=1))
    log(f"wrote {OUT} ({res['meta']['seconds']} s)")


if __name__ == "__main__":
    sys.exit(main())
