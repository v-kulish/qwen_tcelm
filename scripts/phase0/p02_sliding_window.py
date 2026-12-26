#!/usr/bin/env python3
"""P0.2: Per-Layer Sliding-Window Scan with Sink & Opening Controls on Prelude 9B.

Tests H2: Where does genuine long-range attention live (once late-layer sink heads and document
openings are controlled)?
  - Single-layer swap to sliding window W in {128, 2048} for every block b in 0..35
  - Three strictly causal 4D attention masks:
      1. pure:    0 <= q - k < W
      2. +sinks:  (0 <= q - k < W) | (k < 4)     (preserves <eos> at 0 + first 3 tokens)
      3. +opening:(0 <= q - k < W) | (k < 32)    (preserves opening 32 tokens)
  - Full 4k-length test docs: long_pg19 (L=4096) + longest en_parl, sv_parl, web25 docs
  - Stratifies Δbpb by:
      * overall exact UTF-8 bpb
      * long-range copy tokens (repeated 5-gram with distance > 128)
      * short-range copy tokens (repeated 5-gram with distance <= 128)
      * non-copy tokens
      * genre/language (long_pg19, en_parl, sv_parl, web25)
  - Outputs the empirically optimal 9-block Long-Range Attention Band [b_lo, b_hi] for P0.4/P0.7.

Outputs:
  reports/phase0/p02_sliding_window_<rev>.json
  reports/phase0/p02_sliding_window_<rev>.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/dianegative/prelude9b_tests/src")
from prelude9b.env import PAD, provenance, write_json  # noqa: E402
from prelude9b.model import Prelude  # noqa: E402
from prelude9b.scoring import batches, bootstrap_ratio  # noqa: E402

ROOT = Path("/home/dianegative/qwen_tcelm")
DATA_DIR = ROOT / "analysis_cache" / "phase0" / "datasets"
OUT_DIR = ROOT / "reports" / "phase0"
LN2 = math.log(2)


def load_longest_test_docs(n_per_set: int, max_len: int = 4096):
    """Select the longest test docs from each of long_pg19, en_parl, sv_parl, web25."""
    doc_ids, tags, ids_l, len_l, nb_l, cm_l, cd_l = [], [], [], [], [], [], []
    for name in ("long_pg19", "en_parl", "sv_parl", "web25"):
        z = np.load(DATA_DIR / f"{name}_test.npz", allow_pickle=True)
        lengths = z["length"]
        order = np.argsort(-lengths, kind="stable")[: min(n_per_set, len(lengths))]
        ids = z["ids"][order, :max_len].copy()
        length = np.minimum(lengths[order], max_len).astype(np.int32)
        nb = z["nbytes"][order, : max_len - 1].copy()
        cm = z["copy_mask"][order, : max_len - 1].copy()
        cd = z["copy_dist"][order, : max_len - 1].copy()
        pad_w = max_len - ids.shape[1]
        if pad_w > 0:
            ids = np.pad(ids, ((0, 0), (0, pad_w)), constant_values=PAD)
            nb = np.pad(nb, ((0, 0), (0, pad_w)), constant_values=0)
            cm = np.pad(cm, ((0, 0), (0, pad_w)), constant_values=False)
            cd = np.pad(cd, ((0, 0), (0, pad_w)), constant_values=0)
        doc_ids.extend([str(z["doc_id"][i]) for i in order])
        tags.extend([name] * len(order))
        ids_l.append(ids)
        len_l.append(length)
        nb_l.append(nb)
        cm_l.append(cm)
        cd_l.append(cd)
    return (
        doc_ids,
        tags,
        np.concatenate(ids_l, 0),
        np.concatenate(len_l, 0),
        np.concatenate(nb_l, 0),
        np.concatenate(cm_l, 0),
        np.concatenate(cd_l, 0),
    )


def build_swa_mask(L: int, W: int, keep_prefix: int, device, dtype) -> torch.Tensor:
    """Strictly causal 4D additive mask [1, 1, L, L]: 0 where allowed, min_val where blocked."""
    q = torch.arange(L, device=device)[:, None]
    k = torch.arange(L, device=device)[None, :]
    causal = k <= q
    in_win = (q - k) < W
    in_pref = k < keep_prefix
    allowed = causal & (in_win | in_pref)
    neg = torch.finfo(dtype).min
    m = torch.where(allowed, torch.zeros(1, device=device, dtype=dtype), torch.full((1,), neg, device=device, dtype=dtype))
    return m[None, None, :, :]


@contextmanager
def swa_layer_hook(M: Prelude, layer_idx: int, W: int, keep_prefix: int, mask_cache: dict):
    def pre(mod, args, kwargs):
        hs_in = kwargs.get("hidden_states", args[0] if args else None)
        L = hs_in.shape[1]
        key = (L, W, keep_prefix, hs_in.dtype)
        m = mask_cache.get(key)
        if m is None:
            m = build_swa_mask(L, W, keep_prefix, hs_in.device, hs_in.dtype)
            mask_cache[key] = m
        new_kw = dict(kwargs)
        new_kw["attention_mask"] = m
        return args, new_kw

    h = M.blocks[layer_idx].self_attn.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def score_stratified(
    M: Prelude,
    ids: np.ndarray,
    length: np.ndarray,
    nbytes: np.ndarray,
    copy_mask: np.ndarray,
    copy_dist: np.ndarray,
    batch_tokens: int = 8192,
) -> dict[str, np.ndarray]:
    """Returns per-doc arrays for overall, copy_long (>128), copy_short (<=128), non_copy."""
    N = len(ids)
    out = {
        k: np.zeros(N, dtype=np.float64)
        for k in (
            "bits_all", "bytes_all",
            "bits_copy_long", "bytes_copy_long",
            "bits_copy_short", "bytes_copy_short",
            "bits_noncopy", "bytes_noncopy",
        )
    }
    for sel in batches(length, batch_tokens):
        Lmax = int(length[sel].max())
        x = torch.from_numpy(ids[sel, :Lmax].astype(np.int64))
        for j, i in enumerate(sel):
            x[j, length[i] :] = PAD
        _, last = M.forward(x, layers=())
        nll = M.nll(last, x).float().cpu().numpy()
        for j, i in enumerate(sel):
            L = int(length[i]) - 1
            b_tok = nll[j, :L].astype(np.float64) / LN2
            by = nbytes[i, :L].astype(np.float64)
            cm = copy_mask[i, :L]
            cd = copy_dist[i, :L]

            m_cl = cm & (cd > 128)
            m_cs = cm & (cd <= 128)
            m_nc = ~cm
            m_nc[:4] = False

            out["bits_all"][i] = b_tok.sum()
            out["bytes_all"][i] = by.sum()
            out["bits_copy_long"][i] = b_tok[m_cl].sum()
            out["bytes_copy_long"][i] = by[m_cl].sum()
            out["bits_copy_short"][i] = b_tok[m_cs].sum()
            out["bytes_copy_short"][i] = by[m_cs].sum()
            out["bits_noncopy"][i] = b_tok[m_nc].sum()
            out["bytes_noncopy"][i] = by[m_nc].sum()
        del last
    return out


def delta_summary(cur: dict, base: dict, tags: list[str]) -> dict:
    res = {}
    for split_k in ("all", "copy_long", "copy_short", "noncopy"):
        db = cur[f"bits_{split_k}"] - base[f"bits_{split_k}"]
        by = base[f"bytes_{split_k}"]
        valid = by > 0
        if valid.sum() == 0:
            res[split_k] = [0.0, 0.0, 0.0]
        else:
            res[split_k] = bootstrap_ratio(db[valid], by[valid], n_boot=1000)
    arr_t = np.asarray(tags)
    res["by_set"] = {}
    for s in sorted(set(tags)):
        m = arr_t == s
        db = cur["bits_all"][m] - base["bits_all"][m]
        res["by_set"][s] = float(db.sum() / max(base["bytes_all"][m].sum(), 1.0))
    return res


def causality_unit_test(M: Prelude, ids: np.ndarray, mask_cache: dict):
    """Verify SWA mask is bit-exact causal (mutating token t+1 leaves logits[<=t] identical)."""
    x0 = torch.from_numpy(ids[:1, :64].astype(np.int64))
    x1 = x0.clone()
    x1[0, 32] = (int(x1[0, 32]) + 137) % 10000 + 10
    with torch.no_grad(), swa_layer_hook(M, 0, W=16, keep_prefix=4, mask_cache=mask_cache):
        _, h0 = M.forward(x0, layers=())
        _, h1 = M.forward(x1, layers=())
    diff = float((h0[:, :32] - h1[:, :32]).abs().max().item())
    assert diff == 0.0, f"SWA causality violated! max diff={diff}"
    print("  [P0.2 unit test] SWA 4D mask causality bit-exact (max |Δ| == 0.0).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="post-anneal")
    ap.add_argument("--n-per-set", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()

    if a.smoke:
        a.n_per_set = a.smoke
        a.max_len = 512
        a.batch_tokens = 1024

    t0 = time.time()
    print(f"[P0.2] Loading Prelude rev={a.rev} (n_per_set={a.n_per_set}, max_len={a.max_len})...", flush=True)
    M = Prelude(a.rev, attn="sdpa")
    doc_ids, tags, ids, length, nbytes, cm, cd = load_longest_test_docs(a.n_per_set, a.max_len)
    print(f"[P0.2] Loaded {len(ids)} docs, median_len={int(np.median(length))}, max_len={int(length.max())}", flush=True)

    mask_cache = {}
    causality_unit_test(M, ids, mask_cache)

    print("[P0.2] Scoring baseline...", flush=True)
    base = score_stratified(M, ids, length, nbytes, cm, cd, a.batch_tokens)
    base_bpb = {
        k: float(base[f"bits_{k}"].sum() / max(base[f"bytes_{k}"].sum(), 1.0))
        for k in ("all", "copy_long", "copy_short", "noncopy")
    }
    print("  Baseline bpb:", {k: round(v, 5) for k, v in base_bpb.items()}, flush=True)

    # Full 36-layer scan for W=128 across all 3 masks (pure, +sinks, +opening)
    # Plus W=2048 under +sinks on all 36 layers (since W=2048 only differs on 4k docs)
    layers_to_run = list(range(M.n)) if not a.smoke else [0, 5, 14, 18, 28, 35]
    configs = [
        ("W128_pure", 128, 0),
        ("W128_sinks4", 128, 4),
        ("W128_open32", 128, 32),
        ("W2048_sinks4", 2048, 4),
    ]
    results = {name: {} for name, _, _ in configs}

    for b in layers_to_run:
        tb = time.time()
        parts = []
        for cname, W, kp in configs:
            with swa_layer_hook(M, b, W=W, keep_prefix=kp, mask_cache=mask_cache):
                cur = score_stratified(M, ids, length, nbytes, cm, cd, a.batch_tokens)
            ds = delta_summary(cur, base, tags)
            results[cname][str(b)] = ds
            parts.append(f"{cname}={ds['all'][0]:+.5f}(cl={ds['copy_long'][0]:+.4f})")
        print(f"  block {b:2d} ({time.time()-tb:.1f}s): " + " | ".join(parts), flush=True)

    # Empirical 9-block Long-Range Attention Band [b_lo, b_hi] maximizing W128_sinks4 Δbpb
    best_band = None
    if not a.smoke:
        vals = np.array([results["W128_sinks4"][str(b)]["all"][0] for b in range(M.n)])
        cl_vals = np.array([results["W128_sinks4"][str(b)]["copy_long"][0] for b in range(M.n)])
        band_scores = []
        for start in range(0, M.n - 9 + 1):
            s_all = float(vals[start : start + 9].sum())
            s_cl = float(cl_vals[start : start + 9].sum())
            band_scores.append({"b_lo": start, "b_hi": start + 8, "sum_delta_bpb": round(s_all, 6), "sum_copy_long_delta_bpb": round(s_cl, 6)})
        band_scores.sort(key=lambda r: (r["sum_delta_bpb"], r["sum_copy_long_delta_bpb"]), reverse=True)
        best_band = band_scores[0]
        print(f"  [P0.2 Decision] Optimal 9-block Long-Range Attention Band: [{best_band['b_lo']}, {best_band['b_hi']}] "
              f"(sum Δbpb={best_band['sum_delta_bpb']:+.5f}, copy_long={best_band['sum_copy_long_delta_bpb']:+.4f})", flush=True)

    suffix = f"{a.rev}{'_smoke' if a.smoke else ''}"
    out = {
        "experiment": "P0.2_Sliding_Window_Scan",
        "rev": a.rev,
        "commit": M.commit,
        "n_docs": len(ids),
        "n_per_set": a.n_per_set,
        "max_len": a.max_len,
        "baseline_bpb": base_bpb,
        "results": results,
        "optimal_9block_band": best_band,
        "seconds": round(time.time() - t0, 1),
        "provenance": provenance({"rev": a.rev, "smoke": a.smoke}),
    }
    write_json(OUT_DIR / f"p02_sliding_window_{suffix}.json", out)

    md = [
        f"# P0.2 — Per-Layer Sliding-Window Scan with Sink & Opening Controls (`{suffix}`)",
        "",
        f"- **Commit:** `{M.commit}` | **Docs:** {len(ids)} ({a.n_per_set}/set × 4 sets, max_len={a.max_len}) | **Runtime:** {out['seconds']}s",
        f"- **Baseline bpb:** all=`{base_bpb['all']:.5f}`, copy_long(>128)=`{base_bpb['copy_long']:.5f}`, copy_short=`{base_bpb['copy_short']:.5f}`, noncopy=`{base_bpb['noncopy']:.5f}`",
    ]
    if best_band:
        md.append(
            f"- **Selected 9-Block Long-Range Attention Band (`P0.2` decision rule):** **`[{best_band['b_lo']}, {best_band['b_hi']}]`** "
            f"(summed `W128_sinks4` Δbpb=`{best_band['sum_delta_bpb']:+.5f}`, copy_long=`{best_band['sum_copy_long_delta_bpb']:+.4f}`)"
        )
    md += [
        "",
        "| Block `b` | `W128 pure` Δbpb | `W128 +sinks4` Δbpb | `W128 +open32` Δbpb | `W128 +sinks4` Copy>128 | `W128 +sinks4` NonCopy | `W2048 +sinks4` Δbpb |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in layers_to_run:
        r_p = results["W128_pure"][str(b)]["all"][0]
        r_s = results["W128_sinks4"][str(b)]["all"][0]
        r_o = results["W128_open32"][str(b)]["all"][0]
        r_cl = results["W128_sinks4"][str(b)]["copy_long"][0]
        r_nc = results["W128_sinks4"][str(b)]["noncopy"][0]
        r_2k = results["W2048_sinks4"][str(b)]["all"][0]
        md.append(f"| {b:2d} | {r_p:+.5f} | {r_s:+.5f} | {r_o:+.5f} | {r_cl:+.5f} | {r_nc:+.5f} | {r_2k:+.5f} |")
    (OUT_DIR / f"p02_sliding_window_{suffix}.md").write_text("\n".join(md) + "\n")
    print(f"[P0.2] Complete in {out['seconds']}s -> {OUT_DIR / f'p02_sliding_window_{suffix}.md'}", flush=True)


if __name__ == "__main__":
    main()
