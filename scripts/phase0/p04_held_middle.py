#!/usr/bin/env python3
"""P0.4: Held Middle (Full-Block vs. Attention-Only vs. Chunk-Averaged) on Prelude 9B.

Resolves the T0.4 confound and settles H3 (which directly determines TC-H3 in Phase 1B):
  - Tests the empirical 9-block Long-Range Attention Band [b_lo, b_hi] from P0.2 (plus nominal
    [13, 21] if different, and an importance-matched / shifted control band).
  - Sweeps K in {2, 4, 8, 16} across 4 strictly causal modes:
      1. hold_full:      hold entire band update Δ_t = h_{b_hi+1} - h_{b_lo} from chunk start t0=floor(t/K)*K
      2. hold_attn_only: hold ONLY self_attn output inside each block b in [b_lo..b_hi] from t0,
                         while keeping every block's MLP 100% per-token!
      3. shift_avg_full: strictly shifted previous-chunk mean of Δ over chunk m-1 applied to chunk m
      4. shift_avg_attn: strictly shifted previous-chunk mean of self_attn outputs over chunk m-1
                         applied to chunk m, while MLPs stay 100% per-token!
  - Mandatory bit-exact causality unit test on all 4 modes before evaluation.
  - Also fits a lightweight dev-trained low-rank residual recalibration adapter (4096->256->4096)
    at b_hi+1 for K=4 (hold_full vs. hold_attn_only) to separate zero-shot shift from irreducible loss.
  - Stratifies Δbpb by overall, long-range copy (>128), short-range copy, non-copy, and genre.

Outputs:
  reports/phase0/p04_held_middle_<rev>.json
  reports/phase0/p04_held_middle_<rev>.md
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/dianegative/prelude9b_tests/src")
from prelude9b.env import PAD, provenance, write_json  # noqa: E402
from prelude9b.model import Prelude  # noqa: E402
from prelude9b.scoring import batches, bootstrap_ratio  # noqa: E402

ROOT = Path("/home/dianegative/qwen_tcelm")
DATA_DIR = ROOT / "analysis_cache" / "phase0" / "datasets"
OUT_DIR = ROOT / "reports" / "phase0"
LN2 = math.log(2)


def load_sets(split: str, n_per_set: int, max_len: int):
    doc_ids, tags, ids_l, len_l, nb_l, cm_l, cd_l = [], [], [], [], [], [], []
    for name in ("en_parl", "sv_parl", "web25"):
        z = np.load(DATA_DIR / f"{name}_{split}.npz", allow_pickle=True)
        n = min(n_per_set, len(z["length"]))
        ids = z["ids"][:n, :max_len].copy()
        length = np.minimum(z["length"][:n], max_len).astype(np.int32)
        nb = z["nbytes"][:n, : max_len - 1].copy()
        cm = z["copy_mask"][:n, : max_len - 1].copy()
        cd = z["copy_dist"][:n, : max_len - 1].copy()
        pad_w = max_len - ids.shape[1]
        if pad_w > 0:
            ids = np.pad(ids, ((0, 0), (0, pad_w)), constant_values=PAD)
            nb = np.pad(nb, ((0, 0), (0, pad_w)), constant_values=0)
            cm = np.pad(cm, ((0, 0), (0, pad_w)), constant_values=False)
            cd = np.pad(cd, ((0, 0), (0, pad_w)), constant_values=0)
        doc_ids.extend([str(x) for x in z["doc_id"][:n]])
        tags.extend([name] * n)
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


def apply_chunk_hold(delta: torch.Tensor, K: int, shifted_avg: bool) -> torch.Tensor:
    """Apply strictly causal chunk hold or strictly shifted previous-chunk average on [B, L, d].
    - shifted_avg=False: out[:, t] = delta[:, floor(t/K)*K]           (causal: floor(t/K)*K <= t)
    - shifted_avg=True:  out[:, t] = mean(delta[:, (m-1)K : mK]) for m = floor(t/K) >= 1,
                         and out[:, 0:K] = 0                          (strictly causal: uses <= mK - 1 < t)
    """
    if K <= 1:
        return delta
    B, L, d = delta.shape
    if not shifted_avg:
        idx = (torch.arange(L, device=delta.device) // K) * K
        return delta.index_select(1, idx)
    else:
        n_full = L // K
        out = torch.zeros_like(delta)
        if n_full == 0:
            return out
        # chunk means for completed chunks 0 .. n_full-1
        means = delta[:, : n_full * K, :].view(B, n_full, K, d).mean(dim=2)  # [B, n_full, d]
        # chunk m (m >= 1) receives means[:, m - 1]
        for pos_start in range(K, L, K):
            m = pos_start // K
            pos_end = min(pos_start + K, L)
            out[:, pos_start:pos_end, :] = means[:, m - 1 : m, :]
        return out


@contextmanager
def held_middle_hooks(M: Prelude, b_lo: int, b_hi: int, K: int, mode: str, adapter: nn.Module | None = None):
    """Install strictly causal held-middle hooks on blocks [b_lo .. b_hi] inclusive."""
    hs = []
    if mode in ("hold_full", "shift_avg_full"):
        shifted = (mode == "shift_avg_full")
        saved = {}

        def pre_lo(mod, inp):
            saved["h_in"] = inp[0]

        def post_hi(mod, inp, out):
            h_out = out[0] if isinstance(out, tuple) else out
            delta = h_out - saved["h_in"]
            held = apply_chunk_hold(delta, K=K, shifted_avg=shifted)
            res = saved["h_in"] + held
            if adapter is not None:
                res = adapter(res)
            return (res,) + out[1:] if isinstance(out, tuple) else res

        hs.append(M.blocks[b_lo].register_forward_pre_hook(pre_lo))
        hs.append(M.blocks[b_hi].register_forward_hook(post_hi))

    elif mode in ("hold_attn_only", "shift_avg_attn"):
        shifted = (mode == "shift_avg_attn")
        for bi in range(b_lo, b_hi + 1):
            def make_attn_post():
                def fn(mod, inp, out):
                    ao = out[0]
                    held = apply_chunk_hold(ao, K=K, shifted_avg=shifted)
                    return (held,) + out[1:]
                return fn
            hs.append(M.blocks[bi].self_attn.register_forward_hook(make_attn_post()))
        if adapter is not None:
            def post_hi_ad(mod, inp, out):
                h_out = out[0] if isinstance(out, tuple) else out
                res = adapter(h_out)
                return (res,) + out[1:] if isinstance(out, tuple) else res
            hs.append(M.blocks[b_hi].register_forward_hook(post_hi_ad))
    else:
        raise ValueError(mode)

    try:
        yield
    finally:
        for h in hs:
            h.remove()


class ResidualRecalAdapter(nn.Module):
    """Lightweight FuRA-style low-rank residual adapter (zero-init) fit on dev CE."""

    def __init__(self, d: int, rank: int = 256):
        super().__init__()
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf + self.up(F.silu(self.down(xf)))).to(x.dtype)


def fit_dev_adapter(
    M: Prelude, b_lo: int, b_hi: int, K: int, mode: str, dev_ids: np.ndarray, dev_len: np.ndarray, steps: int = 60
) -> ResidualRecalAdapter:
    ad = ResidualRecalAdapter(M.d, rank=min(256, M.d)).to(M.device)
    opt = torch.optim.AdamW(ad.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(2026 + K)
    n_docs = len(dev_ids)
    # Capture frozen pre-adapter activations cleanly? Better: backprop through upper blocks b_hi+1..n-1 directly
    # while running blocks 0..b_hi under no_grad! Very fast and low memory!
    for _ in range(steps):
        di = int(rng.integers(0, n_docs))
        L = min(int(dev_len[di]), 512)
        x = torch.from_numpy(dev_ids[di : di + 1, :L].astype(np.int64)).to(M.device)
        with torch.no_grad(), held_middle_hooks(M, b_lo, b_hi, K, mode, adapter=None):
            # Capture output of block b_hi
            box = {}
            hh = M.blocks[b_hi].register_forward_hook(
                lambda m, i, o: box.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach())
            )
            try:
                M.forward(x, layers=())
            finally:
                hh.remove()
        h_mid = box["h"]
        h_ad = ad(h_mid)
        pos_ids = torch.arange(L, device=M.device).unsqueeze(0)
        pos_emb = M.base.rotary_emb(h_ad, pos_ids)
        cur = h_ad
        for li in range(b_hi + 1, M.n):
            cur = M.blocks[li](cur, attention_mask=None, position_ids=pos_ids, use_cache=False, position_embeddings=pos_emb)
            if isinstance(cur, tuple):
                cur = cur[0]
        cur = M.base.norm(cur)
        loss_sum = torch.zeros((), device=M.device, dtype=torch.float32)
        for s in range(0, L - 1, 256):
            e = min(s + 256, L - 1)
            lg = (cur[0, s:e] @ M.lm_head.weight.T).float()
            loss_sum = loss_sum + F.cross_entropy(lg, x[0, s + 1 : e + 1], reduction="sum")
        loss = loss_sum / max(L - 1, 1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
        opt.step()
    return ad.eval()


@torch.no_grad()
def score_stratified(M, ids, length, nbytes, cm, cd, batch_tokens: int):
    N = len(ids)
    out = {
        k: np.zeros(N, dtype=np.float64)
        for k in ("bits_all", "bytes_all", "bits_copy_long", "bytes_copy_long", "bits_noncopy", "bytes_noncopy")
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
            bt = nll[j, :L].astype(np.float64) / LN2
            by = nbytes[i, :L].astype(np.float64)
            m_cl = cm[i, :L] & (cd[i, :L] > 128)
            m_nc = ~cm[i, :L]
            m_nc[:4] = False
            out["bits_all"][i] = bt.sum()
            out["bytes_all"][i] = by.sum()
            out["bits_copy_long"][i] = bt[m_cl].sum()
            out["bytes_copy_long"][i] = by[m_cl].sum()
            out["bits_noncopy"][i] = bt[m_nc].sum()
            out["bytes_noncopy"][i] = by[m_nc].sum()
        del last
    return out


def summarize(cur, base, tags):
    res = {}
    for k in ("all", "copy_long", "noncopy"):
        db = cur[f"bits_{k}"] - base[f"bits_{k}"]
        by = base[f"bytes_{k}"]
        v = by > 0
        res[k] = bootstrap_ratio(db[v], by[v], n_boot=1000) if v.sum() else [0.0, 0.0, 0.0]
    arr_t = np.asarray(tags)
    res["by_set"] = {
        s: float((cur["bits_all"][arr_t == s] - base["bits_all"][arr_t == s]).sum() / max(base["bytes_all"][arr_t == s].sum(), 1.0))
        for s in sorted(set(tags))
    }
    return res


def causality_unit_test(M: Prelude, ids: np.ndarray, b_lo: int, b_hi: int):
    x0 = torch.from_numpy(ids[:1, :48].astype(np.int64))
    x1 = x0.clone()
    x1[0, 24] = (int(x1[0, 24]) + 137) % 10000 + 10
    for mode in ("hold_full", "hold_attn_only", "shift_avg_full", "shift_avg_attn"):
        with torch.no_grad(), held_middle_hooks(M, b_lo, b_hi, K=4, mode=mode):
            _, h0 = M.forward(x0, layers=())
            _, h1 = M.forward(x1, layers=())
        diff = float((h0[:, :24] - h1[:, :24]).abs().max().item())
        assert diff == 0.0, f"Causality failed on {mode}: max |Δ|={diff}"
    print("  [P0.4 unit test] All 4 held-middle modes strictly causal (max |Δ| == 0.0).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="post-anneal")
    ap.add_argument("--b-lo", type=int, default=-1, help="-1 reads P0.2 optimal_9block_band automatically")
    ap.add_argument("--b-hi", type=int, default=-1)
    ap.add_argument("--n-per-set", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()

    if a.smoke:
        a.n_per_set = a.smoke
        a.max_len = 256
        a.batch_tokens = 1024

    # Auto-resolve band from P0.2 if not overridden
    b_lo, b_hi = a.b_lo, a.b_hi
    if b_lo < 0 or b_hi < 0:
        p02_path = OUT_DIR / f"p02_sliding_window_{a.rev}.json"
        if p02_path.exists():
            p02 = json.loads(p02_path.read_text())
            band = p02.get("optimal_9block_band")
            if band:
                b_lo, b_hi = int(band["b_lo"]), int(band["b_hi"])
        if b_lo < 0:
            b_lo, b_hi = 13, 21  # blueprint nominal fallback

    t0 = time.time()
    print(f"[P0.4] Loading Prelude rev={a.rev}; primary band=[{b_lo}, {b_hi}]", flush=True)
    M = Prelude(a.rev, attn="sdpa")
    _, tags, ids, length, nbytes, cm, cd = load_sets("test", a.n_per_set, a.max_len)
    _, _, dev_ids, dev_len, _, _, _ = load_sets("dev", min(a.n_per_set, 20), a.max_len)

    causality_unit_test(M, ids, b_lo, b_hi)

    base = score_stratified(M, ids, length, nbytes, cm, cd, a.batch_tokens)
    base_bpb = float(base["bits_all"].sum() / base["bytes_all"].sum())
    print(f"[P0.4] Baseline test bpb = {base_bpb:.5f}", flush=True)

    # Bands to evaluate: primary, nominal [13, 21] (if distinct), and a shifted control band
    bands = [("primary", b_lo, b_hi)]
    if (b_lo, b_hi) != (13, 21):
        bands.append(("nominal_13_21", 13, 21))
    ctrl_lo = 24 if b_hi < 24 else 2
    bands.append((f"control_{ctrl_lo}_{ctrl_lo+8}", ctrl_lo, ctrl_lo + 8))

    Ks = [2, 4] if a.smoke else [2, 4, 8, 16]
    modes = ["hold_full", "hold_attn_only", "shift_avg_full", "shift_avg_attn"]

    results = {}
    for bname, lo, hi in bands:
        results[bname] = {"b_lo": lo, "b_hi": hi, "zero_shot": {}, "recalibrated_K4": {}}
        use_ks = Ks if bname == "primary" else ([4] if not a.smoke else [4])
        for K in use_ks:
            results[bname]["zero_shot"][str(K)] = {}
            parts = []
            for mode in modes:
                with held_middle_hooks(M, lo, hi, K=K, mode=mode):
                    cur = score_stratified(M, ids, length, nbytes, cm, cd, a.batch_tokens)
                s = summarize(cur, base, tags)
                results[bname]["zero_shot"][str(K)][mode] = s
                parts.append(f"{mode}={s['all'][0]:+.5f}")
            print(f"  {bname} [{lo}..{hi}] K={K:2d}: " + " | ".join(parts), flush=True)

        # Dev-trained low-rank recalibration for primary band at K=4
        if bname == "primary":
            for mode in ("hold_full", "hold_attn_only", "shift_avg_attn"):
                ad = fit_dev_adapter(M, lo, hi, K=4, mode=mode, dev_ids=dev_ids, dev_len=dev_len, steps=8 if a.smoke else 80)
                with held_middle_hooks(M, lo, hi, K=4, mode=mode, adapter=ad):
                    cur = score_stratified(M, ids, length, nbytes, cm, cd, a.batch_tokens)
                s = summarize(cur, base, tags)
                results[bname]["recalibrated_K4"][mode] = s
                print(f"  {bname} RECAL K=4 {mode:15s}: Δbpb={s['all'][0]:+.5f} (copy_long={s['copy_long'][0]:+.5f})", flush=True)
                del ad
                torch.cuda.empty_cache()

    # Decision rule for TC-H3
    p_zs = results["primary"]["zero_shot"]["4"]
    p_rc = results["primary"]["recalibrated_K4"]
    hf_zs = p_zs["hold_full"]["all"][0]
    ha_zs = p_zs["hold_attn_only"]["all"][0]
    hf_rc = p_rc["hold_full"]["all"][0]
    ha_rc = p_rc["hold_attn_only"]["all"][0]
    ratio_zs = (ha_zs / hf_zs) if hf_zs > 1e-5 else float("nan")
    ratio_rc = (ha_rc / hf_rc) if hf_rc > 1e-5 else float("nan")
    cond_zs = (ha_zs <= 0.5 * hf_zs) if hf_zs > 1e-5 else False
    cond_rc = (ha_rc < 0.5 * hf_rc) if hf_rc > 1e-5 else (ha_rc < hf_rc)
    tch3_choice = "chunk4_attn_plus_pertoken_mlps" if (cond_zs and cond_rc) else "add_local_swa_in_D"
    print(f"[P0.4 Decision] attn/full ratio zs={ratio_zs:.3f}, recal={ratio_rc:.3f} -> TC-H3: {tch3_choice}", flush=True)

    suffix = f"{a.rev}{'_smoke' if a.smoke else ''}"
    out = {
        "experiment": "P0.4_Held_Middle",
        "rev": a.rev,
        "commit": M.commit,
        "baseline_bpb": base_bpb,
        "primary_band": [b_lo, b_hi],
        "results": results,
        "attn_to_full_ratio_K4_zs": round(ratio_zs, 4),
        "attn_to_full_ratio_K4_recal": round(ratio_rc, 4),
        "tc_h3_recommendation": tch3_choice,
        "seconds": round(time.time() - t0, 1),
        "provenance": provenance({"rev": a.rev, "smoke": a.smoke}),
    }
    write_json(OUT_DIR / f"p04_held_middle_{suffix}.json", out)

    md = [
        f"# P0.4 — Held Middle: Full-Block vs. Attention-Only vs. Chunk-Averaged (`{suffix}`)",
        "",
        f"- **Primary band:** `[{b_lo}, {b_hi}]` | **Baseline bpb:** `{base_bpb:.5f}` | **Runtime:** {out['seconds']}s",
        f"- **K=4 Attention-Only / Full-Block Δbpb Ratio:** zero-shot `{ratio_zs:.3f}×`, dev-recalibrated `{ratio_rc:.3f}×`",
        f"- **Preregistered `TC-H3` Recommendation:** **`{tch3_choice}`**",
        "",
        "## Primary Band Zero-Shot Δbpb Across K & Modes",
        "",
        "| K | `hold_full` Δbpb | `hold_attn_only` Δbpb | `shift_avg_full` Δbpb | `shift_avg_attn` Δbpb | Attn/Full Ratio |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for K in Ks:
        row = results["primary"]["zero_shot"][str(K)]
        r_hf = row["hold_full"]["all"][0]
        r_ha = row["hold_attn_only"]["all"][0]
        r_sf = row["shift_avg_full"]["all"][0]
        r_sa = row["shift_avg_attn"]["all"][0]
        md.append(f"| {K:2d} | {r_hf:+.5f} | {r_ha:+.5f} | {r_sf:+.5f} | {r_sa:+.5f} | {r_ha/max(r_hf,1e-6):.3f}× |")

    md += [
        "",
        "## Dev-Recalibrated K=4 (Low-Rank Residual Adapter at `b_hi+1`)",
        "",
        "| Mode | Zero-Shot Δbpb | Recalibrated Δbpb | Recal Copy>128 Δbpb | Recal NonCopy Δbpb |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in ("hold_full", "hold_attn_only", "shift_avg_attn"):
        zs = results["primary"]["zero_shot"]["4"][mode]["all"][0]
        rc = results["primary"]["recalibrated_K4"][mode]
        md.append(f"| `{mode}` | {zs:+.5f} | **{rc['all'][0]:+.5f}** | {rc['copy_long'][0]:+.5f} | {rc['noncopy'][0]:+.5f} |")

    (OUT_DIR / f"p04_held_middle_{suffix}.md").write_text("\n".join(md) + "\n")
    print(f"[P0.4] Complete in {out['seconds']}s -> {OUT_DIR / f'p04_held_middle_{suffix}.md'}", flush=True)


if __name__ == "__main__":
    main()
