#!/usr/bin/env python3
"""P0.7b — Gentle SIGReg + 2nd-Order Curvature Sweep on Prelude 9B b_lo=15 Chunks.

Pins the non-destructive (lambda_sig, lambda_curv) sweet spot for Phase 1B TC-C1
after P0.7 showed lambda_sig=0.05 over-regularized C1_SIGReg_Curv (+0.445 vs +0.368 bpb).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/dianegative/prelude9b_tests/src")
from prelude9b.env import provenance, write_json  # noqa: E402
from prelude9b.model import Prelude  # noqa: E402
from prelude9b.scoring import bootstrap_ratio  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p07_latent_zoo import (  # noqa: E402
    LN2,
    OUT_DIR,
    ChunkCompressor,
    eval_axis4_downstream_splice,
    evaluate_axes_1_2_3,
    extract_layer_states,
    load_sets,
    pack_chunks,
    sigreg_loss,
)


def train_cont_reg(
    X_dev: torch.Tensor,
    doc_spans: list[tuple[int, int]],
    d_c: int,
    steps: int,
    batch_size: int,
    lam_sig: float,
    lam_curv: float,
    device: str,
) -> ChunkCompressor:
    mean = X_dev.mean(dim=0)
    scale = float((X_dev - mean).pow(2).mean().sqrt().item()) + 1e-6
    model = ChunkCompressor(X_dev.shape[1], d_c, "C1_SIGReg_Curv", mean, scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    X_gpu = X_dev.to(device)
    N = X_gpu.shape[0]
    rng = torch.Generator(device=device).manual_seed(2026)

    triples = [m for a, b in doc_spans for m in range(a, b - 2)]
    triples_t = torch.tensor(triples, dtype=torch.long, device=device)

    model.train()
    for _ in range(steps):
        if (lam_sig > 0 or lam_curv > 0) and len(triples_t) > 0:
            nb = max(16, batch_size // 3)
            ti = triples_t[torch.randint(0, len(triples_t), (nb,), generator=rng, device=device)]
            idx = torch.stack([ti, ti + 1, ti + 2], dim=1).reshape(-1)
            xb = X_gpu[idx]
            xh, _, z, _, _ = model(xb)
            recon = F.mse_loss(xh, xb) / (scale ** 2)
            loss = recon
            if lam_sig > 0:
                loss = loss + lam_sig * sigreg_loss(z)
            if lam_curv > 0:
                z3 = z.view(nb, 3, d_c)
                loss = loss + lam_curv * ((z3[:, 2] - 2.0 * z3[:, 1] + z3[:, 0]) ** 2).mean()
        else:
            idx = torch.randint(0, N, (min(batch_size, N),), generator=rng, device=device)
            xb = X_gpu[idx]
            xh, _, _, _, _ = model(xb)
            loss = F.mse_loss(xh, xb) / (scale ** 2)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="post-anneal")
    ap.add_argument("--b-lo", type=int, default=15)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--d-c", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--n-dev-per-set", type=int, default=24)
    ap.add_argument("--n-test-per-set", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-tokens", type=int, default=4096)
    a = ap.parse_args()

    t0 = time.time()
    M = Prelude(a.rev, attn="sdpa")
    b_lo = a.b_lo

    _, _, dev_ids, dev_len, _, _, _ = load_sets("dev", a.n_dev_per_set, a.max_len)
    _, _, test_ids, test_len, test_nb, test_cm, test_cd = load_sets("test", a.n_test_per_set, a.max_len)

    print(f"[P0.7b] Extracting b_lo={b_lo} chunks (dev={len(dev_ids)}, test={len(test_ids)})...", flush=True)
    H_dev, _ = extract_layer_states(M, b_lo, dev_ids, dev_len, a.batch_tokens)
    H_test, base_nlls = extract_layer_states(M, b_lo, test_ids, test_len, a.batch_tokens)

    N = len(test_ids)
    base = {k: np.zeros(N, dtype=np.float64) for k in ("bits_all", "bytes_all", "bits_copy_long", "bytes_copy_long", "bits_noncopy", "bytes_noncopy")}
    for i in range(N):
        L = int(test_len[i]) - 1
        bt = base_nlls[i][:L].astype(np.float64) / LN2
        by = test_nb[i, :L].astype(np.float64)
        m_cl = test_cm[i, :L] & (test_cd[i, :L] > 128)
        m_nc = ~test_cm[i, :L]
        m_nc[:4] = False
        base["bits_all"][i] = bt.sum()
        base["bytes_all"][i] = by.sum()
        base["bits_copy_long"][i] = bt[m_cl].sum()
        base["bytes_copy_long"][i] = by[m_cl].sum()
        base["bits_noncopy"][i] = bt[m_nc].sum()
        base["bytes_noncopy"][i] = by[m_nc].sum()
    base_bpb = float(base["bits_all"].sum() / base["bytes_all"].sum())
    print(f"[P0.7b] Baseline test bpb={base_bpb:.5f}", flush=True)

    X_dev, dev_spans = pack_chunks(H_dev, dev_len, K=a.K)
    X_test, test_spans = pack_chunks(H_test, test_len, K=a.K)

    grid = [
        ("C0_0_0", 0.0, 0.0),
        ("sig1e-4_c1e-3", 1e-4, 1e-3),
        ("sig1e-3_c0", 1e-3, 0.0),
        ("sig1e-3_c1e-3", 1e-3, 1e-3),
        ("sig5e-3_c5e-3", 5e-3, 5e-3),
        ("sig1e-2_c1e-2", 1e-2, 1e-2),
        ("sig5e-2_c2e-2", 5e-2, 2e-2),
    ]

    results = {}
    for name, lsig, lcurv in grid:
        tn = time.time()
        model = train_cont_reg(X_dev, dev_spans, a.d_c, a.steps, 256, lsig, lcurv, M.device)
        m123 = evaluate_axes_1_2_3(model, X_test, test_spans, M.device)
        Xh_cpu = m123.pop("X_hat_cpu")
        cur = eval_axis4_downstream_splice(
            M, b_lo, Xh_cpu, test_spans, H_test, test_ids, test_len, test_nb, test_cm, test_cd, a.K, a.batch_tokens
        )
        axis4 = {}
        for k in ("all", "copy_long", "noncopy"):
            db = cur[f"bits_{k}"] - base[f"bits_{k}"]
            by = base[f"bytes_{k}"]
            v = by > 0
            axis4[k] = bootstrap_ratio(db[v], by[v], n_boot=1000) if v.sum() else [0.0, 0.0, 0.0]
        m123["axis4_downstream_delta_bpb"] = axis4
        m123["lam_sig"] = lsig
        m123["lam_curv"] = lcurv
        m123["sec"] = round(time.time() - tn, 1)
        results[name] = m123
        print(
            f"  {name:15s} ({m123['sec']:4.1f}s): relMSE={m123['rel_mse']:.4f} | "
            f"ret@0.1={m123['stability']['eps_0.10']['soft_retention']:.3f} | "
            f"RSA={m123['pop_rsa']:.3f} | R2={m123['next_chunk_r2']:.3f} | "
            f"Δbpb={axis4['all'][0]:+.5f}",
            flush=True,
        )
        del model, Xh_cpu
        torch.cuda.empty_cache()

    out = {
        "experiment": "P0.7b_Gentle_SIGReg_Curv_Sweep",
        "rev": a.rev,
        "commit": M.commit,
        "b_lo": b_lo,
        "K": a.K,
        "d_c": a.d_c,
        "steps": a.steps,
        "baseline_bpb": base_bpb,
        "results": results,
        "seconds": round(time.time() - t0, 1),
        "provenance": provenance({"rev": a.rev}),
    }
    write_json(OUT_DIR / f"p07b_sigreg_sweep_{a.rev}.json", out)

    md = [
        f"# P0.7b — Gentle SIGReg + Curvature Sweep (`{a.rev}`, `b_lo={b_lo}`)",
        "",
        f"- **Baseline bpb:** `{base_bpb:.5f}` | **Runtime:** `{out['seconds']}s`",
        "",
        "| Config | `λ_sig` | `λ_curv` | Rel-MSE | SoftRet@0.1σ | Pop RSA | Next-R² | Prelude Δbpb (95% CI) | Copy>128 Δbpb |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, _, _ in grid:
        r = results[name]
        d4 = r["axis4_downstream_delta_bpb"]["all"]
        dc = r["axis4_downstream_delta_bpb"]["copy_long"][0]
        md.append(
            f"| `{name}` | {r['lam_sig']:g} | {r['lam_curv']:g} | {r['rel_mse']:.4f} | "
            f"{r['stability']['eps_0.10']['soft_retention']:.4f} | {r['pop_rsa']:.3f} | {r['next_chunk_r2']:.3f} | "
            f"**{d4[0]:+.5f}** [{d4[1]:+.5f}, {d4[2]:+.5f}] | {dc:+.4f} |"
        )
    (OUT_DIR / f"p07b_sigreg_sweep_{a.rev}.md").write_text("\n".join(md) + "\n")
    print(f"[P0.7b] Done in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
