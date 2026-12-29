"""Phase 0 Eval-Only Latent Reasoning & Dynamic-Clock Probes (0 training GPU-h).

Runs three diagnostic probes directly on finished Phase 1 checkpoints/exports
(e.g., Hopper 280M x 6B exports for B1, TC-H3, TC-C1, TC-H2):

  Probe 0A — Latent Manifold Readiness (gate for Items 3 & 4):
    - Isotropy / effective rank (participation ratio, d90, mean pairwise cosine,
      sliced Epps-Pulley SIGReg statistic) on held-out chunk latents c_m.
    - 1st- and 2nd-order within-doc trajectory smoothness / curvature.
    - Next-chunk predictability (h = 1, 2, 4 chunks ahead) via ridge regression
      and a tiny 2-layer MLP vs persistence and linear-extrapolation baselines.

  Probe 0B — Surprisal-Boundary Alignment (gate & calibration for Dynamic K):
    - Per-token causal surprisal (-log p(x_t | x_<t)) and predictive entropy H_t
      from B1 across val_fwe_small, val_cosmo_small, val_web_raw_small.
    - Thresholds calibrated on val_fwe_small for target mean strides K_bar in {4, 6, 8},
      bounded span [1, 12], cross-domain drift check, and linguistic boundary
      alignment (word start, punctuation/clause) vs fixed stride K=4.

  Probe 0C — Item 1: Zero-Retraining Chunk-Level Beam Search:
    - Synthetic KV-lookup (ctx_1024, ctx_3800, 64 prompts) with B in {1, 2, 4}.
    - Multi-KV 2-fact lookup (12-16 tokens = 3-4 chunks, ctx_1024) comparing
      greedy (B=1), token beam (B=4), and chunk-boundary beam (B=4, K=4).
    - Held-out continuation generation (val_fwe + val_cosmo, 32 tokens = 8 chunks)
      comparing greedy, token beam (B=4), chunk beam (B=4), and 1-chunk lookahead
      chunk beam, cross-scored by B1 for fluency + Rep-4 + Distinct-3 + latency.

Usage:
  python scripts/phase1/eval_phase0_latent_probes.py \\
      --b1 <export_dir> --tc-h3 <export_dir> --tc-c1 <export_dir> [--tc-h2 <export_dir>] \\
      --val-dir data/val --out reports/phase0_latent_probes.json
  python scripts/phase1/eval_phase0_latent_probes.py --smoke --out /tmp/p0_smoke.json
"""
from __future__ import annotations

import argparse
import gc
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tcelm.data.loader import ValStream
from tcelm.eval.copy_lookup import build_synthetic_kv_prompts
from tcelm.eval.run import _doc_windows, load_model
from tcelm.hooks.latent_reg import doc_curvature_loss, sigreg_epps_pulley
from tcelm.model.kernels import same_doc
from tcelm.model.loss import token_logprobs
from tcelm.model.model import set_compile
from tcelm.utils import atomic_write_json

LN2 = math.log(2.0)


# ==============================================================================
# Probe 0A: Latent Manifold Readiness (TC-H3 vs TC-C1 vs TC-H2)
# ==============================================================================
@torch.no_grad()
def extract_chunk_latents(
    model,
    vs: ValStream,
    device: torch.device,
    seq_len: int = 4096,
    max_docs: int = 128,
    batch_tokens: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract concatenated chunk_latents [M, d] (fp32, CPU) and doc boundaries cu_chunks [S+1] (int64, CPU)."""
    wins = list(_doc_windows(vs, seq_len, max_docs))
    zs: list[torch.Tensor] = []
    cu_all = [0]
    total = 0
    use_amp = device.type == "cuda"

    i = 0
    while i < len(wins):
        batch, ntok = [], 0
        while i < len(wins) and ntok + (wins[i][2] - wins[i][1]) <= batch_tokens:
            batch.append(wins[i])
            ntok += wins[i][2] - wins[i][1]
            i += 1
        if not batch:
            batch = [wins[i]]
            i += 1
        seg_arrs = [vs.read(s, e - s).astype(np.int64) for _, s, e in batch]
        ids = np.concatenate(seg_arrs)
        lens = [len(a) for a in seg_arrs]
        cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=device)
        ids_t = torch.from_numpy(ids).to(device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(ids_t, cu)
        if out.chunk_latents is None or out.chunk_latents.shape[0] == 0:
            continue
        z_b = out.chunk_latents.detach().float().cpu()
        cu_b = out.chunk_cu_seqlens.detach().long().cpu().tolist()
        zs.append(z_b)
        for a, b in zip(cu_b[:-1], cu_b[1:]):
            if b > a:
                total += b - a
                cu_all.append(total)

    if not zs:
        return torch.zeros((0, model.cfg.d_model)), torch.tensor([0], dtype=torch.long)
    return torch.cat(zs, dim=0), torch.tensor(cu_all, dtype=torch.long)


def _fit_ridge_and_mlp(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    Y_te: torch.Tensor,
    device: torch.device,
    mlp_steps: int = 150,
    seed: int = 42,
) -> dict:
    """Compare persistence, ridge regression, and tiny 2-layer MLP predicting Y (d) from X (2*d or d)."""
    d = Y_tr.shape[1]
    # Persistence baseline: predict Y from the first d dims of X (= z_m)
    z_m_te = X_te[:, :d]
    y_mean = Y_te.mean(dim=0, keepdim=True)
    ss_tot = ((Y_te - y_mean) ** 2).sum().item() + 1e-12

    def score(pred: torch.Tensor) -> dict:
        mse = ((pred - Y_te) ** 2).mean().item()
        ss_res = ((pred - Y_te) ** 2).sum().item()
        r2 = 1.0 - ss_res / ss_tot
        cos = F.cosine_similarity(pred, Y_te, dim=-1).mean().item()
        return {"r2": round(r2, 4), "cos": round(cos, 4), "mse": round(mse, 5)}

    res = {"persistence": score(z_m_te)}
    if X_te.shape[1] == 2 * d:
        # Linear extrapolation: z_m + (z_m - z_{m-1})
        z_prev_te = X_te[:, d:]
        res["lin_extrap"] = score(2.0 * z_m_te - z_prev_te)

    # Closed-form Ridge on GPU/CPU in fp64 (fast for d <= 2048)
    Xtr_d = X_tr.to(device=device, dtype=torch.float64)
    Ytr_d = Y_tr.to(device=device, dtype=torch.float64)
    Xte_d = X_te.to(device=device, dtype=torch.float64)
    xm = Xtr_d.mean(dim=0, keepdim=True)
    ym = Ytr_d.mean(dim=0, keepdim=True)
    Xc = Xtr_d - xm
    Yc = Ytr_d - ym
    XtX = Xc.T @ Xc
    XtY = Xc.T @ Yc
    eye = torch.eye(X_tr.shape[1], device=device, dtype=torch.float64)
    # 80/20 split of train for ridge alpha selection
    n_tr = X_tr.shape[0]
    n_val = max(32, n_tr // 5)
    X_fit, Y_fit = Xc[:-n_val], Yc[:-n_val]
    X_cv, Y_cv = Xc[-n_val:], Yc[-n_val:]
    XtX_f = X_fit.T @ X_fit
    XtY_f = X_fit.T @ Y_fit
    best_a, best_mse = 10.0, float("inf")
    for alpha in (1.0, 10.0, 100.0, 1000.0):
        W = torch.linalg.solve(XtX_f + alpha * eye, XtY_f)
        mse_cv = ((X_cv @ W - Y_cv) ** 2).mean().item()
        if mse_cv < best_mse:
            best_mse, best_a = mse_cv, alpha
    W_best = torch.linalg.solve(XtX + best_a * eye, XtY)
    pred_ridge = ((Xte_d - xm) @ W_best + ym).float().cpu()
    res["ridge"] = {**score(pred_ridge), "alpha": best_a}

    # Tiny 2-layer residual MLP predictor (tests nonlinear manifold predictability)
    torch.manual_seed(seed)
    din = X_tr.shape[1]
    hid = min(1024, max(256, d))
    mlp = nn.Sequential(
        nn.Linear(din, hid),
        nn.SiLU(),
        nn.Linear(hid, d),
    ).to(device)
    nn.init.zeros_(mlp[2].weight)
    nn.init.zeros_(mlp[2].bias)
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-2)
    Xtr_f = X_tr.to(device)
    Ytr_f = Y_tr.to(device)
    Xte_f = X_te.to(device)
    bs = min(1024, Xtr_f.shape[0])
    for step in range(mlp_steps):
        idx = torch.randint(0, Xtr_f.shape[0], (bs,), device=device)
        xb, yb = Xtr_f[idx], Ytr_f[idx]
        pred = xb[:, :d] + mlp(xb)
        loss = F.mse_loss(pred, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred_mlp = (Xte_f[:, :d] + mlp(Xte_f)).cpu()
    res["mlp"] = score(pred_mlp)
    return res


def analyze_latent_manifold(
    z_raw: torch.Tensor,
    cu_chunks: torch.Tensor,
    device: torch.device,
    horizons: tuple[int, ...] = (1, 2, 4),
    mlp_steps: int = 150,
) -> dict:
    """Compute isotropy, effective rank, curvature, and multi-horizon predictability."""
    m, d = z_raw.shape
    if m < 16:
        return {"n_chunks": int(m), "error": "too_few_chunks"}

    norms = z_raw.norm(dim=-1)
    z = F.rms_norm(z_raw, (d,))  # unit-RMS per chunk (matches SIGRegCurvLoss)

    # 1. Isotropy / effective rank via covariance eigenvalues (computed on device)
    z_dev = z.to(device)
    zc = z_dev - z_dev.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, m - 1)
    eigvals = torch.linalg.eigvalsh(cov.double()).clamp(min=0.0).flip(0).cpu().numpy()
    eig_sum = float(eigvals.sum()) + 1e-12
    pr = float((eig_sum ** 2) / (float((eigvals ** 2).sum()) + 1e-12))
    cum = np.cumsum(eigvals) / eig_sum
    d90 = int(np.searchsorted(cum, 0.90) + 1)
    d99 = int(np.searchsorted(cum, 0.99) + 1)

    # Random pairwise cosine (20k pairs)
    rng = np.random.default_rng(1234)
    n_pairs = min(20000, m * 2)
    ia = torch.from_numpy(rng.integers(0, m, size=n_pairs))
    ib = torch.from_numpy(rng.integers(0, m, size=n_pairs))
    mask = ia != ib
    pair_cos = F.cosine_similarity(z[ia[mask]], z[ib[mask]], dim=-1)

    # SIGReg Epps-Pulley statistic (average over 4 seeds of 64 slices)
    sig_vals = [
        float(sigreg_epps_pulley(z_dev[: min(m, 16384)], n_slices=64, n_t=17, seed=100 + s).item())
        for s in range(4)
    ]

    # 2. Trajectory smoothness (strictly within doc boundaries)
    cu32 = cu_chunks.to(dtype=torch.int32)
    v1 = same_doc(cu32, m, 1).nonzero().squeeze(1)
    v2 = same_doc(cu32, m, 2).nonzero().squeeze(1)
    d1 = z[v1 + 1] - z[v1]
    step_mse = float((d1 ** 2).mean().item())
    step_cos = float(F.cosine_similarity(z[v1], z[v1 + 1], dim=-1).mean().item())
    curv_mse = float(doc_curvature_loss(z, cu32).item())
    if v2.numel() > 0:
        vel_a = z[v2 + 1] - z[v2]
        vel_b = z[v2 + 2] - z[v2 + 1]
        vel_cos = float(F.cosine_similarity(vel_a, vel_b, dim=-1).mean().item())
    else:
        vel_cos = float("nan")

    # 3. Multi-horizon next-chunk predictability (strictly split by document 70/30)
    n_docs = len(cu_chunks) - 1
    split_doc = max(1, int(0.7 * n_docs))
    split_tok = int(cu_chunks[split_doc].item())
    pred_out = {}
    for h in horizons:
        # Need z_{m-1}, z_m -> z_{m+h}: check same_doc(m-1, m+h) i.e. same_doc(cu, m, h+1) at idx = m-1
        vh = same_doc(cu32, m, h + 1).nonzero().squeeze(1)  # index of m-1
        if vh.numel() < 64:
            continue
        m_idx = vh + 1
        tr_mask = (m_idx + h) < split_tok
        te_mask = vh >= split_tok
        if tr_mask.sum().item() < 32 or te_mask.sum().item() < 32:
            continue
        # Cap to 16k train / 8k test for fast, bounded runtime
        tr_m = m_idx[tr_mask][:16384]
        te_m = m_idx[te_mask][:8192]
        X_tr = torch.cat([z[tr_m], z[tr_m - 1]], dim=-1)
        Y_tr = z[tr_m + h]
        X_te = torch.cat([z[te_m], z[te_m - 1]], dim=-1)
        Y_te = z[te_m + h]
        pred_out[f"h{h}"] = _fit_ridge_and_mlp(X_tr, Y_tr, X_te, Y_te, device=device, mlp_steps=mlp_steps)

    return {
        "n_chunks": int(m),
        "n_docs": int(n_docs),
        "raw_norm_mean": round(float(norms.mean().item()), 4),
        "raw_norm_std": round(float(norms.std().item()), 4),
        "participation_ratio": round(pr, 2),
        "pr_frac_of_d": round(pr / d, 4),
        "d90": d90,
        "d99": d99,
        "top1_var_share": round(float(eigvals[0] / eig_sum), 4),
        "top10_var_share": round(float(eigvals[:10].sum() / eig_sum), 4),
        "top64_var_share": round(float(eigvals[:64].sum() / eig_sum), 4),
        "pairwise_cos_mean": round(float(pair_cos.mean().item()), 4),
        "pairwise_cos_abs_mean": round(float(pair_cos.abs().mean().item()), 4),
        "sigreg_epps_pulley": round(float(np.mean(sig_vals)), 5),
        "step1_mse": round(step_mse, 5),
        "step1_cos": round(step_cos, 4),
        "curv2_mse": round(curv_mse, 5),
        "curv_over_step1": round(curv_mse / max(step_mse, 1e-12), 4),
        "vel_cos": round(vel_cos, 4) if math.isfinite(vel_cos) else None,
        "predictability": pred_out,
    }


# ==============================================================================
# Probe 0B: Surprisal-Boundary Alignment (gate & calibration for Dynamic K)
# ==============================================================================
def _classify_token_boundary(tok_str: str) -> str:
    if not tok_str:
        return "other"
    if tok_str[0] in (" ", "\n", "\t", "\r", "Ġ", "Ċ"):
        s = tok_str.lstrip(" \n\t\rĠĊ")
        if s and s[0] in ".,;:!?()[]{}\"'`—–-":
            return "punct"
        return "word_start"
    if tok_str[0] in ".,;:!?()[]{}\"'`—–-":
        return "punct"
    if tok_str[0].isdigit():
        return "digit"
    return "mid_word"


@torch.no_grad()
def collect_surprisal_and_entropy(
    model,
    vs: ValStream,
    device: torch.device,
    seq_len: int = 4096,
    max_docs: int = 120,
    batch_tokens: int = 16384,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Return per-document lists of (token_ids[L], surprisal_at_t[L], entropy_at_t[L]).
    Causality note:
      - surprisal_at_t[0] = 0.0; surprisal_at_t[t] = -log p(x_t | x_<t) for t >= 1 (causal at t!).
      - entropy_at_t[t] = H(p(. | x_<=t)) (causal predictive uncertainty at t!).
    """
    wins = list(_doc_windows(vs, seq_len, max_docs))
    use_amp = device.type == "cuda"
    w_out = model.output_weight
    bias = model.logit_bias()

    doc_ids, doc_surp, doc_ent = [], [], []
    i = 0
    while i < len(wins):
        batch, ntok = [], 0
        while i < len(wins) and ntok + (wins[i][2] - wins[i][1]) <= batch_tokens:
            batch.append(wins[i])
            ntok += wins[i][2] - wins[i][1]
            i += 1
        if not batch:
            batch = [wins[i]]
            i += 1
        seg_arrs = [vs.read(s, e - s).astype(np.int64) for _, s, e in batch]
        ids = np.concatenate(seg_arrs)
        lens = [len(a) for a in seg_arrs]
        cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=device)
        ids_t = torch.from_numpy(ids).to(device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            h = model(ids_t, cu).hidden

        # Compute exact fp32 next-token surprisal & entropy in chunks of 2048 tokens
        N = h.shape[0]
        ent_all = torch.empty(N, dtype=torch.float32, device=device)
        nll_next = torch.empty(N, dtype=torch.float32, device=device)
        lab_next = np.concatenate([np.append(a[1:], 0) for a in seg_arrs])
        lab_t = torch.from_numpy(lab_next).to(device)
        for s0 in range(0, N, 2048):
            e0 = min(N, s0 + 2048)
            logits = h[s0:e0].float() @ w_out.float().T
            if bias is not None:
                logits = logits + bias.float()
            lp = F.log_softmax(logits, dim=-1)
            p = lp.exp()
            ent_all[s0:e0] = -(p * lp).sum(dim=-1)
            nll_next[s0:e0] = -lp.gather(-1, lab_t[s0:e0, None]).squeeze(-1)

        ent_np = ent_all.cpu().numpy()
        nll_np = nll_next.cpu().numpy()
        off = 0
        for a in seg_arrs:
            L = len(a)
            surp = np.zeros(L, dtype=np.float32)
            if L > 1:
                surp[1:] = nll_np[off : off + L - 1]
            doc_ids.append(a)
            doc_surp.append(surp)
            doc_ent.append(ent_np[off : off + L].copy())
            off += L
    return doc_ids, doc_surp, doc_ent


def simulate_dynamic_boundaries(
    doc_ids: list[np.ndarray],
    doc_signal: list[np.ndarray],
    threshold: float,
    tok_classes: list[str],
    min_span: int = 1,
    max_span: int = 12,
    fixed_stride: int = 0,
) -> dict:
    """Simulate strictly causal chunk emission: close a chunk at t when signal[t] >= threshold
    (and span >= min_span) OR span == max_span. Token t+1 then starts the next chunk."""
    spans: list[int] = []
    next_tok_cls = Counter()
    end_tok_cls = Counter()
    clipped = 0

    for ids, sig in zip(doc_ids, doc_signal):
        L = len(ids)
        if L < 2:
            continue
        cur_span = 0
        for t in range(L):
            cur_span += 1
            if fixed_stride > 0:
                fire = (cur_span == fixed_stride)
            else:
                fire = (cur_span >= max_span) or (cur_span >= min_span and float(sig[t]) >= threshold)
            if fire:
                spans.append(cur_span)
                if cur_span >= max_span and fixed_stride == 0:
                    clipped += 1
                end_tok_cls[tok_classes[int(ids[t])]] += 1
                if t + 1 < L:
                    next_tok_cls[tok_classes[int(ids[t + 1])]] += 1
                cur_span = 0

    if not spans:
        return {"n_chunks": 0}
    sp = np.array(spans, dtype=np.float64)
    tot_next = max(1, sum(next_tok_cls.values()))
    tot_end = max(1, sum(end_tok_cls.values()))
    return {
        "n_chunks": int(len(spans)),
        "mean_span": round(float(sp.mean()), 3),
        "std_span": round(float(sp.std()), 3),
        "p50_span": round(float(np.percentile(sp, 50)), 2),
        "p90_span": round(float(np.percentile(sp, 90)), 2),
        "p99_span": round(float(np.percentile(sp, 99)), 2),
        "frac_clipped_max": round(clipped / len(spans), 4),
        "next_tok_word_start_frac": round(next_tok_cls["word_start"] / tot_next, 4),
        "next_tok_punct_frac": round(next_tok_cls["punct"] / tot_next, 4),
        "next_tok_mid_word_frac": round(next_tok_cls["mid_word"] / tot_next, 4),
        "end_tok_punct_frac": round(end_tok_cls["punct"] / tot_end, 4),
    }


def calibrate_threshold_for_stride(
    doc_ids: list[np.ndarray],
    doc_signal: list[np.ndarray],
    target_mean_span: float,
    min_span: int = 1,
    max_span: int = 12,
) -> float:
    """Binary search threshold so simulated causal chunking hits target_mean_span on calibration split."""
    all_sig = np.concatenate([s[1:] for s in doc_signal if len(s) > 1])
    lo, hi = float(np.percentile(all_sig, 1)), float(np.percentile(all_sig, 99.5))
    dummy_cls = ["other"] * (int(max(a.max() for a in doc_ids)) + 1)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        st = simulate_dynamic_boundaries(doc_ids[:40], doc_signal[:40], mid, dummy_cls, min_span, max_span)
        if st["mean_span"] < target_mean_span:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


# ==============================================================================
# Probe 0C: Item 1 — Zero-Retraining Chunk-Level Beam Search
# ==============================================================================
@torch.no_grad()
def _batch_last_logprobs(model, seqs: list[list[int]], device: torch.device) -> torch.Tensor:
    """Return fp32 log-probs [B, V] at the last token of each sequence in `seqs`."""
    use_amp = device.type == "cuda"
    lens = [len(s) for s in seqs]
    ids = torch.tensor([t for s in seqs for t in s], dtype=torch.long, device=device)
    cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=device)
    last_idx = cu[1:].long() - 1
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        h = model(ids, cu).hidden[last_idx]
    logits = h.float() @ model.output_weight.float().T
    b = model.logit_bias()
    if b is not None:
        logits = logits + b.float()
    return F.log_softmax(logits, dim=-1)


@torch.no_grad()
def token_beam_generate(
    model,
    prefix: list[int],
    n_steps: int,
    beam_width: int,
    device: torch.device,
) -> tuple[list[int], float]:
    """Exact token-level beam search of width B for n_steps tokens."""
    beams: list[tuple[float, list[int]]] = [(0.0, list(prefix))]
    for _ in range(n_steps):
        lps = _batch_last_logprobs(model, [b[1] for b in beams], device)  # [nb, V]
        topk_v, topk_i = torch.topk(lps, k=beam_width, dim=-1)
        cands = []
        for bi, (score, seq) in enumerate(beams):
            for k in range(beam_width):
                cands.append((score + float(topk_v[bi, k].item()), seq + [int(topk_i[bi, k].item())]))
        cands.sort(key=lambda x: x[0], reverse=True)
        beams = cands[:beam_width]
    best_score, best_seq = beams[0]
    return best_seq[len(prefix) :], best_score


@torch.no_grad()
def chunk_beam_generate(
    model,
    prefix: list[int],
    n_steps: int,
    beam_width: int,
    chunk_stride: int,
    device: torch.device,
    lookahead_chunks: int = 0,
) -> tuple[list[int], float]:
    """Item 1: Zero-retraining chunk-boundary beam search (branch at chunk boundaries,
    roll out each candidate chunk greedily inside the fast decoder D, then prune after
    the slow clock ticks on the completed K-token chunk — optionally with 1-chunk lookahead)."""
    K_s = int(chunk_stride)
    beams: list[tuple[float, list[int]]] = [(0.0, list(prefix))]
    emitted = 0

    while emitted < n_steps:
        # Advance to next chunk boundary (or n_steps)
        cur_len = len(beams[0][1])
        rem_in_chunk = K_s - (cur_len % K_s)
        step_span = min(rem_in_chunk, n_steps - emitted)

        # Branch: at the start of each chunk, expand every beam by top-B first tokens
        lps0 = _batch_last_logprobs(model, [b[1] for b in beams], device)
        topk_v, topk_i = torch.topk(lps0, k=beam_width, dim=-1)
        expanded: list[tuple[float, list[int]]] = []
        for bi, (score, seq) in enumerate(beams):
            for k in range(beam_width):
                expanded.append((score + float(topk_v[bi, k].item()), seq + [int(topk_i[bi, k].item())]))

        # Roll out the remaining (step_span - 1) tokens of the chunk greedily inside fast decoder D
        for _ in range(step_span - 1):
            lps = _batch_last_logprobs(model, [b[1] for b in expanded], device)
            mv, mi = lps.max(dim=-1)
            expanded = [
                (sc + float(mv[j].item()), seq + [int(mi[j].item())])
                for j, (sc, seq) in enumerate(expanded)
            ]

        # Optional 1-chunk lookahead: let the slow clock absorb the completed chunk, then score
        # 1 greedy lookahead chunk to evaluate whether the committed chunk latent leads cleanly!
        if lookahead_chunks > 0 and emitted + step_span < n_steps:
            la_seqs = [list(seq) for _, seq in expanded]
            la_bonus = [0.0] * len(expanded)
            for _ in range(lookahead_chunks * K_s):
                lps = _batch_last_logprobs(model, la_seqs, device)
                mv, mi = lps.max(dim=-1)
                for j in range(len(expanded)):
                    la_bonus[j] += float(mv[j].item())
                    la_seqs[j].append(int(mi[j].item()))
            order = sorted(range(len(expanded)), key=lambda j: expanded[j][0] + 0.5 * la_bonus[j], reverse=True)
            beams = [expanded[j] for j in order[:beam_width]]
        else:
            expanded.sort(key=lambda x: x[0], reverse=True)
            beams = expanded[:beam_width]
        emitted += step_span

    best_score, best_seq = beams[0]
    return best_seq[len(prefix) :], best_score


def build_multi_kv_prompts(
    tok,
    target_ctx_tokens: int = 1024,
    n_prompts: int = 64,
    n_facts: int = 2,
    seed: int = 3026,
    vocab_size: int = 49152,
) -> list[tuple[list[int], list[int]]]:
    """Multi-fact KV recall prompts where target spans 2-3 chunks (~10-16 tokens)."""
    rng = np.random.default_rng(seed + target_ctx_tokens)
    prompts = []
    if tok is None:
        for _ in range(n_prompts):
            n_pairs = max(12, (target_ctx_tokens - 20) // 9)
            slots = sorted(rng.choice(range(1, max(3, n_pairs // 3)), size=n_facts, replace=False).tolist())
            seq, tks, tvs = [], [], []
            for p in range(n_pairs):
                k = rng.integers(20, min(vocab_size, 200), size=3).tolist()
                v = rng.integers(20, min(vocab_size, 200), size=4).tolist()
                if p in slots:
                    tks.append(k)
                    tvs.append(v)
                seq.extend(k + [10] + v + [11])
            pref = seq + [12] + tks[0] + [13] + tks[1] + [10]
            val = tvs[0] + [13] + tvs[1]
            prompts.append((pref, val))
        return prompts

    alpha = list("abcdefghjkmnpqrstuvwxyz23456789")
    for _ in range(n_prompts):
        pairs, used_k = [], set()
        est_pairs = max(16, target_ctx_tokens // 12)
        while len(pairs) < est_pairs:
            k = "".join(rng.choice(alpha, size=6))
            if k in used_k:
                continue
            used_k.add(k)
            v = str(int(rng.integers(100000, 999999)))
            pairs.append((k, v))
        slots = sorted(rng.choice(range(1, max(3, len(pairs) // 4)), size=n_facts, replace=False).tolist())
        (k1, v1), (k2, v2) = pairs[slots[0]], pairs[slots[1]]
        lines = [f"Key {k} = {v}\n" for k, v in pairs]
        # Give a 1-shot formatting example from pair 0 so the format is unambiguous
        k0, v0 = pairs[0]
        query = f"Pair {k0} & {k0} -> {v0} ; {v0}\nPair {k1} & {k2} ->"
        pref_ids = tok.encode("".join(lines) + query)
        val_ids = tok.encode(f" {v1} ; {v2}")
        prompts.append((pref_ids, val_ids))
    return prompts


def _continuation_metrics(gen_list: list[list[int]]) -> dict:
    """Distinct-3 and 4-gram repetition across generated token sequences."""
    tot_3, uniq_3 = 0, set()
    rep4_num, rep4_den = 0, 0
    for seq in gen_list:
        for i in range(len(seq) - 2):
            uniq_3.add((seq[i], seq[i + 1], seq[i + 2]))
            tot_3 += 1
        seen4 = set()
        for i in range(len(seq) - 3):
            g = (seq[i], seq[i + 1], seq[i + 2], seq[i + 3])
            if g in seen4:
                rep4_num += 1
            seen4.add(g)
            rep4_den += 1
    return {
        "distinct_3": round(len(uniq_3) / max(1, tot_3), 4),
        "rep_4": round(rep4_num / max(1, rep4_den), 4),
    }


@torch.no_grad()
def cross_score_continuations(
    ref_model,
    prefixes: list[list[int]],
    gens: list[list[int]],
    device: torch.device,
) -> float:
    """Score generated continuations under reference model `ref_model` (mean NLL per generated token)."""
    use_amp = device.type == "cuda"
    tot_nll, tot_tok = 0.0, 0
    for pref, gen in zip(prefixes, gens):
        full = pref + gen
        ids = torch.tensor(full[:-1], dtype=torch.long, device=device)
        lab = torch.full((len(full) - 1,), -100, dtype=torch.long, device=device)
        s0 = len(pref) - 1
        lab[s0:] = torch.tensor(gen, dtype=torch.long, device=device)
        cu = torch.tensor([0, len(ids)], dtype=torch.int32, device=device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            h = ref_model(ids, cu).hidden
            nll, _, _ = token_logprobs(h, ref_model.output_weight, lab.clamp(min=0), bias=ref_model.logit_bias())
        tot_nll += float(nll[s0:].double().sum().item())
        tot_tok += len(gen)
    return round(tot_nll / max(1, tot_tok), 4)


def run_probe_0c_for_model(
    model,
    name: str,
    kv_1k: list[tuple[list[int], list[int]]],
    kv_38k: list[tuple[list[int], list[int]]],
    multi_kv: list[tuple[list[int], list[int]]],
    cont_prefixes: list[list[int]],
    device: torch.device,
    cont_steps: int = 32,
    chunk_stride: int = 4,
) -> tuple[dict, dict[str, list[list[int]]]]:
    """Run all Item 1 beam search comparisons for one model; return metrics + generated continuations."""
    res: dict = {"model": name}

    def eval_kv_set(prompts, widths=(1, 2, 4), do_chunk=False):
        out_set = {}
        for B in widths:
            t0 = time.perf_counter()
            em, tok_ok, tok_tot = 0, 0, 0
            for pref, val in prompts:
                gen, _ = token_beam_generate(model, pref, len(val), B, device)
                if gen == val:
                    em += 1
                tok_ok += sum(1 for a, b in zip(gen, val) if a == b)
                tok_tot += len(val)
            dt = time.perf_counter() - t0
            out_set[f"tok_beam_B{B}"] = {
                "em": round(em / max(1, len(prompts)), 4),
                "tok_acc": round(tok_ok / max(1, tok_tot), 4),
                "ms_per_prompt": round(1000.0 * dt / max(1, len(prompts)), 1),
            }
        if do_chunk:
            t0 = time.perf_counter()
            em, tok_ok, tok_tot = 0, 0, 0
            for pref, val in prompts:
                gen, _ = chunk_beam_generate(model, pref, len(val), 4, chunk_stride, device, lookahead_chunks=0)
                if gen == val:
                    em += 1
                tok_ok += sum(1 for a, b in zip(gen, val) if a == b)
                tok_tot += len(val)
            dt = time.perf_counter() - t0
            out_set["chunk_beam_B4"] = {
                "em": round(em / max(1, len(prompts)), 4),
                "tok_acc": round(tok_ok / max(1, tok_tot), 4),
                "ms_per_prompt": round(1000.0 * dt / max(1, len(prompts)), 1),
            }
        return out_set

    res["kv_1024"] = eval_kv_set(kv_1k, widths=(1, 2, 4), do_chunk=False)
    res["kv_3800"] = eval_kv_set(kv_38k, widths=(1, 2, 4), do_chunk=False)
    res["multi_kv_1024"] = eval_kv_set(multi_kv, widths=(1, 4), do_chunk=True)

    # Held-out multi-chunk continuations (32 tokens = 8 K=4 chunks)
    modes = [
        ("greedy_B1", lambda p: token_beam_generate(model, p, cont_steps, 1, device)),
        ("tok_beam_B4", lambda p: token_beam_generate(model, p, cont_steps, 4, device)),
        ("chunk_beam_B4", lambda p: chunk_beam_generate(model, p, cont_steps, 4, chunk_stride, device, 0)),
        ("chunk_beam_B4_la1", lambda p: chunk_beam_generate(model, p, cont_steps, 4, chunk_stride, device, 1)),
    ]
    cont_res = {}
    gens_by_mode: dict[str, list[list[int]]] = {}
    for mname, fn in modes:
        t0 = time.perf_counter()
        gens, scores = [], []
        for pref in cont_prefixes:
            g, sc = fn(pref)
            gens.append(g)
            scores.append(-sc / max(1, len(g)))
        dt = time.perf_counter() - t0
        gens_by_mode[mname] = gens
        cont_res[mname] = {
            "self_nll": round(float(np.mean(scores)), 4),
            **_continuation_metrics(gens),
            "ms_per_prompt": round(1000.0 * dt / max(1, len(cont_prefixes)), 1),
        }
    res["continuations"] = cont_res
    return res, gens_by_mode


# ==============================================================================
# Smoke mode & main entrypoint
# ==============================================================================
def _run_smoke(out_path: str):
    """Fast CPU/GPU synthetic smoke test covering Probes 0A, 0B, and 0C end-to-end."""
    from tcelm.config import ModelConfig, TwoClockConfig
    from tcelm.model.model import TCELM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_kw = dict(
        vocab_size=256, d_model=64, n_layers=6, ffn_dim=128,
        layer_pattern=["linear", "linear", "linear", "full"],
        n_heads=4, n_kv_heads=2, head_dim=16,
        dn_num_k_heads=4, dn_num_v_heads=4, dn_head_k_dim=16, dn_head_v_dim=16,
        attn_backend="sdpa", dn_backend="naive", conv_backend="torch", gated_norm_backend="torch",
    )
    m_b1 = TCELM(ModelConfig(**base_kw), init_seed=1).to(device).eval()
    m_tc = TCELM(
        ModelConfig(**base_kw, two_clock=TwoClockConfig(enabled=True, mode="h3_dual", stride=4, b_lo=2, b_hi=4)),
        init_seed=2,
    ).to(device).eval()

    # Fake ValStream with 20 synthetic docs of len 64
    rng = np.random.default_rng(7)
    docs = [rng.integers(1, 250, size=64, dtype=np.int64) for _ in range(20)]
    buf = np.concatenate(docs)
    starts = np.cumsum([0] + [len(d) for d in docs[:-1]])

    class _FakeVS:
        doc_starts = starts
        n_tokens = len(buf)
        def read(self, s, n):
            return buf[s : s + n]

    vs = _FakeVS()
    z, cu_c = extract_chunk_latents(m_tc, vs, device, seq_len=128, max_docs=20)
    p0a = analyze_latent_manifold(z, cu_c, device, horizons=(1, 2), mlp_steps=10)
    d_ids, d_surp, d_ent = collect_surprisal_and_entropy(m_b1, vs, device, seq_len=128, max_docs=20)
    tok_cls = ["word_start" if i % 4 == 0 else "mid_word" for i in range(256)]
    th = calibrate_threshold_for_stride(d_ids, d_surp, 4.0)
    p0b = simulate_dynamic_boundaries(d_ids, d_surp, th, tok_cls)
    kv1 = build_synthetic_kv_prompts(None, 48, n_prompts=2, seed=1, vocab_size=250)
    mkv = build_multi_kv_prompts(None, 48, n_prompts=2, seed=2, vocab_size=250)
    prefs = [d[:24].tolist() for d in docs[:2]]
    p0c, gens = run_probe_0c_for_model(m_tc, "smoke_tc", kv1, kv1, mkv, prefs, device, cont_steps=8)
    ref_nll = cross_score_continuations(m_b1, prefs, gens["chunk_beam_B4"], device)
    res = {"smoke": True, "probe_0a": p0a, "probe_0b": {"th": th, **p0b}, "probe_0c": p0c, "ref_nll": ref_nll}
    atomic_write_json(out_path, res)
    print("Phase 0 smoke PASS ->", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--b1", default="")
    ap.add_argument("--tc-h3", default="")
    ap.add_argument("--tc-c1", default="")
    ap.add_argument("--tc-h2", default="")
    ap.add_argument("--val-dir", default="data/val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-docs-0a", type=int, default=160)
    ap.add_argument("--max-docs-0b", type=int, default=150)
    ap.add_argument("--kv-prompts", type=int, default=64)
    ap.add_argument("--cont-prompts", type=int, default=48)
    ap.add_argument("--cont-steps", type=int, default=32)
    args = ap.parse_args()

    if args.smoke:
        _run_smoke(args.out)
        return

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_compile(False)

    from tcelm.tokenizer import get_tokenizer

    tok = get_tokenizer("")
    tok_classes = [_classify_token_boundary(tok.decode([tid])) for tid in range(tok.vocab_size)]

    results: dict = {
        "protocol": "phase0_latent_probes_v1",
        "checkpoints": {"b1": args.b1, "tc_h3": args.tc_h3, "tc_c1": args.tc_c1, "tc_h2": args.tc_h2},
        "probe_0a_manifold": {},
        "probe_0b_dynamic_boundaries": {},
        "probe_0c_chunk_beam": {},
    }

    # --- Load B1 first (used for Probe 0B, Probe 0C baseline, and Probe 0C cross-scoring) ---
    print("[P0] Loading B1...", flush=True)
    m_b1, cfg_b1 = load_model(args.b1, device=device)

    # --- Probe 0B: Surprisal-Boundary Alignment ---
    print("[P0B] Running Surprisal-Boundary Alignment on B1...", flush=True)
    t0 = time.time()
    splits_0b = ["val_fwe_small", "val_cosmo_small", "val_web_raw_small"]
    sig_cache = {}
    for sp in splits_0b:
        vs = ValStream(args.val_dir, sp)
        sig_cache[sp] = collect_surprisal_and_entropy(m_b1, vs, device, max_docs=args.max_docs_0b)
        print(f"  collected {sp}: {len(sig_cache[sp][0])} docs", flush=True)

    p0b: dict = {"calibrated_on": "val_fwe_small", "fixed_k4": {}, "surprisal": {}, "entropy": {}}
    fwe_ids, fwe_surp, fwe_ent = sig_cache["val_fwe_small"]
    for sp in splits_0b:
        d_ids, d_surp, _ = sig_cache[sp]
        p0b["fixed_k4"][sp] = simulate_dynamic_boundaries(d_ids, d_surp, 0.0, tok_classes, fixed_stride=4)

    for sig_name, sig_idx in (("surprisal", 1), ("entropy", 2)):
        for target_k in (4.0, 6.0, 8.0):
            key = f"target_k{int(target_k)}"
            th_m1 = calibrate_threshold_for_stride(fwe_ids, sig_cache["val_fwe_small"][sig_idx], target_k, min_span=1, max_span=12)
            th_m2 = calibrate_threshold_for_stride(fwe_ids, sig_cache["val_fwe_small"][sig_idx], target_k, min_span=2, max_span=12)
            entry = {"threshold_min1": th_m1, "threshold_min2": th_m2, "splits_min1": {}, "splits_min2": {}}
            for sp in splits_0b:
                d_ids = sig_cache[sp][0]
                d_sig = sig_cache[sp][sig_idx]
                entry["splits_min1"][sp] = simulate_dynamic_boundaries(d_ids, d_sig, th_m1, tok_classes, min_span=1, max_span=12)
                entry["splits_min2"][sp] = simulate_dynamic_boundaries(d_ids, d_sig, th_m2, tok_classes, min_span=2, max_span=12)
            p0b[sig_name][key] = entry
    p0b["seconds"] = round(time.time() - t0, 1)
    results["probe_0b_dynamic_boundaries"] = p0b
    print(f"[P0B] Done in {p0b['seconds']}s", flush=True)

    # Prepare Probe 0C prompts (shared across all models)
    kv_1k = build_synthetic_kv_prompts(tok, target_ctx_tokens=1024, n_prompts=args.kv_prompts, seed=2026)
    kv_38k = build_synthetic_kv_prompts(tok, target_ctx_tokens=3800, n_prompts=args.kv_prompts, seed=2026)
    multi_kv = build_multi_kv_prompts(tok, target_ctx_tokens=1024, n_prompts=args.kv_prompts, seed=3026)

    cont_prefixes: list[list[int]] = []
    half = args.cont_prompts // 2
    for sp, need in (("val_fwe_small", half), ("val_cosmo_small", args.cont_prompts - half)):
        d_ids = sig_cache[sp][0]
        got = 0
        for arr in d_ids:
            if len(arr) >= 320:
                cont_prefixes.append(arr[:256].tolist())
                got += 1
                if got >= need:
                    break
    del sig_cache

    # --- Probe 0C for B1 ---
    print("[P0C] Running Item 1 beam search on B1...", flush=True)
    t0 = time.time()
    p0c_b1, gens_b1 = run_probe_0c_for_model(
        m_b1, "B1", kv_1k, kv_38k, multi_kv, cont_prefixes, device, cont_steps=args.cont_steps, chunk_stride=4
    )
    for mname, gens in gens_b1.items():
        p0c_b1["continuations"][mname]["ref_b1_nll"] = cross_score_continuations(m_b1, cont_prefixes, gens, device)
    p0c_b1["seconds"] = round(time.time() - t0, 1)
    results["probe_0c_chunk_beam"]["B1"] = p0c_b1
    print(f"[P0C] B1 done in {p0c_b1['seconds']}s", flush=True)

    # Keep B1 on CPU to cross-score other models later, freeing GPU VRAM cleanly
    m_b1_cpu = m_b1.cpu()
    del m_b1
    torch.cuda.empty_cache()

    # --- Probe 0A + Probe 0C for Two-Clock models ---
    tc_specs = [("TC-H3", args.tc_h3, True), ("TC-C1", args.tc_c1, True)]
    if args.tc_h2:
        tc_specs.append(("TC-H2", args.tc_h2, False))

    saved_gens: dict[str, dict[str, list[list[int]]]] = {}
    for label, ckpt_path, run_0c in tc_specs:
        if not ckpt_path:
            continue
        print(f"[P0A] Loading {label} from {ckpt_path}...", flush=True)
        model, _ = load_model(ckpt_path, device=device)

        # Probe 0A on val_fwe_small and val_cosmo_small
        t0 = time.time()
        m_res = {}
        for sp in ("val_fwe_small", "val_cosmo_small"):
            vs = ValStream(args.val_dir, sp)
            z_raw, cu_c = extract_chunk_latents(model, vs, device, max_docs=args.max_docs_0a)
            m_res[sp] = analyze_latent_manifold(z_raw, cu_c, device, horizons=(1, 2, 4), mlp_steps=150)
            print(
                f"  [P0A {label} {sp}] chunks={m_res[sp]['n_chunks']} PR={m_res[sp]['participation_ratio']} "
                f"SIGReg={m_res[sp]['sigreg_epps_pulley']} curv={m_res[sp]['curv2_mse']} "
                f"h1_mlp_r2={m_res[sp]['predictability'].get('h1', {}).get('mlp', {}).get('r2')}",
                flush=True,
            )
        m_res["seconds"] = round(time.time() - t0, 1)
        results["probe_0a_manifold"][label] = m_res

        if run_0c:
            print(f"[P0C] Running Item 1 beam search on {label}...", flush=True)
            t0 = time.time()
            p0c_m, gens_m = run_probe_0c_for_model(
                model, label, kv_1k, kv_38k, multi_kv, cont_prefixes, device,
                cont_steps=args.cont_steps, chunk_stride=int(model.cfg.two_clock.stride),
            )
            p0c_m["seconds"] = round(time.time() - t0, 1)
            results["probe_0c_chunk_beam"][label] = p0c_m
            saved_gens[label] = gens_m
            print(f"[P0C] {label} done in {p0c_m['seconds']}s", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Cross-score TC-H3 & TC-C1 continuations under B1 for unbiased external fluency NLL
    if saved_gens:
        print("[P0C] Cross-scoring TC-H3/TC-C1 continuations with B1...", flush=True)
        m_b1 = m_b1_cpu.to(device).eval()
        for label, gdict in saved_gens.items():
            for mname, gens in gdict.items():
                results["probe_0c_chunk_beam"][label]["continuations"][mname]["ref_b1_nll"] = (
                    cross_score_continuations(m_b1, cont_prefixes, gens, device)
                )

    results["total_seconds"] = round(time.time() - t_start, 1)
    atomic_write_json(args.out, results)
    print(f"[P0] ALL PROBES COMPLETE in {results['total_seconds']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
