#!/usr/bin/env python3
"""P0.3: Checkpoint Splice (2.6T & pre-anneal -> post-anneal) with Four Joins & Controls.

Respects Prelude's single-checkpoint memory rule: loads ONLY ONE 9B checkpoint at a time!
  Phase A: Load each source checkpoint (stage1-step_0307200 [2.6T], pre-anneal [8.0T], post-anneal [10.0T])
           one by one, extract hidden states at cut depths k in {4, 8, 12, 16, 18, 24, 27, 30} on
           dev (for fitting joins) and test (for evaluation), plus native baseline NLLs on test.
           Also extracts early blocks fed with post-anneal embeddings (explicit embedding-source control).
  Phase B: Fit 4 joins strictly on dev:
           (1) none (identity)
           (2) orthogonal Procrustes (SVD of X^T Y -> Q = U V^T)
           (3) linear ridge (closed-form ridge with α tuned on held-out dev split)
           (4) residual MLP (4096->512->4096, zero-init residual, trained on dev MSE + upper-block CE)
  Phase C: Load post-anneal once and evaluate all forward splices (2.6T->post, pre->post, self-stitch post->post)
           through upper blocks k..35 + norm + lm_head; then load pre-anneal once for reverse splice
           (post 0..k-1 -> pre k..35) to quantify how much of the 5-9% decay gain lives in upper blocks!

Outputs:
  reports/phase0/p03_checkpoint_splice.json
  reports/phase0/p03_checkpoint_splice.md
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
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
CACHE_DIR = ROOT / "analysis_cache" / "phase0" / "p03"
OUT_DIR = ROOT / "reports" / "phase0"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
LN2 = math.log(2)

CUTS = [4, 8, 12, 16, 18, 24, 27, 30]


def load_subset(split: str, n_per_set: int, max_len: int):
    doc_ids, tags, ids_l, len_l, nb_l = [], [], [], [], []
    for name in ("en_parl", "sv_parl", "web25"):
        z = np.load(DATA_DIR / f"{name}_{split}.npz", allow_pickle=True)
        n = min(n_per_set, len(z["length"]))
        ids = z["ids"][:n, :max_len].copy()
        length = np.minimum(z["length"][:n], max_len).astype(np.int32)
        nb = z["nbytes"][:n, : max_len - 1].copy()
        pad_w = max_len - ids.shape[1]
        if pad_w > 0:
            ids = np.pad(ids, ((0, 0), (0, pad_w)), constant_values=PAD)
            nb = np.pad(nb, ((0, 0), (0, pad_w)), constant_values=0)
        doc_ids.extend([str(x) for x in z["doc_id"][:n]])
        tags.extend([name] * n)
        ids_l.append(ids)
        len_l.append(length)
        nb_l.append(nb)
    return doc_ids, tags, np.concatenate(ids_l, 0), np.concatenate(len_l, 0), np.concatenate(nb_l, 0)


@torch.no_grad()
def extract_checkpoint_states(
    rev: str,
    cuts: list[int],
    dev_ids: np.ndarray,
    dev_len: np.ndarray,
    test_ids: np.ndarray,
    test_len: np.ndarray,
    test_nb: np.ndarray,
    batch_tokens: int,
    override_embed_weight: torch.Tensor | None = None,
) -> dict:
    """Load `rev`, extract flattened dev states (for join fitting), full [N, L, d] test states (bf16 on CPU),
    and native baseline test per-doc bits/bytes."""
    M = Prelude(rev, attn="sdpa")
    orig_w = None
    if override_embed_weight is not None:
        orig_w = M.base.embed_tokens.weight.data.clone()
        M.base.embed_tokens.weight.data.copy_(override_embed_weight.to(M.device, M.base.embed_tokens.weight.dtype))

    # Extract dev states (subsampled cleanly: every token of dev docs -> [N_dev_tok, d] bf16)
    dev_states = {k: [] for k in cuts}
    for sel in batches(dev_len, batch_tokens):
        Lmax = int(dev_len[sel].max())
        x = torch.from_numpy(dev_ids[sel, :Lmax].astype(np.int64))
        for j, i in enumerate(sel):
            x[j, dev_len[i] :] = PAD
        st, _ = M.forward(x, layers=cuts)
        for k in cuts:
            hk = st[k].cpu()
            for j, i in enumerate(sel):
                dev_states[k].append(hk[j, : int(dev_len[i])].clone())
        del st
    dev_cat = {k: torch.cat(dev_states[k], dim=0) for k in cuts}  # [T_dev, d] bf16

    # Extract test states & baseline NLL
    N_test, L_test = test_ids.shape
    test_states = {k: torch.zeros((N_test, L_test, M.d), dtype=torch.bfloat16) for k in cuts}
    base_bits = np.zeros(N_test, dtype=np.float64)
    base_byts = np.zeros(N_test, dtype=np.float64)
    for sel in batches(test_len, batch_tokens):
        Lmax = int(test_len[sel].max())
        x = torch.from_numpy(test_ids[sel, :Lmax].astype(np.int64))
        for j, i in enumerate(sel):
            x[j, test_len[i] :] = PAD
        st, last = M.forward(x, layers=cuts)
        nll = M.nll(last, x).float().cpu().numpy()
        for k in cuts:
            hk = st[k].cpu()
            for j, i in enumerate(sel):
                L = int(test_len[i])
                test_states[k][i, :L] = hk[j, :L]
        for j, i in enumerate(sel):
            L = int(test_len[i]) - 1
            base_bits[i] = float(nll[j, :L].sum()) / LN2
            base_byts[i] = float(test_nb[i, :L].sum())
        del st, last

    emb_cpu = None
    if override_embed_weight is None:
        emb_cpu = M.base.embed_tokens.weight.detach().cpu().clone()
    elif orig_w is not None:
        M.base.embed_tokens.weight.data.copy_(orig_w)

    commit = M.commit
    del M
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "rev": rev,
        "commit": commit,
        "dev_states": dev_cat,
        "test_states": test_states,
        "base_bits": base_bits,
        "base_byts": base_byts,
        "embed_weight": emb_cpu,
    }


def fit_procrustes(X: torch.Tensor, Y: torch.Tensor, device: str = "cuda") -> torch.Tensor:
    """Exact orthogonal Procrustes Q minimizing ||X Q - Y||_F^2 (Q^T Q = I)."""
    Xf = X.to(device=device, dtype=torch.float32)
    Yf = Y.to(device=device, dtype=torch.float32)
    M = Xf.T @ Yf
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    Q = U @ Vt
    return Q.cpu()


def fit_ridge(X: torch.Tensor, Y: torch.Tensor, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor, float]:
    """Closed-form ridge regression X W + b -> Y with α selected on 20% dev holdout."""
    N = X.shape[0]
    n_tr = int(N * 0.8)
    Xtr = X[:n_tr].to(device=device, dtype=torch.float32)
    Ytr = Y[:n_tr].to(device=device, dtype=torch.float32)
    Xva = X[n_tr:].to(device=device, dtype=torch.float32)
    Yva = Y[n_tr:].to(device=device, dtype=torch.float32)

    mx = Xtr.mean(0, keepdim=True)
    my = Ytr.mean(0, keepdim=True)
    Xc = Xtr - mx
    Yc = Ytr - my
    XtX = Xc.T @ Xc
    XtY = Xc.T @ Yc
    d = X.shape[1]
    eye = torch.eye(d, device=device, dtype=torch.float32)
    tr_scale = float(torch.trace(XtX).item() / d)

    best_loss, best_alpha = float("inf"), 1e-2
    for mult in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        lam = mult * tr_scale
        W = torch.linalg.solve(XtX + lam * eye, XtY)
        pred = (Xva - mx) @ W + my
        mse = float(F.mse_loss(pred, Yva).item())
        if mse < best_loss:
            best_loss = mse
            best_alpha = mult

    # Refit on full dev with best_alpha
    Xf = X.to(device=device, dtype=torch.float32)
    Yf = Y.to(device=device, dtype=torch.float32)
    mx = Xf.mean(0, keepdim=True)
    my = Yf.mean(0, keepdim=True)
    Xc, Yc = Xf - mx, Yf - my
    XtX = Xc.T @ Xc
    lam = best_alpha * float(torch.trace(XtX).item() / d)
    W = torch.linalg.solve(XtX + lam * eye, Xc.T @ Yc)
    b = (my - mx @ W).squeeze(0)
    return W.cpu(), b.cpu(), best_alpha


class ResidualMLPJoin(nn.Module):
    """Low-rank residual MLP initialized at Procrustes Q + zero-init nonlinear residual."""

    def __init__(self, Q: torch.Tensor, bottleneck: int = 512):
        super().__init__()
        d = Q.shape[0]
        self.register_buffer("Q", Q.float())
        self.fc1 = nn.Linear(d, bottleneck)
        self.fc2 = nn.Linear(bottleneck, d)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        base = xf @ self.Q
        return (base + self.fc2(F.silu(self.fc1(base)))).to(x.dtype)


def fit_mlp_join(
    M_upper: Prelude,
    cut_k: int,
    X_dev: torch.Tensor,
    Y_dev: torch.Tensor,
    Q: torch.Tensor,
    dev_ids: np.ndarray,
    dev_len: np.ndarray,
    steps_mse: int = 120,
    steps_ce: int = 40,
) -> ResidualMLPJoin:
    """Two-stage dev fit: (1) fast MSE alignment to Y_dev, (2) output-aligned CE through frozen upper blocks."""
    dev = M_upper.device
    mlp = ResidualMLPJoin(Q, bottleneck=512).to(dev)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)

    N = X_dev.shape[0]
    bs = min(2048, N)
    X_gpu = X_dev.to(dev)
    Y_gpu = Y_dev.to(dev)
    rng = torch.Generator(device=dev).manual_seed(2026 + cut_k)
    for _ in range(steps_mse):
        idx = torch.randint(0, N, (bs,), generator=rng, device=dev)
        pred = mlp(X_gpu[idx])
        loss = F.mse_loss(pred.float(), Y_gpu[idx].float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    del X_gpu, Y_gpu

    # Stage 2: short output-aligned CE pass through frozen upper blocks on dev sequences
    # Reconstruct per-doc offsets into X_dev
    offsets = np.cumsum([0] + [int(l) for l in dev_len])
    n_docs = len(dev_len)
    opt_ce = torch.optim.AdamW(mlp.parameters(), lr=3e-4, weight_decay=1e-4)
    rng_np = np.random.default_rng(777 + cut_k)
    for _ in range(steps_ce):
        di = int(rng_np.integers(0, n_docs))
        L = int(dev_len[di])
        a, b = int(offsets[di]), int(offsets[di + 1])
        h_in = X_dev[a:b].unsqueeze(0).to(dev, dtype=torch.bfloat16)  # [1, L, d]
        ids_d = torch.from_numpy(dev_ids[di, :L].astype(np.int64)).unsqueeze(0).to(dev)
        h_aligned = mlp(h_in)
        h_out = run_upper_blocks(M_upper, h_aligned, cut_k, requires_grad=True)
        # Chunked CE for memory safety
        loss_sum = torch.zeros((), device=dev, dtype=torch.float32)
        for s in range(0, L - 1, 256):
            e = min(s + 256, L - 1)
            lg = (h_out[0, s:e] @ M_upper.lm_head.weight.T).float()
            loss_sum = loss_sum + F.cross_entropy(lg, ids_d[0, s + 1 : e + 1], reduction="sum")
        loss = loss_sum / max(L - 1, 1)
        opt_ce.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
        opt_ce.step()
    return mlp.eval()


def run_upper_blocks(M: Prelude, h: torch.Tensor, start_layer: int, requires_grad: bool = False) -> torch.Tensor:
    """Feed hidden state h [B, L, d] into M.blocks[start_layer..n-1] -> M.base.norm."""
    B, L, _ = h.shape
    pos_ids = torch.arange(L, device=h.device).unsqueeze(0).expand(B, L)
    pos_emb = M.base.rotary_emb(h, pos_ids)
    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    with ctx:
        cur = h
        for li in range(start_layer, M.n):
            cur = M.blocks[li](
                cur,
                attention_mask=None,
                position_ids=pos_ids,
                past_key_values=None,
                use_cache=False,
                position_embeddings=pos_emb,
            )
            if isinstance(cur, tuple):
                cur = cur[0]
        return M.base.norm(cur)


@torch.no_grad()
def eval_spliced(
    M_upper: Prelude,
    cut_k: int,
    test_h: torch.Tensor,
    test_ids: np.ndarray,
    test_len: np.ndarray,
    test_nb: np.ndarray,
    transform_fn,
    batch_tokens: int,
) -> tuple[np.ndarray, np.ndarray]:
    N = len(test_ids)
    bits = np.zeros(N, dtype=np.float64)
    byts = np.zeros(N, dtype=np.float64)
    for sel in batches(test_len, batch_tokens):
        Lmax = int(test_len[sel].max())
        x = torch.from_numpy(test_ids[sel, :Lmax].astype(np.int64))
        for j, i in enumerate(sel):
            x[j, test_len[i] :] = PAD
        h_in = test_h[sel, :Lmax].to(M_upper.device, dtype=torch.bfloat16)
        h_tr = transform_fn(h_in) if transform_fn is not None else h_in
        last = run_upper_blocks(M_upper, h_tr, cut_k, requires_grad=False)
        nll = M_upper.nll(last, x).float().cpu().numpy()
        for j, i in enumerate(sel):
            L = int(test_len[i]) - 1
            bits[i] = float(nll[j, :L].sum()) / LN2
            byts[i] = float(test_nb[i, :L].sum())
        del h_in, h_tr, last
    return bits, byts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev-per-set", type=int, default=16)
    ap.add_argument("--n-test-per-set", type=int, default=24)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-tokens", type=int, default=4096)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()

    cuts = [4, 12, 18, 27] if a.smoke else CUTS
    if a.smoke:
        a.n_dev_per_set = a.smoke
        a.n_test_per_set = a.smoke
        a.max_len = 128
        a.batch_tokens = 512

    t0 = time.time()
    dev_dids, dev_tags, dev_ids, dev_len, dev_nb = load_subset("dev", a.n_dev_per_set, a.max_len)
    test_dids, test_tags, test_ids, test_len, test_nb = load_subset("test", a.n_test_per_set, a.max_len)
    print(f"[P0.3] dev={len(dev_ids)} docs ({int(dev_len.sum())} tok), test={len(test_ids)} docs ({int(test_len.sum())} tok)", flush=True)

    revs = [("post", "fixture"), ("pre", "fixture"), ("t26", "fixture")] if a.smoke else [
        ("post", "post-anneal"),
        ("pre", "pre-anneal"),
        ("t26", "stage1-step_0307200"),
    ]

    # Phase A: extract states one checkpoint at a time (never 2 checkpoints in RAM!)
    extracted = {}
    for alias, rev in revs:
        print(f"[P0.3] Extracting states for {alias} ({rev})...", flush=True)
        extracted[alias] = extract_checkpoint_states(
            rev, cuts, dev_ids, dev_len, test_ids, test_len, test_nb, a.batch_tokens
        )
        bpb = float(extracted[alias]["base_bits"].sum() / extracted[alias]["base_byts"].sum())
        print(f"  {alias} native test bpb = {bpb:.5f}", flush=True)

    # Explicit embedding-source control: feed post-anneal embeddings into pre-anneal lower blocks
    emb_cuts = [k for k in (8, 12, 18) if k in cuts]
    print(f"[P0.3] Extracting embedding-source control (post-emb -> pre blocks, cuts={emb_cuts})...", flush=True)
    pre_with_post_emb = extract_checkpoint_states(
        revs[1][1],
        emb_cuts,
        dev_ids,
        dev_len,
        test_ids,
        test_len,
        test_nb,
        a.batch_tokens,
        override_embed_weight=extracted["post"]["embed_weight"],
    )
    for v in extracted.values():
        v["embed_weight"] = None

    post_bits = extracted["post"]["base_bits"]
    post_byts = extracted["post"]["base_byts"]
    post_bpb = float(post_bits.sum() / post_byts.sum())
    pre_bpb = float(extracted["pre"]["base_bits"].sum() / post_byts.sum())
    t26_bpb = float(extracted["t26"]["base_bits"].sum() / post_byts.sum())
    decay_gap = pre_bpb - post_bpb
    print(f"[P0.3] Native bpbs: post={post_bpb:.5f}, pre={pre_bpb:.5f} (decay gap={decay_gap:+.5f}), 2.6T={t26_bpb:.5f}", flush=True)

    # Phase B & C: Load post-anneal ONCE and evaluate all forward splices + self-stitch + post-emb control
    print("[P0.3] Loading post-anneal for forward splices + self-stitch...", flush=True)
    M_post = Prelude(revs[0][1], attn="sdpa")

    def eval_pair(src_alias: str, src_data: dict, tgt_data: dict, M_tgt: Prelude, cut_list: list[int], run_mlp: bool = True):
        res_pair = {}
        tgt_bits = tgt_data["base_bits"]
        tgt_byts = tgt_data["base_byts"]
        for k in cut_list:
            tk = time.time()
            X_dev, Y_dev = src_data["dev_states"][k], tgt_data["dev_states"][k]
            X_test = src_data["test_states"][k]

            # 1. none
            b_none, _ = eval_spliced(M_tgt, k, X_test, test_ids, test_len, test_nb, None, a.batch_tokens)

            # 2. Procrustes
            Q = fit_procrustes(X_dev, Y_dev, device=M_tgt.device)
            Qg = Q.to(M_tgt.device, dtype=torch.bfloat16)
            b_proc, _ = eval_spliced(M_tgt, k, X_test, test_ids, test_len, test_nb, lambda h, Qg=Qg: h @ Qg, a.batch_tokens)

            # 3. Linear ridge
            W, bias, alpha = fit_ridge(X_dev, Y_dev, device=M_tgt.device)
            Wg = W.to(M_tgt.device, dtype=torch.bfloat16)
            bg = bias.to(M_tgt.device, dtype=torch.bfloat16)
            b_lin, _ = eval_spliced(M_tgt, k, X_test, test_ids, test_len, test_nb, lambda h, Wg=Wg, bg=bg: h @ Wg + bg, a.batch_tokens)

            # 4. Residual MLP (output-aligned)
            b_mlp = None
            if run_mlp:
                mlp = fit_mlp_join(
                    M_tgt, k, X_dev, Y_dev, Q, dev_ids, dev_len,
                    steps_mse=20 if a.smoke else 120,
                    steps_ce=5 if a.smoke else 40,
                )
                b_mlp, _ = eval_spliced(M_tgt, k, X_test, test_ids, test_len, test_nb, lambda h, m=mlp: m(h), a.batch_tokens)
                del mlp

            row = {
                "none": bootstrap_ratio(b_none - tgt_bits, tgt_byts, n_boot=1000),
                "procrustes": bootstrap_ratio(b_proc - tgt_bits, tgt_byts, n_boot=1000),
                "linear": bootstrap_ratio(b_lin - tgt_bits, tgt_byts, n_boot=1000),
                "ridge_alpha_mult": alpha,
            }
            if b_mlp is not None:
                row["mlp"] = bootstrap_ratio(b_mlp - tgt_bits, tgt_byts, n_boot=1000)
            res_pair[str(k)] = row
            m_str = f"mlp={row['mlp'][0]:+.5f}" if b_mlp is not None else ""
            print(
                f"  {src_alias}->tgt k={k:2d} ({time.time()-tk:.1f}s): "
                f"none={row['none'][0]:+.5f} proc={row['procrustes'][0]:+.5f} lin={row['linear'][0]:+.5f} {m_str}",
                flush=True,
            )
            del Qg, Wg, bg
            torch.cuda.empty_cache()
        return res_pair

    forward_pre_to_post = eval_pair("pre", extracted["pre"], extracted["post"], M_post, cuts, run_mlp=True)
    forward_t26_to_post = eval_pair("t26", extracted["t26"], extracted["post"], M_post, cuts, run_mlp=True)
    emb_ctrl_pre_post = eval_pair("pre_postemb", pre_with_post_emb, extracted["post"], M_post, emb_cuts, run_mlp=False)
    self_stitch = eval_pair("post_self", extracted["post"], extracted["post"], M_post, [cuts[1], cuts[-2]], run_mlp=False)

    del M_post
    gc.collect()
    torch.cuda.empty_cache()

    # Reverse splice: post 0..k-1 -> pre k..35
    rev_cuts = [k for k in (12, 18, 24, 30) if k in cuts]
    print(f"[P0.3] Loading pre-anneal for reverse splice (post 0..k-1 -> pre k..35, cuts={rev_cuts})...", flush=True)
    M_pre = Prelude(revs[1][1], attn="sdpa")
    reverse_post_to_pre = eval_pair("post_rev", extracted["post"], extracted["pre"], M_pre, rev_cuts, run_mlp=False)
    del M_pre
    gc.collect()
    torch.cuda.empty_cache()

    # Preregistered decision rule for L_E
    chosen_LE = None
    if decay_gap > 1e-6:
        for k in sorted(c for c in cuts if c <= 18):
            cost = forward_pre_to_post[str(k)]["procrustes"][0]
            if cost < 0.15 * decay_gap:
                chosen_LE = k
    print(f"[P0.3 Decision] Recommended freeze depth L_E = {chosen_LE} (of 36; ratio={chosen_LE/36 if chosen_LE else None})", flush=True)

    suffix = "smoke" if a.smoke else "prelude9b"
    out = {
        "experiment": "P0.3_Checkpoint_Splice",
        "commits": {k: v["commit"] for k, v in extracted.items()},
        "cuts": cuts,
        "native_bpb": {"post": post_bpb, "pre": pre_bpb, "t26": t26_bpb, "decay_gap_pre_minus_post": decay_gap},
        "forward_pre_to_post": forward_pre_to_post,
        "forward_t26_to_post": forward_t26_to_post,
        "embed_source_control_pre_postemb_to_post": emb_ctrl_pre_post,
        "self_stitch_control": self_stitch,
        "reverse_post_to_pre": reverse_post_to_pre,
        "recommended_LE_of_36": chosen_LE,
        "seconds": round(time.time() - t0, 1),
        "provenance": provenance({"smoke": a.smoke}),
    }
    write_json(OUT_DIR / f"p03_checkpoint_splice_{suffix}.json", out)

    md = [
        f"# P0.3 — Checkpoint Splice (`2.6T` & `pre-anneal` → `post-anneal`, `{suffix}`)",
        "",
        f"- **Native test bpb:** `post-anneal`={post_bpb:.5f}, `pre-anneal`={pre_bpb:.5f} (decay gain={decay_gap:+.5f}), `2.6T`={t26_bpb:.5f} | **Runtime:** {out['seconds']}s",
        f"- **Preregistered Decision (`L_E`, cost < 15% of decay gap under Procrustes):** **`L_E = {chosen_LE} / 36`**",
        "",
        "## Forward Splice: `pre-anneal` (0..k-1) → `post-anneal` (k..35) [Δbpb vs. `post-anneal`]",
        "",
        "| Cut `k` | `none` | `Procrustes` | `Linear (Ridge)` | `MLP (Output-Aligned)` | `% of Decay Gap (Proc)` |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for k in cuts:
        r = forward_pre_to_post[str(k)]
        pct = 100.0 * r["procrustes"][0] / max(decay_gap, 1e-6)
        md.append(f"| {k:2d} | {r['none'][0]:+.5f} | {r['procrustes'][0]:+.5f} | {r['linear'][0]:+.5f} | {r['mlp'][0]:+.5f} | {pct:5.1f}% |")

    md += [
        "",
        "## Forward Splice: `2.6T` (0..k-1) → `post-anneal` (k..35) [Δbpb vs. `post-anneal`]",
        "",
        "| Cut `k` | `none` | `Procrustes` | `Linear (Ridge)` | `MLP (Output-Aligned)` |",
        "|---:|---:|---:|---:|---:|",
    ]
    for k in cuts:
        r = forward_t26_to_post[str(k)]
        md.append(f"| {k:2d} | {r['none'][0]:+.5f} | {r['procrustes'][0]:+.5f} | {r['linear'][0]:+.5f} | {r['mlp'][0]:+.5f} |")

    md += [
        "",
        "## Controls: Reverse Splice (`post`→`pre`), Embedding-Source (`post-emb`→`pre`→`post`) & Self-Stitch",
        "",
        "| Control | Cut `k` | `none` Δbpb | `Procrustes` Δbpb | `Linear` Δbpb |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in rev_cuts:
        r = reverse_post_to_pre[str(k)]
        md.append(f"| Reverse `post→pre` (vs `pre`) | {k:2d} | {r['none'][0]:+.5f} | {r['procrustes'][0]:+.5f} | {r['linear'][0]:+.5f} |")
    for k in emb_cuts:
        r = emb_ctrl_pre_post[str(k)]
        md.append(f"| Emb-ctrl `post-emb→pre→post` (vs `post`) | {k:2d} | {r['none'][0]:+.5f} | {r['procrustes'][0]:+.5f} | {r['linear'][0]:+.5f} |")
    for k, r in self_stitch.items():
        md.append(f"| Self-stitch `post→post` (vs `post`) | {int(k):2d} | {r['none'][0]:+.5f} | {r['procrustes'][0]:+.5f} | {r['linear'][0]:+.5f} |")

    (OUT_DIR / f"p03_checkpoint_splice_{suffix}.md").write_text("\n".join(md) + "\n")
    print(f"[P0.3] Complete in {out['seconds']}s -> {OUT_DIR / f'p03_checkpoint_splice_{suffix}.md'}", flush=True)


if __name__ == "__main__":
    main()
