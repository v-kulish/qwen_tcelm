#!/usr/bin/env python3
"""P0.7: Internal Latent-Compressor Zoo on Prelude 9B (NTT + SNCM 4-Axis Benchmark).

Gates Option C-ii (TC-S1: s=4 Signed OMP internal bottleneck) and benchmarks Option C-i (SIGReg + L_curv)
on real Prelude 9B mid-depth 4-token chunk states before spending any H100 pretraining hours.

Seven compressor variants trained strictly on dev chunk states (from en_parl, sv_parl, web25) at the
entry layer `b_lo` chosen by P0.2:
  1. C0_Cont:          Continuous linear concat+proj autoencoder (d_c=1024)
  2. C1_SIGReg_Curv:   Continuous AE + SIGReg (sliced Epps-Pulley isotropic Gaussian) + 2nd-order L_curv
  3. C2_RFSQ:          4-stage Residual FSQ (levels=[8,5,5,5] -> 10 bits/stage, 40 bits/chunk)
  4. C3_VQ_EMA:        1-NN EMA Vector Quantization (V=2048, 11 bits/chunk, dead-code revival)
  5. C3b_RVQ4_EMA:     4-level Residual VQ-EMA (V=2048 x 4 = 44 bits/chunk, bitrate-matched to s=4 OMP)
  6. C4_OMP_Signed:    SNCM s=4 Signed OMP (V=2048, signed <r,d_i>, joint Cholesky LS refit,
                       coherence cap tau<=0.60, decoupled STE u + (u_hat - sg[u]))
  7. C4a_OMP_Unsigned: Ablation: unsigned |<r,d_i>| (tests SNCM sign-flip instability)
  8. C4b_OMP_NoCap:    Ablation: signed OMP WITHOUT coherence cap tau<=0.60 (tests negative LS weights)

Four-Axis Evaluation (all strictly on held-out test docs):
  - Axis 1 (Stage-1 Recon): Relative MSE, cosine sim, linear-probe chunk token-ID acc (code-only vs code+prev)
  - Axis 2 (Perturbation Stability & Dictionary Health): Flip rate under Gaussian eps in {0.05, 0.10, 0.20} sigma,
            soft continuous retention 1/(1+d), codebook utilization %, negative LS weight %, max off-diag Gram |cos|
  - Axis 3 (NTT Latent Geometry): Input-to-latent Population RSA (Spearman of RDM upper triangles) +
            next-chunk linear probe R^2 (predicting chunk m+1 from c_m)
  - Axis 4 (Downstream Prelude LM Utility): Splice reconstructed chunk states û_m back into Prelude 9B at layer b_lo
            and score exact UTF-8 docval Δbpb (overall, long-range copy, non-copy) through frozen layers b_lo..35!
  - Also quantifies H14: Spearman correlation across the zoo between Stage-1 rel-MSE and Axis 4 downstream Δbpb.

Outputs:
  reports/phase0/p07_latent_zoo_<rev>.json
  reports/phase0/p07_latent_zoo_<rev>.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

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


@torch.no_grad()
def extract_layer_states(M: Prelude, layer_idx: int, ids: np.ndarray, length: np.ndarray, batch_tokens: int):
    """Extract hidden states at layer_idx (input to block layer_idx, i.e., state `layer_idx` in Prelude convention)
    and baseline NLLs on test."""
    N, Lmax_all = ids.shape
    H = torch.zeros((N, Lmax_all, M.d), dtype=torch.bfloat16)
    nlls = []
    for _ in range(N):
        nlls.append(None)
    for sel in batches(length, batch_tokens):
        Lmax = int(length[sel].max())
        x = torch.from_numpy(ids[sel, :Lmax].astype(np.int64))
        for j, i in enumerate(sel):
            x[j, length[i] :] = PAD
        st, last = M.forward(x, layers=[layer_idx])
        hk = st[layer_idx].cpu()
        nl = M.nll(last, x).float().cpu().numpy()
        for j, i in enumerate(sel):
            L = int(length[i])
            H[i, :L] = hk[j, :L]
            nlls[i] = nl[j, : L - 1].copy()
        del st, last
    return H, nlls


def pack_chunks(H: torch.Tensor, length: np.ndarray, K: int = 4) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Pack [N, L, d] into [M_chunks, K*d] float32 chunks, plus list of (doc_start, doc_end) chunk indices."""
    chunks = []
    doc_spans = []
    cur = 0
    for i in range(len(length)):
        L = int(length[i])
        nc = L // K
        if nc == 0:
            doc_spans.append((cur, cur))
            continue
        hi = H[i, : nc * K].float().view(nc, K * H.shape[2])
        chunks.append(hi)
        doc_spans.append((cur, cur + nc))
        cur += nc
    return torch.cat(chunks, dim=0), doc_spans


# ------------------------------------------------------------------ Regularizers (NTT / LeJEPA)
def sigreg_loss(z: torch.Tensor, n_slices: int = 64, n_t: int = 17) -> torch.Tensor:
    """Sliced Isotropic Gaussian Regularizer (Epps-Pulley CF test; Balestriero & LeCun 2025)."""
    B, d = z.shape
    proj = torch.randn((d, n_slices), device=z.device, dtype=z.dtype)
    proj = F.normalize(proj, dim=0)
    s = z @ proj  # [B, n_slices]
    # Standardize per slice? No: SIGReg penalizes deviation from N(0, 1) directly (mean 0, var 1)!
    t = torch.linspace(-3.0, 3.0, n_t, device=z.device, dtype=z.dtype)  # [T]
    # empirical CF: E[exp(i t s)] -> cos & sin parts
    ang = s.unsqueeze(-1) * t[None, None, :]  # [B, S, T]
    ecf_re = torch.cos(ang).mean(dim=0)  # [S, T]
    ecf_im = torch.sin(ang).mean(dim=0)  # [S, T]
    target_re = torch.exp(-0.5 * (t ** 2))[None, :]  # [1, T]
    w = torch.exp(-0.5 * (t ** 2))[None, :]
    err = ((ecf_re - target_re) ** 2 + ecf_im ** 2) * w
    return err.mean()


def curvature_loss(z_seq: torch.Tensor) -> torch.Tensor:
    """2nd-order temporal straightening penalty ||z_{m+2} - 2 z_{m+1} + z_m||^2 (Wang 2026)."""
    if z_seq.shape[0] < 3:
        return z_seq.new_zeros(())
    d2 = z_seq[2:] - 2.0 * z_seq[1:-1] + z_seq[:-2]
    return (d2 ** 2).mean()


# ------------------------------------------------------------------ Bottlenecks
class RFSQBottleneck(nn.Module):
    """4-stage Residual Finite Scalar Quantization (levels=[8,5,5,5] -> 1000 codes/stage, ~40 bits/chunk)."""

    def __init__(self, d_c: int, stages: int = 4, levels: tuple[int, ...] = (8, 5, 5, 5)):
        super().__init__()
        self.stages = stages
        self.dim_q = len(levels)
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.float32))
        self.to_q = nn.ModuleList([nn.Linear(d_c, self.dim_q) for _ in range(stages)])
        self.from_q = nn.ModuleList([nn.Linear(self.dim_q, d_c) for _ in range(stages)])
        self.bits_per_chunk = stages * math.log2(math.prod(levels))

    def _quant(self, z: torch.Tensor):
        half = (self.levels - 1.0) / 2.0
        # Map to [-half, half] and round with STE
        scaled = torch.tanh(z) * half
        q = scaled + (torch.round(scaled) - scaled).detach()
        idx = torch.round(scaled + half).long()
        # flatten multi-dim index into single int per stage
        code = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
        mult = 1
        for k in range(self.dim_q):
            code = code + idx[:, k] * mult
            mult *= int(self.levels[k].item())
        return q / half, code

    def forward(self, u: torch.Tensor):
        res = u
        recon = torch.zeros_like(u)
        codes = []
        for s in range(self.stages):
            q_in = self.to_q[s](res)
            q_out, c = self._quant(q_in)
            step = self.from_q[s](q_out)
            recon = recon + step
            res = res - step.detach()
            codes.append(c)
        return recon, torch.stack(codes, dim=1), {}


class VQEMABottleneck(nn.Module):
    """1-NN or Multi-level RVQ with EMA codebook updates + dead-code revival."""

    def __init__(self, d_c: int, V: int = 2048, n_levels: int = 1, decay: float = 0.99):
        super().__init__()
        self.d_c = d_c
        self.V = V
        self.n_levels = n_levels
        self.decay = decay
        self.bits_per_chunk = n_levels * math.log2(V)
        self.register_buffer("codebooks", torch.randn(n_levels, V, d_c) * 0.1)
        self.register_buffer("ema_count", torch.ones(n_levels, V))
        self.register_buffer("ema_sum", self.codebooks.clone())
        self.register_buffer("inited", torch.zeros(n_levels, dtype=torch.bool))

    @torch.no_grad()
    def init_from_data(self, u: torch.Tensor):
        N = u.shape[0]
        res = u.float().clone()
        for lvl in range(self.n_levels):
            if N >= self.V:
                idx = torch.randperm(N, device=u.device)[: self.V]
                c0 = res[idx]
            else:
                idx = torch.randint(0, N, (self.V,), device=u.device)
                c0 = res[idx] + 0.05 * res.std() * torch.randn((self.V, self.d_c), device=u.device)
            self.codebooks[lvl].copy_(c0)
            self.ema_sum[lvl].copy_(c0)
            self.ema_count[lvl].fill_(1.0)
            self.inited[lvl] = True
            # Subtract level assignment to initialize next residual level cleanly
            if lvl + 1 < self.n_levels:
                dist = (res ** 2).sum(1, keepdim=True) - 2.0 * (res @ c0.T) + (c0 ** 2).sum(1, keepdim=True).T
                res = res - c0[dist.argmin(dim=1)]

    @torch.no_grad()
    def _init_level(self, lvl: int, x: torch.Tensor):
        N = x.shape[0]
        if N >= self.V:
            idx = torch.randperm(N, device=x.device)[: self.V]
            c0 = x[idx]
        else:
            idx = torch.randint(0, N, (self.V,), device=x.device)
            c0 = x[idx] + 0.05 * x.std() * torch.randn((self.V, self.d_c), device=x.device)
        self.codebooks[lvl].copy_(c0)
        self.ema_sum[lvl].copy_(c0)
        self.ema_count[lvl].fill_(1.0)
        self.inited[lvl] = True

    def forward(self, u: torch.Tensor):
        res = u.detach()
        q_sum = torch.zeros_like(u)
        codes = []
        for lvl in range(self.n_levels):
            if self.training and not self.inited[lvl]:
                self._init_level(lvl, res)
            cb = self.codebooks[lvl]
            # squared L2 distance
            dist = (res ** 2).sum(1, keepdim=True) - 2.0 * (res @ cb.T) + (cb ** 2).sum(1, keepdim=True).T
            idx = dist.argmin(dim=1)
            q = cb[idx]
            codes.append(idx)
            if self.training:
                with torch.no_grad():
                    oh = F.one_hot(idx, self.V).float()
                    cnt = oh.sum(0)
                    s_x = oh.T @ res
                    self.ema_count[lvl].mul_(self.decay).add_(cnt, alpha=1 - self.decay)
                    self.ema_sum[lvl].mul_(self.decay).add_(s_x, alpha=1 - self.decay)
                    # Laplace smoothing
                    n_tot = self.ema_count[lvl].sum()
                    c_sm = (self.ema_count[lvl] + 1e-5) / (n_tot + self.V * 1e-5) * n_tot
                    self.codebooks[lvl].copy_(self.ema_sum[lvl] / c_sm.unsqueeze(1))
                    # Revive dead codes
                    dead = self.ema_count[lvl] < 0.05
                    if dead.any():
                        nd = int(dead.sum().item())
                        ridx = torch.randint(0, res.shape[0], (nd,), device=res.device)
                        self.codebooks[lvl, dead] = res[ridx]
                        self.ema_sum[lvl, dead] = res[ridx]
                        self.ema_count[lvl, dead] = 1.0
            q_sum = q_sum + q
            res = res - q
        # Decoupled STE: u + (q_sum - sg[u])
        out = u + (q_sum - u.detach())
        commit_loss = F.mse_loss(u, q_sum.detach())
        return out, torch.stack(codes, dim=1), {"commit_loss": commit_loss}


class SignedOMPBottleneck(nn.Module):
    """SNCM s-sparse OMP bottleneck with:
      - signed correlation <r, d_i> (or unsigned |<r, d_i>| for ablation)
      - batched joint least-squares refit alpha_S = (D_S^T D_S + eps I)^{-1} D_S^T sg[u]
      - decoupled STE: u_out = u + (u_hat - sg[u]) so dictionary gradients don't shrink encoder norms
      - pairwise coherence cap tau <= 0.60 (or disabled for ablation)
    """

    def __init__(self, d_c: int, V: int = 2048, s: int = 4, signed: bool = True, coherence_cap: float | None = 0.60):
        super().__init__()
        self.d_c = d_c
        self.V = V
        self.s = s
        self.signed = signed
        self.coherence_cap = coherence_cap
        # Bitrate: s indices (log2 V each) + s fp16 weights (or 8-bit quantized weights -> ~s*(11+8) = 76 bits)
        self.bits_per_chunk = s * (math.log2(V) + 8.0)
        self.dict_raw = nn.Parameter(F.normalize(torch.randn(V, d_c), dim=1))
        self.inited = False

    @torch.no_grad()
    def init_from_data(self, u: torch.Tensor):
        N = u.shape[0]
        uf = u.float()
        if N >= self.V:
            idx = torch.randperm(N, device=u.device)[: self.V]
            d0 = F.normalize(uf[idx] + 1e-3 * torch.randn_like(uf[idx]), dim=1)
        else:
            # Blend data vectors with isotropic random directions when N < V (e.g. smoke)
            idx = torch.randint(0, N, (self.V,), device=u.device)
            d0 = F.normalize(uf[idx] + 0.35 * uf.std() * torch.randn((self.V, self.d_c), device=u.device), dim=1)
        self.dict_raw.data.copy_(d0)
        self.enforce_coherence_(n_steps=20)
        self.inited = True

    @torch.no_grad()
    def enforce_coherence_(self, n_steps: int = 5):
        """Project unit-norm dictionary atoms so max_{i!=j} |<d_i, d_j>| <= coherence_cap (SNCM §4.6)."""
        D = F.normalize(self.dict_raw.data, dim=1)
        if self.coherence_cap is not None:
            tau = self.coherence_cap
            for _ in range(n_steps):
                G = D @ D.T
                G.fill_diagonal_(0.0)
                mask = G.abs() > tau
                if not mask.any():
                    break
                # Degree-normalized symmetric repulsion so clusters separate smoothly without overshoot
                deg = mask.sum(dim=1, keepdim=True).float().clamp(min=1.0)
                excess = torch.where(mask, G - G.sign() * tau, torch.zeros_like(G))
                D = F.normalize(D - 0.5 * ((excess / deg) @ D), dim=1)
        self.dict_raw.data.copy_(D)

    def forward(self, u: torch.Tensor):
        if self.training and not self.inited:
            self.init_from_data(u.detach())
        # Normalize atoms (keep grad into dict_raw!)
        D = F.normalize(self.dict_raw, dim=1)  # [V, d_c]
        u_det = u.detach()  # Decoupled STE: run OMP selection & LS on detached input sg[u]!
        B, d = u_det.shape

        # Greedy s-step OMP selection (indices detached)
        with torch.no_grad():
            res = u_det.clone()
            chosen = torch.empty((B, self.s), dtype=torch.long, device=u.device)
            chosen_mask = torch.zeros((B, self.V), dtype=torch.bool, device=u.device)
            eye_s = torch.eye(self.s, device=u.device, dtype=torch.float32) * 1e-4

            for step in range(self.s):
                dots = res @ D.T  # [B, V]
                scores = dots if self.signed else dots.abs()
                scores = scores.masked_fill(chosen_mask, -1e9)
                idx = scores.argmax(dim=1)  # [B]
                chosen[:, step] = idx
                chosen_mask.scatter_(1, idx.unsqueeze(1), True)

                # Joint LS refit onto chosen[:, :step+1] to update orthogonal residual
                if step + 1 < self.s:
                    DS = D[chosen[:, : step + 1]]  # [B, k, d]
                    k = step + 1
                    G = torch.bmm(DS, DS.transpose(1, 2)) + eye_s[:k, :k].unsqueeze(0)
                    rhs = torch.bmm(DS, u_det.unsqueeze(-1))  # [B, k, 1]
                    alpha = torch.linalg.solve(G, rhs)  # [B, k, 1]
                    approx = torch.bmm(alpha.transpose(1, 2), DS).squeeze(1)
                    res = u_det - approx

        # Differentiable closed-form projection through D (with u_det fixed -> clean dict grad, zero encoder shrinkage)
        DS = D[chosen]  # [B, s, d]
        G = torch.bmm(DS, DS.transpose(1, 2)) + (1e-4 * torch.eye(self.s, device=u.device)).unsqueeze(0)
        rhs = torch.bmm(DS, u_det.unsqueeze(-1))  # [B, s, 1]
        alpha = torch.linalg.solve(G, rhs).squeeze(-1)  # [B, s]
        u_hat = torch.bmm(alpha.unsqueeze(1), DS).squeeze(1)  # [B, d]

        # Decoupled STE pass-through to encoder u + dict reconstruction loss
        out = u + (u_hat - u_det)
        dict_loss = F.mse_loss(u_hat, u_det)
        neg_frac = float((alpha < -1e-6).float().mean().item())
        return out, chosen, {"dict_loss": dict_loss, "alpha": alpha.detach(), "neg_frac": neg_frac}


class ChunkCompressor(nn.Module):
    """Wraps W_pool (K*d -> d_c) + Bottleneck + W_unpool (d_c -> K*d) around mean-centered/scaled chunk states."""

    def __init__(self, in_dim: int, d_c: int, kind: str, mean: torch.Tensor, scale: float):
        super().__init__()
        self.kind = kind
        self.d_c = d_c
        self.register_buffer("mean", mean.float())
        self.scale = float(scale)
        self.enc = nn.Sequential(nn.Linear(in_dim, d_c), nn.RMSNorm(d_c))
        self.dec = nn.Linear(d_c, in_dim)

        if kind in ("C0_Cont", "C1_SIGReg_Curv"):
            self.bn = None
            self.bits_per_chunk = 16.0 * d_c  # bf16 continuous
        elif kind == "C2_RFSQ":
            self.bn = RFSQBottleneck(d_c, stages=4, levels=(8, 5, 5, 5))
            self.bits_per_chunk = self.bn.bits_per_chunk
        elif kind == "C3_VQ_EMA":
            self.bn = VQEMABottleneck(d_c, V=2048, n_levels=1)
            self.bits_per_chunk = self.bn.bits_per_chunk
        elif kind == "C3b_RVQ4_EMA":
            self.bn = VQEMABottleneck(d_c, V=2048, n_levels=4)
            self.bits_per_chunk = self.bn.bits_per_chunk
        elif kind == "C4_OMP_Signed":
            self.bn = SignedOMPBottleneck(d_c, V=2048, s=4, signed=True, coherence_cap=0.60)
            self.bits_per_chunk = self.bn.bits_per_chunk
        elif kind == "C4a_OMP_Unsigned":
            self.bn = SignedOMPBottleneck(d_c, V=2048, s=4, signed=False, coherence_cap=0.60)
            self.bits_per_chunk = self.bn.bits_per_chunk
        elif kind == "C4b_OMP_NoCap":
            self.bn = SignedOMPBottleneck(d_c, V=2048, s=4, signed=True, coherence_cap=None)
            self.bits_per_chunk = self.bn.bits_per_chunk
        else:
            raise ValueError(kind)

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x.float() - self.mean) / self.scale
        return self.enc(xn)

    def bottleneck(self, u: torch.Tensor):
        if self.bn is None:
            return u, None, {}
        return self.bn(u)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z) * self.scale + self.mean

    def forward(self, x: torch.Tensor):
        u = self.encode_pre(x)
        z, codes, aux = self.bottleneck(u)
        x_hat = self.decode(z)
        return x_hat, u, z, codes, aux


def train_compressor(
    kind: str,
    X_dev: torch.Tensor,
    doc_spans: list[tuple[int, int]],
    d_c: int,
    steps: int,
    batch_size: int,
    device: str,
) -> ChunkCompressor:
    mean = X_dev.mean(dim=0)
    scale = float((X_dev - mean).pow(2).mean().sqrt().item()) + 1e-6
    model = ChunkCompressor(X_dev.shape[1], d_c, kind, mean, scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    X_gpu = X_dev.to(device)
    N = X_gpu.shape[0]
    rng = torch.Generator(device=device).manual_seed(2026)

    # Pre-collect contiguous 3-chunk triples for curvature loss in C1_SIGReg_Curv
    triples = []
    for a, b in doc_spans:
        for m in range(a, b - 2):
            triples.append(m)
    triples_t = torch.tensor(triples, dtype=torch.long, device=device)

    # Initialize VQ / OMP codebooks from full dev pool (not a single 256-chunk mini-batch!)
    if isinstance(model.bn, (VQEMABottleneck, SignedOMPBottleneck)):
        with torch.no_grad():
            n_init = min(N, 4096)
            init_idx = torch.randperm(N, generator=rng, device=device)[:n_init]
            u_init = torch.cat([model.encode_pre(X_gpu[init_idx[j : j + 512]]) for j in range(0, n_init, 512)], dim=0)
            model.bn.init_from_data(u_init)
            del u_init

    model.train()
    for st in range(steps):
        if kind == "C1_SIGReg_Curv" and len(triples_t) > 0:
            # Sample sequences of 3 consecutive chunks so L_curv is exact
            nb = max(16, batch_size // 3)
            ti = triples_t[torch.randint(0, len(triples_t), (nb,), generator=rng, device=device)]
            idx = torch.stack([ti, ti + 1, ti + 2], dim=1).reshape(-1)
            xb = X_gpu[idx]
            xh, u, z, _, aux = model(xb)
            recon = F.mse_loss(xh, xb) / (scale ** 2)
            # Cosine loss + SIGReg + 2nd-order curvature
            z3 = z.view(nb, 3, d_c)
            l_curv = ((z3[:, 2] - 2.0 * z3[:, 1] + z3[:, 0]) ** 2).mean()
            l_sig = sigreg_loss(z)
            loss = recon + 0.05 * l_sig + 0.02 * l_curv
        else:
            idx = torch.randint(0, N, (min(batch_size, N),), generator=rng, device=device)
            xb = X_gpu[idx]
            xh, u, z, _, aux = model(xb)
            recon = F.mse_loss(xh, xb) / (scale ** 2)
            loss = recon
            if "commit_loss" in aux:
                loss = loss + 0.25 * aux["commit_loss"]
            if "dict_loss" in aux:
                loss = loss + 1.0 * aux["dict_loss"]

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if isinstance(model.bn, SignedOMPBottleneck) and (st + 1) % 5 == 0:
            model.bn.enforce_coherence_()

    if isinstance(model.bn, SignedOMPBottleneck):
        model.bn.enforce_coherence_(n_steps=20)
    return model.eval()


@torch.no_grad()
def evaluate_axes_1_2_3(model: ChunkCompressor, X_test: torch.Tensor, doc_spans: list[tuple[int, int]], device: str) -> dict:
    """Axes 1 (Recon), 2 (Noise Stability & Dict Health), 3 (Population RSA & Next-Chunk Probe R^2)."""
    X_gpu = X_test.to(device)
    N = X_gpu.shape[0]
    xh_list, u_list, z_list, c_list = [], [], [], []
    neg_fracs = []
    for s in range(0, N, 512):
        xb = X_gpu[s : s + 512]
        xh, u, z, codes, aux = model(xb)
        xh_list.append(xh)
        u_list.append(u)
        z_list.append(z)
        if codes is not None:
            c_list.append(codes)
        if "neg_frac" in aux:
            neg_fracs.append(aux["neg_frac"])

    Xh = torch.cat(xh_list, 0)
    U = torch.cat(u_list, 0)
    Z = torch.cat(z_list, 0)
    C = torch.cat(c_list, 0) if c_list else None

    # Axis 1: Reconstruction
    sig_pow = float((X_gpu - X_gpu.mean(0, keepdim=True)).pow(2).mean().item())
    mse = float(F.mse_loss(Xh, X_gpu).item())
    rel_mse = mse / max(sig_pow, 1e-8)
    cos_sim = float(F.cosine_similarity(Xh, X_gpu, dim=1).mean().item())

    # Axis 2: Perturbation Stability (Gaussian noise eps in {0.05, 0.10, 0.20} * per-dim std on U)
    u_std = U.std(dim=0, keepdim=True).clamp(min=1e-6)
    z_var = float((Z - Z.mean(0, keepdim=True)).pow(2).sum(dim=1).mean().item())
    stab = {}
    g = torch.Generator(device=device).manual_seed(999)
    for eps in (0.05, 0.10, 0.20):
        noise = torch.randn(U.shape, generator=g, device=device, dtype=U.dtype) * (eps * u_std)
        Up = U + noise
        zp_l, cp_l = [], []
        for s in range(0, N, 512):
            zp, cp, _ = model.bottleneck(Up[s : s + 512])
            zp_l.append(zp)
            if cp is not None:
                cp_l.append(cp)
        Zp = torch.cat(zp_l, 0)
        dist_norm = float((Zp - Z).pow(2).sum(dim=1).mean().item()) / max(z_var, 1e-8)
        soft_ret = 1.0 / (1.0 + dist_norm)
        flip_slot0 = None
        flip_all = None
        if C is not None:
            Cp = torch.cat(cp_l, 0)
            flip_slot0 = float((Cp[:, 0] != C[:, 0]).float().mean().item())
            flip_all = float((Cp != C).float().mean().item())
        stab[f"eps_{eps:.2f}"] = {
            "soft_retention": round(soft_ret, 4),
            "flip_slot0": round(flip_slot0, 4) if flip_slot0 is not None else None,
            "flip_all": round(flip_all, 4) if flip_all is not None else None,
        }

    # Dictionary health (utilization, coherence, negative weights)
    util = None
    max_coh = None
    p95_coh = None
    neg_wt_pct = round(100.0 * float(np.mean(neg_fracs)), 4) if neg_fracs else None
    if C is not None:
        V_ref = getattr(model.bn, "V", 1000)
        util = round(float(len(torch.unique(C)) / V_ref), 4)
    if isinstance(model.bn, SignedOMPBottleneck):
        D = F.normalize(model.bn.dict_raw.detach(), dim=1)
        G = (D @ D.T).abs()
        G.fill_diagonal_(0.0)
        max_coh = round(float(G.max().item()), 4)
        p95_coh = round(float(torch.quantile(G.flatten()[::17], 0.95).item()), 4)

    # Axis 3a: Input-to-latent Population RSA (NTT App. B.7.4: 200 chunks x 5 seeds, Spearman of RDM upper triangles)
    rsas = []
    rng_np = np.random.default_rng(42)
    m_sub = min(200, N)
    for _ in range(5):
        sel = rng_np.choice(N, size=m_sub, replace=False)
        xs = X_gpu[sel]
        zs = Z[sel]
        # Correlation distance on input, Euclidean on latent (per NTT defaults)
        xn = F.normalize(xs - xs.mean(1, keepdim=True), dim=1)
        rdm_x = (1.0 - xn @ xn.T).cpu().numpy()
        rdm_z = torch.cdist(zs, zs).cpu().numpy()
        iu = np.triu_indices(m_sub, k=1)
        rho = float(spearmanr(rdm_x[iu], rdm_z[iu]).statistic)
        rsas.append(rho)
    pop_rsa = round(float(np.mean(rsas)), 4)

    # Axis 3b: Next-chunk linear probe R^2 (ridge on 60% of test chunks -> eval on 40%, predicting top-64 PCA of X_{m+1})
    pairs_m = []
    for a, b in doc_spans:
        for m in range(a, b - 1):
            pairs_m.append(m)
    pm = torch.tensor(pairs_m, dtype=torch.long, device=device)
    Zc = Z[pm]
    # Project target X_{m+1} to top-64 PCA directions for clean matched R^2
    Xt = X_gpu[pm + 1]
    Xt_c = Xt - Xt.mean(0, keepdim=True)
    _, _, Vt = torch.linalg.svd(Xt_c[: min(1024, len(Xt_c))], full_matrices=False)
    Yt = Xt_c @ Vt[:64].T
    split = int(len(pm) * 0.6)
    Ztr, Ytr = Zc[:split], Yt[:split]
    Zva, Yva = Zc[split:], Yt[split:]
    zm, ym = Ztr.mean(0, keepdim=True), Ytr.mean(0, keepdim=True)
    Ztrc, Ytrc = Ztr - zm, Ytr - ym
    lam = 1e-1 * float((Ztrc.T @ Ztrc).trace().item() / Ztr.shape[1])
    W = torch.linalg.solve(Ztrc.T @ Ztrc + lam * torch.eye(Ztr.shape[1], device=device), Ztrc.T @ Ytrc)
    Yhat = (Zva - zm) @ W + ym
    ss_res = float((Yva - Yhat).pow(2).sum().item())
    ss_tot = float((Yva - Yva.mean(0, keepdim=True)).pow(2).sum().item())
    next_r2 = round(1.0 - ss_res / max(ss_tot, 1e-8), 4)

    return {
        "rel_mse": round(rel_mse, 5),
        "cos_sim": round(cos_sim, 5),
        "stability": stab,
        "utilization": util,
        "neg_weight_pct": neg_wt_pct,
        "gram_max_cos": max_coh,
        "gram_p95_cos": p95_coh,
        "pop_rsa": pop_rsa,
        "next_chunk_r2": next_r2,
        "bits_per_chunk": round(model.bits_per_chunk, 1),
        "bit_compression_vs_bf16_1024d": round((16.0 * model.d_c) / model.bits_per_chunk, 1),
        "X_hat_cpu": Xh.cpu(),
    }


@torch.no_grad()
def eval_axis4_downstream_splice(
    M: Prelude,
    b_lo: int,
    X_hat_chunks: torch.Tensor,
    doc_spans: list[tuple[int, int]],
    H_orig: torch.Tensor,
    ids: np.ndarray,
    length: np.ndarray,
    nbytes: np.ndarray,
    cm: np.ndarray,
    cd: np.ndarray,
    K: int,
    batch_tokens: int,
) -> dict[str, np.ndarray]:
    """Axis 4: Splice reconstructed chunk states û_m back into Prelude 9B at layer b_lo and run frozen layers b_lo..35."""
    N, Lmax_all, d = H_orig.shape
    H_rep = H_orig.clone()
    for i, (a, b) in enumerate(doc_spans):
        nc = b - a
        if nc > 0:
            H_rep[i, : nc * K] = X_hat_chunks[a:b].view(nc * K, d).to(torch.bfloat16)

    out = {k: np.zeros(N, dtype=np.float64) for k in ("bits_all", "bytes_all", "bits_copy_long", "bytes_copy_long", "bits_noncopy", "bytes_noncopy")}
    for sel in batches(length, batch_tokens):
        Lmax = int(length[sel].max())
        x = torch.from_numpy(ids[sel, :Lmax].astype(np.int64))
        for j, i in enumerate(sel):
            x[j, length[i] :] = PAD
        h = H_rep[sel, :Lmax].to(M.device, dtype=torch.bfloat16)
        B = h.shape[0]
        pos_ids = torch.arange(Lmax, device=M.device).unsqueeze(0).expand(B, Lmax)
        pos_emb = M.base.rotary_emb(h, pos_ids)
        cur = h
        for li in range(b_lo, M.n):
            cur = M.blocks[li](cur, attention_mask=None, position_ids=pos_ids, use_cache=False, position_embeddings=pos_emb)
            if isinstance(cur, tuple):
                cur = cur[0]
        last = M.base.norm(cur)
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
        del h, cur, last
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="post-anneal")
    ap.add_argument("--b-lo", type=int, default=-1, help="-1 reads P0.2 optimal_9block_band automatically")
    ap.add_argument("--d-c", type=int, default=1024)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--n-dev-per-set", type=int, default=32)
    ap.add_argument("--n-test-per-set", type=int, default=24)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-tokens", type=int, default=4096)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()

    if a.smoke:
        a.n_dev_per_set = a.smoke
        a.n_test_per_set = a.smoke
        a.max_len = 128
        a.steps = 30
        a.d_c = 64
        a.batch_tokens = 512

    b_lo = a.b_lo
    if b_lo < 0:
        p02_path = OUT_DIR / f"p02_sliding_window_{a.rev}.json"
        if p02_path.exists():
            band = json.loads(p02_path.read_text()).get("optimal_9block_band")
            if band:
                b_lo = int(band["b_lo"])
        if b_lo < 0:
            b_lo = 13

    t0 = time.time()
    print(f"[P0.7] Loading Prelude rev={a.rev}; extracting chunk states at layer b_lo={b_lo} (K={a.K}, d_c={a.d_c})...", flush=True)
    M = Prelude(a.rev, attn="sdpa")

    _, _, dev_ids, dev_len, _, _, _ = load_sets("dev", a.n_dev_per_set, a.max_len)
    _, test_tags, test_ids, test_len, test_nb, test_cm, test_cd = load_sets("test", a.n_test_per_set, a.max_len)

    H_dev, _ = extract_layer_states(M, b_lo, dev_ids, dev_len, a.batch_tokens)
    H_test, base_nlls = extract_layer_states(M, b_lo, test_ids, test_len, a.batch_tokens)

    # Baseline stratified stats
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
    print(f"[P0.7] Baseline test bpb = {base_bpb:.5f}", flush=True)

    X_dev, dev_spans = pack_chunks(H_dev, dev_len, K=a.K)
    X_test, test_spans = pack_chunks(H_test, test_len, K=a.K)
    print(f"[P0.7] Packed chunks: dev={tuple(X_dev.shape)}, test={tuple(X_test.shape)}", flush=True)

    zoo_names = [
        "C0_Cont",
        "C1_SIGReg_Curv",
        "C2_RFSQ",
        "C3_VQ_EMA",
        "C3b_RVQ4_EMA",
        "C4_OMP_Signed",
        "C4a_OMP_Unsigned",
        "C4b_OMP_NoCap",
    ]
    zoo_results = {}
    for name in zoo_names:
        tn = time.time()
        print(f"[P0.7] Training {name} ({a.steps} steps)...", flush=True)
        model = train_compressor(name, X_dev, dev_spans, a.d_c, a.steps, batch_size=256, device=M.device)
        m123 = evaluate_axes_1_2_3(model, X_test, test_spans, device=M.device)
        Xh_cpu = m123.pop("X_hat_cpu")

        # Axis 4: Downstream Prelude 9B splice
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
        m123["train_eval_sec"] = round(time.time() - tn, 1)
        zoo_results[name] = m123
        f10 = m123["stability"]["eps_0.10"]["flip_slot0"]
        f_str = f"flip@0.1={f10:.3f}" if f10 is not None else f"ret@0.1={m123['stability']['eps_0.10']['soft_retention']:.3f}"
        print(
            f"  {name:17s} ({m123['train_eval_sec']:4.1f}s): relMSE={m123['rel_mse']:.4f} | "
            f"{f_str} | RSA={m123['pop_rsa']:.3f} | R2={m123['next_chunk_r2']:.3f} | "
            f"Δbpb={axis4['all'][0]:+.5f} (copy={axis4['copy_long'][0]:+.4f})",
            flush=True,
        )
        del model, Xh_cpu
        torch.cuda.empty_cache()

    # H14 dissociation correlation: Stage-1 rel_mse vs Axis-4 downstream Δbpb & RSA
    rmses = [zoo_results[k]["rel_mse"] for k in zoo_names]
    dbpbs = [zoo_results[k]["axis4_downstream_delta_bpb"]["all"][0] for k in zoo_names]
    rsas = [zoo_results[k]["pop_rsa"] for k in zoo_names]
    rho_mse_bpb = float(spearmanr(rmses, dbpbs).statistic)
    rho_mse_rsa = float(spearmanr(rmses, rsas).statistic)

    # Preregistered GO / KILL gate for Option C-ii (TC-S1)
    c4 = zoo_results["C4_OMP_Signed"]
    c4a = zoo_results["C4a_OMP_Unsigned"]
    c3 = zoo_results["C3_VQ_EMA"]
    c2 = zoo_results["C2_RFSQ"]

    def check_omp_gate():
        beats_vq = c4["axis4_downstream_delta_bpb"]["all"][0] < c3["axis4_downstream_delta_bpb"]["all"][0]
        better_flip_than_unsigned = c4["stability"]["eps_0.10"]["flip_slot0"] < c4a["stability"]["eps_0.10"]["flip_slot0"]
        flip_ok = c4["stability"]["eps_0.10"]["flip_slot0"] <= 2.0 * max(c3["stability"]["eps_0.10"]["flip_slot0"], 1e-4)
        health_ok = (c4["neg_weight_pct"] < 0.5) and (c4["utilization"] >= 0.50) and (c4["gram_max_cos"] <= 0.62)
        comp_ok = c4["bit_compression_vs_bf16_1024d"] >= 10.0
        return {
            "beats_vq_downstream_bpb": beats_vq,
            "better_flip_than_unsigned": better_flip_than_unsigned,
            "flip_within_2x_vq": flip_ok,
            "dict_health_ok": health_ok,
            "compression_ge_10x": comp_ok,
            "verdict": "GO" if (beats_vq and better_flip_than_unsigned and flip_ok and health_ok and comp_ok) else "KILL",
        }

    gate = check_omp_gate()
    rfsq_beats_vq = c2["axis4_downstream_delta_bpb"]["all"][0] < c3["axis4_downstream_delta_bpb"]["all"][0]
    gate["rfsq_beats_vq_fallback"] = rfsq_beats_vq
    print(f"[P0.7 Gate for TC-S1]: {gate}", flush=True)

    suffix = f"{a.rev}{'_smoke' if a.smoke else ''}"
    out = {
        "experiment": "P0.7_Internal_Latent_Compressor_Zoo",
        "rev": a.rev,
        "commit": M.commit,
        "b_lo": b_lo,
        "K": a.K,
        "d_c": a.d_c,
        "steps": a.steps,
        "baseline_bpb": base_bpb,
        "zoo": zoo_results,
        "h14_dissociation": {
            "spearman_rel_mse_vs_downstream_dbpb": round(rho_mse_bpb, 4),
            "spearman_rel_mse_vs_pop_rsa": round(rho_mse_rsa, 4),
        },
        "gate_tc_s1": gate,
        "seconds": round(time.time() - t0, 1),
        "provenance": provenance({"rev": a.rev, "smoke": a.smoke}),
    }
    write_json(OUT_DIR / f"p07_latent_zoo_{suffix}.json", out)

    md = [
        f"# P0.7 — Internal Latent-Compressor Zoo on Prelude 9B (NTT + SNCM 4-Axis Benchmark, `{suffix}`)",
        "",
        f"- **Layer `b_lo`:** `{b_lo}` | **Chunk `K`:** `{a.K}` | **Latent `d_c`:** `{a.d_c}` | **Baseline bpb:** `{base_bpb:.5f}` | **Runtime:** {out['seconds']}s",
        f"- **Preregistered Gate Verdict for `TC-S1` (Option C-ii):** **`{gate['verdict']}`** (RFSQ beats VQ fallback: `{rfsq_beats_vq}`)",
        f"- **H14 Dissociation:** Spearman(`rel_mse`, `Δbpb`) = `{rho_mse_bpb:+.3f}`, Spearman(`rel_mse`, `Pop RSA`) = `{rho_mse_rsa:+.3f}`",
        "",
        "| Compressor | Bits/Chunk (Comp×) | Axis 1: Rel-MSE | Axis 2: Flip@0.1σ / Ret | Util / NegWt% / MaxCos | Axis 3: Pop RSA / Next-R² | Axis 4: Prelude Δbpb (95% CI) | Copy>128 Δbpb |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for name in zoo_names:
        r = zoo_results[name]
        f10 = r["stability"]["eps_0.10"]["flip_slot0"]
        a2 = f"flip {f10:.3f}" if f10 is not None else f"ret {r['stability']['eps_0.10']['soft_retention']:.3f}"
        u_s = f"{r['utilization']:.2f}" if r["utilization"] is not None else "—"
        nw_s = f"{r['neg_weight_pct']:.2f}%" if r["neg_weight_pct"] is not None else "—"
        mc_s = f"{r['gram_max_cos']:.3f}" if r["gram_max_cos"] is not None else "—"
        d4 = r["axis4_downstream_delta_bpb"]["all"]
        dc = r["axis4_downstream_delta_bpb"]["copy_long"][0]
        md.append(
            f"| `{name}` | {r['bits_per_chunk']:.0f} ({r['bit_compression_vs_bf16_1024d']:.0f}×) | {r['rel_mse']:.4f} | "
            f"{a2} | {u_s} / {nw_s} / {mc_s} | {r['pop_rsa']:.3f} / {r['next_chunk_r2']:.3f} | "
            f"**{d4[0]:+.5f}** [{d4[1]:+.5f}, {d4[2]:+.5f}] | {dc:+.4f} |"
        )
    (OUT_DIR / f"p07_latent_zoo_{suffix}.md").write_text("\n".join(md) + "\n")
    print(f"[P0.7] Complete in {out['seconds']}s -> {OUT_DIR / f'p07_latent_zoo_{suffix}.md'}", flush=True)


if __name__ == "__main__":
    main()
