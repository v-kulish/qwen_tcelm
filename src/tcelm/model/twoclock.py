"""Track 2 Two-Clock chunk-rate middle band R (TC-H1, TC-H2, TC-H3) and Phase 1B extensions:
  - Item 2: Looped Slow-Clock Thinking (`TwoClockLoopMod`, recurrent chunk-rate R passes)
  - Pyramidal / Multi-Scale Clocks (`h3_pyramid`, e.g. K = 2 -> 4 -> 8 across R)
  - Dynamic / Entropy-Gated Causal Boundaries (`h3_dynamic`, variable span [1..12], rate-regularized)

Strict causality invariant (verified bit-exact by tests/test_twoclock.py):
  Within each document segment [s, e) of length L_seg:
    - Fixed stride K: complete chunks m = 0 .. M_seg - 1 cover tokens [s + m*K, s + (m+1)*K).
      Chunk-rate causal attention runs over cu_chunks with RoPE positions (m+1)*K - 1, so chunk
      output a_c[m] depends ONLY on tokens [0 .. (m+1)*K - 1]. Every token t at segment position p
      reads strictly preceding chunk m(t) = (p // K) - 1 (0 for p < K).
    - Pyramidal K_0 -> K_1 -> ...: transitioning K_prev -> K_cur downsamples r = K_cur // K_prev
      completed fine chunks [r*m .. (r+1)*m - 1] (covering tokens [0 .. (m+1)*K_cur - 1]) into
      coarse chunk m (or strictly causal upsampling from (m // r) - 1 if K_cur < K_prev).
    - Dynamic boundaries: causal gate p_b[t] depends ONLY on x_<=t; chunk m closes at e_m when
      p_b[e_m] >= 0.5 (with span >= min_span) OR span == max_span; token t reads ONLY the most
      recent completed chunk with e_m < t (zero before the first completed chunk).
    - Looped R: T_think - 1 extra chunk-rate passes run strictly over causal chunk attention + MLP
      on c_m (never touching future chunks) before the final dual-stream broadcast to x_t.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tcelm.config import ModelConfig
from tcelm.model import kernels as K

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _dyn_boundary_scan_kernel(
        cand_ptr,
        cu_ptr,
        fire_ptr,
        elig_ptr,
        clip_ptr,
        seg_counts_ptr,
        clip_counts_ptr,
        min_span: tl.constexpr,
        max_span: tl.constexpr,
    ):
        pid = tl.program_id(0)
        s = tl.load(cu_ptr + pid)
        e = tl.load(cu_ptr + pid + 1)
        cur_start = s
        seg_m = tl.zeros((), dtype=tl.int32)
        clip_m = tl.zeros((), dtype=tl.int32)
        for t in range(s, e):
            span = t - cur_start + 1
            c = tl.load(cand_ptr + t)
            is_max = span >= max_span
            is_elig = (span >= min_span) & (~is_max)
            do_fire = is_max | (is_elig & (c != 0))
            do_clip = is_max & (c == 0)
            fire_i = tl.where(do_fire, 1, 0)
            elig_i = tl.where(is_elig, 1, 0)
            clip_i = tl.where(do_clip, 1, 0)
            tl.store(fire_ptr + t, fire_i.to(tl.uint8))
            tl.store(elig_ptr + t, elig_i.to(tl.uint8))
            tl.store(clip_ptr + t, clip_i.to(tl.uint8))
            seg_m = seg_m + fire_i
            clip_m = clip_m + clip_i
            cur_start = tl.where(do_fire, t + 1, cur_start)
        tl.store(seg_counts_ptr + pid, seg_m)
        tl.store(clip_counts_ptr + pid, clip_m)

    _HAS_TRITON = True
except Exception:
    _dyn_boundary_scan_kernel = None
    _HAS_TRITON = False


@dataclass
class ChunkPlan:
    stride: int
    n_chunks: int
    chunk_tok_idx: torch.Tensor       # int64 [M, K] token indices belonging to each complete chunk
    cu_chunks: torch.Tensor           # int32 [S_active + 1] cumulative chunk lengths (non-empty segments)
    cu_chunks_list: list[int]
    max_chunks: int
    chunk_pos_ids: torch.Tensor       # int64 [M] token-scale end position (m+1)*K - 1 per chunk
    tok_read_chunk: torch.Tensor      # int64 [N] global chunk index m(t) = (p // K) - 1 (clamped >= 0)
    tok_read_valid: torch.Tensor      # bool  [N] True where p >= K and segment has >= 1 complete chunk
    tok_offset: torch.Tensor          # int64 [N] p % K in {0..K-1}
    seg_chunk_counts: list[int]       # length S_orig: chunks per original doc segment (for pyramid mapping)


def build_chunk_plan(cu_seqlens: torch.Tensor, cu_seqlens_list: list[int], n_tokens: int, stride: int) -> ChunkPlan:
    """Build varlen complete-chunk indexing on `cu_seqlens.device` (zero future tokens ever included)."""
    dev = cu_seqlens.device
    K_s = int(stride)
    seg_starts = cu_seqlens_list[:-1]
    seg_ends = cu_seqlens_list[1:]

    chunk_tok_rows = []
    chunk_pos = []
    cu_c = [0]
    seg_counts: list[int] = []
    tok_read = torch.zeros(n_tokens, dtype=torch.long)
    tok_valid = torch.zeros(n_tokens, dtype=torch.bool)
    tok_off = torch.zeros(n_tokens, dtype=torch.long)

    g_chunk = 0
    for s, e in zip(seg_starts, seg_ends):
        L = e - s
        if L <= 0:
            seg_counts.append(0)
            continue
        p = torch.arange(L, dtype=torch.long)
        tok_off[s:e] = p % K_s
        m_seg = L // K_s
        seg_counts.append(m_seg)
        if m_seg > 0:
            base = s + torch.arange(m_seg, dtype=torch.long) * K_s
            rows = base[:, None] + torch.arange(K_s, dtype=torch.long)[None, :]
            chunk_tok_rows.append(rows)
            chunk_pos.append((torch.arange(m_seg, dtype=torch.long) + 1) * K_s - 1)
            cu_c.append(g_chunk + m_seg)
            read_local = (p // K_s) - 1
            valid = read_local >= 0
            tok_read[s:e] = torch.where(valid, g_chunk + read_local.clamp(min=0), torch.zeros_like(read_local))
            tok_valid[s:e] = valid
            g_chunk += m_seg

    if g_chunk > 0:
        chunk_tok_idx = torch.cat(chunk_tok_rows, dim=0).to(dev, non_blocking=True)
        chunk_pos_ids = torch.cat(chunk_pos, dim=0).to(dev, non_blocking=True)
        max_chunks = max(b - a for a, b in zip(cu_c[:-1], cu_c[1:]))
    else:
        chunk_tok_idx = torch.zeros((0, K_s), dtype=torch.long, device=dev)
        chunk_pos_ids = torch.zeros((0,), dtype=torch.long, device=dev)
        max_chunks = 0

    cu_chunks_t = torch.tensor(cu_c, dtype=torch.int32, device=dev)
    return ChunkPlan(
        stride=K_s,
        n_chunks=g_chunk,
        chunk_tok_idx=chunk_tok_idx,
        cu_chunks=cu_chunks_t,
        cu_chunks_list=cu_c,
        max_chunks=max_chunks,
        chunk_pos_ids=chunk_pos_ids,
        tok_read_chunk=tok_read.to(dev, non_blocking=True),
        tok_read_valid=tok_valid.to(dev, non_blocking=True),
        tok_offset=tok_off.to(dev, non_blocking=True),
        seg_chunk_counts=seg_counts,
    )


def make_chunk_context(plan, rot_dim: int, rope_theta: float):
    """Build a SeqContext for chunk-rate GatedAttention (works for both ChunkPlan & DynamicChunkPlan)."""
    from tcelm.model.model import SeqContext

    if plan.n_chunks == 0:
        empty = torch.zeros((0, rot_dim), device=plan.chunk_pos_ids.device, dtype=torch.float32)
        return SeqContext(plan.cu_chunks, 0, plan.chunk_pos_ids, empty, empty, plan.cu_chunks_list)
    cos, sin = K.rope_cos_sin(plan.chunk_pos_ids, rot_dim, rope_theta)
    return SeqContext(plan.cu_chunks, plan.max_chunks, plan.chunk_pos_ids, cos, sin, plan.cu_chunks_list)


def transfer_pyramid_chunk_state(
    c_prev: torch.Tensor | None,
    plan_prev: ChunkPlan,
    plan_cur: ChunkPlan,
) -> torch.Tensor | None:
    """Strictly causal transfer of chunk stream c between consecutive pyramid strides K_prev -> K_cur.
    - Equal stride (K_cur == K_prev): identity.
    - Downsample (K_cur = r * K_prev): mean-pool the r completed fine chunks [r*m .. (r+1)*m - 1]
      inside each document segment (covering exact same tokens [0..(m+1)*K_cur - 1], zero future leak).
    - Upsample (K_prev = r * K_cur): causal lag-1 read of coarse chunk (m // r) - 1 (0 for m < r).
    """
    if c_prev is None or plan_cur.n_chunks == 0:
        return None
    if plan_cur.stride == plan_prev.stride:
        return c_prev
    dev = c_prev.device
    if plan_cur.stride > plan_prev.stride:
        assert plan_cur.stride % plan_prev.stride == 0, (plan_prev.stride, plan_cur.stride)
        r = plan_cur.stride // plan_prev.stride
        rows = []
        off_p = 0
        for mp, mc in zip(plan_prev.seg_chunk_counts, plan_cur.seg_chunk_counts):
            if mc > 0:
                base = off_p + torch.arange(mc, dtype=torch.long) * r
                rows.append(base[:, None] + torch.arange(r, dtype=torch.long)[None, :])
            off_p += mp
        idx = torch.cat(rows, dim=0).to(dev, non_blocking=True)  # [M_cur, r]
        return c_prev[idx].mean(dim=1)
    # Causal upsample (K_prev = r * K_cur)
    assert plan_prev.stride % plan_cur.stride == 0, (plan_prev.stride, plan_cur.stride)
    r = plan_prev.stride // plan_cur.stride
    read_idx = torch.zeros(plan_cur.n_chunks, dtype=torch.long)
    read_val = torch.zeros(plan_cur.n_chunks, dtype=torch.bool)
    off_p = off_c = 0
    for mp, mc in zip(plan_prev.seg_chunk_counts, plan_cur.seg_chunk_counts):
        if mc > 0 and mp > 0:
            loc = (torch.arange(mc, dtype=torch.long) // r) - 1
            v = loc >= 0
            read_idx[off_c : off_c + mc] = torch.where(v, off_p + loc.clamp(min=0), torch.zeros_like(loc))
            read_val[off_c : off_c + mc] = v
        off_p += mp
        off_c += mc
    out = c_prev[read_idx.to(dev, non_blocking=True)]
    return out * read_val.to(dev, non_blocking=True)[:, None].to(out.dtype)


# ==============================================================================
# Item 2: Looped Slow-Clock Thinking Module (Recurrent R)
# ==============================================================================
class TwoClockLoopMod(nn.Module):
    """Lightweight step-conditioning & residual damping for looped slow-clock R passes.
    Uses fixed sinusoidal step encodings projected via zero-init `step_proj`, so test-time
    extrapolation to T_think > max(loop_train_steps) (e.g. T=8) stays smooth and bounded."""

    def __init__(self, d_model: int, enc_dim: int = 32):
        super().__init__()
        self.enc_dim = int(enc_dim)
        self.step_proj = nn.Linear(self.enc_dim, d_model, bias=False)
        self.loop_logit = nn.Parameter(torch.zeros(1))  # sigmoid(0) = 0.5 initial residual damping
        half = self.enc_dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        self.register_buffer("step_freqs", freqs, persistent=False)

    @torch.no_grad()
    def init(self, gen: torch.Generator | None = None):
        self.step_proj.weight.zero_()
        self.loop_logit.zero_()

    def step_bias(self, step_idx: int, dtype: torch.dtype) -> torch.Tensor:
        ang = float(step_idx + 1) * self.step_freqs
        enc = torch.cat([torch.sin(ang), torch.cos(ang)], dim=0)
        return F.linear(enc.to(self.step_proj.weight.dtype), self.step_proj.weight).to(dtype)

    def damp(self, dtype: torch.dtype) -> torch.Tensor:
        return torch.sigmoid(self.loop_logit).to(dtype)


class TwoClockLoopModV3(nn.Module):
    """Dory 2.0 / ELR Lesson 1 loop module for `TC-C1-Loop v3-1` and `v3-2`:
      1. Progress + budget conditioner MLP:
           tau_i = i / k,  kappa = k / K_max,  c_i = MLP([sin/cos(tau_i), sin/cos(kappa)])
         Cached by (i, k) in eval mode (zero inference overhead).
      2. Zero-initialized per-layer FiLM scale/shift + residual output gates inside R
         (exact identity at step 0; smooth gradient flow from step 1).
      3. Input chunk anchor re-injection on loops i >= 2:
           c_tilde = (1 - w_anc(c_i)) * c_prev + w_anc(c_i) * c_0
         preserves residual magnitude while grounding deep loops in c_0.
      4. Per-chunk, per-channel adaptive-delta exit update:
           beta_i = sigmoid(DeltaGate(RMSNorm(c_tilde)) + exit_proj(c_i))
           c_i    = c_prev + beta_i * (r_i - c_prev)
      5. Zero-init final-pass R->D broadcast modulation `1 + final_bc_proj(c_k)`.
    """

    def __init__(
        self,
        d_model: int,
        n_r_layers: int,
        loop_max_steps: int = 4,
        cond_dim: int = 64,
        delta_gate_rank: int = 64,
        enc_dim: int = 32,
        norm_eps: float = 1e-6,
        zero_init_exit: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_r_layers = int(n_r_layers)
        self.loop_max_steps = max(1, int(loop_max_steps))
        self.cond_dim = int(cond_dim)
        self.delta_gate_rank = max(8, int(delta_gate_rank))
        self.enc_dim = int(enc_dim)
        self.eps = float(norm_eps)
        self.zero_init_exit = bool(zero_init_exit)

        half = self.enc_dim // 2
        freqs = torch.exp(math.log(100.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        self.register_buffer("cond_freqs", freqs, persistent=False)

        self.cond_in = nn.Linear(2 * self.enc_dim, self.cond_dim, bias=True)
        self.cond_out = nn.Linear(self.cond_dim, self.cond_dim, bias=True)
        # Per-layer FiLM: [scale_attn, shift_attn, gate_attn, scale_mlp, shift_mlp, gate_mlp]
        self.layer_films = nn.ModuleList([nn.Linear(self.cond_dim, 6 * self.d_model, bias=True) for _ in range(self.n_r_layers)])
        # Entry anchor re-injection gate (convex blend with c_0 on loops i >= 2)
        self.anchor_proj = nn.Linear(self.cond_dim, self.d_model, bias=True)
        # Per-chunk, per-channel adaptive-delta gate + loop-dependent exit bias
        self.delta_in = nn.Linear(self.d_model, self.delta_gate_rank, bias=True)
        self.delta_out = nn.Linear(self.delta_gate_rank, self.d_model, bias=False)
        self.exit_proj = nn.Linear(self.cond_dim, self.d_model, bias=True)
        # Final-pass broadcast modulation at R -> D
        self.final_bc_proj = nn.Linear(self.cond_dim, self.d_model, bias=True)
        self._cond_cache: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def train(self, mode: bool = True):
        if mode:
            self._cond_cache.clear()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cond_cache.clear()
        return super()._load_from_state_dict(*args, **kwargs)

    @torch.no_grad()
    def init(self, gen: torch.Generator | None = None, std: float = 0.02):
        for lin in (self.cond_in, self.cond_out, self.delta_in):
            if gen is not None:
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=gen) * std)
            else:
                nn.init.normal_(lin.weight, std=std)
            if lin.bias is not None:
                lin.bias.zero_()
        for f in self.layer_films:
            f.weight.zero_()
            f.bias.zero_()
        self.anchor_proj.weight.zero_()
        self.anchor_proj.bias.fill_(-1.5)  # sigmoid(-1.5) ~= 0.182 initial c_0 grounding
        self.delta_out.weight.zero_()
        self.exit_proj.weight.zero_()
        self.exit_proj.bias.fill_(-8.0 if self.zero_init_exit else 0.0)
        self.final_bc_proj.weight.zero_()
        self.final_bc_proj.bias.zero_()
        self._cond_cache.clear()

    def _encode_scalar(self, val: float) -> torch.Tensor:
        ang = float(val) * math.pi * self.cond_freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=0)

    def cond_vec(self, loop_i: int, total_k: int, dtype: torch.dtype) -> torch.Tensor:
        """Compute conditioning vector c_i [cond_dim] for 1-based loop_i in [1..total_k]."""
        use_cache = (not self.training) and (not torch.is_grad_enabled())
        if use_cache:
            key = (int(loop_i), int(total_k), str(self.cond_freqs.device), dtype)
            cached = self._cond_cache.get(key)
            if cached is not None:
                return cached
        tau = float(loop_i) / float(max(1, total_k))
        kappa = float(total_k) / float(self.loop_max_steps)
        feat = torch.cat([self._encode_scalar(tau), self._encode_scalar(kappa)], dim=0)
        w_dt = self.cond_in.weight.dtype
        h = F.silu(F.linear(feat.to(w_dt), self.cond_in.weight, self.cond_in.bias))
        c = F.linear(h, self.cond_out.weight, self.cond_out.bias).to(dtype)
        if use_cache:
            self._cond_cache[(int(loop_i), int(total_k), str(self.cond_freqs.device), dtype)] = c
        return c

    def layer_film(self, layer_offset: int, c_cond: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        """Return 6-tuple (s_attn, b_attn, g_attn, s_mlp, b_mlp, g_mlp), each shape [1, d_model]."""
        proj = self.layer_films[layer_offset]
        raw = F.linear(c_cond.to(proj.weight.dtype), proj.weight, proj.bias).to(dtype)
        return tuple(t[None, :] for t in raw.chunk(6, dim=-1))

    def reinject_anchor(
        self, c_prev: torch.Tensor, c_0: torch.Tensor, c_cond: torch.Tensor, loop_i: int
    ) -> tuple[torch.Tensor, float]:
        """Convex anchor re-injection of c_0 (identity on loop_i == 1, active on loop_i >= 2)."""
        w_anc = torch.sigmoid(
            F.linear(c_cond.to(self.anchor_proj.weight.dtype), self.anchor_proj.weight, self.anchor_proj.bias).float()
        ).to(c_prev.dtype)[None, :]
        if loop_i <= 1:
            # Touch anchor_proj with 0.0 so DDP always sees grads even when total_k == 2 (only loop_i=1 in think loop)
            c_tilde = c_prev + (w_anc * 0.0)
            return c_tilde, 0.0
        c_tilde = (1.0 - w_anc) * c_prev + w_anc * c_0
        return c_tilde, float(w_anc.detach().float().mean().item())

    def adaptive_delta_update(
        self, c_prev: torch.Tensor, c_tilde: torch.Tensor, r_out: torch.Tensor, c_cond: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """Per-chunk, per-channel adaptive-delta state update:
          beta_i = sigmoid(DeltaGate(RMSNorm(c_tilde)) + exit_proj(c_i))
          c_i    = c_prev + beta_i * (r_out - c_prev)
        """
        d = c_tilde.shape[-1]
        cn = F.rms_norm(c_tilde.float(), (d,), eps=self.eps).to(self.delta_in.weight.dtype)
        h_g = F.silu(F.linear(cn, self.delta_in.weight, self.delta_in.bias))
        tok_logit = F.linear(h_g, self.delta_out.weight).float()
        exit_logit = F.linear(
            c_cond.to(self.exit_proj.weight.dtype), self.exit_proj.weight, self.exit_proj.bias
        ).float()[None, :]
        beta = torch.sigmoid(tok_logit + exit_logit).to(c_prev.dtype)
        c_next = c_prev + beta * (r_out - c_prev)
        return c_next, float(beta.detach().float().mean().item())

    def final_broadcast_scale(self, c_cond: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Zero-init broadcast scale (1 + g_bc) [1, d_model] at final R->D transfer."""
        g = F.linear(c_cond.to(self.final_bc_proj.weight.dtype), self.final_bc_proj.weight, self.final_bc_proj.bias)
        return (1.0 + g.float()).to(dtype)[None, :]

    def zero_touch(self) -> torch.Tensor:
        """Zero scalar keeping every v3 parameter in the autograd graph for DDP safety on T=1 / empty chunks."""
        return sum(p.sum() for p in self.parameters()) * 0.0


class TwoClockLoopModV4(nn.Module):
    """Clean, bounded, zero-bloat loop module for `TC-C1-Loop v4` (fixes all Wave 4 v3-1/v3-2 pathologies):
      1. Compact normalized progress + budget conditioning `(tau_i = i/k, kappa = k/K_max)` -> zero-init
         per-layer additive step bias `[n_r_layers, d_model]` (0.27M params vs 1.83M in v3; zero dead params).
      2. Bounded per-layer sigmoid residual damping `damp_l = sigmoid(layer_damp_logits[l])` inside R
         (init ~= 0.25 from scratch, or ~= 3.35e-4 when `zero_init_exit=True` for parked Lesson 3).
      3. Compact scalar convex anchor `w_anc = sigmoid(anchor_logit)` re-injecting `c_0` on loops `i >= 2`.
      4. Soft per-chunk RMS ceiling (`<= rms_cap_ratio * rms(c_0)`) making v3's 13,683x chunk_rms runaway
         and SIGRegCurv norm-gaming mathematically impossible across any T_think (including T=8/16).
      5. Pairs with attention-only `chunk_think_step` (`use_mlp=False`, no token-MLP pollution) and
         single-pool `skip_pool=True` (no double `c_in_proj` GEMM, no `- c_d0` hack, exact T=1 identity).
    """

    def __init__(
        self,
        d_model: int,
        n_r_layers: int,
        loop_max_steps: int = 4,
        cond_dim: int = 64,
        enc_dim: int = 32,
        norm_eps: float = 1e-6,
        zero_init_exit: bool = False,
        rms_cap_ratio: float = 1.5,
        damp_init_logit: float = -1.1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_r_layers = int(n_r_layers)
        self.loop_max_steps = max(1, int(loop_max_steps))
        self.cond_dim = int(cond_dim)
        self.enc_dim = int(enc_dim)
        self.eps = float(norm_eps)
        self.zero_init_exit = bool(zero_init_exit)
        self.rms_cap_ratio = float(rms_cap_ratio)
        self.damp_init_logit = float(damp_init_logit)

        half = self.enc_dim // 2
        freqs = torch.exp(math.log(100.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        self.register_buffer("cond_freqs", freqs, persistent=False)

        self.cond_in = nn.Linear(2 * self.enc_dim, self.cond_dim, bias=True)
        self.cond_out = nn.Linear(self.cond_dim, self.cond_dim, bias=True)
        self.layer_step_proj = nn.Linear(self.cond_dim, self.n_r_layers * self.d_model, bias=False)
        # Per-layer bounded residual damping inside chunk_think_step (init sigmoid(damp_init_logit), or -8.0 if zero_init_exit)
        init_d = -8.0 if self.zero_init_exit else self.damp_init_logit
        self.layer_damp_logits = nn.Parameter(
            torch.full((self.n_r_layers,), init_d, dtype=torch.float32)
        )
        # Scalar convex grounding weight toward c_0 on loops i >= 2 (init sigmoid(-2.0) ~= 0.119)
        self.anchor_logit = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
        self._cond_cache: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def train(self, mode: bool = True):
        if mode:
            self._cond_cache.clear()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cond_cache.clear()
        return super()._load_from_state_dict(*args, **kwargs)

    @torch.no_grad()
    def init(self, gen: torch.Generator | None = None, std: float = 0.02):
        for lin in (self.cond_in, self.cond_out):
            if gen is not None:
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=gen) * std)
            else:
                nn.init.normal_(lin.weight, std=std)
            if lin.bias is not None:
                lin.bias.zero_()
        self.layer_step_proj.weight.zero_()
        self.layer_damp_logits.fill_(-8.0 if self.zero_init_exit else self.damp_init_logit)
        self.anchor_logit.fill_(-2.0)
        self._cond_cache.clear()

    def _encode_scalar(self, val: float) -> torch.Tensor:
        ang = float(val) * math.pi * self.cond_freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=0)

    def step_biases(self, loop_i: int, total_k: int, dtype: torch.dtype) -> torch.Tensor:
        """Return per-layer additive norm biases [n_r_layers, d_model] for 1-based loop_i in [1..total_k]."""
        use_cache = (not self.training) and (not torch.is_grad_enabled())
        if use_cache:
            key = (int(loop_i), int(total_k), str(self.cond_freqs.device), dtype)
            cached = self._cond_cache.get(key)
            if cached is not None:
                return cached
        tau = float(loop_i) / float(max(1, total_k))
        kappa = float(total_k) / float(self.loop_max_steps)
        feat = torch.cat([self._encode_scalar(tau), self._encode_scalar(kappa)], dim=0)
        w_dt = self.cond_in.weight.dtype
        h = F.silu(F.linear(feat.to(w_dt), self.cond_in.weight, self.cond_in.bias))
        c = F.linear(h, self.cond_out.weight, self.cond_out.bias)
        sb = F.linear(c.to(self.layer_step_proj.weight.dtype), self.layer_step_proj.weight)
        sb = sb.view(self.n_r_layers, self.d_model).to(dtype)
        if use_cache:
            self._cond_cache[(int(loop_i), int(total_k), str(self.cond_freqs.device), dtype)] = sb
        return sb

    def layer_damps(self, dtype: torch.dtype) -> torch.Tensor:
        """Return per-layer bounded residual damping [n_r_layers] strictly in (0, 1)."""
        return torch.sigmoid(self.layer_damp_logits.float()).to(dtype)

    def reinject_anchor(
        self, c_prev: torch.Tensor, c_0: torch.Tensor, loop_i: int
    ) -> tuple[torch.Tensor, float]:
        """Convex anchor re-injection of c_0 (identity on loop_i == 1, active on loop_i >= 2)."""
        w_anc = torch.sigmoid(self.anchor_logit.float()).to(c_prev.dtype)
        if loop_i <= 1:
            return c_prev + (w_anc * 0.0), 0.0
        return (1.0 - w_anc) * c_prev + w_anc * c_0, float(w_anc.detach().float().item())

    def bound_chunk_rms(self, c_next: torch.Tensor, c_0: torch.Tensor) -> torch.Tensor:
        """Soft per-chunk RMS ceiling <= rms_cap_ratio * rms(c_0): exact identity for healthy updates,
        mathematically preventing exponential norm runaway across any T_think."""
        if self.rms_cap_ratio <= 0.0 or c_next.numel() == 0:
            return c_next
        c_rms = c_next.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        c0_rms = c_0.detach().float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        cap = float(self.rms_cap_ratio) * c0_rms
        scale = (cap / c_rms).clamp(max=1.0).to(c_next.dtype)
        return c_next * scale

    def zero_touch(self) -> torch.Tensor:
        """Zero scalar keeping every v4 parameter in the autograd graph for DDP safety on T=1 / empty chunks."""
        return sum(p.sum() for p in self.parameters()) * 0.0


# ==============================================================================
# Dynamic / Entropy-Gated Causal Clock Boundaries (h3_dynamic)
# ==============================================================================
@dataclass
class DynamicChunkPlan:
    n_chunks: int
    n_tokens: int
    cu_chunks: torch.Tensor          # int32 [S_active + 1]
    cu_chunks_list: list[int]
    max_chunks: int
    chunk_pos_ids: torch.Tensor      # int64 [M] segment-relative pos of closing token e_m
    chunk_tok_end: torch.Tensor      # int64 [M] global token index of closing token e_m
    tok_to_chunk: torch.Tensor       # int64 [N] chunk id m for tokens inside a completed chunk, else -1
    tok_read_chunk: torch.Tensor     # int64 [N] global index of most recent completed chunk with e_m < t
    tok_read_valid: torch.Tensor     # bool  [N] True where a strictly preceding completed chunk exists
    tok_offset: torch.Tensor         # int64 [N] clamped (t - 1 - e_{m(t)}) in [0, max_span - 1]
    mean_span: float
    clipped_frac: float
    fire_mask: torch.Tensor | None = None          # bool  [N] realized boundary fires
    eligible_mask: torch.Tensor | None = None      # bool  [N] min_span <= span < max_span (free-choice tokens)
    clipped_mask: torch.Tensor | None = None       # bool  [N] forced max_span clips where p_b < 0.5
    chunk_spans: torch.Tensor | None = None        # int64 [M] realized length in [1, max_span] per chunk
    chunk_is_doc_start: torch.Tensor | None = None # bool  [M] True for first chunk of each document


def _fast_scan_fire_cpu(
    cand_list: list[bool],
    cu_list: list[int],
    min_span: int,
    max_span: int,
) -> tuple[bytearray, bytearray, bytearray, list[int], list[int], list[int], int, int]:
    """~94x faster pure-Python bytearray causal boundary scan (zero ATen per-element dispatch)."""
    n = len(cand_list)
    fire = bytearray(n)
    eligible = bytearray(n)
    clipped_mask = bytearray(n)
    cu_chunks = [0]
    seg_cbase: list[int] = []
    seg_cend: list[int] = []
    g_chunk = 0
    clipped = 0
    for si in range(len(cu_list) - 1):
        s = cu_list[si]
        e = cu_list[si + 1]
        seg_cbase.append(g_chunk)
        if e <= s:
            seg_cend.append(g_chunk)
            continue
        cur_start = s
        seg_m = 0
        for t in range(s, e):
            span = t - cur_start + 1
            if span >= max_span:
                fire[t] = 1
                if not cand_list[t]:
                    clipped_mask[t] = 1
                    clipped += 1
                g_chunk += 1
                seg_m += 1
                cur_start = t + 1
            elif span >= min_span:
                eligible[t] = 1
                if cand_list[t]:
                    fire[t] = 1
                    g_chunk += 1
                    seg_m += 1
                    cur_start = t + 1
        seg_cend.append(g_chunk)
        if seg_m > 0:
            cu_chunks.append(g_chunk)
    return fire, eligible, clipped_mask, cu_chunks, seg_cbase, seg_cend, g_chunk, clipped


def _triton_scan_fire_gpu(
    cand_bool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    min_span: int,
    max_span: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int], list[int], int, int]:
    """On-GPU Triton per-document causal boundary scan (eliminates 32k-bool GPU->CPU sync & Python loop)."""
    dev = cand_bool.device
    n_tok = int(cand_bool.shape[0])
    cu_i32 = cu_seqlens.to(device=dev, dtype=torch.int32).contiguous()
    n_segs = max(0, int(cu_i32.numel()) - 1)
    fire_u8 = torch.zeros(n_tok, dtype=torch.uint8, device=dev)
    elig_u8 = torch.zeros(n_tok, dtype=torch.uint8, device=dev)
    clip_u8 = torch.zeros(n_tok, dtype=torch.uint8, device=dev)
    if n_tok == 0 or n_segs == 0:
        return fire_u8.bool(), elig_u8.bool(), clip_u8.bool(), [0], [], [], 0, 0
    cand_u8 = cand_bool.to(torch.uint8).contiguous()
    counts_pair = torch.empty((2, n_segs), dtype=torch.int32, device=dev)
    _dyn_boundary_scan_kernel[(n_segs,)](
        cand_u8,
        cu_i32,
        fire_u8,
        elig_u8,
        clip_u8,
        counts_pair[0],
        counts_pair[1],
        min_span=int(min_span),
        max_span=int(max_span),
    )
    # Single tiny host sync: 2 * n_segs ints (~16-64 ints vs 32,768 bools in v2)
    sc_cpu, cc_cpu = counts_pair.tolist()
    cu_list = [0]
    seg_cbase_l: list[int] = []
    seg_cend_l: list[int] = []
    g_chunk = 0
    for c_s in sc_cpu:
        seg_cbase_l.append(g_chunk)
        g_chunk += int(c_s)
        seg_cend_l.append(g_chunk)
        if c_s > 0:
            cu_list.append(g_chunk)
    clipped = int(sum(cc_cpu))
    return fire_u8.bool(), elig_u8.bool(), clip_u8.bool(), cu_list, seg_cbase_l, seg_cend_l, g_chunk, clipped


class DynamicBoundaryGate(nn.Module):
    """Strictly causal boundary gate for `h3_dynamic` (reads only x_<=t from encoder E).
    Combines a lightweight learned projection (plus optional 2-layer velocity+state MLP when
    `gate_hidden > 0`) on RMSNorm(x_t) with causal cosine dissimilarity (1 - cos(x_t, x_{t-1}))
    within each document, initialized to tick near 1 / target_stride."""

    def __init__(
        self,
        d_model: int,
        norm_eps: float,
        target_stride: float = 4.0,
        gate_temp: float = 1.0,
        gate_hidden: int = 0,
        init_bias_offset: float = -0.5,
    ):
        super().__init__()
        self.eps = norm_eps
        self.target_stride = float(target_stride)
        self.gate_temp = float(gate_temp)
        self.gate_hidden = int(gate_hidden)
        self.init_bias_offset = float(init_bias_offset)
        self.norm = nn.Parameter(torch.zeros(d_model))
        self.proj = nn.Linear(d_model, 1, bias=False)
        self.cos_weight = nn.Parameter(torch.tensor(1.0))
        p_star = min(0.95, max(0.05, 1.0 / max(1.0, self.target_stride)))
        self.bias = nn.Parameter(torch.tensor(math.log(p_star / (1.0 - p_star)) + self.init_bias_offset))
        if self.gate_hidden > 0:
            self.mlp_in = nn.Linear(2 * d_model, self.gate_hidden, bias=True)
            self.mlp_out = nn.Linear(self.gate_hidden, 1, bias=False)
        else:
            self.mlp_in = None
            self.mlp_out = None

    @torch.no_grad()
    def init(self, gen: torch.Generator | None = None, std: float = 0.02):
        self.norm.zero_()
        if gen is not None:
            self.proj.weight.copy_(torch.randn(self.proj.weight.shape, generator=gen) * (std * 0.1))
        else:
            self.proj.weight.zero_()
        self.cos_weight.fill_(1.0)
        p_star = min(0.95, max(0.05, 1.0 / max(1.0, self.target_stride)))
        self.bias.fill_(math.log(p_star / (1.0 - p_star)) + self.init_bias_offset)
        if self.mlp_in is not None and self.mlp_out is not None:
            if gen is not None:
                self.mlp_in.weight.copy_(torch.randn(self.mlp_in.weight.shape, generator=gen) * std)
            else:
                nn.init.normal_(self.mlp_in.weight, std=std)
            self.mlp_in.bias.zero_()
            self.mlp_out.weight.zero_()  # zero-init residual so step-0 tick rate stays calibrated

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        """Return causal boundary probabilities p_b [N] in (0, 1) (fp32)."""
        n, d = x.shape
        with torch.amp.autocast(x.device.type, enabled=False):
            xf = x.float()
            xn = F.rms_norm(xf, (d,), weight=(1.0 + self.norm.float()), eps=self.eps)
            # Causal shift-right within document boundaries (zero at each doc start)
            prev = torch.zeros_like(xn)
            if n > 1:
                prev[1:] = xn[:-1]
            starts = cu_seqlens[:-1].long()
            starts = starts[starts < n]
            if starts.numel() > 0:
                prev[starts] = 0.0
            cos_sim = F.cosine_similarity(xn, prev, dim=-1, eps=1e-6)
            if starts.numel() > 0:
                cos_sim[starts] = 1.0  # doc start has no prior transition spike
            dissim = 1.0 - cos_sim  # in [0, 2], higher when representation shifts sharply
            logit = F.linear(xn, self.proj.weight.float()).squeeze(-1) + self.cos_weight.float() * dissim + self.bias.float()
            if self.mlp_in is not None and self.mlp_out is not None:
                vel = xn - prev
                if starts.numel() > 0:
                    vel[starts] = 0.0
                h_g = F.silu(F.linear(torch.cat([xn, vel], dim=-1), self.mlp_in.weight.float(), self.mlp_in.bias.float()))
                logit = logit + F.linear(h_g, self.mlp_out.weight.float()).squeeze(-1)
            return torch.sigmoid(logit / max(1e-3, self.gate_temp))


def build_dynamic_chunk_plan(
    p_b: torch.Tensor,
    cu_seqlens: torch.Tensor,
    min_span: int = 1,
    max_span: int = 12,
    cu_seqlens_list: list[int] | None = None,
    use_triton: bool = False,
) -> DynamicChunkPlan:
    """Build DynamicChunkPlan on `p_b.device` via on-GPU Triton scan (when `use_triton=True` on CUDA)
    or fast bytearray scan + vectorized index builder (bit-exact parity)."""
    dev = p_b.device
    n_tok = int(p_b.shape[0])
    min_s = int(min_span)
    max_s = int(max_span)
    cu_i32 = cu_seqlens.to(device=dev, dtype=torch.int32)

    if use_triton and _HAS_TRITON and p_b.is_cuda:
        cand_bool = p_b.detach() >= 0.5
        fire_t, elig_t, clip_t, cu_list, seg_cbase_l, seg_cend_l, m, clipped = _triton_scan_fire_gpu(
            cand_bool, cu_i32, min_s, max_s
        )
        seg_start = cu_i32[:-1].long()
        seg_lens = (cu_i32[1:] - cu_i32[:-1]).clamp(min=0).long()
    else:
        cand_list = (p_b.detach() >= 0.5).to(device="cpu", dtype=torch.bool).tolist()
        cu_l = list(cu_seqlens_list) if cu_seqlens_list is not None else cu_i32.detach().to(device="cpu", dtype=torch.long).tolist()
        fire_buf, elig_buf, clip_buf, cu_list, seg_cbase_l, seg_cend_l, m, clipped = _fast_scan_fire_cpu(
            cand_list, cu_l, min_s, max_s
        )
        fire_t = torch.frombuffer(fire_buf, dtype=torch.bool).clone().to(dev, non_blocking=True)
        elig_t = torch.frombuffer(elig_buf, dtype=torch.bool).clone().to(dev, non_blocking=True)
        clip_t = torch.frombuffer(clip_buf, dtype=torch.bool).clone().to(dev, non_blocking=True)
        seg_lens = torch.tensor([max(0, e - s) for s, e in zip(cu_l[:-1], cu_l[1:])], dtype=torch.long, device=dev)
        seg_start = torch.tensor(cu_l[:-1], dtype=torch.long, device=dev)

    cu_c = torch.tensor(cu_list, dtype=torch.int32, device=dev)
    max_c = max((b - a for a, b in zip(cu_list[:-1], cu_list[1:])), default=0)

    if m == 0:
        return DynamicChunkPlan(
            n_chunks=0,
            n_tokens=n_tok,
            cu_chunks=cu_c,
            cu_chunks_list=cu_list,
            max_chunks=0,
            chunk_pos_ids=torch.zeros((0,), dtype=torch.long, device=dev),
            chunk_tok_end=torch.zeros((0,), dtype=torch.long, device=dev),
            tok_to_chunk=torch.full((n_tok,), -1, dtype=torch.long, device=dev),
            tok_read_chunk=torch.zeros((n_tok,), dtype=torch.long, device=dev),
            tok_read_valid=torch.zeros((n_tok,), dtype=torch.bool, device=dev),
            tok_offset=torch.zeros((n_tok,), dtype=torch.long, device=dev),
            mean_span=float(max_s),
            clipped_frac=0.0,
            fire_mask=fire_t,
            eligible_mask=elig_t,
            clipped_mask=clip_t,
            chunk_spans=torch.zeros((0,), dtype=torch.long, device=dev),
            chunk_is_doc_start=torch.zeros((0,), dtype=torch.bool, device=dev),
        )

    seg_id = torch.repeat_interleave(torch.arange(seg_lens.shape[0], dtype=torch.long, device=dev), seg_lens)
    seg_cbase = torch.tensor(seg_cbase_l, dtype=torch.long, device=dev)
    seg_cend = torch.tensor(seg_cend_l, dtype=torch.long, device=dev)

    c_end = fire_t.nonzero(as_tuple=False).squeeze(1)
    c_seg = seg_id[c_end]
    c_pos = c_end - seg_start[c_seg]
    c_idx = torch.arange(m, dtype=torch.long, device=dev)
    c_is_doc_start = c_idx == seg_cbase[c_seg]
    c_end_prev = torch.zeros_like(c_end)
    if m > 1:
        c_end_prev[1:] = c_end[:-1]
    prev_bound = torch.where(c_is_doc_start, seg_start[c_seg] - 1, c_end_prev)
    c_spans = (c_end - prev_bound).clamp(min=1, max=max_s)

    fire_i = fire_t.long()
    c_before = fire_i.cumsum(0) - fire_i

    t2c = torch.where(c_before < seg_cend[seg_id], c_before, torch.full_like(c_before, -1))
    trv = c_before > seg_cbase[seg_id]
    trc = torch.where(trv, (c_before - 1).clamp(min=0), torch.zeros_like(c_before))

    tok_idx = torch.arange(n_tok, dtype=torch.long, device=dev)
    raw_off = (tok_idx - 1 - c_end[trc]).clamp(min=0, max=max(0, max_s - 1))
    toff = torch.where(trv, raw_off, torch.zeros_like(raw_off))

    covered = int(c_spans.sum().item())
    mean_span = float(covered / max(1, m))
    return DynamicChunkPlan(
        n_chunks=m,
        n_tokens=n_tok,
        cu_chunks=cu_c,
        cu_chunks_list=cu_list,
        max_chunks=max_c,
        chunk_pos_ids=c_pos,
        chunk_tok_end=c_end,
        tok_to_chunk=t2c,
        tok_read_chunk=trc,
        tok_read_valid=trv,
        tok_offset=toff,
        mean_span=mean_span,
        clipped_frac=float(clipped / max(1, m)),
        fire_mask=fire_t,
        eligible_mask=elig_t,
        clipped_mask=clip_t,
        chunk_spans=c_spans,
        chunk_is_doc_start=c_is_doc_start,
    )


def compute_dyn_rate_loss(p_b: torch.Tensor, plan: DynamicChunkPlan, target_stride: float) -> torch.Tensor:
    """v2 H-Net style load-balancing ratio loss + gentle mean anchor targeting mean stride `target_stride`.
    Kept intact for backwards compatibility with `dyn_version='v2'` checkpoints."""
    n_r = max(1.01, float(target_stride))
    p_star = 1.0 / n_r
    f_real = float(plan.n_chunks) / max(1.0, float(plan.n_tokens))
    g_prob = p_b.float().mean()
    # H-Net Eq. (10): d/dg = (n_r / (n_r - 1)) * (n_r * f_real - 1.0)
    l_ratio = (n_r / (n_r - 1.0)) * ((n_r - 1.0) * f_real * g_prob + (1.0 - f_real) * (1.0 - g_prob))
    l_anchor = 0.5 * ((g_prob - p_star) ** 2)
    return (l_ratio - 1.0) + l_anchor


def compute_dyn_rate_loss_v3(
    p_b: torch.Tensor,
    plan: DynamicChunkPlan,
    target_stride: float,
    sharpness_weight: float = 0.02,
    clip_penalty_weight: float = 0.10,
) -> tuple[torch.Tensor, dict[str, float]]:
    """v3 strictly non-negative composite rate regularizer eliminating v2's negative-loss reward hack:
      1. l_rate  : STE MSE on realized firing rate vs 1/target_stride (zero hack, exact push direction)
      2. l_calib : gentle probability mean calibration toward 1/target_stride
      3. l_sharp : bimodality E[p*(1-p)] on eligible tokens (pushes p_b out of the [0.40, 0.49] gray zone)
      4. l_clip  : direct push-up on forced max_span-clipped boundaries so the gate learns crisp splits
    """
    n_r = max(1.01, float(target_stride))
    p_star = 1.0 / n_r
    pf = p_b.float()
    if plan.fire_mask is not None and plan.eligible_mask is not None:
        fire_f = plan.fire_mask.float()
        elig_m = plan.eligible_mask
        elig_f = elig_m.float()
    else:
        fire_f = (pf.detach() >= 0.5).float()
        elig_m = torch.ones_like(pf, dtype=torch.bool)
        elig_f = torch.ones_like(pf)

    # 1. Strictly non-negative STE firing-rate MSE (forward == f_real, grad flows through eligible + clipped tokens)
    clip_m = plan.clipped_mask if plan.clipped_mask is not None else torch.zeros_like(elig_m)
    ste_mask = (elig_m | clip_m).float()
    b_ste = fire_f + (pf - pf.detach()) * ste_mask
    l_rate = ((b_ste.mean() - p_star) ** 2) * (n_r ** 2)

    # 2. Gentle probability mean calibration (anchors blocked tokens & ensures non-zero grad if ste_mask is empty)
    p_mean = pf.mean()
    l_calib = 0.05 * ((p_mean - p_star) ** 2) * (n_r ** 2)

    # 3. Bimodality / sharpness on eligible free-choice tokens
    if elig_m.any():
        p_elig = pf[elig_m]
        l_sharp = float(sharpness_weight) * (p_elig * (1.0 - p_elig)).mean()
        p_elig_mean = float(p_elig.detach().mean().item())
    else:
        l_sharp = pf.sum() * 0.0
        p_elig_mean = float(p_mean.detach().item())

    # 4. Clipped-boundary push-up: penalizes passive max_span timeouts where p_b < 0.5
    if plan.clipped_mask is not None and plan.clipped_mask.any() and plan.n_chunks > 0:
        clip_f = plan.clipped_mask.float()
        l_clip = float(clip_penalty_weight) * ((1.0 - pf) * clip_f).sum() / float(plan.n_chunks)
    else:
        l_clip = pf.sum() * 0.0

    total = l_rate + l_calib + l_sharp + l_clip
    stats = {
        "dyn_p_elig_mean": p_elig_mean,
        "dyn_sharp_loss": float(l_sharp.detach().item()),
        "dyn_clip_loss": float(l_clip.detach().item()),
    }
    return total, stats


# ==============================================================================
# Dual-Stream Layer (supports Fixed K, Pyramidal K_l, Looped Chunk Pass, Dynamic K)
# ==============================================================================
class TwoClockDualLayer(nn.Module):
    """Locked TC-H3 layer (`h3_dual`), also supporting per-layer pyramidal strides (`h3_pyramid`),
    chunk-rate looped refinement (`chunk_think_step`), and variable-span dynamic boundaries (`forward_dynamic`).

    Parameter names keep standard `input_layernorm`, `self_attn`, `post_attention_layernorm`, `mlp`
    plus 4 compact extras (`chunk_norm`, `c_in_proj`, `offset_in`, `offset_out`) saved to
    `tcelm_extra.safetensors` by `export_hf`.
    """

    def __init__(self, cfg: ModelConfig, stride: int | None = None, offset_slots: int | None = None):
        super().__init__()
        from tcelm.model.model import GatedAttention, Linear, MLP, ZCRMSNorm

        self.layer_type = "full"
        self.eps = cfg.norm_eps
        self.stride = int(stride if stride is not None else cfg.two_clock.stride)
        slots = int(offset_slots if offset_slots is not None else self.stride)
        d = cfg.d_model
        self.input_layernorm = ZCRMSNorm(d, cfg.norm_eps)
        self.chunk_norm = ZCRMSNorm(d, cfg.norm_eps)
        self.c_in_proj = Linear(d, d, bias=False)
        self.offset_in = nn.Parameter(torch.zeros((slots, d)))
        if cfg.two_clock.mode == "h3_dynamic":
            # forward_dynamic uses dynamic boundary weights rather than fixed offset_in;
            # freezing keeps state_dict compatibility while preventing DDP unused-parameter errors.
            self.offset_in.requires_grad_(False)
        self.self_attn = GatedAttention(cfg)
        self.offset_out = nn.Parameter(torch.zeros((slots, d)))
        self.span_emb = (
            nn.Parameter(torch.zeros((slots, d)))
            if (cfg.two_clock.mode == "h3_dynamic" and bool(getattr(cfg.two_clock, "dyn_span_emb", False)))
            else None
        )
        self.post_attention_layernorm = ZCRMSNorm(d, cfg.norm_eps)
        self.mlp = MLP(d, cfg.ffn_dim)

    @property
    def mixer(self):
        return self.self_attn

    def init_chunk_state(
        self, x: torch.Tensor, plan: ChunkPlan, pending=None, return_delta: bool = False
    ):
        """Build initial chunk state c^(0) from x at entry to R (used by looped slow clock)."""
        from tcelm.model.model import add_rmsnorm_f, rmsnorm_f

        if plan.n_chunks == 0:
            return (None, None) if return_delta else None
        if pending is None:
            n_x = rmsnorm_f(x, self.input_layernorm.weight, self.eps)
            x_cur = x
        else:
            x_cur, n_x = add_rmsnorm_f(x, pending, self.input_layernorm.weight, self.eps)
        w_in = ((1.0 / self.stride) + self.offset_in[: self.stride]).to(n_x.dtype)[None, :, :]
        p_n = (n_x[plan.chunk_tok_idx] * w_in).sum(dim=1)
        c_base = (x_cur[plan.chunk_tok_idx] * w_in).sum(dim=1)
        c_delta = self.c_in_proj(p_n)
        c_0 = c_base + c_delta
        return (c_0, c_delta) if return_delta else c_0

    def chunk_think_step(
        self,
        c: torch.Tensor,
        chunk_ctx,
        damp: torch.Tensor | None,
        loop_film: tuple[torch.Tensor, ...] | None = None,
        kv_last: tuple[torch.Tensor, torch.Tensor] | None = None,
        capture_kv: list | None = None,
        step_bias: torch.Tensor | None = None,
        use_mlp: bool = True,
    ) -> torch.Tensor:
        """One pure chunk-rate thinking pass at L/K for looped R (v2, v3 legacy, and v4 bounded attn-only)."""
        from tcelm.model.model import rmsnorm_f

        c_n = rmsnorm_f(c, self.chunk_norm.weight, self.eps)
        if step_bias is not None:
            c_n = c_n + step_bias.to(c_n.dtype)
        if loop_film is not None:
            s_a, b_a, g_a, s_m, b_m, g_m = loop_film
            c_n = c_n * (1.0 + s_a) + b_a
            a_c = self.self_attn(c_n, chunk_ctx, None, kv_last=kv_last, capture_kv=capture_kv)
            c = c + (1.0 + g_a) * a_c
            c_m = rmsnorm_f(c, self.post_attention_layernorm.weight, self.eps)
            c_m = c_m * (1.0 + s_m) + b_m
            c = c + (1.0 + g_m) * self.mlp(c_m)
            return c
        a_c = self.self_attn(c_n, chunk_ctx, None, kv_last=kv_last, capture_kv=capture_kv)
        c = c + damp * a_c
        if not use_mlp:
            return c
        c_m = rmsnorm_f(c, self.post_attention_layernorm.weight, self.eps)
        c = c + damp * self.mlp(c_m)
        return c

    def forward(
        self,
        x,
        chunk_state,
        plan: ChunkPlan,
        chunk_ctx,
        diag=None,
        pending=None,
        loop_film: tuple[torch.Tensor, ...] | None = None,
        final_bc_scale: torch.Tensor | None = None,
        capture_kv: list | None = None,
        step_bias: torch.Tensor | None = None,
        skip_pool: bool = False,
    ):
        from tcelm.model.model import add_rmsnorm_f, rmsnorm_f

        do_skip_pool = bool(skip_pool and chunk_state is not None and plan.n_chunks > 0)
        if do_skip_pool:
            if pending is not None:
                x = x + pending
            n_x = None
        elif pending is None:
            n_x = rmsnorm_f(x, self.input_layernorm.weight, self.eps)
        else:
            x, n_x = add_rmsnorm_f(x, pending, self.input_layernorm.weight, self.eps)

        if plan.n_chunks > 0:
            if do_skip_pool:
                c = chunk_state
            else:
                w_in = ((1.0 / self.stride) + self.offset_in[: self.stride]).to(n_x.dtype)[None, :, :]  # [1, K, d]
                p_n = (n_x[plan.chunk_tok_idx] * w_in).sum(dim=1)  # [M, d]
                c_delta = self.c_in_proj(p_n)
                if chunk_state is None:
                    c_base = (x[plan.chunk_tok_idx] * w_in).sum(dim=1)
                    c = c_base + c_delta
                else:
                    c = chunk_state + c_delta
            c_n = rmsnorm_f(c, self.chunk_norm.weight, self.eps)
            if step_bias is not None:
                c_n = c_n + step_bias.to(c_n.dtype)
            if loop_film is not None:
                s_a, b_a, g_a, s_m, b_m, g_m = loop_film
                c_n = c_n * (1.0 + s_a) + b_a
                a_c = self.self_attn(c_n, chunk_ctx, diag, capture_kv=capture_kv)
                a_c = (1.0 + g_a) * a_c
                # Keep mlp FiLM params in graph on T=1 passes
                a_c = a_c + (s_m.sum() + b_m.sum() + g_m.sum()) * 0.0
            else:
                a_c = self.self_attn(c_n, chunk_ctx, diag, capture_kv=capture_kv)
            c = c + a_c
            # Strictly causal broadcast: token t reads a_c[m(t)] for m(t) = (p // K) - 1; 0 for p < K
            scale_r = (1.0 + self.offset_out[plan.tok_offset]).to(a_c.dtype)
            delta_c = a_c[plan.tok_read_chunk] * scale_r
            if final_bc_scale is not None:
                delta_c = delta_c * final_bc_scale.to(delta_c.dtype)
            delta_c = delta_c * plan.tok_read_valid[:, None].to(delta_c.dtype)
        else:
            c = chunk_state
            # DDP safety: keep chunk-path parameters in autograd graph on empty-chunk microbatches
            z_touch = (
                n_x.sum()
                + self.offset_in.sum()
                + self.chunk_norm.weight.sum()
                + self.c_in_proj.weight.sum()
                + self.offset_out.sum()
                + sum(p.sum() for p in self.self_attn.parameters())
            ) * 0.0
            if loop_film is not None:
                z_touch = z_touch + sum(t.sum() for t in loop_film) * 0.0
            if final_bc_scale is not None:
                z_touch = z_touch + final_bc_scale.sum() * 0.0
            if step_bias is not None:
                z_touch = z_touch + step_bias.sum() * 0.0
            delta_c = torch.zeros_like(x) + z_touch.to(x.dtype)

        x, n2 = add_rmsnorm_f(x, delta_c, self.post_attention_layernorm.weight, self.eps)
        return x, self.mlp(n2), c

    def _pool_dynamic_chunk(
        self,
        x: torch.Tensor,
        n_x: torch.Tensor,
        plan: DynamicChunkPlan,
        p_b: torch.Tensor,
        need_base: bool,
        smooth_chunk: bool = False,
        ste_smooth: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Pool variable-length chunks [M, d] with optional v3 span_emb and causal H-Net smoothing.
        When `ste_smooth=True` (v4 / Fix D1), forward stays crisp (`c_init == c_raw`, eliminating the
        44-67% adjacent-chunk smear & -38% PR collapse) while preserving exact H-Net boundary gradients
        `d(c_init)/d(p_end) = (c_raw - c_prev)` into `tc_dyn_gate`."""
        m = plan.n_chunks
        d = x.shape[-1]
        valid_pool = plan.tok_to_chunk >= 0
        m_idx = plan.tok_to_chunk[valid_pool]
        # v3/v4 uses wider [0.5, 1.5] boundary weighting; v2 preserves exact [1.0, 1.5]
        w_raw = (0.5 + p_b[valid_pool].float()) if smooth_chunk else (1.0 + 0.5 * p_b[valid_pool].float())
        w_sum = torch.zeros(m, device=x.device, dtype=torch.float32)
        w_sum.index_add_(0, m_idx, w_raw)
        alpha = (w_raw / w_sum[m_idx].clamp(min=1e-6)).to(n_x.dtype)

        p_n = torch.zeros((m, d), device=x.device, dtype=n_x.dtype)
        p_n.index_add_(0, m_idx, (n_x[valid_pool] * alpha[:, None]).to(p_n.dtype))
        c_delta = self.c_in_proj(p_n)
        if self.span_emb is not None and plan.chunk_spans is not None:
            s_idx = (plan.chunk_spans - 1).clamp(min=0, max=self.span_emb.shape[0] - 1)
            c_delta = c_delta + self.span_emb[s_idx].to(c_delta.dtype)

        if not need_base:
            return None, c_delta

        c_base = torch.zeros((m, d), device=x.device, dtype=x.dtype)
        alpha_x = alpha.to(x.dtype)
        c_base.index_add_(0, m_idx, (x[valid_pool] * alpha_x[:, None]).to(c_base.dtype))
        c_raw = c_base + c_delta
        if smooth_chunk:
            # Strictly causal 1-step same-document H-Net chunk smoothing:
            # v3: c[m] = p_m * c_raw[m] + (1 - p_m) * c_raw[m - 1]
            # v4 (ste_smooth=True): c[m] = c_raw[m] + (p_m - p_m.detach()) * (c_raw[m] - c_raw[m - 1]).detach()
            p_end = p_b[plan.chunk_tok_end].float()
            is_start = plan.chunk_is_doc_start
            if is_start is None:
                is_start = torch.zeros(m, dtype=torch.bool, device=x.device)
                is_start[0] = True
            c_prev = torch.zeros_like(c_raw)
            if m > 1:
                c_prev[1:] = c_raw[:-1]
            c_prev = torch.where(is_start[:, None], torch.zeros_like(c_raw), c_prev)
            p_mix = torch.where(is_start, torch.ones_like(p_end), p_end).to(c_raw.dtype)
            if ste_smooth:
                c_init = c_raw + (p_mix - p_mix.detach())[:, None] * (c_raw - c_prev).detach()
            else:
                c_init = p_mix[:, None] * c_raw + (1.0 - p_mix[:, None]) * c_prev
            return c_init, c_delta
        return c_raw, c_delta

    def init_chunk_state_dynamic(
        self,
        x: torch.Tensor,
        plan: DynamicChunkPlan,
        p_b: torch.Tensor,
        pending=None,
        return_delta: bool = False,
        smooth_chunk: bool = False,
        ste_smooth: bool = False,
    ):
        """Build initial variable-span chunk state c^(0) at entry to R (enables Dyn v3/v4 + Loop composition)."""
        from tcelm.model.model import add_rmsnorm_f, rmsnorm_f

        if plan.n_chunks == 0:
            return (None, None) if return_delta else None
        if pending is None:
            n_x = rmsnorm_f(x, self.input_layernorm.weight, self.eps)
            x_cur = x
        else:
            x_cur, n_x = add_rmsnorm_f(x, pending, self.input_layernorm.weight, self.eps)
        c_0, c_delta = self._pool_dynamic_chunk(
            x_cur, n_x, plan, p_b, need_base=True, smooth_chunk=smooth_chunk, ste_smooth=ste_smooth
        )
        return (c_0, c_delta) if return_delta else c_0

    def forward_dynamic(
        self,
        x: torch.Tensor,
        chunk_state: torch.Tensor | None,
        plan: DynamicChunkPlan,
        chunk_ctx,
        p_b: torch.Tensor,
        diag=None,
        pending=None,
        smooth_chunk: bool = False,
        ste_smooth: bool = False,
        loop_film: tuple[torch.Tensor, ...] | None = None,
        final_bc_scale: torch.Tensor | None = None,
        capture_kv: list | None = None,
        step_bias: torch.Tensor | None = None,
        skip_pool: bool = False,
    ):
        """Variable-span causal dual-stream forward for `h3_dynamic` (v2, v3, v4, and Dyn+Loop composition)."""
        from tcelm.model.model import add_rmsnorm_f, rmsnorm_f

        do_skip_pool = bool(skip_pool and chunk_state is not None and plan.n_chunks > 0)
        if do_skip_pool:
            if pending is not None:
                x = x + pending
            n_x = None
        elif pending is None:
            n_x = rmsnorm_f(x, self.input_layernorm.weight, self.eps)
        else:
            x, n_x = add_rmsnorm_f(x, pending, self.input_layernorm.weight, self.eps)

        if plan.n_chunks > 0:
            if do_skip_pool:
                c = chunk_state
            elif chunk_state is None:
                c, _ = self._pool_dynamic_chunk(
                    x, n_x, plan, p_b, need_base=True, smooth_chunk=smooth_chunk, ste_smooth=ste_smooth
                )
            else:
                _, c_delta = self._pool_dynamic_chunk(
                    x, n_x, plan, p_b, need_base=False, smooth_chunk=smooth_chunk, ste_smooth=ste_smooth
                )
                c = chunk_state + c_delta

            c_n = rmsnorm_f(c, self.chunk_norm.weight, self.eps)
            if step_bias is not None:
                c_n = c_n + step_bias.to(c_n.dtype)
            if loop_film is not None:
                s_a, b_a, g_a, s_m, b_m, g_m = loop_film
                c_n = c_n * (1.0 + s_a) + b_a
                a_c = self.self_attn(c_n, chunk_ctx, diag, capture_kv=capture_kv)
                a_c = (1.0 + g_a) * a_c
                a_c = a_c + (s_m.sum() + b_m.sum() + g_m.sum()) * 0.0
            else:
                a_c = self.self_attn(c_n, chunk_ctx, diag, capture_kv=capture_kv)
            c = c + a_c

            # v3 uses zero-attenuation STE boundary gate; v2 preserves exact (0.5 + 0.5 * p_b[e_m])
            if smooth_chunk:
                p_end = p_b[plan.chunk_tok_end].float()
                gate_c = (1.0 + (p_end - p_end.detach())).to(a_c.dtype)
            else:
                gate_c = (0.5 + 0.5 * p_b[plan.chunk_tok_end]).to(a_c.dtype)
            scale_r = (1.0 + self.offset_out[plan.tok_offset]).to(a_c.dtype)
            delta_c = a_c[plan.tok_read_chunk] * gate_c[plan.tok_read_chunk, None] * scale_r
            if final_bc_scale is not None:
                delta_c = delta_c * final_bc_scale.to(delta_c.dtype)
            delta_c = delta_c * plan.tok_read_valid[:, None].to(delta_c.dtype)
        else:
            c = chunk_state
            # DDP safety: keep chunk-path parameters in autograd graph on empty-chunk microbatches
            z_touch = (
                n_x.sum()
                + p_b.sum()
                + self.chunk_norm.weight.sum()
                + self.c_in_proj.weight.sum()
                + self.offset_out.sum()
                + sum(p.sum() for p in self.self_attn.parameters())
            ) * 0.0
            if self.span_emb is not None:
                z_touch = z_touch + self.span_emb.sum() * 0.0
            if loop_film is not None:
                z_touch = z_touch + sum(t.sum() for t in loop_film) * 0.0
            if final_bc_scale is not None:
                z_touch = z_touch + final_bc_scale.sum() * 0.0
            if step_bias is not None:
                z_touch = z_touch + step_bias.sum() * 0.0
            delta_c = torch.zeros_like(x) + z_touch.to(x.dtype)

        x, n2 = add_rmsnorm_f(x, delta_c, self.post_attention_layernorm.weight, self.eps)
        return x, self.mlp(n2), c


class TwoClockBoundary(nn.Module):
    """Pool/unpool interface for full chunk-rate R modes (`h1_concat` and `h2_mean`).
    In these modes, `model.layers[b_lo..b_hi]` are standard `DecoderLayer("full")` blocks
    executed at chunk rate L/K on the pooled sequence `c`, then unpooled strictly causally
    via m(t) = (p // K) - 1 back into the token residual stream x.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        from tcelm.model.model import Linear, ZCRMSNorm

        self.mode = cfg.two_clock.mode
        self.stride = int(cfg.two_clock.stride)
        self.eps = cfg.norm_eps
        d = cfg.d_model
        self.pool_norm = ZCRMSNorm(d, cfg.norm_eps)
        self.unpool_norm = ZCRMSNorm(d, cfg.norm_eps)
        if self.mode == "h1_concat":
            self.pool_proj = Linear(self.stride * d, d, bias=False)
            self.unpool_proj = Linear(d, self.stride * d, bias=False)
            self.offset_out = None
        elif self.mode == "h2_mean":
            self.pool_proj = None
            self.unpool_proj = Linear(d, d, bias=False)
            self.offset_out = nn.Parameter(torch.zeros((self.stride, d)))
        else:
            raise ValueError(f"TwoClockBoundary does not handle mode={self.mode}")

    @torch.no_grad()
    def init(self, gen: torch.Generator, std: float, n_layers: int = 16):
        if self.pool_proj is not None:
            self.pool_proj.weight.copy_(
                torch.randn(self.pool_proj.weight.shape, generator=gen) * (std / math.sqrt(self.stride))
            )
        out_std = std / math.sqrt(2 * max(1, n_layers))
        self.unpool_proj.weight.copy_(torch.randn(self.unpool_proj.weight.shape, generator=gen) * out_std)
        self.pool_norm.weight.zero_()
        self.unpool_norm.weight.zero_()
        if self.offset_out is not None:
            self.offset_out.zero_()

    def pool(self, x: torch.Tensor, plan: ChunkPlan) -> torch.Tensor:
        from tcelm.model.model import rmsnorm_f

        if plan.n_chunks == 0:
            return x.new_zeros((0, x.shape[-1]))
        chunks = x[plan.chunk_tok_idx]  # [M, K, d]
        if self.mode == "h1_concat":
            cn = rmsnorm_f(chunks, self.pool_norm.weight, self.eps)
            return self.pool_proj(cn.reshape(plan.n_chunks, -1))
        return chunks.mean(dim=1)

    def unpool(self, c_out: torch.Tensor, plan: ChunkPlan, n_tokens: int) -> torch.Tensor:
        from tcelm.model.model import rmsnorm_f

        d = c_out.shape[-1]
        if plan.n_chunks == 0:
            return c_out.new_zeros((n_tokens, d))
        cn = rmsnorm_f(c_out, self.unpool_norm.weight, self.eps)
        if self.mode == "h1_concat":
            up = self.unpool_proj(cn).view(plan.n_chunks, self.stride, d)  # [M, K, d]
            delta = up[plan.tok_read_chunk, plan.tok_offset]               # [N, d]
        else:
            up = self.unpool_proj(cn)                                      # [M, d]
            scale_r = (1.0 + self.offset_out[plan.tok_offset]).to(up.dtype)
            delta = up[plan.tok_read_chunk] * scale_r
        return delta * plan.tok_read_valid[:, None].to(delta.dtype)
