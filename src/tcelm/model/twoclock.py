"""Track 2 Two-Clock chunk-rate middle band R (TC-H1, TC-H2, locked TC-H3).

Strict causality invariant (verified bit-exact by tests/test_twoclock.py):
  Within each document segment [s, e) of length L_seg and chunk stride K (default 4):
    - Complete chunks m = 0 .. M_seg - 1 cover tokens [s + m*K, s + (m+1)*K).
      Chunk 0 covers tokens [0..K-1] (the >= 4 prefix sink tokens, preserved intact).
    - Chunk-rate causal attention runs over cu_chunks with RoPE positions (m+1)*K - 1,
      so chunk output a_c[m] depends ONLY on tokens [0 .. (m+1)*K - 1].
    - Every token t at segment position p reads strictly preceding chunk m(t) = (p // K) - 1
      for p >= K, and ZERO for p < K. Since (p // K) * K - 1 <= p - 1 < p, no future
      token at >= t + 1 can ever influence position <= t.
    - In TC-H3 (h3_dual), a synchronized chunk stream c_m runs alongside the per-token stream
      x_t across all layers in R, keeping lag constant at 1 chunk (1..K tokens) regardless of
      the depth L_R of R (zero compounding lag).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tcelm.config import ModelConfig
from tcelm.model import kernels as K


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


def build_chunk_plan(cu_seqlens: torch.Tensor, cu_seqlens_list: list[int], n_tokens: int, stride: int) -> ChunkPlan:
    """Build varlen complete-chunk indexing on `cu_seqlens.device` (zero future tokens ever included)."""
    dev = cu_seqlens.device
    K_s = int(stride)
    seg_starts = cu_seqlens_list[:-1]
    seg_ends = cu_seqlens_list[1:]

    chunk_tok_rows = []
    chunk_pos = []
    cu_c = [0]
    tok_read = torch.zeros(n_tokens, dtype=torch.long)
    tok_valid = torch.zeros(n_tokens, dtype=torch.bool)
    tok_off = torch.zeros(n_tokens, dtype=torch.long)

    g_chunk = 0
    for s, e in zip(seg_starts, seg_ends):
        L = e - s
        if L <= 0:
            continue
        p = torch.arange(L, dtype=torch.long)
        tok_off[s:e] = p % K_s
        m_seg = L // K_s
        if m_seg > 0:
            # Complete chunks 0 .. m_seg - 1
            base = s + torch.arange(m_seg, dtype=torch.long) * K_s
            rows = base[:, None] + torch.arange(K_s, dtype=torch.long)[None, :]
            chunk_tok_rows.append(rows)
            chunk_pos.append((torch.arange(m_seg, dtype=torch.long) + 1) * K_s - 1)
            cu_c.append(g_chunk + m_seg)
            # Token at local position p reads chunk (p // K_s) - 1 when p >= K_s
            read_local = (p // K_s) - 1
            valid = read_local >= 0
            # Note: read_local <= (L - 1) // K_s - 1 <= m_seg - 1 ALWAYS!
            # Wait: check L = 4*q + r (0 <= r < 4): max p = 4q + r - 1 -> p // 4 <= q;
            # if r == 0: max p = 4q - 1 -> p // 4 = q - 1 -> read_local <= q - 2 < m_seg.
            # if r >= 1: max p = 4q + r - 1 -> p // 4 = q -> read_local <= q - 1 = m_seg - 1!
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
    )


def make_chunk_context(plan: ChunkPlan, rot_dim: int, rope_theta: float):
    """Build a SeqContext for chunk-rate GatedAttention."""
    from tcelm.model.model import SeqContext

    if plan.n_chunks == 0:
        empty = torch.zeros((0, rot_dim), device=plan.chunk_pos_ids.device, dtype=torch.float32)
        return SeqContext(plan.cu_chunks, 0, plan.chunk_pos_ids, empty, empty, plan.cu_chunks_list)
    cos, sin = K.rope_cos_sin(plan.chunk_pos_ids, rot_dim, rope_theta)
    return SeqContext(plan.cu_chunks, plan.max_chunks, plan.chunk_pos_ids, cos, sin, plan.cu_chunks_list)


class TwoClockDualLayer(nn.Module):
    """Locked TC-H3 layer (h3_dual): chunk-4 GatedAttention + per-token SwiGLU MLP, synchronized
    dual chunk/token streams with zero compounding lag and >= 4 prefix sinks (chunk 0).

    Parameter names keep standard `input_layernorm`, `self_attn`, `post_attention_layernorm`, `mlp`
    plus 4 compact extras (`chunk_norm`, `c_in_proj`, `offset_in`, `offset_out`) saved to
    `tcelm_extra.safetensors` by `export_hf`.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        from tcelm.model.model import GatedAttention, Linear, MLP, ZCRMSNorm

        self.layer_type = "full"
        self.eps = cfg.norm_eps
        self.stride = int(cfg.two_clock.stride)
        d = cfg.d_model
        self.input_layernorm = ZCRMSNorm(d, cfg.norm_eps)
        self.chunk_norm = ZCRMSNorm(d, cfg.norm_eps)
        self.c_in_proj = Linear(d, d, bias=False)
        self.offset_in = nn.Parameter(torch.zeros((self.stride, d)))
        self.self_attn = GatedAttention(cfg)
        self.offset_out = nn.Parameter(torch.zeros((self.stride, d)))
        self.post_attention_layernorm = ZCRMSNorm(d, cfg.norm_eps)
        self.mlp = MLP(d, cfg.ffn_dim)

    @property
    def mixer(self):
        return self.self_attn

    def forward(self, x, chunk_state, plan: ChunkPlan, chunk_ctx, diag=None, pending=None):
        from tcelm.model.model import add_rmsnorm_f, rmsnorm_f

        if pending is None:
            n_x = rmsnorm_f(x, self.input_layernorm.weight, self.eps)
        else:
            x, n_x = add_rmsnorm_f(x, pending, self.input_layernorm.weight, self.eps)

        if plan.n_chunks > 0:
            w_in = ((1.0 / self.stride) + self.offset_in).to(n_x.dtype)[None, :, :]  # [1, K, d]
            p_n = (n_x[plan.chunk_tok_idx] * w_in).sum(dim=1)  # [M, d]
            c_delta = self.c_in_proj(p_n)
            if chunk_state is None:
                c_base = (x[plan.chunk_tok_idx] * w_in).sum(dim=1)
                c = c_base + c_delta
            else:
                c = chunk_state + c_delta
            c_n = rmsnorm_f(c, self.chunk_norm.weight, self.eps)
            a_c = self.self_attn(c_n, chunk_ctx, diag)
            c = c + a_c
            # Strictly causal broadcast: token t reads a_c[m(t)] for m(t) = (p // K) - 1; 0 for p < K
            scale_r = (1.0 + self.offset_out[plan.tok_offset]).to(a_c.dtype)
            delta_c = a_c[plan.tok_read_chunk] * scale_r
            delta_c = delta_c * plan.tok_read_valid[:, None].to(delta_c.dtype)
        else:
            c = chunk_state
            delta_c = torch.zeros_like(x)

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
        import math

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
        # h2_mean: parameter-free mean pooling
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
