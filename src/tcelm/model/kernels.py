"""Kernel wrappers with explicit document masking, plus plain-PyTorch reference implementations.

All token tensors use the *varlen* layout: a micro-batch of B sequences is flattened to N = B*T
tokens, and `cu_seqlens` (int32, [S+1]) delimits S segments (document pieces). Segments never
cross sequence boundaries. Every mixer resets at each segment start:
  - attention: no attention across segments (block-diagonal causal mask)
  - DeltaNet: recurrent state and short-conv state reset at each segment start
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------
# norms


def rms_norm_zc(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Zero-centered RMSNorm (Qwen3.5): x * rsqrt(mean(x^2)+eps) * (1 + w), computed in fp32."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + weight.float())).type_as(x)


def rms_norm_gated_torch(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3_5RMSNormGated: w * norm(x) * silu(gate) (norm before gate)."""
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    out = weight * xf.to(dtype)
    out = out * F.silu(gate.float())
    return out.to(dtype)


def rms_norm_gated_fla(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    try:
        from fla.modules.fused_norm_gate import rms_norm_gated
    except ModuleNotFoundError:
        from fla.modules.norm.fused_norm_gate import rms_norm_gated

    return rms_norm_gated(x=x, g=gate, weight=weight, bias=None, activation="swish", eps=eps)


# --------------------------------------------------------------------------------------------
# rotary (partial, rotate-half within the rotary slice; matches HF apply_rotary_pos_emb)


def rope_cos_sin(position_ids: torch.Tensor, rot_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, device=position_ids.device, dtype=torch.float32) / rot_dim))
    freqs = position_ids.float()[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)  # [N, rot_dim]
    return emb.cos(), emb.sin()


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [N, H, D]; cos/sin: [N, rot_dim] fp32. Rotation computed in fp32."""
    rot = cos.shape[-1]
    xr, xp = x[..., :rot].float(), x[..., rot:]
    c, s = cos[:, None, :], sin[:, None, :]
    half = rot // 2
    rotated = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1)
    xr = xr * c + rotated * s
    return torch.cat([xr.to(x.dtype), xp], dim=-1)


# --------------------------------------------------------------------------------------------
# segment helpers


def segment_ids(cu_seqlens: torch.Tensor, n: int) -> torch.Tensor:
    """[N] int64 segment index for each token."""
    pos = torch.arange(n, device=cu_seqlens.device)
    return torch.searchsorted(cu_seqlens[1:].to(torch.int64), pos, right=True)


def position_ids_from_cu(cu_seqlens: torch.Tensor, n: int) -> torch.Tensor:
    seg = segment_ids(cu_seqlens, n)
    return torch.arange(n, device=cu_seqlens.device) - cu_seqlens.to(torch.int64)[seg]


def same_doc(cu_seqlens: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Extension hook (TASK 10.3): bool [N], True where t and t+k lie in the same segment."""
    seg = segment_ids(cu_seqlens, n)
    out = torch.zeros(n, dtype=torch.bool, device=cu_seqlens.device)
    if 0 <= k < n:
        out[: n - k] = seg[: n - k] == seg[k:]
    return out


# --------------------------------------------------------------------------------------------
# attention backends


def _have_varlen() -> bool:
    try:
        from torch.nn.attention.varlen import varlen_attn  # noqa: F401

        return True
    except Exception:
        return False


def attn_varlen(q, k, v, cu_seqlens, max_seqlen, scale):
    """FlashAttention varlen (bundled in PyTorch >= 2.10). q [N,H,D], k/v [N,KV,D]."""
    from torch.nn.attention.varlen import varlen_attn

    if q.dtype not in (torch.bfloat16, torch.float16):  # FA supports half precision only
        return attn_sdpa_segments(q, k, v, cu_seqlens, max_seqlen, scale)
    cu = cu_seqlens.to(torch.int32)
    return varlen_attn(q, k, v, cu, cu, max_seqlen, max_seqlen, scale=scale, window_size=(-1, 0),
                       enable_gqa=q.shape[1] != k.shape[1])


def attn_sdpa_segments(q, k, v, cu_seqlens, max_seqlen, scale):
    """Correctness fallback: causal SDPA run independently per segment."""
    out = torch.empty_like(q)
    cu = cu_seqlens.tolist()
    gqa = q.shape[1] != k.shape[1]
    for s, e in zip(cu[:-1], cu[1:]):
        if e <= s:
            continue
        qs, ks, vs = (t[s:e].transpose(0, 1)[None] for t in (q, k, v))
        o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=scale, enable_gqa=gqa)
        out[s:e] = o[0].transpose(0, 1)
    return out


def attn_sdpa_math_segments(q, k, v, cu_seqlens, max_seqlen, scale):
    """Deterministic reference (math SDPA, fp32 softmax). FlashAttention's backward accumulates dq with
    atomics (run-to-run differences ~1e-6 relative), so bitwise-reproducibility tests use this."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        return attn_sdpa_segments(q, k, v, cu_seqlens, max_seqlen, scale)


_flex_compiled = None


def attn_flex(q, k, v, cu_seqlens, max_seqlen, scale):
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    global _flex_compiled
    if _flex_compiled is None:
        _flex_compiled = torch.compile(flex_attention, dynamic=False)
    n = q.shape[0]
    seg = segment_ids(cu_seqlens, n)

    def mask_mod(b, h, qi, ki):
        return (seg[qi] == seg[ki]) & (qi >= ki)

    bm = create_block_mask(mask_mod, B=None, H=None, Q_LEN=n, KV_LEN=n, device=q.device)
    o = _flex_compiled(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None], block_mask=bm,
                       scale=scale, enable_gqa=q.shape[1] != k.shape[1])
    return o[0].transpose(0, 1)


def resolve_attn_backend(name: str) -> str:
    if name == "auto":
        return "varlen" if _have_varlen() and torch.cuda.is_available() else "sdpa"
    return name


ATTN_BACKENDS = {"varlen": attn_varlen, "sdpa": attn_sdpa_segments, "sdpa_math": attn_sdpa_math_segments,
                 "flex": attn_flex}


# --------------------------------------------------------------------------------------------
# short causal conv with per-segment reset


def causal_conv_fla(x, weight, cu_seqlens):
    """x [N, C]; weight [C, W]; SiLU activation. Resets at segment starts."""
    try:
        from fla.modules.convolution import causal_conv1d
    except ModuleNotFoundError:
        from fla.modules.causal_conv1d import causal_conv1d

    y, _ = causal_conv1d(x[None], weight=weight, bias=None, activation="silu", cu_seqlens=cu_seqlens.to(torch.int32))
    return y[0]


def causal_conv_torch(x, weight, cu_seqlens):
    """Reference: depthwise causal conv per segment (HF causal_conv1d_fn semantics)."""
    C, W = weight.shape
    out = torch.empty_like(x)
    for s, e in zip(cu_seqlens.tolist()[:-1], cu_seqlens.tolist()[1:]):
        if e <= s:
            continue
        xs = x[s:e].transpose(0, 1)[None]  # [1, C, L]
        y = F.conv1d(xs.to(weight.dtype), weight[:, None, :], None, padding=W - 1, groups=C)[..., : e - s]
        out[s:e] = F.silu(y)[0].transpose(0, 1).to(x.dtype)
    return out


# --------------------------------------------------------------------------------------------
# gated delta rule


def gdr_fla(q, k, v, g, beta, cu_seqlens, scale=None):
    """q,k [N,Hk,Dk], v [N,Hv,Dv], g/beta [N,Hv] fp32. Returns [N,Hv,Dv]. L2 norm of q,k in kernel."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    o, _ = chunk_gated_delta_rule(q[None], k[None], v[None], g[None], beta[None], scale=scale,
                                  use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens.to(torch.int64))
    return o[0]


def gdr_naive(q, k, v, g, beta, cu_seqlens, scale=None):
    """Plain-PyTorch FP32 step-by-step reference (HF torch_recurrent_gated_delta_rule semantics)."""
    dtype = v.dtype
    hk, hv = q.shape[1], v.shape[1]
    if hk != hv:
        q = q.repeat_interleave(hv // hk, dim=1)
        k = k.repeat_interleave(hv // hk, dim=1)
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    q = q * scale
    out = torch.zeros_like(v)
    dk, dv = q.shape[-1], v.shape[-1]
    for s, e in zip(cu_seqlens.tolist()[:-1], cu_seqlens.tolist()[1:]):
        S = torch.zeros(hv, dk, dv, dtype=torch.float32, device=v.device)
        for t in range(s, e):
            S = S * g[t].exp()[:, None, None]
            kv_mem = (S * k[t][:, :, None]).sum(-2)
            delta = (v[t] - kv_mem) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            out[t] = (S * q[t][:, :, None]).sum(-2)
    return out.to(dtype)


GDR_BACKENDS = {"fla": gdr_fla, "naive": gdr_naive}
CONV_BACKENDS = {"fla": causal_conv_fla, "torch": causal_conv_torch}
GATED_NORM_BACKENDS = {"fla": rms_norm_gated_fla, "torch": rms_norm_gated_torch}
