"""Training-time hybrid decoder (Qwen3.5-style): [GDN, GDN, GDN, GatedAttn] x 7.

Parameter names mirror `transformers` Qwen3_5ForCausalLM (`model.` prefix dropped) so that the
HF export is a pure prefix copy (see tcelm.eval.export_hf).

Input layout is varlen: input_ids [N] (a flattened micro-batch), cu_seqlens [S+1] (int32) and
position_ids [N] (position within segment; derived from cu_seqlens if omitted).

Precision (TASK 5): fp32 master weights; under bf16 autocast all GEMMs run in bf16 with fp32
accumulation, the residual stream and activations are bf16, norms/softmax/gates/loss are computed
in fp32, DeltaNet state is fp32 inside the fla kernels, and weight gradients are produced directly
in fp32 (`_FusedLinearFP32WGrad`). Projections that share an input are computed as one GEMM on
concatenated weights (q|k|v, z|b|a, gate|up); low-precision copies of the weights are cached
once per optimizer step (`prepare_weights` / `release_weights`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from tcelm.config import ModelConfig
from tcelm.model import kernels as K
from tcelm.model.loss import IGNORE, chunked_linear_ce, token_logprobs


# ===================================================================================== GEMMs
class _FusedLinearFP32WGrad(torch.autograd.Function):
    """y = x @ cat(W_i)^T with low-precision GEMMs; the weight gradient GEMM writes fp32 directly
    (bf16 inputs, fp32 accumulate + output) and is split back into one fp32 gradient per W_i.
    Under plain autocast the per-micro-batch weight gradient would be rounded to bf16 (~2^-9) before
    accumulation into .grad, making the accumulated gradient depend on the micro-batch split
    (cf. Megatron's fp32 main_grad / gradient-accumulation fusion)."""

    @staticmethod
    def forward(ctx, x, w_lp, *weights):
        xc = x.to(w_lp.dtype)
        ctx.save_for_backward(xc, w_lp)
        ctx.x_dtype = x.dtype
        ctx.rows = [w.shape[0] for w in weights]
        return F.linear(xc, w_lp)

    @staticmethod
    def backward(ctx, g):
        xc, w_lp = ctx.saved_tensors
        g = g.to(w_lp.dtype)
        gx = (g @ w_lp).to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
        g2, x2 = g.reshape(-1, g.shape[-1]), xc.reshape(-1, xc.shape[-1])
        gw = torch.mm(g2.t(), x2, out_dtype=torch.float32) if g2.dtype != torch.float32 else g2.t() @ x2
        return (gx, None, *torch.split(gw, ctx.rows, dim=0))


def fused_linear(x: torch.Tensor, weights: list, cached: torch.Tensor | None = None) -> torch.Tensor:
    if torch.is_autocast_enabled("cuda") and x.is_cuda:
        dtype = torch.get_autocast_dtype("cuda")
        if cached is None or cached.dtype != dtype:
            with torch.no_grad():
                cached = torch.cat([w.to(dtype) for w in weights]) if len(weights) > 1 else weights[0].to(dtype)
        return _FusedLinearFP32WGrad.apply(x, cached, *weights)
    w = torch.cat(list(weights)) if len(weights) > 1 else weights[0]
    return F.linear(x.to(w.dtype), w)


class Linear(nn.Linear):
    """nn.Linear (same parameter names, no bias) routed through the fp32-wgrad GEMM."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._w_lp = None

    def forward(self, x):
        return fused_linear(x, [self.weight], self._w_lp)


class FusedProjection:
    """Concatenation of Linear layers that share an input (computed as one GEMM)."""

    def __init__(self, owner: nn.Module, names: list[str]):
        self.owner, self.names = owner, names
        self.cache = None

    def weights(self):
        return [getattr(self.owner, n).weight for n in self.names]

    def sizes(self):
        return [getattr(self.owner, n).weight.shape[0] for n in self.names]

    def __call__(self, x):
        return torch.split(fused_linear(x, self.weights(), self.cache), self.sizes(), dim=-1)


# ===================================================================================== compiled pieces
_COMPILE = {"on": False, "dynamic": False}


def _maybe_compiled(fn):
    """Pure tensor functions (no module state) - compiled once, shared by all layers."""
    compiled = {}

    def wrapper(*args):
        if not _COMPILE["on"]:
            return fn(*args)
        key = "f_dyn" if _COMPILE["dynamic"] else "f"
        if key not in compiled:
            compiled[key] = torch.compile(fn, dynamic=_COMPILE["dynamic"])
        return compiled[key](*args)

    wrapper.__name__ = fn.__name__
    wrapper.eager = fn
    return wrapper


@_maybe_compiled
def rmsnorm_f(x, w, eps: float):
    return K.rms_norm_zc(x, w, eps)


@_maybe_compiled
def add_rmsnorm_f(x, h, w, eps: float):
    """Residual add fused with the following zero-centered RMSNorm (HF order: round, then norm)."""
    s = x + h
    return s, K.rms_norm_zc(s, w, eps)


@_maybe_compiled
def swiglu_fused_f(gu):
    """SwiGLU on the fused [gate | up] GEMM output; the (compiled) backward writes d[gate|up] directly
    instead of concatenating two split gradients."""
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


@_maybe_compiled
def attn_qk_f(q, k, wq, wk, cos, sin, eps: float):
    q = K.apply_partial_rope(K.rms_norm_zc(q, wq, eps), cos, sin)
    k = K.apply_partial_rope(K.rms_norm_zc(k, wk, eps), cos, sin)
    return q, k


@_maybe_compiled
def sigmoid_gate_f(o, gate):
    return o * torch.sigmoid(gate)


@_maybe_compiled
def dn_gates_f(a, b, A_log, dt_bias):
    beta = torch.sigmoid(b.float())
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    return g, beta


def slow_heads_f(g, beta, mask, g_const: float, beta_scale: float):
    """H6 (A-2): constant decay and capped write strength on the masked value heads; g, beta: (n, Hv) fp32."""
    return torch.where(mask, torch.full_like(g, g_const), g), torch.where(mask, beta * beta_scale, beta)


def set_compile(on: bool, dynamic: bool = False):
    _COMPILE["on"] = on
    _COMPILE["dynamic"] = bool(dynamic)
    if on:
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)


# ===================================================================================== modules
class ZCRMSNorm(nn.Module):
    """Zero-centered RMSNorm (weight initialized to 0 = identity), as Qwen3_5RMSNorm."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return rmsnorm_f(x, self.weight, self.eps)


class GatedRMSNorm(nn.Module):
    """Qwen3_5RMSNormGated (standard parameterization, weight init 1)."""

    def __init__(self, dim: int, eps: float, backend: str):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.fn = K.GATED_NORM_BACKENDS[backend]

    def forward(self, x, gate):
        return self.fn(x, gate, self.weight, self.eps)


class MLP(nn.Module):
    def __init__(self, d: int, f: int):
        super().__init__()
        self.gate_proj = Linear(d, f, bias=False)
        self.up_proj = Linear(d, f, bias=False)
        self.down_proj = Linear(f, d, bias=False)
        self.gate_up = FusedProjection(self, ["gate_proj", "up_proj"])

    def forward(self, x):
        gu = fused_linear(x, self.gate_up.weights(), self.gate_up.cache)
        return self.down_proj(swiglu_fused_f(gu))


class GatedAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, H, KV, D = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.H, self.KV, self.D = H, KV, D
        self.eps = cfg.norm_eps
        self.q_proj = Linear(d, H * D * 2, bias=False)  # per head: [query(D) | gate(D)]
        self.k_proj = Linear(d, KV * D, bias=False)
        self.v_proj = Linear(d, KV * D, bias=False)
        self.o_proj = Linear(H * D, d, bias=False)
        self.q_norm = ZCRMSNorm(D, cfg.norm_eps)
        self.k_norm = ZCRMSNorm(D, cfg.norm_eps)
        self.qkv = FusedProjection(self, ["q_proj", "k_proj", "v_proj"])
        self.scale = D ** -0.5
        self.backend = K.resolve_attn_backend(cfg.attn_backend)
        self.attn_fn = K.ATTN_BACKENDS[self.backend]

    def forward(self, x, ctx: "SeqContext", diag: dict | None = None, kv_last=None, capture_kv: list | None = None):
        n = x.shape[0]
        qg, k, v = self.qkv(x)
        q, gate = qg.view(n, self.H, 2 * self.D).chunk(2, dim=-1)
        q, k = attn_qk_f(q, k.view(n, self.KV, self.D), self.q_norm.weight, self.k_norm.weight, ctx.cos, ctx.sin,
                         self.eps)
        v = v.view(n, self.KV, self.D)
        if capture_kv is not None:
            capture_kv.append((k.detach(), v.detach()))
        if diag is not None:
            diag["max_attn_logit"] = _max_attn_logit_sample(q, k, ctx, self.scale)
        if kv_last is not None:
            from tcelm.model.twoclock_infer import attn_last_loop_kv

            o = attn_last_loop_kv(
                q.contiguous(), k.contiguous(), v.contiguous(),
                kv_last[0], kv_last[1], ctx.cu_seqlens_list, self.scale, backend=self.backend,
            )
        else:
            o = self.attn_fn(q.contiguous(), k.contiguous(), v.contiguous(), ctx.cu_seqlens, ctx.max_seqlen, self.scale)
        o = sigmoid_gate_f(o.reshape(n, -1), gate.reshape(n, -1))
        if diag is not None:
            diag["gate_mean"] = torch.sigmoid(gate.float()).mean().detach()
        return self.o_proj(o)


@torch.no_grad()
def _max_attn_logit_sample(q, k, ctx, scale, max_tokens: int = 1024):
    """Max pre-softmax logit within the first segment (sampled, diagnostics only)."""
    cu = ctx.cu_seqlens_list
    s, e = cu[0], min(cu[1], cu[0] + max_tokens)
    qs, ks = q[s:e].float(), k[s:e].float()
    rep = qs.shape[1] // ks.shape[1]
    ks = ks.repeat_interleave(rep, dim=1)
    logits = torch.einsum("qhd,khd->hqk", qs, ks) * scale
    mask = torch.ones(e - s, e - s, dtype=torch.bool, device=q.device).tril()
    return logits.masked_fill(~mask, float("-inf")).max()


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.Hk, self.Hv = cfg.dn_num_k_heads, cfg.dn_num_v_heads
        self.Dk, self.Dv = cfg.dn_head_k_dim, cfg.dn_head_v_dim
        self.key_dim, self.value_dim = self.Hk * self.Dk, self.Hv * self.Dv
        conv_dim = 2 * self.key_dim + self.value_dim
        self.in_proj_qkv = Linear(d, conv_dim, bias=False)
        self.in_proj_z = Linear(d, self.value_dim, bias=False)
        self.in_proj_b = Linear(d, self.Hv, bias=False)
        self.in_proj_a = Linear(d, self.Hv, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=cfg.dn_conv_kernel, groups=conv_dim, bias=False,
                                padding=cfg.dn_conv_kernel - 1)
        self.dt_bias = nn.Parameter(torch.ones(self.Hv))
        self.A_log = nn.Parameter(torch.zeros(self.Hv))
        self.norm = GatedRMSNorm(self.Dv, cfg.norm_eps, cfg.gated_norm_backend)
        self.out_proj = Linear(self.value_dim, d, bias=False)
        # qkv is its own GEMM (contiguous input for the conv, no split-gradient concat); z|b|a fused
        self.in_proj_zba = FusedProjection(self, ["in_proj_z", "in_proj_b", "in_proj_a"])
        self.gdr = K.GDR_BACKENDS[cfg.dn_backend]
        self.conv = K.CONV_BACKENDS[cfg.conv_backend]
        sh = cfg.slow_heads
        self.slow = None
        if sh.enabled:  # H6: non-persistent mask (rebuilt from the config), so checkpoints and exports are unchanged
            assert all(0 <= h < self.Hv for h in sh.heads), sh.heads
            m = torch.zeros(self.Hv, dtype=torch.bool)
            m[list(sh.heads)] = True
            self.register_buffer("slow_mask", m, persistent=False)
            self.slow = (-math.log(2.0) / float(sh.half_life), float(sh.beta_scale))

    def forward(self, x, ctx: "SeqContext", diag: dict | None = None):
        n = x.shape[0]
        mixed = self.in_proj_qkv(x)
        z, b, a = self.in_proj_zba(x)
        mixed = self.conv(mixed, self.conv1d.weight[:, 0, :].to(mixed.dtype), ctx.cu_seqlens)
        q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(n, self.Hk, self.Dk)
        k = k.reshape(n, self.Hk, self.Dk)
        v = v.reshape(n, self.Hv, self.Dv)
        g, beta = dn_gates_f(a, b, self.A_log, self.dt_bias)
        if self.slow is not None:
            g, beta = slow_heads_f(g, beta, self.slow_mask, *self.slow)
        o = self.gdr(q, k, v, g, beta, ctx.cu_seqlens)
        if diag is not None:
            diag["alpha_mean"] = g.exp().mean().detach()          # per-step decay factor alpha = exp(g)
            diag["alpha_min"] = g.exp().amin().detach()
            diag["beta_mean"] = beta.mean().detach()
            diag["state_proxy_norm"] = _deltanet_state_norm(q, k, v, g, beta, ctx)
        if diag is not None:
            diag["out_gate_mean"] = F.silu(z.float()).mean().detach()   # gated-RMSNorm output gate silu(z)
        o = self.norm(o, z.reshape(n, self.Hv, self.Dv))
        return self.out_proj(o.reshape(n, -1))


@torch.no_grad()
def _deltanet_state_norm(q, k, v, g, beta, ctx, max_tokens: int = 512):
    """Frobenius norm of the recurrent state after (a prefix of) the first segment, from the naive fp32
    recurrence on a short prefix; diagnostics only."""
    cu = ctx.cu_seqlens_list
    s, e = cu[0], min(cu[1], cu[0] + max_tokens)
    sl = slice(s, e)
    kk, vv, gg, bb = k[sl], v[sl], g[sl], beta[sl]
    hk, hv = kk.shape[1], vv.shape[1]
    kk = kk.float()
    if hk != hv:
        kk = kk.repeat_interleave(hv // hk, dim=1)
    kk = kk * torch.rsqrt((kk * kk).sum(-1, keepdim=True) + 1e-6)
    S = torch.zeros(hv, kk.shape[-1], vv.shape[-1], device=v.device)
    for t in range(e - s):
        S = S * gg[t].exp()[:, None, None]
        delta = (vv[t].float() - (S * kk[t][:, :, None]).sum(-2)) * bb[t][:, None]
        S = S + kk[t][:, :, None] * delta[:, None, :]
    return S.flatten(1).norm(dim=-1).mean()


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        self.eps = cfg.norm_eps
        self.input_layernorm = ZCRMSNorm(cfg.d_model, cfg.norm_eps)
        if layer_type == "linear":
            self.linear_attn = GatedDeltaNet(cfg)
        elif layer_type == "full":
            self.self_attn = GatedAttention(cfg)
        else:
            raise ValueError(layer_type)
        self.post_attention_layernorm = ZCRMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = MLP(cfg.d_model, cfg.ffn_dim)

    @property
    def mixer(self):
        return self.linear_attn if self.layer_type == "linear" else self.self_attn

    def forward(self, x, ctx, diag=None, pending=None):
        """Pre-norm block with deferred residual: `pending` is the previous layer's MLP output, added
        to `x` fused with this layer's input norm. Returns (residual before the MLP add, MLP output):
        the layer's output residual is their sum (materialized by the next layer / final norm)."""
        if pending is None:
            n = rmsnorm_f(x, self.input_layernorm.weight, self.eps)
        else:
            x, n = add_rmsnorm_f(x, pending, self.input_layernorm.weight, self.eps)
        h = self.mixer(n, ctx, diag)
        x, n2 = add_rmsnorm_f(x, h, self.post_attention_layernorm.weight, self.eps)
        return x, self.mlp(n2)


@dataclass
class SeqContext:
    cu_seqlens: torch.Tensor          # int32 [S+1]
    max_seqlen: int
    position_ids: torch.Tensor        # int64 [N]
    cos: torch.Tensor
    sin: torch.Tensor
    cu_seqlens_list: list = field(default_factory=list)


@dataclass
class ModelOutput:
    loss: torch.Tensor | None = None         # differentiable training loss (CE + z + MTP if enabled)
    ce: torch.Tensor | None = None
    z: torch.Tensor | None = None
    mtp_ce: torch.Tensor | None = None
    mtp_loss: torch.Tensor | None = None     # differentiable, weighted MTP term inside `loss` (E2 dose logging, N1)
    hidden: torch.Tensor | None = None       # final normed hidden [N, d]
    hidden_layers: dict = field(default_factory=dict)  # {layer: pre-norm residual [N, d]}
    diag: dict = field(default_factory=dict)
    chunk_latents: torch.Tensor | None = None          # Track 2 TC-C1: live chunk states [M, d]
    chunk_cu_seqlens: torch.Tensor | None = None       # Track 2 TC-C1: int32 [S+1] chunk doc boundaries
    tc_aux_loss: torch.Tensor | None = None            # Track 2 Phase 1B: dynamic rate-balance loss (outside CE)
    tc_stats: dict = field(default_factory=dict)       # Track 2 Phase 1B: loop / dynamic clock diagnostics
    tc_loop_steps_used: int = 1                        # Actual T_think used in this forward pass (F1a/A2 FM gating)
    tc_loop_current_max_t: int = 1                     # Active maximum T_think under current schedule (1 during T=1 lock)
    tc_loop_max_t_frac: float = 1.0                    # Fraction of microbatches at current_max_t (for F1a/A2 loss norm)
    lz_stats: dict = field(default_factory=dict)       # Track 3B LZ-Pre compression diagnostics
    gap_ce: torch.Tensor | None = None                 # Track 3C NL2b factored gap NLL per token step


class MTPHead(nn.Module):
    """1-layer multi-token-prediction head predicting token t+2 (Qwen3.5 / DeepSeek-V3 style).
    h'_t = Layer(fc([norm(h_t); norm(emb(x_{t+1}))])); logits via the shared (tied) output head."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.eps = cfg.norm_eps
        self.pre_fc_norm_hidden = ZCRMSNorm(d, cfg.norm_eps)
        self.pre_fc_norm_embedding = ZCRMSNorm(d, cfg.norm_eps)
        self.fc = Linear(2 * d, d, bias=False)
        self.layers = nn.ModuleList([DecoderLayer(cfg, "full") for _ in range(cfg.mtp.num_layers)])
        self.norm = ZCRMSNorm(d, cfg.norm_eps)

    def forward(self, h, next_emb, ctx):
        x = self.fc(torch.cat([self.pre_fc_norm_hidden(h), self.pre_fc_norm_embedding(next_emb)], dim=-1))
        pending = None
        for layer in self.layers:
            x, pending = layer(x, ctx, None, pending)
        _, out = add_rmsnorm_f(x, pending, self.norm.weight, self.eps)
        return out


class ExtraMLP(nn.Module):
    """E2 parameter-matched control: y = h + W2 silu(W1 h + b1 + e) + b2 with exactly `n_params` parameters (e covers
    the remainder on the first hidden units). W2 starts at zero, so the module starts as the identity."""

    def __init__(self, d: int, n_params: int):
        super().__init__()
        w = (n_params - d) // (2 * d + 1)
        r = n_params - (2 * d * w + w + d)
        assert w > 0 and 0 <= r <= w, (n_params, w, r)
        self.fc1 = nn.Linear(d, w, bias=True)
        self.fc2 = nn.Linear(w, d, bias=True)
        self.rem = nn.Parameter(torch.zeros(r)) if r else None
        self.r = r

    def init(self, gen: torch.Generator):
        with torch.no_grad():
            self.fc1.weight.copy_(torch.randn(self.fc1.weight.shape, generator=gen) * 0.02)
            self.fc1.bias.zero_(), self.fc2.weight.zero_(), self.fc2.bias.zero_()

    def forward(self, h):
        z = self.fc1(h)
        if self.rem is not None:
            z = torch.cat([z[..., :self.r] + self.rem.to(z.dtype), z[..., self.r:]], -1)
        return h + self.fc2(F.silu(z))


class ContextRegister(nn.Module):
    """A-track A-1 (H4): r = W_in RMSNorm(x); per group g a causal EMA m = gamma_g m + (1 - gamma_g) r with m = r at
    each document start (gamma_g = 2^(-1/h_g); 0 for the no-memory control); delta = sigmoid(w_g . RMSNorm(x) + b_g) *
    W_out m. W_out starts at zero, so the module starts as a no-op."""

    def __init__(self, d: int, cfg):
        super().__init__()
        self.groups, self.gd = len(cfg.half_lives), int(cfg.group_dim)
        w = self.groups * self.gd
        self.w_in = nn.Linear(d, w, bias=False)
        self.w_out = nn.Linear(w, d, bias=False)
        self.gate = nn.Linear(d, 1, bias=True)
        g = [0.0 if cfg.no_memory else 2.0 ** (-1.0 / float(h)) for h in cfg.half_lives]
        self.register_buffer("gammas", torch.tensor(g, dtype=torch.float32), persistent=False)

    def init(self, gen: torch.Generator, std: float):
        with torch.no_grad():
            self.w_in.weight.copy_(torch.randn(self.w_in.weight.shape, generator=gen) * std)
            self.gate.weight.copy_(torch.randn(self.gate.weight.shape, generator=gen) * std)
            self.gate.bias.zero_(), self.w_out.weight.zero_()

    def forward(self, x, cu_seqlens):
        from tcelm.e2.residual_target import linear_scan

        n = x.shape[0]
        xn = F.rms_norm(x.float(), (x.shape[-1],))
        r = self.w_in(xn.to(self.w_in.weight.dtype) if not torch.is_autocast_enabled("cuda") else xn).float()
        start = torch.zeros(n, dtype=torch.bool, device=x.device)
        start[cu_seqlens[:-1].long()] = True
        ms = []
        for gi in range(self.groups):
            gam = self.gammas[gi]
            rg = r[:, gi * self.gd:(gi + 1) * self.gd]
            a = torch.where(start, torch.zeros_like(start, dtype=torch.float32), gam.expand(n))
            u = torch.where(start[:, None], rg, (1 - gam) * rg)
            ms.append(linear_scan(a, u))
        m = torch.cat(ms, -1)
        g = torch.sigmoid(self.gate(xn).float())
        return (g * self.w_out(m.to(self.w_out.weight.dtype) if not torch.is_autocast_enabled("cuda") else m).float()).to(x.dtype)


class StageAdapter(nn.Module):
    """Track 1 S2 (P0.3): zero-init unconstrained residual linear adapter at a stage boundary.
    Computes delta = W_a RMSNorm(x), starting as exact zero so step-0 / branch-start output is unchanged."""

    def __init__(self, d: int, eps: float):
        super().__init__()
        self.eps = eps
        self.proj = Linear(d, d, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        xn = F.rms_norm(x.float(), (x.shape[-1],), eps=self.eps).to(x.dtype)
        return self.proj(xn).to(x.dtype)


class TCELM(nn.Module):
    def __init__(self, cfg: ModelConfig, init_seed: int | None = 0):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        tc = cfg.two_clock
        if tc.enabled:
            from tcelm.model.twoclock import TwoClockBoundary, TwoClockDualLayer

            assert 0 <= tc.b_lo <= tc.b_hi < cfg.n_layers, (tc.b_lo, tc.b_hi, cfg.n_layers)
            assert tc.stride >= 2 and tc.mode in ("h3_dual", "h1_concat", "h2_mean", "h3_pyramid", "h3_dynamic"), tc
            if tc.mode == "h3_pyramid":
                assert len(tc.pyramid_strides) == (tc.b_hi - tc.b_lo + 1), (tc.pyramid_strides, tc.b_lo, tc.b_hi)
            ltypes = cfg.layer_types()
            layers_list = []
            for i in range(cfg.n_layers):
                if tc.b_lo <= i <= tc.b_hi and tc.mode == "h3_dual":
                    layers_list.append(TwoClockDualLayer(cfg))
                elif tc.b_lo <= i <= tc.b_hi and tc.mode == "h3_pyramid":
                    layers_list.append(TwoClockDualLayer(cfg, stride=int(tc.pyramid_strides[i - tc.b_lo])))
                elif tc.b_lo <= i <= tc.b_hi and tc.mode == "h3_dynamic":
                    layers_list.append(TwoClockDualLayer(cfg, stride=int(tc.stride), offset_slots=int(tc.dyn_max_span)))
                else:
                    layers_list.append(DecoderLayer(cfg, ltypes[i]))
            self.layers = nn.ModuleList(layers_list)
        else:
            self.layers = nn.ModuleList([DecoderLayer(cfg, t) for t in cfg.layer_types()])
        self.norm = ZCRMSNorm(cfg.d_model, cfg.norm_eps)
        if not cfg.tie_embeddings:
            raise NotImplementedError("baseline uses tied embeddings")
        self.rot_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        if init_seed is not None:
            self.init_weights(init_seed)
        if cfg.mimetic_attn.enabled and init_seed is not None:  # head-start S2 (HS-13): own RNG stream, applied last
            self._init_mimetic_attn(torch.Generator().manual_seed(init_seed + 4_000_003))
        self.two_clock = None
        if tc.enabled and tc.mode in ("h1_concat", "h2_mean"):
            from tcelm.model.twoclock import TwoClockBoundary

            self.two_clock = TwoClockBoundary(cfg)
            if init_seed is not None:
                self.two_clock.init(torch.Generator().manual_seed(init_seed + 5_000_003), cfg.init_std, cfg.n_layers)
        self.tc_loop = None
        if tc.enabled and int(tc.loop_max_steps) > 1:
            from tcelm.model.twoclock import TwoClockLoopMod, TwoClockLoopModV3, TwoClockLoopModV4

            assert tc.mode in ("h3_dual", "h3_dynamic"), f"loop_max_steps > 1 requires h3_dual or h3_dynamic, got {tc.mode}"
            lver = getattr(tc, "loop_version", "v2")
            if lver == "v4":
                self.tc_loop = TwoClockLoopModV4(
                    cfg.d_model,
                    n_r_layers=(tc.b_hi - tc.b_lo + 1),
                    loop_max_steps=int(tc.loop_max_steps),
                    cond_dim=int(tc.loop_cond_dim),
                    norm_eps=cfg.norm_eps,
                    zero_init_exit=bool(tc.loop_zero_init_exit),
                    rms_cap_ratio=float(getattr(tc, "loop_rms_cap_ratio", 1.5)),
                    damp_init_logit=float(getattr(tc, "loop_damp_init_logit", -1.1)),
                )
                if init_seed is not None:
                    self.tc_loop.init(torch.Generator().manual_seed(init_seed + 8_000_003), cfg.init_std)
            elif lver == "v3":
                self.tc_loop = TwoClockLoopModV3(
                    cfg.d_model,
                    n_r_layers=(tc.b_hi - tc.b_lo + 1),
                    loop_max_steps=int(tc.loop_max_steps),
                    cond_dim=int(tc.loop_cond_dim),
                    delta_gate_rank=int(tc.loop_delta_gate_rank),
                    norm_eps=cfg.norm_eps,
                    zero_init_exit=bool(tc.loop_zero_init_exit),
                )
                if init_seed is not None:
                    self.tc_loop.init(torch.Generator().manual_seed(init_seed + 8_000_003), cfg.init_std)
            else:
                self.tc_loop = TwoClockLoopMod(cfg.d_model)
                if init_seed is not None:
                    self.tc_loop.init(torch.Generator().manual_seed(init_seed + 8_000_003))
        self.tc_dyn_gate = None
        if tc.enabled and tc.mode == "h3_dynamic":
            from tcelm.model.twoclock import DynamicBoundaryGate

            # v3/v4 removes v2's -0.5 bias offset so free-choice boundaries fire from step 1 instead of 100% clipping
            dyn_bias_off = 0.0 if getattr(tc, "dyn_version", "v2") in ("v3", "v4") else -0.5
            self.tc_dyn_gate = DynamicBoundaryGate(
                cfg.d_model,
                cfg.norm_eps,
                target_stride=tc.dyn_target_stride,
                gate_temp=tc.dyn_gate_temp,
                gate_hidden=tc.dyn_gate_hidden,
                init_bias_offset=dyn_bias_off,
            )
            if init_seed is not None:
                self.tc_dyn_gate.init(torch.Generator().manual_seed(init_seed + 9_000_003), cfg.init_std)
        self._tc_loop_override: int | None = None
        self._tc_loop_call_idx: int = 0
        self._tc_last_kv_override: bool | None = None
        self._tc_loop_current_max_t: int | None = None
        self._tc_loop_max_t_frac: float = 1.0
        # optional modules are built after the base init with their own RNG streams, so enabling them
        # never perturbs base-model initialization (T10)
        self.mtp = None
        if cfg.mtp.enabled:
            self.mtp = MTPHead(cfg)
            if init_seed is not None:
                self._init_module(self.mtp, torch.Generator().manual_seed(init_seed + 1_000_003))
        self.ctx_register = None
        if cfg.context_register.enabled:  # A-track A-1 (H4): own RNG stream, the base init is unchanged
            self.ctx_register = ContextRegister(cfg.d_model, cfg.context_register)
            if init_seed is not None:
                self.ctx_register.init(torch.Generator().manual_seed(init_seed + 3_000_003), cfg.init_std)
        self.extra_mlp = None
        if cfg.extra_mlp_params > 0:  # E2 parameter-matched control; off for the baseline
            self.extra_mlp = ExtraMLP(cfg.d_model, cfg.extra_mlp_params)
            if init_seed is not None:
                self.extra_mlp.init(torch.Generator().manual_seed(init_seed + 2_000_003))
        self.genre_emb = self.era_emb = None
        if cfg.metadata:  # swellm R4: zero init (the model starts as the baseline); row 0 = none stays 0 (padding_idx)
            self.genre_emb = nn.Embedding(cfg.meta_genre_rows, cfg.d_model, padding_idx=0)
            self.era_emb = nn.Embedding(cfg.meta_era_rows, cfg.d_model, padding_idx=0)
            nn.init.zeros_(self.genre_emb.weight), nn.init.zeros_(self.era_emb.weight)
        self.logit_prior_beta = None
        if cfg.logit_prior.enabled:
            self.register_buffer("log_p0", torch.zeros(cfg.vocab_size), persistent=True)
            beta = torch.tensor(float(cfg.logit_prior.beta))
            if cfg.logit_prior.learnable:
                self.logit_prior_beta = nn.Parameter(beta)
            else:
                self.register_buffer("logit_prior_beta_buf", beta, persistent=True)
        self.output_bias = None
        if cfg.output_bias.enabled:  # S1 (HS-2): trainable per-token logit bias; set by init_output_bias(counts)
            self.output_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.stage_adapter = None
        if cfg.stage_adapter.enabled:  # Track 1 S2 (P0.3): zero-init residual linear boundary adapter
            assert 0 < cfg.stage_adapter.layer < cfg.n_layers, cfg.stage_adapter.layer
            self.stage_adapter = StageAdapter(cfg.d_model, cfg.norm_eps)
        self.lz_pre = None
        if cfg.lz_pre.enabled:  # Track 3B LZ-Pre: causal local macro compression + HashMeanEPHN
            from tcelm.model.lz_pre import LZPreModule

            self.lz_pre = LZPreModule(cfg)
            if init_seed is not None:
                self.lz_pre.init(torch.Generator().manual_seed(init_seed + 6_000_003), cfg.init_std)
        self.gap_emb = self.gap_head = None
        if cfg.nltok_gap.enabled:  # Track 3C NL2b: factored dual-head (token_id, gap_k)
            ng = cfg.nltok_gap
            self.gap_emb = nn.Embedding(ng.max_gap + 2, cfg.d_model)
            nn.init.zeros_(self.gap_emb.weight)
            self.gap_head = nn.Sequential(
                nn.Linear(2 * cfg.d_model, ng.hidden_dim, bias=True),
                nn.SiLU(),
                nn.Linear(ng.hidden_dim, ng.max_gap + 1, bias=True),
            )
            if init_seed is not None:
                g_gen = torch.Generator().manual_seed(init_seed + 7_000_003)
                with torch.no_grad():
                    self.gap_head[0].weight.copy_(
                        torch.randn(self.gap_head[0].weight.shape, generator=g_gen) * cfg.init_std
                    )
                    self.gap_head[0].bias.zero_()
                    self.gap_head[2].weight.zero_()
                    self.gap_head[2].bias.zero_()
        self._lz_p_local = 1.0
        self._lz_step = 0
        self._frozen_bottom_layers = 0  # set by trainer when Track 1 S2 hard-freezes bottom layers
        self.activation_checkpointing = False
        self._out_w_lp = None

    # ---------------------------------------------------------------------------------- init
    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator().manual_seed(seed)
        std = self.cfg.init_std
        self.embed_tokens.weight.copy_(torch.randn(self.embed_tokens.weight.shape, generator=gen) * std)
        for layer in self.layers:
            self._init_module(layer, gen)
        self.norm.weight.zero_()

    @torch.no_grad()
    def _init_module(self, root: nn.Module, gen: torch.Generator):
        cfg = self.cfg
        std = cfg.init_std
        out_std = std / math.sqrt(2 * cfg.n_layers)
        for name, mod in root.named_modules():
            if isinstance(mod, (nn.Linear, nn.Conv1d)):
                is_out = name.endswith(("o_proj", "out_proj", "down_proj", "c_in_proj"))
                mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen) * (out_std if is_out else std))
            elif isinstance(mod, ZCRMSNorm):
                mod.weight.zero_()
            elif isinstance(mod, GatedRMSNorm):
                mod.weight.fill_(1.0)
            if hasattr(mod, "offset_in") and getattr(mod, "offset_in", None) is not None:
                mod.offset_in.zero_()
            if hasattr(mod, "offset_out") and getattr(mod, "offset_out", None) is not None:
                mod.offset_out.zero_()
            if hasattr(mod, "span_emb") and getattr(mod, "span_emb", None) is not None:
                mod.span_emb.zero_()
            if isinstance(mod, GatedDeltaNet):
                hv = mod.Hv
                A = cfg.dn_A_min + torch.rand(hv, generator=gen) * (cfg.dn_A_max - cfg.dn_A_min)
                mod.A_log.copy_(A.log())
                dt = torch.exp(torch.rand(hv, generator=gen) * (math.log(cfg.dn_dt_max) - math.log(cfg.dn_dt_min))
                               + math.log(cfg.dn_dt_min)).clamp(min=cfg.dn_dt_floor)
                mod.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus

    @torch.no_grad()
    def _init_mimetic_attn(self, gen: torch.Generator):
        """Head-start S2 (HS-13; docs/headstart_S2_construction.md): mimetic init of the gated-attention layers
        (Trockman & Kolter 2023), row-vector convention (x -> x W, W_Q,h = q_proj query rows of head h, transposed).
        Per layer, with Haar-orthonormal O_g, U_g (d x D, one per KV group g), G entries iid N(0, 1/d),
        s = init_std sqrt(d) and s_o = init_std / sqrt(2 n_layers) * sqrt(d) (the baseline's scales):
          W_K,g = s O_g,          W_Q,h = s (b1 O_g + a1 G_h)               => W_Q,h W_K,g^T = s^2 (a1 Z_h + b1 I) P_g
          W_V,g = v_scale s U_g,  W_O,h = o_scale s_o (a2 G'_h - b2 U_g^T)  => W_V,g W_O,h ~ P'_g (a2 Z'_h - b2 I)
        for each query head h with g = h // (n_heads / n_kv_heads); (a, b) = (alpha, beta) / |(alpha, beta)|. The gate
        half of q_proj, the norms and everything outside the attention layers keep the base init."""
        mc, cfg = self.cfg.mimetic_attn, self.cfg
        d, H, KV, D = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        assert H % KV == 0 and KV * D <= d, (H, KV, D, d)
        r = H // KV
        n1, n2 = math.hypot(mc.alpha1, mc.beta1), math.hypot(mc.alpha2, mc.beta2)
        a1, b1, a2, b2 = mc.alpha1 / n1, mc.beta1 / n1, mc.alpha2 / n2, mc.beta2 / n2
        s = cfg.init_std * math.sqrt(d)
        s_o = cfg.init_std / math.sqrt(2 * cfg.n_layers) * math.sqrt(d)

        def orth(n):  # d x n, Haar-distributed orthonormal columns (QR of a Gaussian, signs fixed by diag(R) > 0)
            q, rr = torch.linalg.qr(torch.randn(d, n, generator=gen, dtype=torch.float64))
            return (q * torch.sign(torch.diagonal(rr))).float()

        for layer in self.layers:
            if layer.layer_type != "full":
                continue
            at = layer.self_attn
            o_qk, o_v = orth(KV * D), orth(KV * D)
            wq = at.q_proj.weight.view(H, 2 * D, d)   # per head: rows [query(D) | gate(D)]
            wo = at.o_proj.weight.view(d, H, D)
            for g in range(KV):
                og, ug = o_qk[:, g * D:(g + 1) * D], o_v[:, g * D:(g + 1) * D]
                at.k_proj.weight[g * D:(g + 1) * D].copy_(s * og.T)
                at.v_proj.weight[g * D:(g + 1) * D].copy_(mc.v_scale * s * ug.T)
                for h in range(g * r, (g + 1) * r):
                    gq = torch.randn(d, D, generator=gen) / math.sqrt(d)
                    wq[h, :D].copy_(s * (b1 * og + a1 * gq).T)
                    go = torch.randn(D, d, generator=gen) / math.sqrt(d)
                    wo[:, h].copy_(mc.o_scale * s_o * (a2 * go - b2 * ug.T).T)

    # ---------------------------------------------------------------------------------- weight cache
    @torch.no_grad()
    def prepare_weights(self, dtype=torch.bfloat16):
        """Cache low-precision (concatenated) weights for the current optimizer step. Must be called
        after every weight update (the trainer calls it at the start of each step) and released with
        `release_weights()` before the optimizer step."""
        for m in self.modules():
            if isinstance(m, Linear):
                m._w_lp = m.weight.to(dtype)
            for fp in m.__dict__.values():
                if isinstance(fp, FusedProjection):
                    fp.cache = torch.cat([w.to(dtype) for w in fp.weights()])
        self._out_w_lp = self.embed_tokens.weight.to(dtype)

    def release_weights(self):
        for m in self.modules():
            if isinstance(m, Linear):
                m._w_lp = None
            for fp in m.__dict__.values():
                if isinstance(fp, FusedProjection):
                    fp.cache = None
        self._out_w_lp = None

    # ---------------------------------------------------------------------------------- helpers
    @property
    def output_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight

    def logit_bias(self):
        b = None
        if self.cfg.logit_prior.enabled:
            beta = self.logit_prior_beta if self.logit_prior_beta is not None else self.logit_prior_beta_buf
            b = beta * self.log_p0
        if self.output_bias is not None:
            b = self.output_bias if b is None else b + self.output_bias
        return b

    @torch.no_grad()
    def init_output_bias(self, counts: torch.Tensor):
        """S1: output bias = log((c + k) / sum(c + k)), mean-centred if configured (deterministic; no RNG)."""
        ob = self.cfg.output_bias
        c = counts.double() + ob.smoothing
        lp = (c / c.sum()).log()
        if ob.center:
            lp = lp - lp.mean()
        self.output_bias.copy_(lp.float().to(self.output_bias.device))

    @torch.no_grad()
    def load_unigram_prior(self, counts: torch.Tensor):
        c = counts.double() + self.cfg.logit_prior.smoothing
        self.log_p0.copy_((c / c.sum()).log().float())

    def make_context(self, cu_seqlens, n, position_ids=None, max_seqlen=None) -> SeqContext:
        cu_seqlens = cu_seqlens.to(torch.int32)
        cu_list = cu_seqlens.tolist()
        if max_seqlen is None:
            max_seqlen = max(b - a for a, b in zip(cu_list[:-1], cu_list[1:]))
        if position_ids is None:
            position_ids = K.position_ids_from_cu(cu_seqlens, n)
        cos, sin = K.rope_cos_sin(position_ids, self.rot_dim, self.cfg.rope_theta)
        return SeqContext(cu_seqlens, int(max_seqlen), position_ids, cos, sin, cu_list)

    def set_lz_step(self, update: int) -> float:
        self._lz_step = int(update)
        if self.lz_pre is None:
            return 0.0
        w = int(self.cfg.lz_pre.p_local_warmup_steps)
        self._lz_p_local = 1.0 if w <= 0 else min(1.0, max(0.0, float(update) / float(w)))
        return self._lz_p_local

    def set_lz_p_local(self, p: float) -> None:
        self._lz_p_local = float(p)

    def set_tc_loop_steps(self, steps: int | None) -> None:
        """Override Item 2 looped slow-clock iteration count (None = config default)."""
        self._tc_loop_override = None if steps is None else max(1, int(steps))

    def set_tc_last_kv(self, enabled: bool | None) -> None:
        """Override eval/inference-time Last-Loop KV Caching mode (None = config default).
        Note: training-time Last-Loop KV pass is parked/disabled during pretraining."""
        self._tc_last_kv_override = None if enabled is None else bool(enabled)

    def set_tc_loop_schedule_info(self, current_max_t: int | None, max_t_frac: float = 1.0) -> None:
        """Inform forward() of active max T_think and its microbatch fraction (used by F1a/A2 Loop+FM)."""
        self._tc_loop_current_max_t = None if current_max_t is None else max(1, int(current_max_t))
        self._tc_loop_max_t_frac = min(1.0, max(1e-4, float(max_t_frac)))

    def _resolve_tc_loop_meta(self, t_steps: int) -> tuple[int, float]:
        if self._tc_loop_current_max_t is not None:
            return int(self._tc_loop_current_max_t), float(self._tc_loop_max_t_frac)
        if self.training:
            s_opts = [int(v) for v in (self.cfg.two_clock.loop_train_steps or [1])]
            cur_max = max(s_opts)
            frac = float(s_opts.count(cur_max)) / float(max(1, len(s_opts)))
            return cur_max, frac
        return int(t_steps), 1.0

    def _run_chunk_think_passes(self, x, pending, tc_plan, tc_ctx, t_steps: int, use_last_kv: bool,
                                out_stats: dict | None = None, dyn_p_b: torch.Tensor | None = None,
                                smooth_chunk: bool = False, ste_smooth: bool = False):
        """Run T_think - 1 chunk-rate thinking passes for h3_dual / h3_dynamic (v2, v3 legacy, v4 bounded).
        Inference/eval-time Last-Loop KV runs only when not training (pretraining LLKV pass is parked)."""
        from tcelm.model.twoclock import TwoClockLoopModV3, TwoClockLoopModV4

        tc = self.cfg.two_clock
        is_v4 = isinstance(self.tc_loop, TwoClockLoopModV4)
        is_v3 = isinstance(self.tc_loop, TwoClockLoopModV3)
        lver = "v4" if is_v4 else ("v3" if is_v3 else "v2")
        # Last-Loop KV Pass 1 is eval/inference-only (removed from pretraining after Wave 4 forensics)
        eff_last_kv = bool(use_last_kv and not (self.training and torch.is_grad_enabled()))
        if t_steps <= 1 or tc_plan.n_chunks == 0:
            z_touch = None
            if self.training and torch.is_grad_enabled() and self.tc_loop is not None:
                z_touch = self.tc_loop.zero_touch() if (is_v3 or is_v4) else (
                    self.tc_loop.step_proj.weight.sum() + self.tc_loop.loop_logit.sum()
                ) * 0.0
            return None, z_touch, lver

        use_mlp_v4 = bool(getattr(tc, "loop_think_mlp", False))

        kv_last_list = None
        if eff_last_kv:
            kv_last_list = []
            with torch.no_grad():
                x_p = x.detach()
                p_p = pending.detach() if pending is not None else None
                pb_p = dyn_p_b.detach() if dyn_p_b is not None else None
                if pb_p is not None:
                    c_p0, c_pd0 = self.layers[tc.b_lo].init_chunk_state_dynamic(
                        x_p, tc_plan, pb_p, p_p, return_delta=True, smooth_chunk=smooth_chunk, ste_smooth=ste_smooth
                    )
                else:
                    c_p0, c_pd0 = self.layers[tc.b_lo].init_chunk_state(x_p, tc_plan, p_p, return_delta=True)
                c_p = c_p0
                c_cond_f = None
                bc_f = None
                sb_f = None
                if is_v4:
                    damps_p = self.tc_loop.layer_damps(c_p.dtype)
                    for t_it in range(t_steps - 1):
                        c_p, _ = self.tc_loop.reinject_anchor(c_p, c_p0, t_it + 1)
                        sbs = self.tc_loop.step_biases(t_it + 1, t_steps, c_p.dtype)
                        for off, li in enumerate(range(tc.b_lo, tc.b_hi + 1)):
                            c_p = self.layers[li].chunk_think_step(
                                c_p, tc_ctx, damps_p[off], step_bias=sbs[off : off + 1], use_mlp=use_mlp_v4
                            )
                        c_p = self.tc_loop.bound_chunk_rms(c_p, c_p0)
                    sb_f = self.tc_loop.step_biases(t_steps, t_steps, x_p.dtype)
                elif is_v3:
                    for t_it in range(t_steps - 1):
                        c_cond = self.tc_loop.cond_vec(t_it + 1, t_steps, c_p.dtype)
                        c_prev = c_p
                        c_tilde, _ = self.tc_loop.reinject_anchor(c_prev, c_p0, c_cond, t_it + 1)
                        r_out = c_tilde
                        for off, li in enumerate(range(tc.b_lo, tc.b_hi + 1)):
                            film = self.tc_loop.layer_film(off, c_cond, r_out.dtype)
                            r_out = self.layers[li].chunk_think_step(r_out, tc_ctx, None, loop_film=film)
                        c_p, _ = self.tc_loop.adaptive_delta_update(c_prev, c_tilde, r_out, c_cond)
                    c_p = c_p - c_pd0
                    c_cond_f = self.tc_loop.cond_vec(t_steps, t_steps, x_p.dtype)
                    bc_f = self.tc_loop.final_broadcast_scale(c_cond_f, x_p.dtype)
                else:
                    damp_p = self.tc_loop.damp(c_p.dtype)
                    for t_it in range(t_steps - 1):
                        c_p = c_p + self.tc_loop.step_bias(t_it, c_p.dtype)[None, :]
                        for li in range(tc.b_lo, tc.b_hi + 1):
                            c_p = self.layers[li].chunk_think_step(c_p, tc_ctx, damp_p)
                for off, li in enumerate(range(tc.b_lo, tc.b_hi + 1)):
                    cap: list = []
                    film_f = self.tc_loop.layer_film(off, c_cond_f, x_p.dtype) if is_v3 else None
                    sb_l = sb_f[off : off + 1] if sb_f is not None else None
                    sk_p = bool(is_v4 and off == 0)
                    if pb_p is not None:
                        x_p, p_p, c_p = self.layers[li].forward_dynamic(
                            x_p, c_p, tc_plan, tc_ctx, pb_p, None, p_p,
                            smooth_chunk=smooth_chunk, ste_smooth=ste_smooth, loop_film=film_f, final_bc_scale=bc_f,
                            capture_kv=cap, step_bias=sb_l, skip_pool=sk_p,
                        )
                    else:
                        x_p, p_p, c_p = self.layers[li](
                            x_p, c_p, tc_plan, tc_ctx, None, p_p,
                            loop_film=film_f, final_bc_scale=bc_f, capture_kv=cap,
                            step_bias=sb_l, skip_pool=sk_p,
                        )
                    kv_last_list.append(cap[0])

        if dyn_p_b is not None:
            c_0, c_d0 = self.layers[tc.b_lo].init_chunk_state_dynamic(
                x, tc_plan, dyn_p_b, pending, return_delta=True, smooth_chunk=smooth_chunk, ste_smooth=ste_smooth
            )
        else:
            c_0, c_d0 = self.layers[tc.b_lo].init_chunk_state(x, tc_plan, pending, return_delta=True)
        c_stream = c_0
        use_ckpt = bool(self.activation_checkpointing and self.training and torch.is_grad_enabled())
        if is_v4:
            damps = self.tc_loop.layer_damps(c_stream.dtype)
            anc_vals = []
            for t_it in range(t_steps - 1):
                c_stream, anc_m = self.tc_loop.reinject_anchor(c_stream, c_0, t_it + 1)
                if t_it + 1 >= 2:
                    anc_vals.append(anc_m)
                sbs = self.tc_loop.step_biases(t_it + 1, t_steps, c_stream.dtype)
                for off, li in enumerate(range(tc.b_lo, tc.b_hi + 1)):
                    kvl = kv_last_list[off] if kv_last_list is not None else None
                    sb_l = sbs[off : off + 1]
                    d_l = damps[off]
                    if use_ckpt:
                        def _step_v4(c_in, d_in, sb_in, _li=li, _kvl=kvl, _umlp=use_mlp_v4):
                            return self.layers[_li].chunk_think_step(
                                c_in, tc_ctx, d_in, kv_last=_kvl, step_bias=sb_in, use_mlp=_umlp
                            )
                        c_stream = checkpoint(_step_v4, c_stream, d_l, sb_l, use_reentrant=False)
                    else:
                        c_stream = self.layers[li].chunk_think_step(
                            c_stream, tc_ctx, d_l, kv_last=kvl, step_bias=sb_l, use_mlp=use_mlp_v4
                        )
                c_stream = self.tc_loop.bound_chunk_rms(c_stream, c_0)
            if out_stats is not None:
                out_stats["loop_damp_mean"] = float(damps.detach().float().mean().item())
                if anc_vals:
                    out_stats["loop_anc_mean"] = float(sum(anc_vals) / len(anc_vals))
        elif is_v3:
            beta_vals = []
            anc_vals = []
            for t_it in range(t_steps - 1):
                c_cond = self.tc_loop.cond_vec(t_it + 1, t_steps, c_stream.dtype)
                c_prev = c_stream
                c_tilde, anc_m = self.tc_loop.reinject_anchor(c_prev, c_0, c_cond, t_it + 1)
                if t_it + 1 >= 2:
                    anc_vals.append(anc_m)
                r_out = c_tilde
                for off, li in enumerate(range(tc.b_lo, tc.b_hi + 1)):
                    film = self.tc_loop.layer_film(off, c_cond, r_out.dtype)
                    kvl = kv_last_list[off] if kv_last_list is not None else None
                    if use_ckpt:
                        def _step_v3(c_in, sa, ba, ga, sm, bm, gm, _li=li, _kvl=kvl):
                            return self.layers[_li].chunk_think_step(
                                c_in, tc_ctx, None, loop_film=(sa, ba, ga, sm, bm, gm), kv_last=_kvl
                            )
                        r_out = checkpoint(_step_v3, r_out, *film, use_reentrant=False)
                    else:
                        r_out = self.layers[li].chunk_think_step(r_out, tc_ctx, None, loop_film=film, kv_last=kvl)
                c_stream, beta_m = self.tc_loop.adaptive_delta_update(c_prev, c_tilde, r_out, c_cond)
                beta_vals.append(beta_m)
            c_stream = c_stream - c_d0
            if out_stats is not None:
                out_stats["loop_beta_mean"] = float(sum(beta_vals) / max(1, len(beta_vals)))
                if anc_vals:
                    out_stats["loop_anc_mean"] = float(sum(anc_vals) / len(anc_vals))
        else:
            damp = self.tc_loop.damp(c_stream.dtype)
            for t_it in range(t_steps - 1):
                c_stream = c_stream + self.tc_loop.step_bias(t_it, c_stream.dtype)[None, :]
                for off, li in enumerate(range(tc.b_lo, tc.b_hi + 1)):
                    kvl = kv_last_list[off] if kv_last_list is not None else None
                    if use_ckpt:
                        def _step_v2(c_in, d_in, _li=li, _kvl=kvl):
                            return self.layers[_li].chunk_think_step(c_in, tc_ctx, d_in, kv_last=_kvl)
                        c_stream = checkpoint(_step_v2, c_stream, damp, use_reentrant=False)
                    else:
                        c_stream = self.layers[li].chunk_think_step(c_stream, tc_ctx, damp, kv_last=kvl)
        return c_stream, None, lver

    # ---------------------------------------------------------------------------------- forward
    def forward(self, input_ids, cu_seqlens, labels=None, position_ids=None, max_seqlen=None,
                return_hidden_layers=None, z_coef: float = 0.0, ce_chunk: int = 8192, collect_diag: bool = False,
                mtp_labels=None, meta_ids=None, input_gaps=None, target_gaps=None, tc_aux_scale: float = 1.0):
        """input_ids [N] (or [1, N]); labels [N] with IGNORE=-100 where no target.

        return_hidden_layers: iterable of ints in [0, n_layers]; 0 = embedding output,
        l = output of layer l (pre-final-norm residual stream). Returned tensors are the live
        activations (not detached) so auxiliary objectives can use them.
        meta_ids: [N, 2] (genre, era) per token (swellm R4); None = no metadata (same as all ids 0).
        """
        if input_ids.dim() == 2:
            input_ids = input_ids.reshape(-1)
            labels = labels.reshape(-1) if labels is not None else None
        want = set(return_hidden_layers or [])
        out = ModelOutput()
        freeze_n = self._frozen_bottom_layers if (self.training and torch.is_grad_enabled()) else 0
        lz_plan = lz_uniq_emb = None
        if self.lz_pre is not None:
            p_loc = self._lz_p_local if self.training else 1.0
            lz_plan = self.lz_pre.encode_batch(input_ids, cu_seqlens, labels, p_local=p_loc, seed=self._lz_step)
            n = lz_plan.n_macros
            ctx = self.make_context(lz_plan.cu_macros, n, position_ids=lz_plan.macro_pos_ids,
                                    max_seqlen=lz_plan.max_macros)
            x, lz_uniq_emb = self.lz_pre.embed_inputs(lz_plan, self.embed_tokens.weight)
            if torch.is_autocast_enabled("cuda") and x.is_cuda:
                x = x.to(torch.get_autocast_dtype("cuda"))
            out.lz_stats = {
                "savings_pct": 100.0 * (1.0 - lz_plan.n_macros / max(1, lz_plan.n_base)),
                "p_local": float(p_loc),
                "n_macros": float(lz_plan.n_macros),
                "n_uniq": float(lz_plan.n_uniq),
            }
        else:
            n = input_ids.shape[0]
            ctx = self.make_context(cu_seqlens, n, position_ids, max_seqlen)
            if freeze_n > 0:
                with torch.no_grad():
                    x = self.embed_tokens(input_ids)
                    if input_gaps is not None and self.gap_emb is not None:
                        x = x + self.gap_emb((input_gaps.reshape(-1) + 1).clamp(min=0, max=self.cfg.nltok_gap.max_gap + 1))
                    if meta_ids is not None and self.genre_emb is not None:
                        meta_ids = meta_ids.reshape(-1, 2)
                        x = x + self.genre_emb(meta_ids[:, 0]) + self.era_emb(meta_ids[:, 1])
                    if torch.is_autocast_enabled("cuda") and x.is_cuda:
                        x = x.to(torch.get_autocast_dtype("cuda"))
            else:
                x = self.embed_tokens(input_ids)
                if input_gaps is not None and self.gap_emb is not None:
                    x = x + self.gap_emb((input_gaps.reshape(-1) + 1).clamp(min=0, max=self.cfg.nltok_gap.max_gap + 1))
                if meta_ids is not None and self.genre_emb is not None:
                    meta_ids = meta_ids.reshape(-1, 2)
                    x = x + self.genre_emb(meta_ids[:, 0]) + self.era_emb(meta_ids[:, 1])
                if torch.is_autocast_enabled("cuda") and x.is_cuda:
                    x = x.to(torch.get_autocast_dtype("cuda"))  # bf16 residual stream
        pending = None
        reg_at = self.cfg.context_register.read_layer if self.ctx_register is not None else -1
        adapter_at = self.cfg.stage_adapter.layer if self.stage_adapter is not None else -1
        tc = self.cfg.two_clock
        tc_on = tc.enabled
        tc_plan = tc_ctx = None
        tc_pyr_plans: dict[int, object] = {}
        tc_pyr_ctxs: dict[int, object] = {}
        dyn_p_b = dyn_plan = dyn_ctx = None
        c_stream = c_pending = x_skip_tc = None
        tc_v3_cond_final = tc_v3_bc_final = None
        tc_v4_sb_final = None
        tc_v4_skip_first = False
        tc_use_llkv = False
        if tc_on:
            from tcelm.model.twoclock import (
                build_chunk_plan,
                build_dynamic_chunk_plan,
                compute_dyn_rate_loss,
                compute_dyn_rate_loss_v3,
                make_chunk_context,
                transfer_pyramid_chunk_state,
            )

            if tc.mode == "h3_pyramid":
                for s_k in sorted({int(s) for s in tc.pyramid_strides}):
                    pl = build_chunk_plan(ctx.cu_seqlens, ctx.cu_seqlens_list, n, s_k)
                    tc_pyr_plans[s_k] = pl
                    tc_pyr_ctxs[s_k] = make_chunk_context(pl, self.rot_dim, self.cfg.rope_theta)
            elif tc.mode != "h3_dynamic":
                tc_plan = build_chunk_plan(ctx.cu_seqlens, ctx.cu_seqlens_list, n, tc.stride)
                tc_ctx = make_chunk_context(tc_plan, self.rot_dim, self.cfg.rope_theta)
        for i, layer in enumerate(self.layers):
            if freeze_n > 0 and i == freeze_n:
                x = (x if pending is None else x + pending).detach()
                pending = None
            if i in want:
                out.hidden_layers[i] = x if pending is None else x + pending
            if i == reg_at:  # the register reads layer read_layer's output and writes at the next layer's input
                h_reg = x if pending is None else x + pending
                delta = self.ctx_register(h_reg, ctx.cu_seqlens)
                if pending is None:
                    x = x + delta
                else:
                    pending = pending + delta
            if i == adapter_at:  # Track 1 S2 boundary adapter (after frozen bottom stack, before layer `adapter_at`)
                h_ad = x if pending is None else x + pending
                delta = self.stage_adapter(h_ad)
                if pending is None:
                    x = x + delta
                else:
                    pending = pending + delta
            d = {} if collect_diag else None
            if tc_on and tc.b_lo <= i <= tc.b_hi:
                if tc.mode == "h3_dual":
                    if i == tc.b_lo and self.tc_loop is not None:
                        if self._tc_loop_override is not None:
                            t_steps = int(self._tc_loop_override)
                        elif self.training:
                            s_opts = [int(v) for v in (tc.loop_train_steps or [1])]
                            t_steps = s_opts[self._tc_loop_call_idx % len(s_opts)]
                            self._tc_loop_call_idx += 1
                        else:
                            t_steps = int(tc.loop_eval_steps)
                        if self._tc_last_kv_override is not None:
                            tc_use_llkv = bool(self._tc_last_kv_override and not (self.training and torch.is_grad_enabled()))
                        elif not self.training:
                            tc_use_llkv = bool(getattr(tc, "loop_last_kv_eval", False))
                        else:
                            tc_use_llkv = False
                        out.tc_stats["loop_steps"] = float(t_steps)
                        out.tc_stats["loop_last_kv"] = 1.0 if (tc_use_llkv and t_steps > 1) else 0.0
                        cur_max_t, max_t_frac = self._resolve_tc_loop_meta(t_steps)
                        out.tc_loop_steps_used = int(t_steps)
                        out.tc_loop_current_max_t = int(cur_max_t)
                        out.tc_loop_max_t_frac = float(max_t_frac)
                        out.tc_stats["loop_current_max_t"] = float(cur_max_t)
                        c_stream, z_touch, lver = self._run_chunk_think_passes(
                            x, pending, tc_plan, tc_ctx, t_steps, use_last_kv=tc_use_llkv, out_stats=out.tc_stats
                        )
                        if z_touch is not None:
                            out.tc_aux_loss = z_touch if out.tc_aux_loss is None else (out.tc_aux_loss + z_touch)
                        if lver == "v4":
                            tc_v4_sb_final = self.tc_loop.step_biases(t_steps, t_steps, x.dtype)
                            tc_v4_skip_first = c_stream is not None
                        elif lver == "v3":
                            tc_v3_cond_final = self.tc_loop.cond_vec(t_steps, t_steps, x.dtype)
                            tc_v3_bc_final = self.tc_loop.final_broadcast_scale(tc_v3_cond_final, x.dtype)
                    film_f = (
                        self.tc_loop.layer_film(i - tc.b_lo, tc_v3_cond_final, x.dtype)
                        if tc_v3_cond_final is not None
                        else None
                    )
                    sb_f = tc_v4_sb_final[i - tc.b_lo : i - tc.b_lo + 1] if tc_v4_sb_final is not None else None
                    sk_pool = bool(tc_v4_skip_first and i == tc.b_lo)
                    if i < freeze_n:
                        with torch.no_grad():
                            x, pending, c_stream = layer(
                                x, c_stream, tc_plan, tc_ctx, d, pending,
                                loop_film=film_f, final_bc_scale=tc_v3_bc_final,
                                step_bias=sb_f, skip_pool=sk_pool,
                            )
                    elif self.activation_checkpointing and self.training and torch.is_grad_enabled():
                        if film_f is not None:
                            if pending is not None:
                                def _fwd_v3p(xin, cin, pin, sa, ba, ga, sm, bm, gm, bc, _layer=layer, _d=d):
                                    return _layer(xin, cin, tc_plan, tc_ctx, _d, pin,
                                                  loop_film=(sa, ba, ga, sm, bm, gm), final_bc_scale=bc)
                                x, pending, c_stream = checkpoint(
                                    _fwd_v3p, x, c_stream, pending, *film_f, tc_v3_bc_final, use_reentrant=False
                                )
                            else:
                                def _fwd_v3n(xin, cin, sa, ba, ga, sm, bm, gm, bc, _layer=layer, _d=d):
                                    return _layer(xin, cin, tc_plan, tc_ctx, _d, None,
                                                  loop_film=(sa, ba, ga, sm, bm, gm), final_bc_scale=bc)
                                x, pending, c_stream = checkpoint(
                                    _fwd_v3n, x, c_stream, *film_f, tc_v3_bc_final, use_reentrant=False
                                )
                        elif sb_f is not None:
                            def _fwd_v4(xin, cin, pin, sb, _layer=layer, _d=d, _sk=sk_pool):
                                return _layer(xin, cin, tc_plan, tc_ctx, _d, pin, step_bias=sb, skip_pool=_sk)
                            x, pending, c_stream = checkpoint(
                                _fwd_v4, x, c_stream, pending, sb_f, use_reentrant=False
                            )
                        else:
                            x, pending, c_stream = checkpoint(
                                layer, x, c_stream, tc_plan, tc_ctx, d, pending, use_reentrant=False
                            )
                    else:
                        x, pending, c_stream = layer(
                            x, c_stream, tc_plan, tc_ctx, d, pending,
                            loop_film=film_f, final_bc_scale=tc_v3_bc_final,
                            step_bias=sb_f, skip_pool=sk_pool,
                        )
                    if i == tc.b_lo and tc.latent_tap == "entry" and c_stream is not None:
                        out.chunk_latents, out.chunk_cu_seqlens = c_stream, tc_plan.cu_chunks
                    if i == tc.b_hi and tc.latent_tap == "exit" and c_stream is not None:
                        out.chunk_latents, out.chunk_cu_seqlens = c_stream, tc_plan.cu_chunks
                elif tc.mode == "h3_pyramid":
                    s_cur = int(tc.pyramid_strides[i - tc.b_lo])
                    plan_cur = tc_pyr_plans[s_cur]
                    ctx_cur = tc_pyr_ctxs[s_cur]
                    if i > tc.b_lo:
                        s_prev = int(tc.pyramid_strides[i - 1 - tc.b_lo])
                        c_stream = transfer_pyramid_chunk_state(c_stream, tc_pyr_plans[s_prev], plan_cur)
                    if i < freeze_n:
                        with torch.no_grad():
                            x, pending, c_stream = layer(x, c_stream, plan_cur, ctx_cur, d, pending)
                    elif self.activation_checkpointing and self.training and torch.is_grad_enabled():
                        x, pending, c_stream = checkpoint(
                            layer, x, c_stream, plan_cur, ctx_cur, d, pending, use_reentrant=False
                        )
                    else:
                        x, pending, c_stream = layer(x, c_stream, plan_cur, ctx_cur, d, pending)
                    if i == tc.b_lo and tc.latent_tap == "entry" and c_stream is not None:
                        out.chunk_latents, out.chunk_cu_seqlens = c_stream, plan_cur.cu_chunks
                    if i == tc.b_hi and tc.latent_tap == "exit" and c_stream is not None:
                        out.chunk_latents, out.chunk_cu_seqlens = c_stream, plan_cur.cu_chunks
                elif tc.mode == "h3_dynamic":
                    dyn_ver = getattr(tc, "dyn_version", "v2")
                    is_dyn_v4 = dyn_ver == "v4"
                    dyn_ste_smooth = bool(getattr(tc, "dyn_ste_smooth", False) or is_dyn_v4)
                    dyn_smooth = bool(getattr(tc, "dyn_smooth_chunk", False) or dyn_ste_smooth)
                    dyn_aux_detach = bool(getattr(tc, "dyn_aux_detach_x", False) or is_dyn_v4)
                    if i == tc.b_lo:
                        if pending is not None:
                            x = x + pending
                            pending = None
                        dyn_p_b = self.tc_dyn_gate(x, ctx.cu_seqlens)
                        dyn_plan = build_dynamic_chunk_plan(
                            dyn_p_b,
                            ctx.cu_seqlens,
                            tc.dyn_min_span,
                            tc.dyn_max_span,
                            cu_seqlens_list=ctx.cu_seqlens_list,
                            use_triton=bool(getattr(tc, "dyn_use_triton_scan", False)),
                        )
                        dyn_ctx = make_chunk_context(dyn_plan, self.rot_dim, self.cfg.rope_theta)
                        # Fix D2: gate-only aux detachment prevents l_rate/l_sharp/l_clip from distorting E
                        # while keeping 100% of rate/sharp/clip gradients into tc_dyn_gate parameters.
                        p_b_rate = (
                            self.tc_dyn_gate(x.detach(), ctx.cu_seqlens)
                            if (dyn_aux_detach and self.training and torch.is_grad_enabled())
                            else dyn_p_b
                        )
                        if dyn_ver in ("v3", "v4"):
                            rate_loss, v3_stats = compute_dyn_rate_loss_v3(
                                p_b_rate,
                                dyn_plan,
                                tc.dyn_target_stride,
                                sharpness_weight=float(getattr(tc, "dyn_sharpness_weight", 0.02)),
                                clip_penalty_weight=float(getattr(tc, "dyn_clip_penalty_weight", 0.10)),
                            )
                        else:
                            rate_loss = compute_dyn_rate_loss(p_b_rate, dyn_plan, tc.dyn_target_stride)
                            v3_stats = {}
                        out.tc_aux_loss = (float(tc.dyn_rate_loss_weight) * float(tc_aux_scale)) * rate_loss
                        out.tc_stats = {
                            "dyn_mean_span": float(dyn_plan.mean_span),
                            "dyn_tick_rate": float(dyn_plan.n_chunks) / max(1, n),
                            "dyn_prob_mean": float(dyn_p_b.detach().mean().item()),
                            "dyn_clipped_frac": float(dyn_plan.clipped_frac),
                            "dyn_rate_loss": float(rate_loss.detach().item()),
                            "dyn_aux_scale": float(tc_aux_scale),
                            **v3_stats,
                        }
                        if self.tc_loop is not None:
                            if self._tc_loop_override is not None:
                                t_steps = int(self._tc_loop_override)
                            elif self.training:
                                s_opts = [int(v) for v in (tc.loop_train_steps or [1])]
                                t_steps = s_opts[self._tc_loop_call_idx % len(s_opts)]
                                self._tc_loop_call_idx += 1
                            else:
                                t_steps = int(tc.loop_eval_steps)
                            if self._tc_last_kv_override is not None:
                                tc_use_llkv = bool(self._tc_last_kv_override and not (self.training and torch.is_grad_enabled()))
                            elif not self.training:
                                tc_use_llkv = bool(getattr(tc, "loop_last_kv_eval", False))
                            else:
                                tc_use_llkv = False
                            out.tc_stats["loop_steps"] = float(t_steps)
                            out.tc_stats["loop_last_kv"] = 1.0 if (tc_use_llkv and t_steps > 1) else 0.0
                            cur_max_t, max_t_frac = self._resolve_tc_loop_meta(t_steps)
                            out.tc_loop_steps_used = int(t_steps)
                            out.tc_loop_current_max_t = int(cur_max_t)
                            out.tc_loop_max_t_frac = float(max_t_frac)
                            out.tc_stats["loop_current_max_t"] = float(cur_max_t)
                            # D1 guardrail: normalize p_b grad entering init_chunk_state_dynamic by 1/T when T>1
                            # (exact forward identity, zero torch.compile graph breaks) so tc_dyn_gate sees uniform
                            # gradient scale across T in {1..4}.
                            pb_for_loop = dyn_p_b
                            if (
                                t_steps > 1
                                and bool(getattr(tc, "dyn_loop_pb_grad_norm", False))
                                and self.training
                                and torch.is_grad_enabled()
                            ):
                                pb_scale = 1.0 / float(t_steps)
                                pb_for_loop = dyn_p_b.detach() + (dyn_p_b - dyn_p_b.detach()) * pb_scale
                            c_stream, z_touch, lver = self._run_chunk_think_passes(
                                x, pending, dyn_plan, dyn_ctx, t_steps, use_last_kv=tc_use_llkv,
                                out_stats=out.tc_stats, dyn_p_b=pb_for_loop,
                                smooth_chunk=dyn_smooth, ste_smooth=dyn_ste_smooth,
                            )
                            if z_touch is not None:
                                out.tc_aux_loss = z_touch if out.tc_aux_loss is None else (out.tc_aux_loss + z_touch)
                            if lver == "v4":
                                tc_v4_sb_final = self.tc_loop.step_biases(t_steps, t_steps, x.dtype)
                                tc_v4_skip_first = c_stream is not None
                            elif lver == "v3":
                                tc_v3_cond_final = self.tc_loop.cond_vec(t_steps, t_steps, x.dtype)
                                tc_v3_bc_final = self.tc_loop.final_broadcast_scale(tc_v3_cond_final, x.dtype)
                    film_f = (
                        self.tc_loop.layer_film(i - tc.b_lo, tc_v3_cond_final, x.dtype)
                        if tc_v3_cond_final is not None
                        else None
                    )
                    sb_f = tc_v4_sb_final[i - tc.b_lo : i - tc.b_lo + 1] if tc_v4_sb_final is not None else None
                    sk_pool = bool(tc_v4_skip_first and i == tc.b_lo)
                    if i < freeze_n:
                        with torch.no_grad():
                            x, pending, c_stream = layer.forward_dynamic(
                                x, c_stream, dyn_plan, dyn_ctx, dyn_p_b, d, pending,
                                smooth_chunk=dyn_smooth, ste_smooth=dyn_ste_smooth, loop_film=film_f,
                                final_bc_scale=tc_v3_bc_final, step_bias=sb_f, skip_pool=sk_pool,
                            )
                    elif self.activation_checkpointing and self.training and torch.is_grad_enabled():
                        if film_f is not None:
                            def _fwd_dyn_v3(xin, cin, pb, pin, sa, ba, ga, sm, bm, gm, bc,
                                            _layer=layer, _d=d, _sm=dyn_smooth, _ste=dyn_ste_smooth):
                                return _layer.forward_dynamic(
                                    xin, cin, dyn_plan, dyn_ctx, pb, _d, pin,
                                    smooth_chunk=_sm, ste_smooth=_ste, loop_film=(sa, ba, ga, sm, bm, gm),
                                    final_bc_scale=bc,
                                )
                            x, pending, c_stream = checkpoint(
                                _fwd_dyn_v3, x, c_stream, dyn_p_b, pending, *film_f, tc_v3_bc_final,
                                use_reentrant=False,
                            )
                        elif sb_f is not None:
                            def _fwd_dyn_v4(xin, cin, pb, pin, sb, _layer=layer, _d=d, _sm=dyn_smooth,
                                            _ste=dyn_ste_smooth, _sk=sk_pool):
                                return _layer.forward_dynamic(
                                    xin, cin, dyn_plan, dyn_ctx, pb, _d, pin,
                                    smooth_chunk=_sm, ste_smooth=_ste, step_bias=sb, skip_pool=_sk,
                                )
                            x, pending, c_stream = checkpoint(
                                _fwd_dyn_v4, x, c_stream, dyn_p_b, pending, sb_f, use_reentrant=False
                            )
                        else:
                            def _fwd_dyn(xin, cin, pb, pin, _layer=layer, _d=d, _sm=dyn_smooth, _ste=dyn_ste_smooth):
                                return _layer.forward_dynamic(
                                    xin, cin, dyn_plan, dyn_ctx, pb, _d, pin, smooth_chunk=_sm, ste_smooth=_ste
                                )
                            x, pending, c_stream = checkpoint(
                                _fwd_dyn, x, c_stream, dyn_p_b, pending, use_reentrant=False
                            )
                    else:
                        x, pending, c_stream = layer.forward_dynamic(
                            x, c_stream, dyn_plan, dyn_ctx, dyn_p_b, d, pending,
                            smooth_chunk=dyn_smooth, ste_smooth=dyn_ste_smooth, loop_film=film_f,
                            final_bc_scale=tc_v3_bc_final, step_bias=sb_f, skip_pool=sk_pool,
                        )
                    if i == tc.b_lo and tc.latent_tap == "entry" and c_stream is not None:
                        out.chunk_latents, out.chunk_cu_seqlens = c_stream, dyn_plan.cu_chunks
                    if i == tc.b_hi and tc.latent_tap == "exit" and c_stream is not None:
                        out.chunk_latents, out.chunk_cu_seqlens = c_stream, dyn_plan.cu_chunks
                else:  # h1_concat / h2_mean: full chunk-rate R
                    if i == tc.b_lo:
                        x_skip_tc = x if pending is None else x + pending
                        pending = None
                        c_stream = self.two_clock.pool(x_skip_tc, tc_plan)
                        c_pending = None
                        if tc.latent_tap == "entry":
                            out.chunk_latents, out.chunk_cu_seqlens = c_stream, tc_plan.cu_chunks
                    if tc_plan.n_chunks > 0:
                        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                            c_stream, c_pending = checkpoint(layer, c_stream, tc_ctx, d, c_pending, use_reentrant=False)
                        else:
                            c_stream, c_pending = layer(c_stream, tc_ctx, d, c_pending)
                    if i == tc.b_hi:
                        c_out = c_stream if c_pending is None else c_stream + c_pending
                        if tc.latent_tap == "exit":
                            out.chunk_latents, out.chunk_cu_seqlens = c_out, tc_plan.cu_chunks
                        delta_tc = self.two_clock.unpool(c_out, tc_plan, n)
                        x = x_skip_tc
                        pending = delta_tc
                        x_skip_tc = c_stream = c_pending = None
                if collect_diag:
                    cur = x if pending is None else x + pending
                    d["resid_rms"] = cur.detach().float().pow(2).mean().sqrt()
                    out.diag[i + 1] = d
                continue
            if i < freeze_n:
                with torch.no_grad():
                    x, pending = layer(x, ctx, d, pending)
            elif self.activation_checkpointing and self.training and torch.is_grad_enabled():
                x, pending = checkpoint(layer, x, ctx, d, pending, use_reentrant=False)
            else:
                x, pending = layer(x, ctx, d, pending)
            if collect_diag:
                d["resid_rms"] = (x + pending).detach().float().pow(2).mean().sqrt()
                out.diag[i + 1] = d
        h_last, h = add_rmsnorm_f(x, pending, self.norm.weight, self.cfg.norm_eps)
        if len(self.layers) in want:
            out.hidden_layers[len(self.layers)] = h_last
        if self.extra_mlp is not None:
            h = self.extra_mlp(h)
        out.hidden = h
        if labels is not None:
            if self.lz_pre is not None:
                loss, ce, z, _ = self.lz_pre.compute_loss(
                    h, self.output_weight, self.logit_bias(), lz_uniq_emb, lz_plan,
                    z_coef=z_coef, ce_chunk=ce_chunk, w_lp=self._out_w_lp,
                )
                out.loss, out.ce, out.z = loss, ce, z
            else:
                loss, ce, z = chunked_linear_ce(h, self.output_weight, labels, z_coef=z_coef, chunk=ce_chunk,
                                                bias=self.logit_bias(), w_lp=self._out_w_lp)
                if self.gap_head is not None and target_gaps is not None:
                    tg = target_gaps.reshape(-1)
                    gm = (labels != IGNORE) & (tg >= 0)
                    if gm.any():
                        n_valid = (labels != IGNORE).sum().clamp(min=1)
                        g_logits = self.predict_gap_logits(h[gm], labels[gm])
                        gap_ce = F.cross_entropy(g_logits.float(), tg[gm], reduction="sum") / n_valid
                    else:
                        gap_ce = sum(p.sum() for p in self.gap_head.parameters()) * 0.0
                    out.gap_ce = gap_ce
                    ce = ce + gap_ce
                    loss = loss + gap_ce
                out.loss, out.ce, out.z = loss, ce, z
                if out.tc_aux_loss is not None:
                    out.loss = out.loss + out.tc_aux_loss
                if self.mtp is not None and mtp_labels is not None:
                    next_emb = self.embed_tokens(labels.clamp(min=0)).to(h_last.dtype)
                    hm = self.mtp(h_last, next_emb, ctx)
                    mloss, mce, _ = chunked_linear_ce(hm, self.output_weight, mtp_labels, z_coef=0.0, chunk=ce_chunk,
                                                      bias=self.logit_bias(), w_lp=self._out_w_lp)
                    out.mtp_ce = mce
                    out.mtp_loss = self.cfg.mtp.loss_weight * mloss
                    out.loss = out.loss + self.cfg.mtp.loss_weight * mloss
        return out

    def predict_gap_logits(self, h: torch.Tensor, tok_ids: torch.Tensor) -> torch.Tensor:
        """Factored NL2b gap distribution p(gap_{t+1} | h_t, emb(tok_{t+1})) [M, max_gap + 1]."""
        assert self.gap_head is not None
        e_tok = self.embed_tokens(tok_ids)
        if bool(getattr(self.cfg.nltok_gap, "norm_tok_emb", False)):
            d = h.shape[-1]
            h_in = F.rms_norm(h.float(), (d,), eps=self.cfg.norm_eps).to(h.dtype)
            e_in = F.rms_norm(e_tok.float(), (d,), eps=self.cfg.norm_eps).to(h.dtype)
            inp = torch.cat([h_in, e_in], dim=-1)
        else:
            inp = torch.cat([h, e_tok.to(h.dtype)], dim=-1)
        if not torch.is_autocast_enabled("cuda"):
            inp = inp.to(self.gap_head[0].weight.dtype)
        return self.gap_head(inp)

    @torch.no_grad()
    def token_nll(self, input_ids, cu_seqlens, labels, want_conf=False, ce_chunk=8192,
                  input_gaps=None, target_gaps=None):
        if self.lz_pre is None:
            out = self.forward(input_ids, cu_seqlens, input_gaps=input_gaps)
            nll, conf, corr = token_logprobs(out.hidden, self.output_weight, labels, chunk=ce_chunk,
                                             bias=self.logit_bias(), want_conf=want_conf)
            if self.gap_head is not None and target_gaps is not None:
                lab = labels.reshape(-1)
                tg = target_gaps.reshape(-1)
                gm = (lab != IGNORE) & (tg >= 0)
                if gm.any():
                    g_logits = self.predict_gap_logits(out.hidden[gm], lab[gm]).float()
                    g_nll = F.cross_entropy(g_logits, tg[gm], reduction="none")
                    nll = nll.clone()
                    nll[gm] = nll[gm] + g_nll
            return nll, conf, corr
        # LZ-Pre exact per-macro NLL over V_base U D_{a_{j+1}}, mapped losslessly onto base target slots
        if input_ids.dim() == 2:
            input_ids = input_ids.reshape(-1)
            labels = labels.reshape(-1)
        lz_plan = self.lz_pre.encode_batch(input_ids, cu_seqlens, labels, p_local=1.0, seed=0)
        ctx = self.make_context(lz_plan.cu_macros, lz_plan.n_macros, position_ids=lz_plan.macro_pos_ids,
                                max_seqlen=lz_plan.max_macros)
        x, lz_uniq_emb = self.lz_pre.embed_inputs(lz_plan, self.embed_tokens.weight)
        if torch.is_autocast_enabled("cuda") and x.is_cuda:
            x = x.to(torch.get_autocast_dtype("cuda"))
        pending = None
        for layer in self.layers:
            x, pending = layer(x, ctx, None, pending)
        _, h = add_rmsnorm_f(x, pending, self.norm.weight, self.cfg.norm_eps)
        if self.extra_mlp is not None:
            h = self.extra_mlp(h)
        _, _, _, nll_m = self.lz_pre.compute_loss(
            h, self.output_weight, self.logit_bias(), lz_uniq_emb, lz_plan, z_coef=0.0, ce_chunk=ce_chunk
        )
        nll_base = self.lz_pre.map_macro_nll_to_base(nll_m, lz_plan)
        if not want_conf:
            return nll_base, None, None
        conf = torch.exp(-nll_base).clamp(0.0, 1.0)
        corr = torch.zeros_like(nll_base, dtype=torch.bool)
        return nll_base, conf, corr

    @torch.no_grad()
    def lz_greedy_next(self, prefix_ids: list[int], device=None) -> tuple[int, ...]:
        """Greedy next-token / next-macro step for single-doc generation (supports both standard & LZ-Pre)."""
        dev = device or next(self.parameters()).device
        ids = torch.tensor(prefix_ids, dtype=torch.long, device=dev)
        cu = torch.tensor([0, len(prefix_ids)], dtype=torch.int32, device=dev)
        if self.lz_pre is None:
            h = self.forward(ids, cu).hidden[-1].float()
            logits = h @ self.output_weight.float().t()
            b = self.logit_bias()
            if b is not None:
                logits = logits + b.float()
            return (int(logits.argmax().item()),)
        from tcelm.model.lz_pre import fast_causal_lz_encode

        ms, ml, mloc, ut, ub, ue = fast_causal_lz_encode(
            prefix_ids, self.lz_pre.n_max, self.lz_pre.c_min, self.lz_pre.cap_M
        )
        lz_plan = self.lz_pre.encode_batch(ids, cu, None, p_local=1.0, seed=0)
        ctx = self.make_context(lz_plan.cu_macros, lz_plan.n_macros, position_ids=lz_plan.macro_pos_ids,
                                max_seqlen=lz_plan.max_macros)
        x, lz_uniq_emb = self.lz_pre.embed_inputs(lz_plan, self.embed_tokens.weight)
        if torch.is_autocast_enabled("cuda") and x.is_cuda:
            x = x.to(torch.get_autocast_dtype("cuda"))
        pending = None
        for layer in self.layers:
            x, pending = layer(x, ctx, None, pending)
        _, h = add_rmsnorm_f(x, pending, self.norm.weight, self.cfg.norm_eps)
        h_last = h[-1].float()
        base_logits = h_last @ self.output_weight.float().t()
        b = self.logit_bias()
        if b is not None:
            base_logits = base_logits + b.float()
        best_base_val, best_base_id = base_logits.max(dim=-1)
        j_s = len(ms)
        active_uids = [u for u in range(len(ut)) if ub[u] <= j_s < ue[u]]
        if active_uids:
            idx_t = torch.tensor(active_uids, dtype=torch.long, device=dev)
            w_act = lz_uniq_emb[idx_t].float()
            lb = self.lz_pre.ephn.len_logit_bias.float()[lz_plan.uniq_lens[idx_t]]
            loc_logits = h_last @ w_act.t() + lb
            best_loc_val, best_loc_pos = loc_logits.max(dim=-1)
            if best_loc_val.item() > best_base_val.item():
                return tuple(ut[active_uids[int(best_loc_pos.item())]])
        return (int(best_base_id.item()),)

    def compile_blocks(self):
        """Compile the elementwise/norm pieces (pure functions shared by all layers); GEMMs go to
        cuBLAS and DeltaNet/attention to their kernels either way."""
        set_compile(True)


def mtp_labels_from(labels: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Target x_{t+2} for position t (= labels[t+1]) where t, t+1 are in the same segment; else IGNORE.
    labels[t] = x_{t+1} (possibly across a boundary for the last token of a segment)."""
    n = labels.shape[0]
    out = torch.full_like(labels, IGNORE)
    ok = K.same_doc(cu_seqlens, n, 1)  # t and t+1 in same segment => x_{t+2} = labels[t+1]
    out[:-1] = torch.where(ok[:-1], labels[1:], torch.full_like(labels[1:], IGNORE))
    return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
