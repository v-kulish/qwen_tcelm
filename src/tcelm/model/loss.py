"""Chunked linear + cross-entropy + z-loss.

Never materializes [N, V] logits for the whole micro-batch: logits are formed per chunk of
`chunk` tokens (bf16 matmul, fp32 softmax/logsumexp), and gradients w.r.t. the hidden states,
the (tied) output weight and an optional additive logit bias are computed in the same pass.
The autograd backward only rescales the stored gradients by grad_output.

loss = mean_t CE_t + z_coef * mean_t lse_t^2      (means over non-ignored targets)
d loss / d logits_t = (softmax_t * (1 + 2 z_coef lse_t) - onehot_t) / n_valid
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None

IGNORE = -100

if triton is not None:
    @triton.jit
    def _ce_fwd_bwd_kernel(logits_ptr, labels_ptr, scale_ptr, dlogits_ptr, lse_ptr, tgt_ptr, stride_l, stride_d,
                           V, z2, WRITE_GRAD: tl.constexpr, BLOCK: tl.constexpr):
        """Per row: online logsumexp over fp32 logits (pass 1), then dlogits =
        (softmax * (1 + z2*lse) - onehot) * scale written in the output dtype (pass 2)."""
        row = tl.program_id(0).to(tl.int64)
        base = logits_ptr + row * stride_l
        lab = tl.load(labels_ptr + row)
        m = tl.full((), float("-inf"), tl.float32)
        acc = tl.zeros((), tl.float32)
        for off in range(0, V, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            x = tl.load(base + cols, mask=cols < V, other=float("-inf")).to(tl.float32)
            m_new = tl.maximum(m, tl.max(x, 0))
            acc = acc * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), 0)
            m = m_new
        lse = m + tl.log(acc)
        tl.store(lse_ptr + row, lse)
        safe_lab = tl.where(lab < 0, 0, lab)
        tl.store(tgt_ptr + row, tl.load(base + safe_lab).to(tl.float32))
        if WRITE_GRAD:
            sc = tl.load(scale_ptr + row)
            factor = 1.0 + z2 * lse
            dbase = dlogits_ptr + row * stride_d
            for off in range(0, V, BLOCK):
                cols = off + tl.arange(0, BLOCK)
                x = tl.load(base + cols, mask=cols < V, other=float("-inf")).to(tl.float32)
                p = tl.exp(x - lse) * factor
                p = tl.where(cols == lab, p - 1.0, p) * sc
                tl.store(dbase + cols, p.to(dlogits_ptr.dtype.element_ty), mask=cols < V)


def _ce_rows(logits, labels, scale, z2: float, grad_dtype, write_grad: bool):
    """Fused per-row CE/z statistics and (optionally) dlogits for a chunk of fp32 logits."""
    c, V = logits.shape
    lse = torch.empty(c, dtype=torch.float32, device=logits.device)
    tgt = torch.empty(c, dtype=torch.float32, device=logits.device)
    dl = torch.empty((c, V), dtype=grad_dtype, device=logits.device) if write_grad else lse
    if triton is not None and logits.is_cuda:
        _ce_fwd_bwd_kernel[(c,)](logits, labels, scale, dl, lse, tgt, logits.stride(0),
                                 dl.stride(0) if write_grad else 0, V, z2, WRITE_GRAD=write_grad, BLOCK=4096,
                                 num_warps=8)
        return lse, tgt, (dl if write_grad else None)
    lse = torch.logsumexp(logits, dim=-1)
    tgt = logits.gather(1, labels.clamp(min=0)[:, None])[:, 0]
    if not write_grad:
        return lse, tgt, None
    p = torch.exp(logits - lse[:, None]) * (1.0 + z2 * lse)[:, None]
    p[torch.arange(c, device=p.device), labels.clamp(min=0)] -= 1.0
    return lse, tgt, (p * scale[:, None]).to(grad_dtype)


def _mm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except (TypeError, RuntimeError):
        return torch.mm(a, b).float()


class ChunkedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight, bias, labels, z_coef: float, chunk: int, compute_dtype, w_lp=None):
        n, d = h.shape
        valid_all = labels != IGNORE
        n_valid = int(valid_all.sum().item())
        denom = max(n_valid, 1)
        w = w_lp if (w_lp is not None and w_lp.dtype == compute_dtype) else weight.to(compute_dtype)
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        grad_h = torch.empty_like(h) if need_grad else None
        grad_w = torch.zeros(weight.shape, dtype=torch.float32, device=h.device) if need_grad else None
        grad_b = torch.zeros(weight.shape[0], dtype=torch.float32, device=h.device) if (
            need_grad and bias is not None) else None
        ce_sum = torch.zeros((), dtype=torch.float32, device=h.device)
        z_sum = torch.zeros((), dtype=torch.float32, device=h.device)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            hc = h[s:e].to(compute_dtype)
            lab = labels[s:e]
            vf = valid_all[s:e].float()
            logits = _mm_f32(hc, w.t())  # [c, V] fp32
            if bias is not None:
                logits += bias.float()
            lse, tgt, dl = _ce_rows(logits, lab, vf / denom, 2.0 * z_coef, compute_dtype, need_grad)
            del logits
            ce_sum += ((lse - tgt) * vf).sum()
            z_sum += (lse.square() * vf).sum()
            if need_grad:
                if grad_b is not None:
                    grad_b += dl.float().sum(0)
                grad_h[s:e] = (dl @ w).to(h.dtype)
                grad_w += _mm_f32(dl.t(), hc)
                del dl
        ce = ce_sum / denom
        z = z_sum / denom
        loss = ce + z_coef * z
        if need_grad:
            ctx.save_for_backward(grad_h, grad_w.to(weight.dtype), grad_b)
        ctx.has_bias = bias is not None
        ctx.mark_non_differentiable(ce, z)
        return loss, ce, z

    @staticmethod
    def backward(ctx, g_loss, g_ce, g_z):
        grad_h, grad_w, grad_b = ctx.saved_tensors
        gh = grad_h * g_loss.to(grad_h.dtype)
        gw = grad_w * g_loss.to(grad_w.dtype)
        gb = (grad_b * g_loss) if ctx.has_bias else None
        return gh, gw, gb, None, None, None, None, None


def chunked_linear_ce(h, weight, labels, z_coef=0.0, chunk=8192, bias=None, compute_dtype=torch.bfloat16, w_lp=None):
    """Returns (loss, ce, z) scalars. `loss` is differentiable; ce/z are detached diagnostics.
    w_lp: optional cached low-precision copy of `weight` (gradients still go to `weight` in fp32)."""
    return ChunkedLinearCE.apply(h, weight, bias, labels, float(z_coef), int(chunk), compute_dtype,
                                 w_lp.detach() if w_lp is not None else None)


@torch.no_grad()
def token_logprobs(h, weight, labels, chunk=8192, bias=None, compute_dtype=torch.bfloat16, want_conf=False):
    """Per-token NLL (fp32) and optionally top-1 prob + correctness for calibration (eval only)."""
    n = h.shape[0]
    w = weight.to(compute_dtype)
    nll = torch.empty(n, dtype=torch.float32, device=h.device)
    conf = torch.empty(n, dtype=torch.float32, device=h.device) if want_conf else None
    correct = torch.empty(n, dtype=torch.bool, device=h.device) if want_conf else None
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        logits = _mm_f32(h[s:e].to(compute_dtype), w.t())
        if bias is not None:
            logits += bias.float()
        lse = torch.logsumexp(logits, -1)
        lab = labels[s:e].clamp(min=0)
        nll[s:e] = lse - logits.gather(1, lab[:, None])[:, 0]
        if want_conf:
            mx, am = logits.max(-1)
            conf[s:e] = (mx - lse).exp()
            correct[s:e] = am == lab
    return nll, conf, correct
