"""Dory 2.0 / ELR Lesson 5 modules for Two-Clock Looped R (`TC-C1-Loop v3-2`):
  - Lesson 5a: Training-aligned & inference-exact **Last-Loop KV Caching** for chunk-rate attention
    in R. On intermediate loops i < T, chunk m's query Q_m^(i) attends causally to strictly earlier
    chunks' FINAL-loop keys/values (K_{<m}^(T), V_{<m}^(T)) plus its own current (K_m^(i), V_m^(i)).
    Uses PyTorch varlen FlashAttention with exact LSE + backward k_bar correction (exact bf16 grads,
    O(M) memory) and an exact fp32 reference fallback for CPU / sdpa / sdpa_math.
  - Lesson 5b: Lossless **Self-Speculative Decoding** (T=1 draft -> T=k parallel verify with exact
    rejection sampling) and held-out acceptance-rate / Last-Loop KV evaluation audits.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from tcelm.model import kernels as K


def _have_varlen_aux() -> bool:
    try:
        from torch.nn.attention.varlen import AuxRequest, varlen_attn  # noqa: F401

        return True
    except Exception:
        return False


class _PastAttnWithLSE(torch.autograd.Function):
    """Causal varlen FlashAttention returning (out, lse [N, H]) with exact backward w.r.t. q.

    `k` and `v` are detached final-loop KV cache tensors (from Pass 1 of Last-Loop KV), so
    we only need exact `dq`, including the `dlse/dq = dlse * scale * Attn(q, k, k)` term that
    FlashAttention's built-in backward drops.
    """

    @staticmethod
    def forward(ctx, q, k, v, cu, max_seqlen: int, scale: float, enable_gqa: bool):
        from torch.nn.attention.varlen import AuxRequest, varlen_attn

        o, lse = varlen_attn(
            q,
            k,
            v,
            cu,
            cu,
            max_seqlen,
            max_seqlen,
            return_aux=AuxRequest(lse=True),
            scale=scale,
            window_size=(-1, 0),
            enable_gqa=enable_gqa,
        )
        ctx.save_for_backward(q, k, v, cu)
        ctx.max_seqlen = int(max_seqlen)
        ctx.scale = float(scale)
        ctx.enable_gqa = bool(enable_gqa)
        return o, lse.transpose(0, 1)  # [N, H] fp32 natural-log LSE

    @staticmethod
    def backward(ctx, do, dlse_nh):
        from torch.nn.attention.varlen import varlen_attn

        q, k, v, cu = ctx.saved_tensors
        do_c = do.contiguous()
        with torch.enable_grad():
            q_req = q.detach().requires_grad_(True)
            o_re = varlen_attn(
                q_req,
                k,
                v,
                cu,
                cu,
                ctx.max_seqlen,
                ctx.max_seqlen,
                scale=ctx.scale,
                window_size=(-1, 0),
                enable_gqa=ctx.enable_gqa,
            )
            (dq_o,) = torch.autograd.grad(o_re, q_req, do_c)
        if dlse_nh is not None:
            k_bar = varlen_attn(
                q,
                k,
                k,
                cu,
                cu,
                ctx.max_seqlen,
                ctx.max_seqlen,
                scale=ctx.scale,
                window_size=(-1, 0),
                enable_gqa=ctx.enable_gqa,
            )
            dq = dq_o + (dlse_nh.float()[..., None] * ctx.scale * k_bar.float()).to(q.dtype)
        else:
            dq = dq_o
        return dq, None, None, None, None, None, None


def _past_attn_sdpa_math(q, k, v, cu_list: list[int], scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 per-segment causal attention returning (out [N, H, D], lse [N, H])."""
    n, h, d = q.shape
    kv = k.shape[1]
    rep = h // kv
    out = torch.empty((n, h, d), device=q.device, dtype=torch.float32)
    lse = torch.empty((n, h), device=q.device, dtype=torch.float32)
    for s, e in zip(cu_list[:-1], cu_list[1:]):
        L = e - s
        if L <= 0:
            continue
        qs = q[s:e].float()
        ks = k[s:e].float()
        vs = v[s:e].float()
        if rep > 1:
            ks = ks.repeat_interleave(rep, dim=1)
            vs = vs.repeat_interleave(rep, dim=1)
        scores = torch.einsum("qhd,khd->qhk", qs, ks) * scale
        mask = torch.ones((L, L), device=q.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
        ls = torch.logsumexp(scores, dim=-1)  # [L, H]
        probs = (scores - ls[..., None]).exp()
        out[s:e] = torch.einsum("qhk,khd->qhd", probs, vs)
        lse[s:e] = ls
    return out.to(q.dtype), lse


def _build_strict_past_indices(
    cu_list: list[int], n_chunks: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], int]:
    """Build indices for strictly-past causal chunk attention across packed segments.

    For each segment [s, e) with length L >= 2:
      - queries at m in [s+1, e) attend causally to keys/values at j in [s, e-1)
      - standard causal mask v <= u maps to j <= m - 1 (strictly past j < m)
    Segment start chunks (m == s) have no past chunks and use their self-key V_cur[s] directly.
    """
    q_parts = []
    k_parts = []
    cu_sub = [0]
    total = 0
    max_sub = 0
    for s, e in zip(cu_list[:-1], cu_list[1:]):
        L = e - s
        if L >= 2:
            sub_len = L - 1
            q_parts.append(torch.arange(s + 1, e, dtype=torch.long))
            k_parts.append(torch.arange(s, e - 1, dtype=torch.long))
            total += sub_len
            cu_sub.append(total)
            if sub_len > max_sub:
                max_sub = sub_len
    if total == 0:
        empty = torch.zeros((0,), dtype=torch.long, device=device)
        return empty, empty, torch.zeros((1,), dtype=torch.int32, device=device), [0], 0
    q_idx = torch.cat(q_parts, dim=0).to(device, non_blocking=True)
    k_idx = torch.cat(k_parts, dim=0).to(device, non_blocking=True)
    cu_sub_t = torch.tensor(cu_sub, dtype=torch.int32, device=device)
    return q_idx, k_idx, cu_sub_t, cu_sub, max_sub


@torch._dynamo.disable
def attn_last_loop_kv(
    q_cur: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    k_last: torch.Tensor,
    v_last: torch.Tensor,
    cu_chunks_list: list[int],
    scale: float,
    backend: str = "varlen",
) -> torch.Tensor:
    """Strictly causal Last-Loop KV chunk attention:
      o[m] = Softmax(q_cur[m] @ [k_last[seg_start..m-1], k_cur[m]]^T * scale)
             @ [v_last[seg_start..m-1], v_cur[m]]

    Bit-exact to inference-time single-slot overwritten KV cache (1x KV memory for any loop count).
    """
    m, h, d = q_cur.shape
    kv = k_cur.shape[1]
    rep = h // kv
    k_cur_h = k_cur.repeat_interleave(rep, dim=1) if rep > 1 else k_cur
    v_cur_h = v_cur.repeat_interleave(rep, dim=1) if rep > 1 else v_cur
    if m == 0:
        return q_cur.new_zeros((0, h, d))

    q_idx, k_idx, cu_sub_t, cu_sub_l, max_sub = _build_strict_past_indices(cu_chunks_list, m, q_cur.device)
    if q_idx.numel() == 0:
        # Every segment has length <= 1: attention over single self-chunk is identity on v_cur
        return v_cur_h.to(q_cur.dtype)

    q_sub = q_cur[q_idx].contiguous()
    k_sub = k_last.detach()[k_idx].contiguous()
    v_sub = v_last.detach()[k_idx].contiguous()

    use_varlen = (
        backend == "varlen"
        and q_cur.is_cuda
        and q_cur.dtype in (torch.bfloat16, torch.float16)
        and _have_varlen_aux()
    )
    if use_varlen:
        o_past, lse_past = _PastAttnWithLSE.apply(
            q_sub, k_sub, v_sub, cu_sub_t, max_sub, float(scale), h != kv
        )
    else:
        o_past, lse_past = _past_attn_sdpa_math(q_sub, k_sub, v_sub, cu_sub_l, float(scale))

    # Exact online-softmax merge of strictly-past (o_past, lse_past) with current self-key (k_cur, v_cur)
    s_self = (q_sub.float() * k_cur_h[q_idx].float()).sum(dim=-1) * float(scale)  # [N_sub, H]
    w_past = torch.sigmoid(lse_past.float() - s_self)[..., None]                  # [N_sub, H, 1]
    o_merged = (w_past * o_past.float() + (1.0 - w_past) * v_cur_h[q_idx].float()).to(q_cur.dtype)

    out = v_cur_h.to(q_cur.dtype).clone()
    out[q_idx] = o_merged
    return out


# ==============================================================================
# Lesson 5b: Lossless Self-Speculative Decoding (T=1 draft -> T=k parallel verify)
# ==============================================================================
@torch.no_grad()
def self_speculative_decode(
    model,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 32,
    draft_len: int = 4,
    T_draft: int = 1,
    T_verify: int = 4,
    temperature: float = 0.0,
    use_last_kv: bool = True,
    generator: torch.Generator | None = None,
) -> dict:
    """Exact lossless Self-Speculative Decoding using the SAME Two-Clock Looped checkpoint:
      1. Draft `draft_len` tokens sequentially at `T_draft` (default 1).
      2. Verify all `draft_len` tokens in ONE parallel forward pass at `T_verify` (default 4).
      3. Accept/reject via exact Leviathan et al. / Dory 2.0 rejection sampling so the output
         token distribution is mathematically identical to running `T_verify` directly.

    Returns dict with `tokens` (1D LongTensor), `accepted_drafts`, `proposed_drafts`,
    `verify_passes`, `accept_rate`, and `tokens_per_verify`.
    """
    dev = prompt_ids.device
    seq = prompt_ids.reshape(-1).clone()
    gamma = max(1, int(draft_len))
    prev_override = getattr(model, "_tc_loop_override", None)
    prev_llkv = getattr(model, "_tc_last_kv_override", None)

    def _next_probs(ids_1d: torch.Tensor, t_steps: int, last_k: int) -> torch.Tensor:
        model.set_tc_loop_steps(t_steps)
        if hasattr(model, "set_tc_last_kv"):
            model.set_tc_last_kv(use_last_kv if t_steps > 1 else False)
        cu = torch.tensor([0, ids_1d.numel()], device=dev, dtype=torch.int32)
        out = model(ids_1d, cu, max_seqlen=int(ids_1d.numel()))
        h_tail = out.hidden[-last_k:]  # [last_k, d]
        logits = F.linear(h_tail.float(), model.output_weight.float(),
                          None if model.logit_bias() is None else model.logit_bias().float())
        if temperature <= 0.0:
            return logits  # caller uses argmax directly
        return F.softmax(logits / float(temperature), dim=-1)

    generated = 0
    proposed_drafts = 0
    accepted_drafts = 0
    verify_passes = 0

    try:
        while generated < max_new_tokens:
            k_step = min(gamma, max_new_tokens - generated)
            draft_toks = []
            draft_probs = []
            cur = seq
            for _ in range(k_step):
                p_d = _next_probs(cur, T_draft, last_k=1)[0]
                if temperature <= 0.0:
                    tok = int(p_d.argmax().item())
                    draft_probs.append(None)
                else:
                    tok = int(torch.multinomial(p_d, 1, generator=generator).item())
                    draft_probs.append(p_d)
                draft_toks.append(tok)
                cur = torch.cat([cur, torch.tensor([tok], device=dev, dtype=seq.dtype)], dim=0)

            proposed_drafts += k_step
            verify_passes += 1

            # Parallel verify: feed [seq, draft_0, ..., draft_{k-1}] -> read logits at positions
            # [len(seq)-1, ..., len(seq)+k-1] (k+1 distributions: k verify + 1 bonus!)
            v_all = _next_probs(cur, T_verify, last_k=k_step + 1)

            n_acc = 0
            bonus_tok: int | None = None
            for j in range(k_step):
                d_tok = draft_toks[j]
                if temperature <= 0.0:
                    v_tok = int(v_all[j].argmax().item())
                    if v_tok == d_tok:
                        n_acc += 1
                    else:
                        bonus_tok = v_tok
                        break
                else:
                    p_v = v_all[j]
                    p_q = draft_probs[j]
                    ratio = float((p_v[d_tok] / p_q[d_tok].clamp(min=1e-12)).clamp(max=1.0).item())
                    u = float(torch.rand((), device=dev, generator=generator).item())
                    if u <= ratio:
                        n_acc += 1
                    else:
                        resid = (p_v - p_q).clamp(min=0.0)
                        s_r = resid.sum()
                        probs_corr = resid / s_r if float(s_r.item()) > 1e-12 else p_v
                        bonus_tok = int(torch.multinomial(probs_corr, 1, generator=generator).item())
                        break

            accepted_drafts += n_acc
            emitted = list(draft_toks[:n_acc])
            if bonus_tok is not None:
                emitted.append(bonus_tok)
            elif generated + n_acc < max_new_tokens:
                # All k_step drafts accepted: sample/take the bonus token from position k_step
                if temperature <= 0.0:
                    emitted.append(int(v_all[k_step].argmax().item()))
                else:
                    emitted.append(int(torch.multinomial(v_all[k_step], 1, generator=generator).item()))

            emitted = emitted[: max_new_tokens - generated]
            seq = torch.cat([seq, torch.tensor(emitted, device=dev, dtype=seq.dtype)], dim=0)
            generated += len(emitted)
    finally:
        model.set_tc_loop_steps(prev_override)
        if hasattr(model, "set_tc_last_kv"):
            model.set_tc_last_kv(prev_llkv)

    return {
        "tokens": seq,
        "generated": generated,
        "proposed_drafts": proposed_drafts,
        "accepted_drafts": accepted_drafts,
        "verify_passes": verify_passes,
        "accept_rate": float(accepted_drafts / max(1, proposed_drafts)),
        "tokens_per_verify": float(generated / max(1, verify_passes)),
    }


@torch.no_grad()
def eval_self_spec_agreement(
    model,
    batches: list[dict],
    T_verify: int = 4,
    draft_len: int = 4,
    ce_chunk: int = 4096,
    use_last_kv_verify: bool = False,
) -> dict:
    """Measure exact held-out self-speculative acceptance probability alpha_{1->T} and
    greedy top-1 match rate between T=1 and T=T_verify without materializing [N, V] fp32 tensors.

    Exact theoretical acceptance rate (Leviathan et al. 2023):
      alpha = E[ sum_v min(p^(1)(v), p^(T)(v)) ] = 1 - E[ TV(p^(1), p^(T)) ]
    Expected tokens emitted per verify pass at draft length gamma:
      E[tau] = (1 - alpha^(gamma + 1)) / (1 - alpha)
    """
    prev_override = getattr(model, "_tc_loop_override", None)
    prev_llkv = getattr(model, "_tc_last_kv_override", None)
    alpha_sum = 0.0
    greedy_sum = 0.0
    kl_sum = 0.0
    n_tok = 0
    w = model.output_weight
    b = model.logit_bias()

    try:
        for batch in batches:
            ids = batch["input_ids"]
            cu = batch["cu_seqlens"]
            labels = batch["labels"]
            ig = batch.get("input_gaps")
            tg = batch.get("target_gaps")
            max_sl = int(batch["max_seqlen"])

            model.set_tc_loop_steps(1)
            if hasattr(model, "set_tc_last_kv"):
                model.set_tc_last_kv(False)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
                h1 = model(ids, cu, max_seqlen=max_sl, input_gaps=ig, target_gaps=tg).hidden

            model.set_tc_loop_steps(int(T_verify))
            if hasattr(model, "set_tc_last_kv"):
                model.set_tc_last_kv(bool(use_last_kv_verify))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
                ht = model(ids, cu, max_seqlen=max_sl, input_gaps=ig, target_gaps=tg).hidden

            valid = labels.reshape(-1) != -100
            n = int(h1.shape[0])
            for a in range(0, n, ce_chunk):
                e = min(n, a + ce_chunk)
                vm = valid[a:e]
                if not vm.any():
                    continue
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
                    h1_c = h1[a:e][vm] if ids.is_cuda else h1[a:e][vm].to(w.dtype)
                    ht_c = ht[a:e][vm] if ids.is_cuda else ht[a:e][vm].to(w.dtype)
                    b_c = b if (b is None or ids.is_cuda) else b.to(w.dtype)
                    l1 = F.linear(h1_c, w, b_c).float()
                    lt = F.linear(ht_c, w, b_c).float()
                lp1 = F.log_softmax(l1, dim=-1)
                lpt = F.log_softmax(lt, dim=-1)
                p1 = lp1.exp()
                pt = lpt.exp()
                alpha_sum += float(torch.minimum(p1, pt).sum(dim=-1).sum().item())
                greedy_sum += float((l1.argmax(dim=-1) == lt.argmax(dim=-1)).float().sum().item())
                kl_sum += float((pt * (lpt - lp1)).sum(dim=-1).sum().item())
                n_tok += int(vm.sum().item())
    finally:
        model.set_tc_loop_steps(prev_override)
        if hasattr(model, "set_tc_last_kv"):
            model.set_tc_last_kv(prev_llkv)

    alpha = alpha_sum / max(1, n_tok)
    g = int(draft_len)
    if abs(1.0 - alpha) < 1e-6:
        exp_tok = float(g + 1)
    else:
        exp_tok = float((1.0 - (alpha ** (g + 1))) / (1.0 - alpha))
    return {
        "T_verify": int(T_verify),
        "use_last_kv": bool(use_last_kv_verify),
        "n_tokens": int(n_tok),
        "accept_prob": round(alpha, 6),
        "greedy_match": round(greedy_sum / max(1, n_tok), 6),
        "kl_T_to_1": round(kl_sum / max(1, n_tok), 6),
        "expected_tok_per_verify_g4": round(exp_tok, 4),
    }
