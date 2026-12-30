"""Parameter and FLOP accounting (TASK 10.5) and MFU estimates."""
from __future__ import annotations

import torch.nn as nn

# Dense BF16 tensor-core peak used as the MFU denominator. GB10: measured cuBLAS peak on this
# machine (82 TFLOPS, 8192^3 GEMM; see reports/systems.md) because no official dense-BF16 figure is
# published. Others: vendor dense (no sparsity) figures.
PEAK_BF16_FLOPS = {
    "NVIDIA GB10": 82e12,
    "NVIDIA H200": 989e12,
    "NVIDIA H100 80GB HBM3": 989e12,
    "NVIDIA H100": 989e12,
    "NVIDIA H100 PCIe": 756e12,
    "NVIDIA GeForce RTX 5090": 209.5e12,
    "NVIDIA A100-SXM4-80GB": 312e12,
}


def peak_flops(device_name: str) -> float:
    """The longest matching name prefix (audit item 1a: "NVIDIA H100 PCIe" used to match "NVIDIA H100", the SXM value;
    every device the runs used so far, "NVIDIA GB10" and "NVIDIA H100 80GB HBM3", resolves as before)."""
    keys = [k for k in PEAK_BF16_FLOPS if device_name.startswith(k)]
    return PEAK_BF16_FLOPS[max(keys, key=len)] if keys else float("nan")


def stream_mean_ctx(source, seq_ids) -> float:
    """Mean number of visible keys per query under document masking over the given training sequences: a document
    segment of L tokens in a sequence contributes L (L + 1) / 2 key visits over its L queries (audit item 1b)."""
    import numpy as np

    visits, queries = 0.0, 0
    for i in seq_ids:
        _, cu = source.sequence(int(i))
        L = np.diff(cu).astype(np.float64)
        visits += float((L * (L + 1) / 2).sum())
        queries += int(L.sum())
    return visits / max(queries, 1)


def _tc_layer_stride(tc, li: int) -> float:
    if tc.mode == "h3_pyramid":
        return float(tc.pyramid_strides[li - tc.b_lo])
    if tc.mode == "h3_dynamic":
        return float(tc.dyn_target_stride)
    return float(tc.stride)


def _tc_mean_loops(tc) -> float:
    if int(getattr(tc, "loop_max_steps", 1)) <= 1:
        return 1.0
    opts = list(getattr(tc, "loop_train_steps", [1]) or [1])
    m_un = sum(float(v) for v in opts) / max(1, len(opts))
    wf = min(1.0, max(0.0, float(getattr(tc, "loop_t1_warmup_frac", 0.0))))
    return wf * 1.0 + (1.0 - wf) * m_un


def model_flops_per_token(model: nn.Module, seq_len: int, mean_ctx: float | None = None) -> dict:
    """Training FLOPs/token = 3 x forward. Forward: 2 x (all matmul weights incl. the tied output
    head) + attention scores/values + DeltaNet chunked recurrence.

    mean_ctx: mean number of visible keys per query under document masking (defaults to the
    no-document-mask causal value (seq_len+1)/2, an upper bound)."""
    cfg = model.cfg
    tc = getattr(cfg, "two_clock", None)
    tc_on = bool(tc and tc.enabled)
    tc_dual_modes = ("h3_dual", "h3_pyramid", "h3_dynamic")
    mean_loops = _tc_mean_loops(tc) if tc_on else 1.0
    matmul = 0.0
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            if n.startswith(("mtp", "lz_pre")):
                continue
            w = float(m.weight.numel())
            if tc_on:
                if n.startswith("two_clock."):
                    w = w / tc.stride
                elif n.startswith("tc_loop."):
                    # Only legacy v3 delta_in/delta_out run per chunk per thinking pass ((mean_loops - 1) / stride).
                    # All conditioning projections (v2 step_proj, v3 cond/film/final_bc, v4 cond/layer_step_proj)
                    # run once per loop on a single 1D vector (divided by seq_len).
                    s_loop = max(1.0, _tc_layer_stride(tc, tc.b_lo))
                    if ".delta_" in n or "delta_in" in n or "delta_out" in n:
                        w = w * max(0.0, mean_loops - 1.0) / s_loop
                    else:
                        w = w * mean_loops / max(1.0, float(seq_len))
                elif n.startswith("layers."):
                    parts = n.split(".")
                    li = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else -1
                    if tc.b_lo <= li <= tc.b_hi:
                        s_l = _tc_layer_stride(tc, li)
                        if tc.mode in tc_dual_modes:
                            if ".c_in_proj" in n:
                                w = w / s_l
                            elif ".mlp." not in n:
                                w = w * mean_loops / s_l
                            elif mean_loops > 1.0 and (
                                getattr(tc, "loop_version", "v2") != "v4" or bool(getattr(tc, "loop_think_mlp", False))
                            ):
                                # Legacy v2/v3 (or v4 with loop_think_mlp=True): extra T-1 passes run MLP at chunk rate 1/s_l
                                w = w * (1.0 + (mean_loops - 1.0) / s_l)
                        else:  # h1_concat / h2_mean: entire R layer runs at 1/K rate
                            w = w / s_l
            matmul += w
    matmul += cfg.vocab_size * cfg.d_model  # output head (tied with the embedding)
    ctx = (seq_len + 1) / 2 if mean_ctx is None else mean_ctx
    types = cfg.layer_types()
    if tc_on:
        r_set = set(range(tc.b_lo, tc.b_hi + 1))
        n_attn_tok = sum(1 for i, t in enumerate(types) if t == "full" and i not in r_set)
        if tc.mode in tc_dual_modes:
            chunk_attn_factor = sum(mean_loops / (_tc_layer_stride(tc, i) ** 2) for i in r_set)
            n_dn_tok = sum(1 for i, t in enumerate(types) if t == "linear" and i not in r_set)
            n_dn_chunk = 0.0
        else:  # h1_concat / h2_mean: R layers follow layer_types at 1/K chunk rate
            chunk_attn_factor = sum(1.0 / (_tc_layer_stride(tc, i) ** 2) for i in r_set if types[i] == "full")
            n_dn_tok = sum(1 for i, t in enumerate(types) if t == "linear" and i not in r_set)
            n_dn_chunk = sum(1.0 / _tc_layer_stride(tc, i) for i in r_set if types[i] == "linear")
        attn_fwd = (n_attn_tok + chunk_attn_factor) * 4 * cfg.n_heads * cfg.head_dim * ctx
        n_dn_eff = n_dn_tok + n_dn_chunk
    else:
        n_attn, n_dn_eff = types.count("full"), float(types.count("linear"))
        attn_fwd = n_attn * 4 * cfg.n_heads * cfg.head_dim * ctx
    C = 64  # fla chunk size
    hv, dk, dv = cfg.dn_num_v_heads, cfg.dn_head_k_dim, cfg.dn_head_v_dim
    dn_fwd = n_dn_eff * hv * (6 * dk * dv + 4 * C * (dk + dv))
    fwd = 2 * matmul + attn_fwd + dn_fwd
    lz = getattr(cfg, "lz_pre", None)
    if lz is not None and lz.enabled:
        # Charge HashMeanEPHN (~0.18 uniq macros/tok) + local dictionary logits (cap_M/2 mean active) to FLOPs_total
        ephn_mat = sum(m.weight.numel() for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith("lz_pre."))
        lz_fwd = 2.0 * (0.18 * ephn_mat + 0.5 * lz.cap_M * cfg.d_model)
        fwd = fwd + lz_fwd
    return {"matmul_params": int(round(matmul)) if not tc_on else matmul,
            "fwd_flops_per_token": fwd, "train_flops_per_token": 3 * fwd,
            "attn_mean_ctx": ctx, "attention_share": attn_fwd / fwd, "deltanet_share": dn_fwd / fwd}


def accounting_report(model: nn.Module, seq_len: int, aux_registry=None, target_provider=None,
                      mean_ctx: float | None = None) -> dict:
    base = model_flops_per_token(model, seq_len, mean_ctx)
    total_params = sum(p.numel() for p in model.parameters())
    mtp_params = sum(p.numel() for p in model.mtp.parameters()) if getattr(model, "mtp", None) is not None else 0
    aux_params = aux_registry.n_params() if aux_registry is not None else 0
    aux_flops = aux_registry.flops_per_token() if aux_registry is not None else 0.0
    mtp_flops = 0.0
    if mtp_params:
        mtp_mat = sum(m.weight.numel() for m in model.mtp.modules() if isinstance(m, nn.Linear))
        mtp_flops = 3 * (2 * (mtp_mat + model.cfg.vocab_size * model.cfg.d_model))
    teacher = target_provider.flops_per_token() if target_provider is not None else 0.0
    return {
        "total_params": total_params + aux_params,
        "backbone_params": total_params - mtp_params,
        "embedding_params": model.embed_tokens.weight.numel(),
        "aux_params": aux_params + mtp_params,
        "train_flops_per_token_backbone": base["train_flops_per_token"],
        "train_flops_per_token_aux": aux_flops + mtp_flops,
        "flops_per_token_teacher": teacher,
        "train_flops_per_token_total": base["train_flops_per_token"] + aux_flops + mtp_flops + teacher,
        "detail": base,
    }


def staged_flops_factor(model: nn.Module, seq_len: int, freeze_layers: int, mean_ctx: float | None = None) -> dict:
    """Exact training FLOPs multiplier when bottom `0..freeze_layers-1` run in no_grad (1x fwd, 0x bwd)
    while layers `freeze_layers..L-1`, adapter, and lm_head run full 3x (1x fwd + 2x bwd)."""
    cfg = model.cfg
    base = model_flops_per_token(model, seq_len, mean_ctx)
    fwd_total = base["fwd_flops_per_token"]
    ctx = base["attn_mean_ctx"]
    types = cfg.layer_types()[:int(freeze_layers)]
    frozen_mat = sum(
        m.weight.numel()
        for li in range(int(freeze_layers))
        for m in model.layers[li].modules()
        if isinstance(m, nn.Linear)
    )
    n_attn, n_dn = types.count("full"), types.count("linear")
    attn_fwd = n_attn * 4 * cfg.n_heads * cfg.head_dim * ctx
    C = 64
    hv, dk, dv = cfg.dn_num_v_heads, cfg.dn_head_k_dim, cfg.dn_head_v_dim
    dn_fwd = n_dn * hv * (6 * dk * dv + 4 * C * (dk + dv))
    fwd_frozen = 2 * frozen_mat + attn_fwd + dn_fwd
    train_staged = fwd_total + 2.0 * max(0.0, fwd_total - fwd_frozen)
    return {
        "freeze_layers": int(freeze_layers),
        "fwd_frozen_share": fwd_frozen / max(fwd_total, 1.0),
        "train_flops_per_token_staged": train_staged,
        "train_flop_factor": train_staged / max(3.0 * fwd_total, 1.0),
    }


def kv_state_bytes(cfg, seq_len: int = 4096, dtype_bytes: int = 2) -> dict:
    """Analytical inference KV-cache + GDN recurrent state memory at context `seq_len` (3-budget ledger M1)."""
    types = cfg.layer_types()
    tc = getattr(cfg, "two_clock", None)
    tc_on = bool(tc and tc.enabled)
    r_set = set(range(tc.b_lo, tc.b_hi + 1)) if tc_on else set()
    n_attn_tok = sum(1 for i, t in enumerate(types) if t == "full" and i not in r_set)
    tc_dual_modes = ("h3_dual", "h3_pyramid", "h3_dynamic")
    if tc_on and tc.mode in tc_dual_modes:
        n_attn_chunk = len(r_set)
        chunk_kv_equiv = sum(1.0 / _tc_layer_stride(tc, i) for i in r_set)
        n_dn = sum(1 for i, t in enumerate(types) if t == "linear" and i not in r_set)
    elif tc_on:
        n_attn_chunk = sum(1 for i, t in enumerate(types) if t == "full" and i in r_set)
        chunk_kv_equiv = sum(1.0 / _tc_layer_stride(tc, i) for i in r_set if types[i] == "full")
        n_dn = sum(1 for t in types if t == "linear")
    else:
        n_attn_chunk = 0
        chunk_kv_equiv = 0.0
        n_dn = types.count("linear")

    # Full-rate KV: 2 (K,V) * n_kv_heads * head_dim * dtype_bytes per token per layer
    kv_per_tok_layer = 2 * cfg.n_kv_heads * cfg.head_dim * dtype_bytes
    eff_kv_layers = n_attn_tok + chunk_kv_equiv
    kv_bytes_per_tok = eff_kv_layers * kv_per_tok_layer
    kv_total_bytes = kv_bytes_per_tok * seq_len
    # GDN recurrent state (fp32): Hv * Dk * Dv * 4 + short conv buffer (conv_dim * (k-1) * dtype_bytes) per GDN layer
    conv_dim = 2 * cfg.dn_num_k_heads * cfg.dn_head_k_dim + cfg.dn_num_v_heads * cfg.dn_head_v_dim
    gdn_state_per_layer = cfg.dn_num_v_heads * cfg.dn_head_k_dim * cfg.dn_head_v_dim * 4 \
        + conv_dim * max(0, cfg.dn_conv_kernel - 1) * dtype_bytes
    gdn_total_bytes = n_dn * gdn_state_per_layer
    return {
        "seq_len": seq_len,
        "n_attn_tok_layers": n_attn_tok,
        "n_attn_chunk_layers": n_attn_chunk,
        "n_gdn_layers": n_dn,
        "eff_kv_layers": eff_kv_layers,
        "kv_bytes_per_token": kv_bytes_per_tok,
        "kv_total_mb": kv_total_bytes / (1024 ** 2),
        "gdn_state_mb": gdn_total_bytes / (1024 ** 2),
        "total_cache_mb": (kv_total_bytes + gdn_total_bytes) / (1024 ** 2),
        "total_cache_bytes_per_token_at_L": (kv_total_bytes + gdn_total_bytes) / max(1, seq_len),
    }
