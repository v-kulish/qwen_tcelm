"""Parameter and FLOP accounting (TASK 10.5) and MFU estimates."""
from __future__ import annotations

import torch.nn as nn

# Dense BF16 tensor-core peak used as the MFU denominator. GB10: measured cuBLAS peak on this
# machine (82 TFLOPS, 8192^3 GEMM; see reports/systems.md) because no official dense-BF16 figure is
# published. Others: vendor dense (no sparsity) figures.
PEAK_BF16_FLOPS = {
    "NVIDIA GB10": 82e12,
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


def model_flops_per_token(model: nn.Module, seq_len: int, mean_ctx: float | None = None) -> dict:
    """Training FLOPs/token = 3 x forward. Forward: 2 x (all matmul weights incl. the tied output
    head) + attention scores/values + DeltaNet chunked recurrence.

    mean_ctx: mean number of visible keys per query under document masking (defaults to the
    no-document-mask causal value (seq_len+1)/2, an upper bound)."""
    cfg = model.cfg
    matmul = 0
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            if n.startswith("mtp"):
                continue
            matmul += m.weight.numel()
    matmul += cfg.vocab_size * cfg.d_model  # output head (tied with the embedding)
    ctx = (seq_len + 1) / 2 if mean_ctx is None else mean_ctx
    types = cfg.layer_types()
    n_attn, n_dn = types.count("full"), types.count("linear")
    attn_fwd = n_attn * 4 * cfg.n_heads * cfg.head_dim * ctx
    C = 64  # fla chunk size
    hv, dk, dv = cfg.dn_num_v_heads, cfg.dn_head_k_dim, cfg.dn_head_v_dim
    dn_fwd = n_dn * hv * (6 * dk * dv + 4 * C * (dk + dv))
    fwd = 2 * matmul + attn_fwd + dn_fwd
    return {"matmul_params": matmul, "fwd_flops_per_token": fwd, "train_flops_per_token": 3 * fwd,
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
