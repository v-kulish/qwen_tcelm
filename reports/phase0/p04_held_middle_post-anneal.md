# P0.4 — Held Middle: Full-Block vs. Attention-Only vs. Chunk-Averaged (`post-anneal`)

- **Primary band:** `[15, 23]` | **Baseline bpb:** `0.62268` | **Runtime:** 897.9s
- **K=4 Attention-Only / Full-Block Δbpb Ratio:** zero-shot `0.043×`, dev-recalibrated `0.094×`
- **Preregistered `TC-H3` Recommendation:** **`chunk4_attn_plus_pertoken_mlps`**

## Primary Band Zero-Shot Δbpb Across K & Modes

| K | `hold_full` Δbpb | `hold_attn_only` Δbpb | `shift_avg_full` Δbpb | `shift_avg_attn` Δbpb | Attn/Full Ratio |
|---:|---:|---:|---:|---:|---:|
|  2 | +1.22846 | +0.02741 | +2.08022 | +0.10723 | 0.022× |
|  4 | +2.08107 | +0.08988 | +1.87292 | +0.15768 | 0.043× |
|  8 | +2.59880 | +0.16691 | +1.72705 | +0.19792 | 0.064× |
| 16 | +2.89092 | +0.23559 | +1.61441 | +0.21988 | 0.081× |

## Dev-Recalibrated K=4 (Low-Rank Residual Adapter at `b_hi+1`)

| Mode | Zero-Shot Δbpb | Recalibrated Δbpb | Recal Copy>128 Δbpb | Recal NonCopy Δbpb |
|---|---:|---:|---:|---:|
| `hold_full` | +2.08107 | **+0.95663** | +1.39693 | +0.95477 |
| `hold_attn_only` | +0.08988 | **+0.09008** | +0.09468 | +0.09322 |
| `shift_avg_attn` | +0.15768 | **+0.14153** | +0.13272 | +0.14468 |
