# P0.4 — Held Middle: Full-Block vs. Attention-Only vs. Chunk-Averaged (`fixture_smoke`)

- **Primary band:** `[13, 21]` | **Baseline bpb:** `3.87184` | **Runtime:** 6.3s
- **K=4 Attention-Only / Full-Block Δbpb Ratio:** zero-shot `0.632×`, dev-recalibrated `nan×`
- **Preregistered `TC-H3` Recommendation:** **`add_local_swa_in_D`**

## Primary Band Zero-Shot Δbpb Across K & Modes

| K | `hold_full` Δbpb | `hold_attn_only` Δbpb | `shift_avg_full` Δbpb | `shift_avg_attn` Δbpb | Attn/Full Ratio |
|---:|---:|---:|---:|---:|---:|
|  2 | +0.00010 | +0.00006 | +0.00035 | +0.00004 | 0.622× |
|  4 | +0.00020 | +0.00013 | +0.00025 | -0.00006 | 0.632× |

## Dev-Recalibrated K=4 (Low-Rank Residual Adapter at `b_hi+1`)

| Mode | Zero-Shot Δbpb | Recalibrated Δbpb | Recal Copy>128 Δbpb | Recal NonCopy Δbpb |
|---|---:|---:|---:|---:|
| `hold_full` | +0.00020 | **-0.01009** | +0.02990 | -0.01009 |
| `hold_attn_only` | +0.00013 | **-0.00958** | +0.02511 | -0.00957 |
| `shift_avg_attn` | -0.00006 | **-0.00933** | +0.03074 | -0.00928 |
