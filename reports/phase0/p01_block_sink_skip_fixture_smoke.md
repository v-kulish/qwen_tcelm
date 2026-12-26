# P0.1 — Block Skip (Full vs. Attention vs. MLP) & Sink-Head Ablation (`fixture_smoke`)

- **Commit:** `87fcd6ea1c131b38ae795661d49126f910ea5ff8` | **Docs:** 12 (4/set × 3 genres, max_len=256) | **Runtime:** 9.2s
- **Baseline bpb:** pooled `3.87184` (`en_parl`=3.71676, `sv_parl`=4.15900, `web25`=3.76870)

## Sink-Head Ablation (258 P11 Sink Heads vs. Matched Random Non-Sink Heads)

| Target | Mode | Pooled Δbpb | 95% CI | `en_parl` Δbpb | `sv_parl` Δbpb | `web25` Δbpb |
|---|---|---:|---|---:|---:|---:|
| **258 Sink Heads** | `zero` | **+0.00353** | [+0.00201, +0.00506] | +0.00373 | +0.00615 | +0.00096 |
| Matched Random (mean 1d) | `zero` | -0.00076 | range [-0.00076, -0.00076] | -0.00074 | +0.00034 | -0.00176 |
| **258 Sink Heads** | `mean` | **+0.00053** | [-0.00003, +0.00101] | +0.00110 | +0.00044 | +0.00005 |
| Matched Random (mean 1d) | `mean` | -0.00018 | range [-0.00018, -0.00018] | -0.00097 | -0.00021 | +0.00066 |
| **258 Sink Heads** | `mask_pos0` | **+0.00002** | [-0.00002, +0.00006] | -0.00004 | +0.00006 | +0.00004 |
| Matched Random (mean 1d) | `mask_pos0` | +0.00003 | range [+0.00003, +0.00003] | +0.00005 | -0.00000 | +0.00005 |

## Per-Block Skip Δbpb & Logit Lens

| Block `b` | Full Δbpb | Attn Δbpb | MLP Δbpb | MLP / Attn Ratio | Logit Lens bpb (`state b+1`) |
|---:|---:|---:|---:|---:|---:|
|  0 | -0.00481 | -0.00434 | +0.00064 |  0.15× | 3.8679 |
|  1 | +0.00578 | +0.00609 | -0.00032 | -0.05× | 3.8704 |
| 17 | -0.00008 | +0.00011 | -0.00019 | -1.70× | 3.8672 |
| 18 | -0.00110 | -0.00120 | +0.00014 |  0.11× | 3.8681 |
| 35 | -0.00116 | -0.00109 | -0.00001 | -0.01× | 3.8718 |
