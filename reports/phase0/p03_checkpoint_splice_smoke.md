# P0.3 — Checkpoint Splice (`2.6T` & `pre-anneal` → `post-anneal`, `smoke`)

- **Native test bpb:** `post-anneal`=3.84069, `pre-anneal`=3.84069 (decay gain=+0.00000), `2.6T`=3.84069 | **Runtime:** 16.0s
- **Preregistered Decision (`L_E`, cost < 15% of decay gap under Procrustes):** **`L_E = None / 36`**

## Forward Splice: `pre-anneal` (0..k-1) → `post-anneal` (k..35) [Δbpb vs. `post-anneal`]

| Cut `k` | `none` | `Procrustes` | `Linear (Ridge)` | `MLP (Output-Aligned)` | `% of Decay Gap (Proc)` |
|---:|---:|---:|---:|---:|---:|
|  4 | +0.00000 | -0.00000 | -0.00002 | -0.00454 | -391.0% |
| 12 | +0.00000 | -0.00001 | -0.00003 | -0.00198 | -956.7% |
| 18 | +0.00000 | -0.00001 | -0.00001 | -0.00141 | -1379.7% |
| 27 | +0.00000 | -0.00000 | -0.00002 | -0.00118 | -425.5% |

## Forward Splice: `2.6T` (0..k-1) → `post-anneal` (k..35) [Δbpb vs. `post-anneal`]

| Cut `k` | `none` | `Procrustes` | `Linear (Ridge)` | `MLP (Output-Aligned)` |
|---:|---:|---:|---:|---:|
|  4 | +0.00000 | -0.00000 | -0.00002 | -0.00457 |
| 12 | +0.00000 | -0.00001 | -0.00003 | -0.00198 |
| 18 | +0.00000 | -0.00001 | -0.00001 | -0.00136 |
| 27 | +0.00000 | -0.00000 | -0.00002 | -0.00119 |

## Controls: Reverse Splice (`post`→`pre`), Embedding-Source (`post-emb`→`pre`→`post`) & Self-Stitch

| Control | Cut `k` | `none` Δbpb | `Procrustes` Δbpb | `Linear` Δbpb |
|---|---:|---:|---:|---:|
| Reverse `post→pre` (vs `pre`) | 12 | +0.00000 | -0.00001 | -0.00003 |
| Reverse `post→pre` (vs `pre`) | 18 | +0.00000 | -0.00001 | -0.00001 |
| Emb-ctrl `post-emb→pre→post` (vs `post`) | 12 | +0.00000 | -0.00001 | -0.00003 |
| Emb-ctrl `post-emb→pre→post` (vs `post`) | 18 | +0.00000 | -0.00001 | -0.00001 |
| Self-stitch `post→post` (vs `post`) | 12 | +0.00000 | -0.00001 | -0.00003 |
| Self-stitch `post→post` (vs `post`) | 18 | +0.00000 | -0.00001 | -0.00001 |
