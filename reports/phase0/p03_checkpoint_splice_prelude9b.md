# P0.3 — Checkpoint Splice (`2.6T` & `pre-anneal` → `post-anneal`, `prelude9b`)

- **Native test bpb:** `post-anneal`=0.63826, `pre-anneal`=0.67576 (decay gain=+0.03750), `2.6T`=0.68401 | **Runtime:** 1961.0s
- **Preregistered Decision (`L_E`, cost < 15% of decay gap under Procrustes):** **`L_E = None / 36`**

## Forward Splice: `pre-anneal` (0..k-1) → `post-anneal` (k..35) [Δbpb vs. `post-anneal`]

| Cut `k` | `none` | `Procrustes` | `Linear (Ridge)` | `MLP (Output-Aligned)` | `% of Decay Gap (Proc)` |
|---:|---:|---:|---:|---:|---:|
|  4 | +0.40134 | +0.57439 | +0.06077 | +0.33064 | 1531.5% |
|  8 | +0.18481 | +0.51296 | +0.03242 | +0.15749 | 1367.7% |
| 12 | +0.15778 | +0.45798 | +0.07709 | +0.10149 | 1221.1% |
| 16 | +0.19903 | +0.58518 | +0.08295 | +0.10814 | 1560.3% |
| 18 | +0.20808 | +0.52672 | +0.05471 | +0.09821 | 1404.4% |
| 24 | +0.30818 | +0.41185 | +0.07016 | +0.19579 | 1098.1% |
| 27 | +0.35883 | +0.40498 | +0.07590 | +0.16848 | 1079.8% |
| 30 | +0.36381 | +0.36012 | +0.08571 | +0.13861 | 960.2% |

## Forward Splice: `2.6T` (0..k-1) → `post-anneal` (k..35) [Δbpb vs. `post-anneal`]

| Cut `k` | `none` | `Procrustes` | `Linear (Ridge)` | `MLP (Output-Aligned)` |
|---:|---:|---:|---:|---:|
|  4 | +2.62858 | +2.64362 | +0.23147 | +0.14617 |
|  8 | +2.67048 | +2.78563 | +0.37136 | +0.39523 |
| 12 | +3.73116 | +2.83652 | +0.25579 | +0.26015 |
| 16 | +4.75585 | +2.79453 | +0.19671 | +0.28411 |
| 18 | +4.00218 | +2.80497 | +0.05713 | +0.22051 |
| 24 | +1.20215 | +0.99489 | +0.10453 | +0.22281 |
| 27 | +1.03010 | +0.53034 | +0.11701 | +0.21534 |
| 30 | +0.98349 | +0.40688 | +0.14526 | +0.18894 |

## Controls: Reverse Splice (`post`→`pre`), Embedding-Source (`post-emb`→`pre`→`post`) & Self-Stitch

| Control | Cut `k` | `none` Δbpb | `Procrustes` Δbpb | `Linear` Δbpb |
|---|---:|---:|---:|---:|
| Reverse `post→pre` (vs `pre`) | 12 | +0.35063 | +2.22811 | +0.02010 |
| Reverse `post→pre` (vs `pre`) | 18 | +0.28511 | +1.20709 | +0.00407 |
| Reverse `post→pre` (vs `pre`) | 24 | +0.16498 | +0.56955 | +0.03407 |
| Reverse `post→pre` (vs `pre`) | 30 | +0.23146 | +0.63830 | +0.02581 |
| Emb-ctrl `post-emb→pre→post` (vs `post`) |  8 | +0.31434 | +1.24326 | +0.91407 |
| Emb-ctrl `post-emb→pre→post` (vs `post`) | 12 | +0.26641 | +1.25426 | +0.79368 |
| Emb-ctrl `post-emb→pre→post` (vs `post`) | 18 | +0.30041 | +1.21768 | +0.23641 |
| Self-stitch `post→post` (vs `post`) |  8 | +0.00000 | -0.00002 | -0.00017 |
| Self-stitch `post→post` (vs `post`) | 27 | +0.00000 | +0.00001 | -0.00002 |
