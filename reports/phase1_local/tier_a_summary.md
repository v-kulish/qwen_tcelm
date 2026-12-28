# Phase 1 Tier A Summary — All 8 × 280M Smokes (100 Steps / 104.9M Tokens on DGX Spark)

All 8/8 architectures completed cleanly with finite gradients, zero NaN/Inf, and **8/8 `M14` HF-export reload PASS** (`logit_cos >= 0.999998`, `nll_diff <= 0.000102`).

| Arm | `val_fwe_small` (bpb) | `Δbpb vs B1` | Spark `tok/s` (`vs B1`) | VRAM | Params | GFLOP/tok | Cache@4k | EffKV | `M14` Reload |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `tc_h2` | **1.76193** | `-0.05174` | 24,598 (`+17.9%`) | 17.2 GB | 262.97M | 1.468 | 20.66 MB | 4.0 | PASS (`0.999998`) |
| `b2` | **1.77789** | `-0.03578` | 19,332 (`-7.3%`) | 19.9 GB | 273.12M | 1.700 | 8.28 MB | 0.0 | PASS (`0.999998`) |
| `lz_pre` | **1.78987** | `-0.02380` | 16,946 (`-18.8%`) | 21.6 GB | 268.60M | 1.750 | 22.21 MB | 4.0 | PASS (`0.999998`) |
| `tc_h1` | **1.80061** | `-0.01306` | 24,685 (`+18.3%`) | 17.4 GB | 270.31M | 1.479 | 20.66 MB | 4.0 | PASS (`0.999998`) |
| `b1` | **1.81367** | `+0.00000` | 20,862 (`+0.0%`) | 19.3 GB | 266.72M | 1.747 | 22.21 MB | 4.0 | PASS (`0.999998`) |
| `tc_h3` | **1.82327** | `+0.00960` | 21,882 (`+4.9%`) | 18.8 GB | 266.15M | 1.628 | 20.66 MB | 4.0 | PASS (`0.999998`) |
| `tc_c1` | **1.82536** | `+0.01169` | 21,657 (`+3.8%`) | 19.8 GB | 266.15M | 1.628 | 20.66 MB | 4.0 | PASS (`0.999998`) |
| `b0` | **2.01760** | `+0.20393` | 27,150 (`+30.1%`) | 17.6 GB | 247.50M | 1.888 | 64.00 MB | 16.0 | PASS (`0.999999`) |

## Key Takeaways & Promotions to NAISS Hopper `280M × 6B`
- **`tc_h2` (`h2_mean`, full chunk-4 R on L7–10) is #1 at 105M tokens (`1.76193 bpb`, `-0.05174` vs `b1`, `+17.9%` faster, `1.468 GFLOP/tok` = `-16.0%` vs `b1`, `EffKV=4.0`)** — promoted to Stage H1 alongside `tc_h1` (`1.80061 bpb`, `-0.01306` vs `b1`, `+18.3%` faster), `tc_h3`, and `tc_c1`.
- **`lz_pre` (`n4_c2_M512` + INT-AppF scaled `HashMeanEPHN`, commit `7de2919`) is #3 overall (`1.78987 bpb`, `-0.02380` vs `b1`)** with exact lossless UTF-8 bpb accounting verified (`compute_loss` divides by `plan.n_valid_base`). Promoted to Stage H1.
- **`tc_c1` (`SIGReg+Curv` `D-062`)** ran cleanly (`1.82536 bpb`, `+0.00209` vs `tc_h3`); full 300-step `cal_280m_tc_c1` shifted to Hopper H200 Stage H0 (~10x faster than Spark).
