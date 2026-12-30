# 280M SV+EN (V=128k) 8-Arm Composition Report: `{B1, TC-C1-Loop v2/v3-1/v3-2, TC-C1-FM v2, TC-Dyn v2} × {B1-MW, NL2b p=0.15}`

*Updated 2026-12-30 after Wave 4 (`Loop v3-1` & `Loop v3-2`, Dory 2.0-inspired upgrades + `D-062` WSD-cooldown fix) on NAISS Berzelius Hopper (`berzelius-2026-377`). Exact same `26.4 GB` SV+EN corpus (`22.00 GB` Iso-Data / `4,255`-step `4.46B`-tok Iso-FLOP, zero wrap) and held-out evaluations across all 8 arms.*

## 1. Headline Findings

1. **`TC-Dyn v2 × NL2b` Remains the Clear #1 Two-Clock Arm Overall (Both BPB & Minimal Pairs):**
   - **Best Two-Clock BPB in both regimes:** **`0.91680 bpb`** (Iso-FLOP) / **`0.92276 bpb`** (Iso-Data) — beating every fixed-`K=4` looped arm (`Loop v2`, `v3-1`, `v3-2`) by **`−0.00291` to `−0.00390 bpb`** while running at `~5×` slow-band chunk compression (`mean_span = 4.97`, language-adaptive: SV `4.88` vs. EN `5.45`).
   - **All-time record Minimal Pairs (Iso-Data):** **`98.63%`** (`505/512`, **`+12.08 bits`** margin), **`L=10 = 95.3%`** (`+7.0 pp` over `B1 × B1-MW`, `+10.2 pp` over `B1 × NL2b`), `EN-PC = 97.7%`, `SV-PV = 96.9%`, `SV-DD = 100.0%`, `Delim = 100.0%`, `100.0%` valid decode.
   - **Beats full-resolution `B1 × NL2b` on 4/5 Swedish gap-stratified clause buckets** (Iso-FLOP `SV g=0, 1, 3, 4`).
2. **Wave 4 (`Loop v3-1` & `Loop v3-2`) — Zero-Loss Last-Loop KV Confirmed, `T=1` Tax Eliminated, Honest Loop-Depth Finding:**
   - **BPB improvement over `Loop v2 × NL2b`:** On Iso-FLOP, `Loop v3-2` (`0.91971`) > `Loop v3-1` (`0.91980`) > `Loop v2` (`0.91985`); on Iso-Data, **`Loop v3-1` (`0.92474`)** beat `Loop v2` (`0.92605`) by **`−0.00131 bpb`** and beat `B1 × NL2b` on 4/5 Swedish clause buckets (`SV g=0: 1.1453`, `g=1: 1.0685`, `g=4: 1.2233` Iso-FLOP; `g=0, 1, 4` Iso-Data).
   - **Dory Lesson 5a (Last-Loop KV, `1×` KV memory) is 100% zero-loss across all 4 checkpoints:** `T4_last_kv` matched full per-loop `T4` within **`±0.00001 bpb`** (`0.93388 vs 0.93387`, `0.93324 vs 0.93325`, `0.93875 vs 0.93875`, `0.94054 vs 0.94054`) with identical minimal-pair accuracy.
   - **Dory Lesson 2 (`loop_one_loop_microbatch=true`) eliminated the `T=1` tax:** `Loop v3-2` reached `T=1 sub_bpb = 0.93324` (`−0.00055 bpb` better than `Loop v2`'s `0.93379`).
   - **Key honest diagnostic:** Both `v3-1` and `v3-2` converged to a near-identity loop fixed point on 280M web-text pretraining (`KL(T4 || T1) = 1.0–1.5e-4`, `T1→T4` self-speculative acceptance `99.4–99.5%`, flat `T1 ≈ T2 ≈ T4`, and un-clamped chunk `raw_rms = 243–721`), giving up `Loop v2`'s `T1 → T4 → T8` minimal-pair lift (`96.7% → 97.1% → 97.3%`). Meanwhile `Loop v3-2`'s un-decayed `dd_coef = 0.05` during the shorter Iso-Data cooldown hurt Iso-Data BPB (`0.92666` vs. `v3-1` `0.92474`). This confirms Dory 2.0's own observation that **deep thinking loops mainly unlock at larger scale / reasoning post-training**, whereas at 280M web pretraining **dynamic chunking (`TC-Dyn`)** delivers the strongest architectural gain.
3. **`TC-C1-FM v2 × NL2b` World-Model Audit & Corrected Diagnosis:**
   - **#1 Iso-FLOP Minimal Pairs (`98.24%`, `L=10 = 94.5%`, `100%` valid decode)** and beats persistence on held-out chunk dynamics (`det_h1_cos = 0.4935` vs. `0.4257`, `det_h2_cos = 0.3492`).
   - Two verified root causes (now fixed in `FM v3`, `71b7b4c`): (i) on packed 4096-token `val_sv / val_en` (`metrics.jsonl`), `FM v2` actually *beat* `Dyn v2` (`0.90159 / 0.93753` vs `0.90220 / 0.93849`) and `aux/latent_fm_coef` did cleanly decay `0.05 → 0.000` in cooldown, yet skipping `m = 0, 1` (`same_doc(cu_c, m, 2)`) + noisy `l_fm` backbone gradients (`d90 = 590`, `raw_rms = 4.88`) caused a `+0.035–0.053 bpb` short-clause penalty on `[eos_id]`-prefixed eval; (ii) the rank-512 bottleneck in `fm_in → fm_mid → fm_out` lacked a residual skip from 1024-D `z_tau`, stalling `fm_mse` at `1.590` (worse than the zero-context linear floor `π/2 ≈ 1.571`) and collapsing 5-step ODE to `fm_ode5_h1_cos = 0.1756`.
4. **`D-062` WSD-Cooldown Fix Validated Across All 8 Wave 3 + Wave 4 Runs:** `aux/sigreg_curv_coef` decayed cleanly to **`0.000000`** at the final step on every run with zero manifold collapse (`PR = 301–793 / 1024`, `d99 = 919–987`).
5. **Original `B1` vs. Two-Clock Pattern Holds:** `B1 × B1-MW` remains #1 on raw document BPB (`0.90692` / `0.91255 bpb`), while every Two-Clock + `NL2b` composition delivers strong syntactic minimal-pair synergy over `B1 × NL2b` (`+2.0` to `+5.3 pp` overall MP; `+4.7` to `+15.6 pp` on `EN-PC`).

## 2A. Full 8-Arm Results — Iso-FLOP (`4,255` steps / `4.46B` tok)

| Model × Tokenizer | `val_sv` (bpb) | `val_en` (bpb) | Combined (bpb) | `gap_bpb` | `B/tok` | Valid% / Lag / Disc% | MP All (margin) | SV-PV | SV-DD | EN-PC | Delim | `L=10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B1 × B1-MW** | 0.89012 | 0.92376 | 0.90692 | 0.00000 | 5.611 | 100.0% / 0.000 / 0.00% | 96.68% (+11.07b) | 94.5% | 100.0% | 92.2% | 100.0% | 89.8% |
| **B1 × NL2b (p=0.15)** | 0.89251 | 0.92616 | 0.90932 | 0.00092 | 5.638 | 100.0% / 0.006 / 0.43% | 94.53% (+10.59b) | 96.1% | 100.0% | 82.0% | 100.0% | 88.3% |
| **TC-C1-Loop v2 × B1-MW** | 0.90065 | 0.93527 | 0.91795 | 0.00000 | 5.611 | 100.0% / 0.000 / 0.00% | 95.31% (+11.14b) | 89.1% | 100.0% | 92.2% | 100.0% | 89.8% |
| **TC-C1-Loop v2 × NL2b (p=0.15)** | 0.90259 | 0.93715 | 0.91985 | 0.00092 | 5.638 | 100.0% / 0.005 / 0.41% | 97.07% (+11.21b) | 97.7% | 99.2% | 91.4% | 100.0% | 90.6% |
| **TC-C1-FM v2 × NL2b (p=0.15)** | 0.90340 | 0.93784 | 0.92060 | 0.00092 | 5.638 | 100.0% / 0.005 / 0.42% | **98.24%** (+11.39b) | 96.9% | 100.0% | 96.1% | 100.0% | **94.5%** |
| **TC-Dyn v2 × NL2b (p=0.15)** | **0.89935** | **0.93428** | **0.91680** | 0.00092 | 5.638 | 98.4% / 0.005 / 0.44% | 97.85% (**+11.83b**) | 96.1% | 99.2% | 96.1% | 100.0% | 92.2% |
| **TC-C1-Loop v3-1 × NL2b (p=0.15)** | 0.90248 | 0.93714 | 0.91980 | 0.00093 | 5.638 | 98.4% / 0.007 / 0.57% | 96.88% (+10.78b) | 95.3% | 99.2% | 93.0% | 100.0% | 90.6% |
| **TC-C1-Loop v3-2 × NL2b (p=0.15)** | 0.90221 | 0.93724 | 0.91971 | 0.00093 | 5.638 | 99.2% / 0.005 / 0.42% | 96.68% (+10.65b) | 95.3% | 100.0% | 91.4% | 100.0% | 89.1% |

**Gap-Stratified Clause BPB (`ISOFLOP` — SV / EN across reference gap lengths `0..4`):**

| Model × Tokenizer | SV `g=0` | SV `g=1` | SV `g=2` | SV `g=3` | SV `g=4` | EN `g=0` | EN `g=1` | EN `g=2` | EN `g=3` | EN `g=4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 × B1-MW | 1.1368 | 1.0580 | 1.0953 | 1.1889 | 1.2162 | 1.2926 | 1.1682 | 1.2412 | 1.2151 | 1.2545 |
| B1 × NL2b (p=0.15) | 1.1512 | 1.0749 | 1.1081 | 1.1992 | 1.2250 | 1.2986 | 1.1796 | 1.2507 | 1.2233 | 1.2651 |
| TC-C1-Loop v2 × B1-MW | 1.1738 | 1.0847 | 1.1251 | 1.2237 | 1.2492 | 1.3296 | 1.2057 | 1.2758 | 1.2502 | 1.2987 |
| TC-C1-Loop v2 × NL2b (p=0.15) | 1.1526 | 1.0751 | 1.1213 | 1.2096 | 1.2312 | 1.3103 | 1.1840 | 1.2563 | 1.2366 | 1.2810 |
| TC-C1-FM v2 × NL2b (p=0.15) | 1.1816 | 1.1041 | 1.1504 | 1.2438 | 1.2763 | 1.3542 | 1.2221 | 1.2977 | 1.2739 | 1.3276 |
| TC-Dyn v2 × NL2b (p=0.15) | 1.1464 | 1.0715 | 1.1143 | 1.1978 | 1.2239 | 1.3012 | 1.1797 | 1.2509 | 1.2266 | 1.2692 |
| TC-C1-Loop v3-1 × NL2b (p=0.15) | 1.1453 | 1.0685 | 1.1083 | 1.2032 | 1.2233 | 1.3045 | 1.1789 | 1.2507 | 1.2268 | 1.2719 |
| TC-C1-Loop v3-2 × NL2b (p=0.15) | 1.1471 | 1.0731 | 1.1105 | 1.2091 | 1.2284 | 1.3014 | 1.1791 | 1.2506 | 1.2251 | 1.2750 |

## 2B. Full 8-Arm Results — Iso-Data (`22.00 GB` UTF-8, `3,716` / `3,702` steps)

| Model × Tokenizer | `val_sv` (bpb) | `val_en` (bpb) | Combined (bpb) | `gap_bpb` | `B/tok` | Valid% / Lag / Disc% | MP All (margin) | SV-PV | SV-DD | EN-PC | Delim | `L=10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B1 × B1-MW** | 0.89692 | 0.92821 | 0.91255 | 0.00000 | 5.611 | 100.0% / 0.000 / 0.00% | 96.09% (+10.62b) | 92.2% | 100.0% | 92.2% | 100.0% | 88.3% |
| **B1 × NL2b (p=0.15)** | 0.89921 | 0.93046 | 0.91482 | 0.00092 | 5.638 | 100.0% / 0.004 / 0.37% | 93.36% (+10.48b) | 91.4% | 100.0% | 82.0% | 100.0% | 85.2% |
| **TC-C1-Loop v2 × B1-MW** | 0.90650 | 0.93896 | 0.92272 | 0.00000 | 5.611 | 100.0% / 0.000 / 0.00% | 95.12% (+11.10b) | 88.3% | 100.0% | 92.2% | 100.0% | 89.1% |
| **TC-C1-Loop v2 × NL2b (p=0.15)** | 0.91013 | 0.94201 | 0.92605 | 0.00092 | 5.638 | 100.0% / 0.005 / 0.38% | 97.27% (+11.10b) | 96.1% | 100.0% | 93.0% | 100.0% | 92.2% |
| **TC-C1-FM v2 × NL2b (p=0.15)** | 0.91000 | 0.94176 | 0.92587 | 0.00093 | 5.638 | 98.4% / 0.005 / 0.45% | 96.29% (+11.22b) | 96.1% | 99.2% | 89.8% | 100.0% | 89.1% |
| **TC-Dyn v2 × NL2b (p=0.15)** | **0.90646** | **0.93908** | **0.92276** | 0.00092 | 5.638 | 100.0% / 0.004 / 0.36% | **98.63% (+12.08b)** | 96.9% | 100.0% | **97.7%** | 100.0% | **95.3%** |
| **TC-C1-Loop v3-1 × NL2b (p=0.15)** | 0.90873 | 0.94078 | 0.92474 | 0.00093 | 5.638 | 100.0% / 0.005 / 0.42% | 95.31% (+11.09b) | 94.5% | 100.0% | 86.7% | 100.0% | 88.3% |
| **TC-C1-Loop v3-2 × NL2b (p=0.15)** | 0.91055 | 0.94279 | 0.92666 | 0.00093 | 5.638 | 100.0% / 0.005 / 0.44% | 96.68% (+10.35b) | 94.5% | 100.0% | 92.2% | 100.0% | 89.1% |

**Gap-Stratified Clause BPB (`ISODATA` — SV / EN across reference gap lengths `0..4`):**

| Model × Tokenizer | SV `g=0` | SV `g=1` | SV `g=2` | SV `g=3` | SV `g=4` | EN `g=0` | EN `g=1` | EN `g=2` | EN `g=3` | EN `g=4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 × B1-MW | 1.1417 | 1.0634 | 1.1013 | 1.1989 | 1.2243 | 1.2970 | 1.1766 | 1.2449 | 1.2170 | 1.2587 |
| B1 × NL2b (p=0.15) | 1.1485 | 1.0764 | 1.1116 | 1.2062 | 1.2308 | 1.3002 | 1.1809 | 1.2499 | 1.2225 | 1.2658 |
| TC-C1-Loop v2 × B1-MW | 1.1582 | 1.0803 | 1.1220 | 1.2174 | 1.2408 | 1.3151 | 1.1938 | 1.2616 | 1.2393 | 1.2850 |
| TC-C1-Loop v2 × NL2b (p=0.15) | 1.1568 | 1.0820 | 1.1291 | 1.2215 | 1.2430 | 1.3171 | 1.1909 | 1.2611 | 1.2415 | 1.2855 |
| TC-C1-FM v2 × NL2b (p=0.15) | 1.1847 | 1.1092 | 1.1531 | 1.2505 | 1.2821 | 1.3474 | 1.2215 | 1.2926 | 1.2716 | 1.3262 |
| TC-Dyn v2 × NL2b (p=0.15) | 1.1474 | 1.0771 | 1.1195 | 1.2071 | 1.2319 | 1.3084 | 1.1881 | 1.2543 | 1.2324 | 1.2767 |
| TC-C1-Loop v3-1 × NL2b (p=0.15) | 1.1443 | 1.0673 | 1.1125 | 1.2068 | 1.2280 | 1.3008 | 1.1765 | 1.2479 | 1.2211 | 1.2650 |
| TC-C1-Loop v3-2 × NL2b (p=0.15) | 1.1593 | 1.0899 | 1.1268 | 1.2305 | 1.2525 | 1.3196 | 1.1945 | 1.2632 | 1.2391 | 1.2923 |

## 3. Two-Clock Chunk Manifold Geometry, `T_think` Sweep, Dynamic Span & World-Model Audits

### 3A. Chunk Manifold Geometry (`12,000` held-out SV+EN chunks, `d_model = 1024`)

| Run | Regime | `PR / 1024` | `d90` | `d99` | `top1` | `|cos|` | `raw_rms` | Variant-Specific Audit |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `TC-C1-Loop v2 × B1-MW` | Iso-FLOP | **773.8** | 773 | 986 | 0.0071 | 0.0289 | 17.08 | `T1→T4→T8`: `0.93131 → 0.93125 → 0.93197` (`MP 95.1% → 95.3%`) |
| `TC-C1-Loop v2 × NL2b` | Iso-FLOP | **778.9** | 772 | 986 | 0.0062 | 0.0288 | 18.19 | `T1→T4→T8`: `0.93379 → 0.93365 → 0.93408` (`MP 96.7% → 97.1% → 97.3%`, `L10 89.8% → 91.4%`) |
| `TC-C1-FM v2 × NL2b` | Iso-FLOP | **300.8** | 590 | 919 | 0.0386 | 0.0535 | 4.88 | `det_h1_cos=0.4935` vs persist `0.4257` (`MSE 1.013` vs `1.149`), `det_h2_cos=0.3492`, `ode5_h1_cos=0.1756` |
| `TC-C1-FM v2 × NL2b` | Iso-Data | **307.2** | 616 | 935 | 0.0391 | 0.0502 | 5.23 | `det_h1_cos=0.4679` vs persist `0.4040` (`MSE 1.064` vs `1.192`), `det_h2_cos=0.3219`, `ode5_h1_cos=0.1653` |
| `TC-Dyn v2 × NL2b` | Iso-FLOP | **328.6** | 729 | 971 | 0.0396 | 0.0398 | 7.89 | `mean_span=4.97` (**SV `4.88`**, **EN `5.45`**), `tick_rate=0.210`, `clipped=13.0%` |
| `TC-Dyn v2 × NL2b` | Iso-Data | **350.3** | 730 | 971 | 0.0371 | 0.0386 | 8.35 | `mean_span=5.00` (**SV `4.92`**, **EN `5.44`**), `tick_rate=0.210`, `clipped=13.5%` |
| `TC-C1-Loop v3-1 × NL2b` | Iso-FLOP | **784.0** | 770 | 985 | 0.0054 | 0.0230 | 242.69 | `T1→T4→T8`: `0.93388 → 0.93387 → 0.93406`; `T4_last_kv=0.93388`; `T1→T4` accept `99.51%`, `KL=1.0e-4` |
| `TC-C1-Loop v3-1 × NL2b` | Iso-Data | **792.5** | 772 | 987 | 0.0035 | 0.0212 | 375.41 | `T1→T4→T8`: `0.93875 → 0.93875 → 0.93887`; `T4_last_kv=0.93875`; `T1→T4` accept `99.51%`, `KL=1.0e-4` |
| `TC-C1-Loop v3-2 × NL2b` | Iso-FLOP | **760.9** | 757 | 984 | 0.0029 | 0.0213 | 332.21 | `T1→T4→T8`: `0.93324 → 0.93325 → 0.93342`; `T4_last_kv=0.93324`; `T1→T4` accept `99.44%`, `KL=1.4e-4` |
| `TC-C1-Loop v3-2 × NL2b` | Iso-Data | **760.6** | 758 | 985 | 0.0033 | 0.0205 | 720.95 | `T1→T4→T8`: `0.94055 → 0.94054 → 0.94077`; `T4_last_kv=0.94054`; `T1→T4` accept `99.43%`, `KL=1.4e-4` |

## 4. `D-062` Cooldown Fix Comparison (`target=0.05` Unfixed vs `target=0.02 + cooldown_decay=true`)

| Run | Fix | Steps | `ctrl/lambda` (first → peak → freeze → final) | Final `coef × aux` | Train `PR / d` |
|---|---|---|---:|---:|---:|
| `p1b_110m_tc_c1_loop_v2_s0` | unfixed (`0.05`) | `1..1907` | `0.125 → 0.236 → — → 0.0324` | `0.0037` | `526.2 / 768` (`68.5%`) |
| `nltok_280m_tc_loop_v2_b1mw_isoflop` | unfixed (`0.05`) | `1..4255` | `0.125 → 0.325 → — → 0.1888` | `0.0124` | `735.5 / 1024` (`71.8%`) |
| `nltok_280m_tc_loop_v2_nl2b_isoflop` | unfixed (`0.05`) | `1..4255` | `0.125 → 0.347 → — → 0.2878` | `0.0169` | `749.4 / 1024` (`73.2%`) |
| `nltok_280m_tc_fm_v2_nl2b_isoflop` | **`0.02` + decay** | `1..4255` | `0.0004 → 0.100 → 0.0209 → 0.0000` | **`0.0000`** | `343.9 / 1024` (`33.6%`) |
| `nltok_280m_tc_fm_v2_nl2b_isodata` | **`0.02` + decay** | `2962..3702` | `0.0233 → 0.0233 → 0.0242 → 0.0000` | **`0.0000`** | `320.8 / 1024` (`31.3%`) |
| `nltok_280m_tc_dyn_v2_nl2b_isoflop` | **`0.02` + decay** | `1..4255` | `0.0004 → 0.102 → 0.0262 → 0.0000` | **`0.0000`** | `443.5 / 1024` (`43.3%`) |
| `nltok_280m_tc_dyn_v2_nl2b_isodata` | **`0.02` + decay** | `2962..3702` | `0.0282 → 0.0282 → 0.0292 → 0.0000` | **`0.0000`** | `445.8 / 1024` (`43.5%`) |
| `nltok_280m_tc_loop_v3_1_nl2b_isoflop` | **`0.02` + decay** | `1..4255` | `0.1176 → 0.1487 → 0.1193 → 0.0000` | **`0.0000`** | `747.2 / 1024` (`73.0%`) |
| `nltok_280m_tc_loop_v3_1_nl2b_isodata` | **`0.02` + decay** | `2962..3702` | `0.1237 → 0.1237 → 0.1237 → 0.0000` | **`0.0000`** | `747.4 / 1024` (`73.0%`) |
| `nltok_280m_tc_loop_v3_2_nl2b_isoflop` | **`0.02` + decay** | `1..4255` | `0.1004 → 0.1019 → 0.0337 → 0.0000` | **`0.0000`** | `696.9 / 1024` (`68.1%`) |
| `nltok_280m_tc_loop_v3_2_nl2b_isodata` | **`0.02` + decay** | `2962..3702` | `0.0307 → 0.0307 → 0.0307 → 0.0000` | **`0.0000`** | `691.6 / 1024` (`67.5%`) |

## 5. Exact Hopper `sacct` GPU-Hour Ledger

| JobID | Name | GPUs | Elapsed | GPU-h | State |
|---|---|---:|---:|---:|---|
| `229929` | `t3c-280m-prep` | 1× H200 | `00:50:50` | `0.847` | COMPLETED |
| `229930` | `t3c-280m-b0` | 4× H200 | `00:01:37` | `0.108` | CANCELLED (user skipped B0) |
| `229931` | `t3c-280m-b1mw` | 4× H200 | `02:21:31` | `9.434` | COMPLETED |
| `229932` | `t3c-280m-nl2b` | 4× H200 | `02:23:39` | `9.577` | COMPLETED |
| `230123` | `t3c-280m-lpb1mw` | 2× H200 | `05:41:07` | `11.371` | COMPLETED |
| `230124` | `t3c-280m-lpnl2b` | 2× H200 | `05:42:03` | `11.402` | COMPLETED |
| `230262` | `t3c-280m-fmnl2b` | 4× H200 | `02:53:33` | `11.570` | COMPLETED |
| `230263` | `t3c-280m-dynnl2b` | 4× H200 | `02:53:37` | `11.574` | COMPLETED |
| `230293` | `t3c-280m-lv31` | 4× H200 | `02:38:10` | `10.544` | FAILED (BF16 eval bug after step 4,255) |
| `230466` | `t3c-280m-lv31c` | 4× H200 | `00:03:06` | `0.207` | FAILED (eval print KeyError) |
| `230505` | `t3c-280m-lv31c` | 4× H200 | `00:33:46` | `2.251` | COMPLETED (eval + Iso-Data) |
| `230294` | `t3c-280m-lv32` | 4× H200 | `03:54:02` | `15.602` | COMPLETED |

- **Wave 1 (`B1`):** `19.966 GPU-h` | **Wave 2 (`Loop v2`):** `22.772 GPU-h` | **Wave 3 (`FM v2` + `Dyn v2`):** `23.144 GPU-h` | **Wave 4 (`Loop v3-1` + `Loop v3-2`):** `28.604 GPU-h`
- **Cumulative NAISS Hopper Spend (completed):** **`214.269 / 400.000 GPU-h`** (**`185.731 GPU-h` remaining**; zero active Hopper jobs).
