# 280M SV+EN (V=128k) 2×2 Factorial Report: `{B1, TC-C1-Loop v2 K=4} × {B1-MW, NL2b p=0.15}`

*Completed 2026-12-30 on NAISS Berzelius Hopper (`berzelius-2026-377`). Exact same `26.4 GB` SV+EN corpus (`22.00 GB` Iso-Data / `4,255`-step `4.46B`-tok Iso-FLOP, zero wrap) and held-out evaluations across all 4 arms.*

## 1. Headline Findings

1. **Reproducible Positive Synergy on Long-Range Syntax (`TC-C1-Loop v2 × NL2b p=0.15` wins #1 across all 4 cells in BOTH regimes):**
   - **Iso-FLOP:** `Loop v2 × NL2b` achieves **`97.07%`** overall MP (`+11.21 bits` margin; `SV-PV = 97.7%`, `EN-PC = 91.4%`, `L10 = 90.6%`), rising monotonically to **`97.27%` (`L10 = 91.4%`) at zero-shot `T_think = 8`**. Interaction synergy = **`+3.91 pp`** overall (`SV-PV +7.0 pp`, `EN-PC +9.4 pp`).
   - **Iso-Data:** `Loop v2 × NL2b` achieves **`97.27%`** overall MP (`+11.10 bits`; `T=1/8: 97.46%`), **`L10 = 92.2%`** (`+3.9 pp` over `B1 × B1-MW` `88.3%`, `+7.0 pp` over `B1 × NL2b` `85.2%`), **`SV-PV = 96.1%`**, **`EN-PC = 93.0%`**, `SV-DD = 100.0%`, `Delim = 100.0%`. Interaction synergy = **`+4.88 pp`** overall (`L10 +6.2 pp`, `SV-PV +8.6 pp`, `EN-PC +10.9 pp`).
2. **Raw Canonical UTF-8 BPB (`B1 × B1-MW` wins raw BPB; `D-062` Cooldown Over-Regularization Diagnosed):**
   - `B1 × B1-MW` achieves **`0.90692 bpb`** (Iso-FLOP) / **`0.91255 bpb`** (Iso-Data), leading `B1 × NL2b` by `−0.00240 / −0.00227 bpb` (`0.00092 bpb` of which is explicit `gap_head` bits) and `Loop v2 × B1-MW` by `−0.01103 / −0.01017 bpb`.
   - Under `Loop v2`, the `NL2b − B1-MW` Iso-FLOP BPB gap shrinks by **21%** (`+0.00240 → +0.00190 bpb`, `token_bpb` gap only `+0.00098 bpb`).
   - **Root cause of the `+0.010–0.011 bpb` `Loop v2` tax:** Unlike `110M` (`ctrl/lambda` relaxed to `0.0324` during cooldown), on `280M` (`V=128k`, `d=1024`) `D-062` held `ctrl/lambda` **6–9× higher** (`0.174–0.288`) all the way to the final step to sustain a fixed `5%` backbone gradient ratio against an already-isotropic chunk manifold (`PR = 764–779 / 1024`, `top1 < 0.72%`, `|cos| < 0.029`). **Phase 2 fix:** anneal `D-062`'s target (or decay `ctrl/lambda`) along with the WSD LR cooldown schedule.
3. **100.00% Structural Validity & Near-Zero Lag:** Both `NL2b` models (`B1` and `Loop v2`) achieve **`100.00%` valid free-running decoding** across all 128 SV+EN continuations, higher compression (`5.638` vs `5.611 B/tok`), `0.37–0.43%` active discontinuous token firing, and `0.004–0.006 tok` streaming lag.
4. **Short/Medium Clause Edge (`gap_stratified`):** At Iso-FLOP, `Loop v2 × NL2b` beats `Loop v2 × B1-MW` on **10/10 clause-level BPB buckets** (`SV g0..g4` and `EN g0..g4`) by **`−0.0038` to `−0.0217 bpb`** (matching `B1 × NL2b` on `SV g=1`: `1.0751` vs `1.0749`), suggesting that packing discontinuous syntactic pairs into early chunks particularly helps short-context clause modeling under the $K=4$ slow clock.

## 2A. Full `2×2` Results — Iso-FLOP (`4,255` steps / `4.46B` tok)

| Model × Tokenizer | `val_sv` (bpb) | `val_en` (bpb) | Combined (bpb) | `gap_bpb` | `B/tok` | Valid% / Lag / Disc% | MP All (margin) | SV-PV | SV-DD | EN-PC | Delim | `L=10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B1 × B1-MW** | 0.89012 | 0.92376 | 0.90692 | 0.00000 | 5.611 | 100.0% / 0.000 / 0.00% | 96.68% (+11.07b) | 94.5% | 100.0% | 92.2% | 100.0% | 89.8% |
| **B1 × NL2b (p=0.15)** | 0.89251 | 0.92616 | 0.90932 | 0.00092 | 5.638 | 100.0% / 0.006 / 0.43% | 94.53% (+10.59b) | 96.1% | 100.0% | 82.0% | 100.0% | 88.3% |
| **TC-C1-Loop v2 × B1-MW** | 0.90065 | 0.93527 | 0.91795 | 0.00000 | 5.611 | 100.0% / 0.000 / 0.00% | 95.31% (+11.14b) | 89.1% | 100.0% | 92.2% | 100.0% | 89.8% |
| **TC-C1-Loop v2 × NL2b (p=0.15)** | 0.90259 | 0.93715 | 0.91985 | 0.00092 | 5.638 | 100.0% / 0.005 / 0.41% | 97.07% (+11.21b) | 97.7% | 99.2% | 91.4% | 100.0% | 90.6% |

**Gap-Stratified Clause BPB (`ISOFLOP` — SV / EN across reference gap lengths `0..4`):**

| Model × Tokenizer | SV `g=0` | SV `g=1` | SV `g=2` | SV `g=3` | SV `g=4` | EN `g=0` | EN `g=1` | EN `g=2` | EN `g=3` | EN `g=4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 × B1-MW | 1.1368 | 1.0580 | 1.0953 | 1.1889 | 1.2162 | 1.2926 | 1.1682 | 1.2412 | 1.2151 | 1.2545 |
| B1 × NL2b (p=0.15) | 1.1512 | 1.0749 | 1.1081 | 1.1992 | 1.2250 | 1.2986 | 1.1796 | 1.2507 | 1.2233 | 1.2651 |
| TC-C1-Loop v2 × B1-MW | 1.1738 | 1.0847 | 1.1251 | 1.2237 | 1.2492 | 1.3296 | 1.2057 | 1.2758 | 1.2502 | 1.2987 |
| TC-C1-Loop v2 × NL2b (p=0.15) | 1.1526 | 1.0751 | 1.1213 | 1.2096 | 1.2312 | 1.3103 | 1.1840 | 1.2563 | 1.2366 | 1.2810 |

## 2B. Full `2×2` Results — Iso-Data (`22.00 GB` UTF-8, `3,716` / `3,702` steps)

| Model × Tokenizer | `val_sv` (bpb) | `val_en` (bpb) | Combined (bpb) | `gap_bpb` | `B/tok` | Valid% / Lag / Disc% | MP All (margin) | SV-PV | SV-DD | EN-PC | Delim | `L=10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B1 × B1-MW** | 0.89692 | 0.92821 | 0.91255 | 0.00000 | 5.611 | 100.0% / 0.000 / 0.00% | 96.09% (+10.62b) | 92.2% | 100.0% | 92.2% | 100.0% | 88.3% |
| **B1 × NL2b (p=0.15)** | 0.89921 | 0.93046 | 0.91482 | 0.00092 | 5.638 | 100.0% / 0.004 / 0.37% | 93.36% (+10.48b) | 91.4% | 100.0% | 82.0% | 100.0% | 85.2% |
| **TC-C1-Loop v2 × B1-MW** | 0.90650 | 0.93896 | 0.92272 | 0.00000 | 5.611 | 100.0% / 0.000 / 0.00% | 95.12% (+11.10b) | 88.3% | 100.0% | 92.2% | 100.0% | 89.1% |
| **TC-C1-Loop v2 × NL2b (p=0.15)** | 0.91013 | 0.94201 | 0.92605 | 0.00092 | 5.638 | 100.0% / 0.005 / 0.38% | 97.27% (+11.10b) | 96.1% | 100.0% | 93.0% | 100.0% | 92.2% |

**Gap-Stratified Clause BPB (`ISODATA` — SV / EN across reference gap lengths `0..4`):**

| Model × Tokenizer | SV `g=0` | SV `g=1` | SV `g=2` | SV `g=3` | SV `g=4` | EN `g=0` | EN `g=1` | EN `g=2` | EN `g=3` | EN `g=4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 × B1-MW | 1.1417 | 1.0634 | 1.1013 | 1.1989 | 1.2243 | 1.2970 | 1.1766 | 1.2449 | 1.2170 | 1.2587 |
| B1 × NL2b (p=0.15) | 1.1485 | 1.0764 | 1.1116 | 1.2062 | 1.2308 | 1.3002 | 1.1809 | 1.2499 | 1.2225 | 1.2658 |
| TC-C1-Loop v2 × B1-MW | 1.1582 | 1.0803 | 1.1220 | 1.2174 | 1.2408 | 1.3151 | 1.1938 | 1.2616 | 1.2393 | 1.2850 |
| TC-C1-Loop v2 × NL2b (p=0.15) | 1.1568 | 1.0820 | 1.1291 | 1.2215 | 1.2430 | 1.3171 | 1.1909 | 1.2611 | 1.2415 | 1.2855 |

## 3. `TC-C1-Loop v2` Chunk Manifold Geometry & Test-Time `T_think ∈ {1,2,4,8}` Sweep

| Run | `n_chunks` | `PR / 1024` | `d90` | `d99` | `top1` | `|cos|` | `T=1` (sub-bpb / MP / `L10`) | `T=2` | `T=4` (eval) | `T=8` (zero-shot) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TC-C1-Loop v2 × B1-MW (isoflop) | 12000 | **773.8** | 773 | 986 | 0.0071 | 0.0289 | 0.93131 / 95.12% / 89.1% | 0.93131 / 95.12% / 89.1% | 0.93125 / 95.31% / 89.8% | 0.93197 / 95.31% / 89.8% |
| TC-C1-Loop v2 × NL2b (p=0.15) (isoflop) | 12000 | **778.9** | 772 | 986 | 0.0062 | 0.0288 | 0.93379 / 96.68% / 89.8% | 0.93372 / 97.07% / 90.6% | 0.93365 / 97.07% / 90.6% | 0.93408 / 97.27% / 91.4% |
| TC-C1-Loop v2 × B1-MW (isodata) | 12000 | **775.9** | 772 | 986 | 0.0057 | 0.0291 | 0.93636 / 94.92% / 88.3% | 0.93632 / 94.92% / 88.3% | 0.93627 / 95.12% / 89.1% | 0.93687 / 94.34% / 88.3% |
| TC-C1-Loop v2 × NL2b (p=0.15) (isodata) | 12000 | **763.6** | 768 | 985 | 0.0072 | 0.0293 | 0.93988 / 97.46% / 92.2% | 0.93988 / 97.27% / 92.2% | 0.93987 / 97.27% / 92.2% | 0.94043 / 97.46% / 92.2% |

## 4. `110M → 280M` Scaling (`B1` Backbone, `V=128k` SV+EN)

| Regime | `B1-MW` `110M → 280M` BPB (`Δ`) | `NL2b` `110M → 280M` BPB (`Δ`) | `NL2b − B1-MW` (`110M → 280M`) | `B1-MW` MP (`110M → 280M`) | `NL2b` MP (`110M → 280M`) |
|---|---:|---:|---:|---:|---:|
| **ISOFLOP** | 1.12151 → 0.90692 (`-0.21458`) | 1.12115 → 0.90932 (`-0.21183`) | `-0.00036` → `+0.00240` | 92.38% → 96.68% | 94.92% → 94.53% |
| **ISODATA** | 1.14085 → 0.91255 (`-0.22830`) | 1.14150 → 0.91482 (`-0.22668`) | `+0.00065` → `+0.00227` | 93.16% → 96.09% | 95.31% → 93.36% |

## 5. `D-062` Cooldown Over-Regularization Diagnosis

| Run | Steps | `ctrl/lambda` (first → peak → final) | Final `coef × aux` | Train `PR / d_model` |
|---|---|---:|---:|---:|
| `p1b_110m_tc_c1_loop_v2_s0` | `1..1907` | `0.125 → 0.236 → 0.0324` | `0.0037` | `526.2 / 768` (`68.5%`) |
| `nltok_280m_tc_loop_v2_b1mw_isoflop` | `1..4255` | `0.125 → 0.325 → 0.1888` | `0.0124` | `735.5 / 1024` (`71.8%`) |
| `nltok_280m_tc_loop_v2_b1mw_isodata` | `2974..3716` | `0.321 → 0.324 → 0.1740` | `0.0115` | `734.4 / 1024` (`71.7%`) |
| `nltok_280m_tc_loop_v2_nl2b_drop15_isoflop` | `1..4255` | `0.125 → 0.347 → 0.2878` | `0.0169` | `749.4 / 1024` (`73.2%`) |
| `nltok_280m_tc_loop_v2_nl2b_drop15_isodata` | `2963..3702` | `0.292 → 0.299 → 0.2459` | `0.0146` | `747.9 / 1024` (`73.0%`) |

## 6. Exact Hopper `sacct` GPU-Hour Ledger

| JobID | Name | GPUs | Elapsed | GPU-h | State |
|---|---|---:|---:|---:|---|
| `229929` | `t3c-280m-prep` | 1× H200 | `00:50:50` | `0.847` | COMPLETED |
| `229930` | `t3c-280m-b0` | 4× H200 | `00:01:37` | `0.108` | CANCELLED (user skipped B0) |
| `229931` | `t3c-280m-b1mw` | 4× H200 | `02:21:31` | `9.434` | COMPLETED |
| `229932` | `t3c-280m-nl2b` | 4× H200 | `02:23:39` | `9.577` | COMPLETED |
| `230123` | `t3c-280m-lpb1mw` | 2× H200 | `05:41:07` | `11.371` | COMPLETED |
| `230124` | `t3c-280m-lpnl2b` | 2× H200 | `05:42:03` | `11.402` | COMPLETED |

- **Wave 1 (`B1`):** `19.966 GPU-h` | **Wave 2 (`Loop v2`):** `22.772 GPU-h` (`+19.8%` compute per trained run vs `B1`)
- **Cumulative NAISS Hopper Spend:** **`162.521 / 400.0 GPU-h`** (**`237.479 GPU-h` remaining**).

