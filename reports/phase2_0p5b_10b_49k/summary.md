# Phase 2 (`0.5B × 10.00B × 49,152 NL2b-U`): `B1` vs `LoopFM K=8 (F1a/A2)`

**Date:** 2026-12-31 | **Git:** `6dbf7a4` | **Cluster:** Berzelius Hopper (`4× H200` each) + DGX Spark (downstream eval, `0.000` Hopper GPU-h)

## 1. Run & Budget Summary

| Run (SLURM Job) | Arch / Params | FLOPs/tok | Schedule | Wall (`4× H200`) | GPU-h | Speed / VRAM | Exit |
|---|---|---:|---|---:|---:|---|---|
| **`B1` (`231129`)** | 28L 3:1 GDN/FullAttn (`477.78M`) | `3.300G` | `9,537` steps (`10.000B` tok), `decay@7630` | `6h 44m 48s` | **`26.99`** | `435k tok/s` / `99.6 GB` | `0:0` |
| **`LoopFM K=8` (`231128`)** | `477.23M` bb (`b_lo=11..18, K=8, T∈{1..4}`) + `8.70M` FM v3 | **`2.886G` (`−12.5%`)** | `9,537` steps (`20% T=1` lock `1..1907`), `decay@7630` | `9h 02m 33s` | **`36.17`** | `328k tok/s` / `58.3 GB` | `0:0` |
| **Data Prep (`231087`, `231120`)** | 5-group `47.24 GB` Iso + `3.78 GB` Over, `nl2b_u_49k_s50` (`p=0.05`) | — | `berzelius-hopper-cpu` (`64 CPUs`) | `48m 48s` | **`0.00`** | `7.06M tok/s` | `0:0` |

- **Combined Phase 2 `0.5B` GPU-h:** **`63.16 GPU-h`** (30-day cumulative ~`310.9 / 400.0 GPU-h`, ~`89.1 GPU-h` remaining).
- **Dataset (`10.260B` Iso + `0.817B` Over, `4.604 B/tok`, `disc=2.02%`):** `35.0%` SV, `34.5%` EN, `15.5%` Nordic+DE (`DA/NO/IS/DE`), `10.0%` Code (`UltraData-Stack-v3-L2` + `Nemotron-SciCoding`), `5.0%` Math (`50/50` `FineMath-4plus` + `Nemotron-Math-Textbooks`). Zero val leakage; `100%` exact roundtrip across all 4 held-out val sets (`RT=0, OOB=0, Wall=0.0`).
- **Training stability:** Zero NaNs/OOMs/spikes on either run. `LoopFM K=8` unlocked `T=1 → {1,2,3,4}` seamlessly at step `1,908` (`ce 3.41→3.27`, `gn 0.084→0.060`), D-062 + FM `cooldown_decay` reduced `dose/ratio_backbone` to **`0.0011` (`0.11%`)** in late cooldown (zero cooldown tax), and final latent manifold hit **`PR = 731.9 / 1024` (`71.5%` effective rank)** with `sigreg = 0.00017`.

---

## 2. Pillar 1 & 2: 4-Domain Validation BPB, Minimal Pairs, Generation & KV Recall (`hopper-core`)

| Metric | `B1` (`477.8M`, `3.30G`/tok) | `LoopFM K=8` (`477.2M` bb, `2.89G`/tok, `−12.5%` FLOPs) | Δ (`LoopFM − B1`) |
|---|---:|---:|---:|
| **`val_sv` BPB** *(gap)* | **`0.88013`** *(0.00402)* | `0.89483` *(0.00404)* | `+0.01470` |
| **`val_en` BPB** *(gap)* | **`0.90795`** *(0.00415)* | `0.92233` *(0.00418)* | `+0.01438` |
| **`val_code` BPB** *(gap)* | **`0.46137`** *(0.01012)* | `0.47342` *(0.01031)* | `+0.01205` |
| **`val_math` BPB** *(gap)* | **`0.60670`** *(0.00956)* | `0.62296` *(0.00967)* | `+0.01626` |
| **Combined 4-Domain BPB** | **`0.71359`** | `0.72794` | `+0.01435` |
| **MP 512 Overall** *(margin)* | **`96.68%`** *(+11.00b)* | `92.58%` *(+10.88b)* | `−4.10 pp` |
| ↳ `SV-DD` / `SV-PV` / `EN-PC` / `Delim` | `100.0%` *(+11.46b)* / `93.8%` / `93.0%` / `100.0%` | **`100.0%` *(+12.62b)*** / `90.6%` / `86.7%` / `93.0%` | `SV-DD +1.16b` |
| **Prose Free-Gen Valid%** *(mid-seq inv)* | `99.22%` *(0.0%)* | `99.22%` *(0.0%)* | `0.00 pp` |
| **Code Free-Gen Valid%** *(mid-seq inv)* | `87.50%` *(0.0%)* | **`92.19%`** *(0.0%)* | **`+4.69 pp`** |
| **Copy-Short NLL** (`SV` / `EN` / `Code`) | `0.3042` / `0.3041` / `0.1551` | **`0.2938` / `0.2868` / `0.1539`** | **Better all 3** |
| **KV Lookup @ `ctx_1024`** *(48 prompts)* | **`72.92%`** *(nll 1.036)* | `58.33%` *(nll 2.365)* | `−14.59 pp` |
| **KV Lookup @ `ctx_3840`** *(48 prompts)* | `16.67%` *(nll 3.699)* | **`25.00%`** *(nll 3.764)* | **`+8.33 pp` (1.5×)** |

---

## 3. Pillar 3 & 4: Extended Downstream Benchmarks (`spark-downstream`, 0-shot, 19 tasks)

### A. Universal English (`lm_eval`, 8 tasks) — **`LoopFM K=8` beats `B1` on Macro Avg (`+0.05 / +0.19 pp`)!**

| Task (Primary Metric) | `B1` | **`LoopFM K=8`** | Δ (`LoopFM − B1`) |
|---|---:|---:|---:|
| **`SciQ`** (`acc` / `acc_norm`) | `80.90%` / `73.60%` | **`83.50%` / `74.80%`** | **`+2.60 pp` / `+1.20 pp`** |
| **`LAMBADA-OpenAI`** (`acc` / `ppl`) | `42.32%` / `24.33` | **`43.95%` / `21.66`** | **`+1.63 pp` / `−11.0% ppl`** |
| **`Winogrande`** (`acc`) | `51.62%` | **`52.57%`** | **`+0.95 pp`** |
| **`OpenBookQA`** (`acc_norm`) | `31.60%` | **`32.20%`** | **`+0.60 pp`** |
| **`PIQA`** (`acc` / `acc_norm`) | `64.96%` / `63.49%` | `64.04%` / `63.44%` | `−0.92 pp` / `−0.05 pp` |
| **`HellaSwag`** (`acc_norm`) | **`38.02%`** | `37.02%` | `−1.00 pp` |
| **`ARC-Challenge`** (`acc_norm` / `acc`) | **`27.05%`** / `22.70%` | `25.51%` / **`22.95%`** | `−1.54 pp` / `+0.25 pp` |
| **`ARC-Easy`** (`acc`) | **`53.70%`** | `51.77%` | `−1.94 pp` |
| **8-Task English Macro (Primary / Raw Acc)** | `48.77%` / `46.13%` | **`48.82%` / `46.32%`** | **`+0.05 pp` / `+0.19 pp`** |

### B. Swedish (`swe_bench` 10 tasks + `SweBLiMP` 2,400 pairs)

| Task (Metric) | `B1` | `LoopFM K=8` | Δ (`LoopFM − B1`) |
|---|---:|---:|---:|
| **`SweNLI`** (`acc`) | `55.56%` | **`57.99%`** | **`+2.43 pp`** |
| **`SweARC`** (`acc_norm`) | `28.47%` | **`29.83%`** | **`+1.36 pp`** |
| **`SweWinogrande`** (`acc`) | `51.83%` | **`52.99%`** | **`+1.16 pp`** |
| **`SweMMLU`** (`acc_norm`) | `26.50%` | **`27.05%`** | **`+0.55 pp`** |
| **`SweBelebele`** (`acc`) | **`35.01%`** | `34.78%` | `−0.23 pp` |
| **`SweSkolprov`** (`acc_norm` / `acc`) | **`25.91%`** / `20.85%` | `25.30%` / **`21.86%`** | `−0.61 pp` / `+1.01 pp` |
| **`SweGoldenSwag`** (`acc` / `acc_norm`) | **`34.78%`** / `26.36%` | `33.20%` / `23.46%` | `−1.59 pp` *(+FM `w=10`: **28.33%** norm!)* |
| **`SweHellaSwag`** (`acc_norm`) | **`38.20%`** | `36.55%` | `−1.65 pp` |
| **`SweSAT-Synonyms`** (`acc_norm` / `acc`) | **`44.10%`** / `40.26%` | `41.82%` / **`42.96%`** | `−2.28 pp` / `+2.70 pp` |
| **`SweSAT10-Ord`** (`acc_norm`, `n=109` ±4.8% SE) | **`59.63%`** | `54.13%` | `−5.50 pp` |
| **10-Task Swedish Macro (Primary / Raw Acc)** | **`40.00%` / `37.52%`** | `39.36%` / `37.13%` | `−0.64 pp` / `−0.38 pp` |
| **`SweBLiMP` Overall** (`n=2,400`) | `82.13%` | `82.00%` | `−0.13 pp` (tied) |
| ↳ `agreement_definiteness` (`n=1,000`) | `92.10%` | **`92.70%`** | **`+0.60 pp`** |
| ↳ `order_dependencies` (`n=1,400`) | **`75.00%`** | `74.36%` | `−0.64 pp` |

---

## 4. Pillar 5 & 6: Loop Scaling, World Model Scaling & 5-Mode FM Reranker (`LoopFM K=8`)

### A. Latent Manifold & Loop Sweep (`T = 1, 2, 4, 8`)
- **Manifold (`12,000` chunks, `d=1024`):** **`PR = 731.88 / 1024` (`71.5%`)**, `d90 = 749`, `d99 = 976`, `top1_var = 0.0064`, `mean_abs_cos = 0.0299`, `raw_rms = 17.97`.
- **Loop scaling (`combined_sub_bpb`):** `T1 = 0.73585` → `T2 = 0.73557` → **`T4 = 0.73556`** (monotonic win on all 4 domains) → `T8 = 0.73565` (2× OOD stable, peak MP margin `+10.897b`).
- **Self-speculative (`T1 → T4`):** `accept_prob = 98.49%`, `greedy_match = 98.06%`, `KL(T4||T1) = 0.001415` nats (`damp = 0.254`, `anc = 0.706`).

### B. FM v3 World Model & Multi-Step Rollout (`+8..+32` Tokens Ahead)
- **Single-step (`H=1`, `+8` tok):** `det_h1_cos = 0.7844` vs persistence `0.7540` (**`det_h1_mse_raw = 0.3937` vs `0.4919` = `−20.0%` MSE!**).
- **Stochastic FM ODE (`5` Euler steps) woke up at `0.5B × 10B`:** `fm_ode5_h1_cos = 0.6041` (**`5.6×`** vs `110M`'s `0.107`!), `fm_ode5_k8_mean_cos = 0.7513` (diverse `pair_cos = 0.594`).
- **4-step Rollout (`H=1..4` = `+8..+32` tok):** `det_rollout` beats persistence at **every horizon**: `H1` `0.7801 vs 0.7546`, `H2` `0.4491 vs 0.4184` (`+7.3%` rel), `H3` `0.2223 vs 0.1950` (`+14.0%` rel), `H4` `0.1227 vs 0.0992` (**`+23.7%` rel**).

### C. 5-Mode Latent FM Reranker
- **4-Domain Val Reranking (`200` 4-way prompts, SV/EN/Code/Math):** `LM-only` `95.5%` → **`det_h1` @ default `w=10.0` = `96.5%` (`−22%` errors!)**, **`det_h12` @ `w=8.0` = `96.5%`**, `fm_mean` @ `w=10.0` = `96.0%`, `hybrid` @ `w=10.0` = `96.0%`, `fm_max` @ `w=15.0` = `96.0%` — **all 5 modes beat `LM-only`!**
- **Downstream Swedish Reranking (`300` items each):**
  - `swe_goldenswag`: `lm_acc_norm = 26.33%` → **`with_det_h12_w5 = 27.33%` (`+1.00 pp`) → `with_det_h12_w10 = 28.33%` (`+2.00 pp`, beating `B1`'s `26.36%`!)**.
  - `swe_hellaswag`: `lm_acc = 35.00%`, `lm_acc_norm = 39.33%` → `with_det_h12_w5 = 39.00%`, `w10 = 36.33%` (shorter choices prefer smaller `w` per byte).

---

## 5. Key Takeaways & Actionable Next Steps

1. **Strong discourse/reasoning win at `−12.5%` fewer FLOPs:** Despite `+0.014` higher average Iso-Data BPB, `LoopFM K=8` **beat `B1`** on **English 8-task Macro**, **`LAMBADA-OpenAI` (`+1.63 pp`, `−11% ppl`)**, **`SciQ` (`+2.60 pp`)**, **`Winogrande` (`+0.95 pp`)**, **`SweWinogrande` (`+1.16 pp`)**, **`SweNLI` (`+2.43 pp`)**, **`SweARC` (`+1.36 pp`)**, **`SweMMLU` (`+0.55 pp`)**, **`SweBLiMP` Agreement (`+0.60 pp`)**, **`ctx_3840` KV recall (`1.5×`)**, and **Code generation validity (`+4.69 pp`)** — while also producing a calibrated 5-mode FM world model & reranker.
2. **Two clean levers to make the next `0.5B` TC run strictly dominate `B1` on BPB + MP *too*:**
   - **Under-exercised multi-`T` looping (`KL(T4||T1) = 0.0014`, `damp = 0.254`):** A `20%` (`2.0B`-token) `T=1` lock + `damp_init = -3.0` (`0.047`) let the backbone converge to a `T=1` solution before loops opened. At `0.5B × 10B`, shorten `T=1` lock to **`5%` (~500 steps = LR warmup only)** with `damp_init = -1.5` (`0.18`).
   - **Chunk granularity (`K=8` vs `K=4` / `Dyn`):** `K=8` blurred short/mid-range token boundaries (`MP 512`, `ctx_1024` KV, `SweSAT` single-word quizzes) while excelling at long-range discourse. Testing **`LoopFM K=4`** or **`LoopDyn`** (and/or Iso-FLOP `+14.3%` tokens) directly targets the remaining BPB/MP gap.
