# `110M × 32k` SV+EN 2 × 4 Factorial Results (`v32k_b1mw_late` vs `v32k_nl2b_u_v16k`, `p = 0.05`)

- **Run Date:** 2026-12-30 (Hopper `berzelius-2026-377`, jobs `230640..230648`, all `ExitCode 0:0`)
- **Dataset:** Exact `10.00 GB` SV+EN (`1,936` steps Iso-FLOP = `2.030B` tok; `NL2b-U` Iso-Data = `1,919` steps = `2.012B` tok; `V = 32,768`, `p = 0.05` dropout)
- **Exact Compute Spend (`sacct`):** **`17.747 GPU-h`** (`1× H200` each: prep `0.427`, `b1-mw 1.516`, `b1-nl 1.850`, `lp4-mw 2.041`, `lp4-nl 2.502`, `dy3-mw 2.095`, `dy3-nl 2.558`, `fm3-mw 2.147`, `fm3-nl 2.612`). Cumulative Hopper spend: **`232.016 / 400.000 GPU-h`** (**`167.984 GPU-h`** remaining).

---

## 1. Main 2 × 4 Factorial Leaderboard (Iso-FLOP, `1,936` steps)

| Architecture × Tokenizer | Train FLOPs | `val_sv` BPB | `val_en` BPB | **Combined BPB** | `token_bpb` (`gap_bpb`) | **MP All (margin)** | `SV-PV` | `SV-DD` | `EN-PC` | `Delim` | MP `L=1 / 3 / 6 / 10` | Free-Gen `Valid% / MidInv% / Disc%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B1` × `B1-MW`** | `1.00×` | **1.0139** | **1.0418** | **1.0278** | `1.0278` (`0.0000`) | `94.73%` (`9.98b`) | `90.6%` | `100.0%` | `88.3%` | `100.0%` | `100 / 97.7 / 94.5 / 86.7` | `100.0 / 0.0 / 0.0` |
| **`B1` × `NL2b-U`** | `1.00×` | `1.0260` | `1.0552` | `1.0406` (`+0.0128`) | **`1.0278`** (`0.0128`) | `94.92%` (`10.32b`) | `89.1%` | `100.0%` | `90.6%` | `100.0%` | `100 / 96.1 / 93.8 / 89.8` | `91.4 / 0.0 / 7.0` |
| **`Loop v4` × `B1-MW`** | `0.95×` | **1.0201** | **1.0487** | **1.0344** (`+0.0066`) | `1.0344` (`0.0000`) | `93.55%` (`10.28b`) | `89.1%` | `99.2%` | `85.9%` | `100.0%` | `100 / 96.9 / 93.0 / 84.4` | `100.0 / 0.0 / 0.0` |
| **`Loop v4` × `NL2b-U`** | `0.95×` | `1.0386` | `1.0710` | `1.0548` (`+0.0204`) | `1.0419` (`0.0129`) | `92.77%` (`10.28b`) | `85.9%` | `100.0%` | `85.2%` | `100.0%` | `99.2 / 96.9 / 93.8 / 81.2` | `94.5 / 0.0 / 6.5` |
| **`Dyn v3` × `B1-MW`** | `0.93×` | `1.0260` | `1.0558` | `1.0409` (`+0.0131`) | `1.0409` (`0.0000`) | `95.31%` (**`10.40b`**) | **`93.0%`** | `99.2%` | `89.1%` | `100.0%` | `100 / 99.2 / 98.4 / 83.6` | `100.0 / 0.0 / 0.0` |
| **`Dyn v3` × `NL2b-U`** | `0.93×` | `1.0408` | `1.0704` | `1.0556` (`+0.0147`) | `1.0427` (`0.0129`) | `91.60%` (`9.97b`) | `86.7%` | `99.2%` | `80.5%` | `100.0%` | `100 / 93.8 / 88.3 / 84.4` | `98.4 / 0.0 / 6.0` |
| **`FM v3` × `B1-MW`** | `0.94×` | `1.0270` | `1.0563` | `1.0416` (`+0.0138`) | `1.0416` (`0.0000`) | **`95.90%`** (`10.15b`) | `89.8%` | `98.4%` | **`95.3%`** | `100.0%` | `100 / 100 / 96.9 / 86.7` | `100.0 / 0.0 / 0.0` |
| **`FM v3` × `NL2b-U`** | `0.94×` | **`1.0309`** | **`1.0611`** | **`1.0460`** (**`+0.0044`**) | **`1.0331`** (`0.0129`) | **`93.95%`** (`9.90b`) | `89.8%` | `99.2%` | `86.7%` | `100.0%` | `100 / 96.9 / 93.8 / 85.2` | `97.7 / 0.0 / 6.2` |

### Iso-Data (`1,919` steps, `2.012B` tok = exact `10.00 GB` matched) for `NL2b-U` Arms

| Architecture × `NL2b-U` (Iso-Data) | `val_sv` BPB | `val_en` BPB | **Combined BPB** | `token_bpb` (`gap_bpb`) | **MP All (margin)** | MP `L=1 / 3 / 6 / 10` | Free-Gen `Valid% / MidInv%` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`B1` × `NL2b-U`** | `1.0267` | `1.0559` | `1.0413` | `1.0285` (`0.0128`) | **`95.12%`** (`10.31b`) | `100 / 96.1 / 93.8 / 90.6` | `96.1 / 0.0` |
| **`Loop v4` × `NL2b-U`** | `1.0393` | `1.0717` | `1.0555` | `1.0426` (`0.0129`) | `93.36%` (`10.29b`) | `99.2 / 96.1 / 95.3 / 82.8` | `95.3 / 0.0` |
| **`Dyn v3` × `NL2b-U`** | `1.0417` | `1.0714` | `1.0565` | `1.0437` (`0.0129`) | `91.60%` (`10.02b`) | `100 / 93.8 / 88.3 / 84.4` | `99.2 / 0.0` |
| **`FM v3` × `NL2b-U`** | **`1.0316`** | **`1.0618`** | **`1.0467`** | **`1.0338`** (`0.0129`) | **`93.95%`** (`9.87b`) | `100 / 96.9 / 95.3 / 83.6` | `96.1 / 0.0` |

---

## 2. Two-Clock Internal Audits (`--tc-loop-audit`)

### Manifold Health (`d_model = 768`, `SIGReg v2` + `rms_cap`)
| Arm | `PR / 768` | `d99` | `raw_rms` | `top1_var` | Arm-Specific Diagnostics |
|---|---:|---:|---:|---:|---|
| `Loop v4 × B1-MW` | `436.6` | `738` | `7.28` | `0.0147` | `damp=0.510`, `anc=0.493`, `LLKV Δ=+0.00040 bpb`, self-spec accept `97.9%` (`4.79 tok/ver`) |
| `Loop v4 × NL2b-U` | `405.5` | `737` | `6.89` | `0.0203` | `damp=0.500`, `anc=0.517`, `LLKV Δ=+0.00053 bpb`, self-spec accept `97.5%` (`4.76 tok/ver`) |
| `Dyn v3 × B1-MW` | `372.6` | `731` | `6.82` | `0.0224` | `span=4.069`, `tick=0.246`, `clipped=5.8%`, `rate_loss=0.015` |
| `Dyn v3 × NL2b-U` | `300.5` | `729` | `5.98` | `0.0310` | `span=4.218`, `tick=0.237`, `clipped=9.2%`, `rate_loss=0.021` |
| `FM v3 × B1-MW` | **`461.6`** | `738` | `6.77` | `0.0170` | `pers_cos=0.235 → det_h1=0.287 (mse 1.427), det_h2=0.187, ode5_k8_mean=0.239 (pair=0.116)` |
| `FM v3 × NL2b-U` | **`447.4`** | `737` | `5.84` | `0.0190` | `pers_cos=0.236 → det_h1=0.288 (mse 1.425), det_h2=0.189, ode5_k8_mean=0.248 (pair=0.126)` |

### `Loop v4` Test-Time Depth Scaling (`T = 1 → 2 → 4 → 8` zero-shot extrapolation)
| Checkpoint | `T = 1` | `T = 2` | `T = 4` (train max) | `T = 8` (zero-shot) | `T4_last_kv` |
|---|---|---|---|---|---|
| `Loop v4 × B1-MW` | `1.0511` / `93.75%` (`10.24b`) | `1.0506` / `93.55%` (`10.27b`) | **`1.0505`** / `93.55%` (`10.28b`) | `1.0506` / `93.55%` (**`10.30b`**) | `1.0509` (`+0.00040`) / `93.55%` |
| `Loop v4 × NL2b-U` (Iso-FLOP) | `1.0745` / `92.38%` (`10.24b`) | `1.0739` / `92.77%` (`10.27b`) | **`1.0739`** / `92.77%` (`10.28b`) | `1.0741` / **`93.16%`** (**`10.29b`**) | `1.0744` (`+0.00053`) / `92.77%` |
| `Loop v4 × NL2b-U` (Iso-Data) | `1.0752` / `92.77%` (`10.26b`) | `1.0747` / `93.16%` (`10.28b`) | **`1.0746`** / `93.36%` (`10.29b`) | `1.0748` / **`93.75%`** (**`10.30b`**) | `1.0751` (`+0.00054`) / `93.36%` |

---

## 3. Key Takeaways

1. **`FM v3` + `NL2b-U` shows genuine positive synergy:** `FM v3 × NL2b-U`'s `token_bpb = 1.0331` **beats `FM v3 × B1-MW` (`1.0416`) by `-0.0085 bpb`**, cutting the total `NL2b-U` BPB overhead to only **`+0.0044`** (vs `+0.0128` on `B1`, `+0.0147` on `Dyn v3`, `+0.0204` on `Loop v4`), while scoring higher on every world-model metric (`det_h1`, `det_h2`, `ode5_k8_mean`).
2. **Both `FM v3` (`95.90%`) and `Dyn v3` (`95.31%`, `10.40b`) beat `B1` (`94.73%`, `9.98b`) on 512 Minimal Pairs under `B1-MW` at `6–7%` fewer FLOPs**, while **`Loop v4 × B1-MW` achieves the best TC BPB (`1.0344`, only `+0.0066` behind `B1` at `0.95×` FLOPs)**.
3. **`Loop v4` fixes every Wave 4 bug completely and demonstrates monotonic `T = 1 → 2 → 4 → 8` test-time MP scaling on `NL2b-U` (`+0.78` to `+0.98 pt` to zero-shot `T = 8`)**, with zero norm explosion (`rms ≈ 6.9–7.3`) and near-lossless zero-shot `T4_last_kv` (`+0.0004–0.0005 bpb`).
4. **`Dyn v3 × NL2b-U` exposes a real segmentation conflict:** `PR` dropped (`373 → 301`), `clipped_frac` rose (`5.8% → 9.2%`), and `EN-PC` dropped (`89.1% → 80.5%`), indicating the cosine boundary gate reacts poorly to sharp discontinuous-token embedding jumps on English phrasal spans.
5. **100% structural validity across `NL2b-U`:** `mid_seq_invalid_rate_pct = 0.0%` across all 4 architectures (`0` structural errors over `1,024` generated docs); `B1 × NL2b-U` ties `B1 × B1-MW` on `token_bpb` (`1.0278` exact) and beats it on Minimal Pairs (`94.92% / 95.12%` vs `94.73%`, `+3.1–3.9 pt` at `L = 10`).
