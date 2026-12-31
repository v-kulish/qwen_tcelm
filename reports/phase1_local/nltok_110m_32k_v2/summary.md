# `110M × 32k v2` Clean `NL2b-U` + Architecture Fixes Results (`nl2b_u_v20k_s50`, `p = 0.05`)

- **Run Date:** 2026-12-30 – 2026-12-31 (Hopper `berzelius-2026-377`, git `072b10d`, all 6 final runs `ExitCode 0:0`)
- **Tokenizer (`230817`):** Clean `NL2b-U` (`nl2b_u_v20k_s50`, `V = 32,767`, `base = 19,660` [60%], `contig = 12,399`, `El = 708`, `allow_d0 = True`, `min_pmi = 3.0`, `min_split_frac = 0.50`, `ban_punct_pairs = True`, `scope_mode = "punct_clause"`, `p = 0.05` dropout). Passed 100% of automated diagnostic gates (`B/tok = 4.892`, `gap_bpb = 0.00393`, `d0% = 6.9%`, `≥90%d0 = 1.2%`, `d0_bit_share = 3.8%`, `has_the_of = False`, `EN-PC G/B = 24/1`, `Delim = 64/0`, `RT/OOB/Wall = 0/0/0.0`).
- **Dataset:** Exact same `10.00 GB` SV+EN Iso-Data stream (`2,703,840` docs) & locked `val_sv` / `val_en` as Wave 1 (`1,936` steps Iso-FLOP = `2.030B` tok; `1,923` steps Iso-Data = `2.016B` tok). All 4 looped arms used `20% T = 1` warmup lock (steps `1..387`) + `loop_damp_init_logit = -3.0`.
- **Mid-Run Fix (`072b10d`):** Caught `ste_smooth` amplifying `SIGRegCurv`'s `L_curv` gradient `24×` into `tc_dyn_gate` (pinning `p ≈ 0.49` on initial `230832` / `230835`); cancelled both, replaced with crisp `c_raw + real gate_c (0.5 + 0.5*p_end) + dyn_sharpness_weight = 0.10`, and relaunched as `230861` (`Dyn v4`) & `230862` (`LoopDyn D1`).
- **Exact Compute Spend (`sacct`):** **`15.769 GPU-h`** total for Wave 2 (`1× H200` each: failed `230815` `0.071`, prep `230817` `0.266`, cancelled `230832/230835` `0.538 + 0.418`, completed runs `B1 1.862`, `Loop K=4 2.495`, `Loop K=8 2.256`, `LoopFM K=8 2.359`, `Dyn v4 2.691`, `LoopDyn D1 2.814`).
  - **Cumulative Hopper spend (all 68 jobs, 30-day `sacct`):** **`247.786 / 400.000 GPU-h`** (**`152.214 GPU-h`** remaining).

---

## 1. Wave 2 Main Leaderboard (Iso-FLOP, `1,936` steps = `2.030B` tok)

| Arm (`× NL2b-v2`, `p=0.05`) | `val_sv` BPB | `val_en` BPB | **Combined BPB** | `tok_bpb` (`gap_bpb`) | **MP All (margin)** | `SV-PV` | `SV-DD` | `EN-PC` | `Delim` | MP `L=1 / 3 / 6 / 10` | `L=10` (`PV / DD / PC / Dl`) | Free-Gen `Valid% / MidInv% / Lag / Disc%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B1`** | **1.01833** | **1.04553** | **1.03192** | `1.02877` (`0.00315`) | `93.16%` (`+10.25b`) | `91.4%` | `100.0%` | `81.2%` | `100.0%` | `100 / 98.4 / 91.4 / 82.8` | `81.2 / 100 / 50.0 / 100` | `98.4 / 0.0 / 0.015 / 0.96` |
| **`Loop v4 K=4`** | **1.02718** | **1.05506** | **1.04111** | `1.03795` (`0.00316`) | **`96.09%`** (`+10.30b`) | `91.4%` | `100.0%` | **`93.0%`** | `100.0%` | `100 / 99.2 / 95.3 / 89.8` | `78.1 / 100 / 81.2 / 100` | `97.7 / 0.0 / 0.019 / 1.13` |
| **`LoopFM K=8` (A2)** | `1.03117` | `1.05916` | `1.04515` | `1.04198` (`0.00317`) | `95.31%` (`+10.57b`) | **`94.5%`** | `100.0%` | `86.7%` | `100.0%` | `100 / 97.7 / 95.3 / 88.3` | `84.4 / 100 / 68.8 / 100` | `99.2 / 0.0 / 0.020 / 1.31` |
| **`Dyn v4`** *(fixed `072b10d`)* | `1.03159` | `1.06009` | `1.04583` | `1.04265` (`0.00317`) | `95.12%` (`+10.14b`) | `87.5%` | `100.0%` | **`93.0%`** | `100.0%` | `100 / 98.4 / 94.5 / 87.5` | `68.8 / 100 / 81.2 / 100` | `97.7 / 0.0 / 0.017 / 1.09` |
| **`LoopDyn D1`** *(fixed `072b10d`)* | `1.03312` | `1.06231` | `1.04770` | `1.04453` (`0.00318`) | `93.75%` (`+9.98b`) | `90.6%` | `100.0%` | `84.4%` | `100.0%` | `100 / 98.4 / 91.4 / 85.2` | `75.0 / 100 / 65.6 / 100` | **`100.0`** `/ 0.0 / 0.017 / 1.04` |
| **`Loop v4 K=8`** | `1.03390` | `1.06317` | `1.04852` | `1.04534` (`0.00318`) | `95.90%` (**`+11.12b`**) | **`94.5%`** | `100.0%` | `89.1%` | `100.0%` | `99.2 / 98.4 / 95.3 /` **`90.6`** | **`90.6`** `/ 100 / 71.9 / 100` | `99.2 / 0.0 / 0.016 / 1.08` |

### Iso-Data (`1,923` steps = `2.016B` tok, exact `10.00 GB` UTF-8 matched to Wave 1 `B1-MW`)

| Arm (`× NL2b-v2`, Iso-Data) | `val_sv` BPB | `val_en` BPB | **Combined BPB** | `gap_bpb` | **MP All (margin)** | MP `L=1 / 3 / 6 / 10` | `L=10` (`PV / DD / PC / Dl`) | Free-Gen `Valid% / MidInv%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B1`** | **1.01883** | **1.04604** | **1.03242** | `0.00315` | `92.97%` (`+10.23b`) | `100 / 98.4 / 91.4 / 82.0` | `78.1 / 100 / 50.0 / 100` | `98.4 / 0.0` |
| **`Loop v4 K=4`** | **1.02771** | **1.05559** | **1.04164** | `0.00316` | **`96.09%`** (`+10.23b`) | `100 / 99.2 / 95.3 / 89.8` | `78.1 / 100 / 81.2 / 100` | `98.4 / 0.0` |
| **`LoopFM K=8` (A2)** | `1.03186` | `1.05975` | `1.04579` | `0.00317` | `95.70%` (`+10.59b`) | `100 / 98.4 / 95.3 / 89.1` | `81.2 / 100 / 75.0 / 100` | `98.4 / 0.0` |
| **`Dyn v4`** | `1.03218` | `1.06070` | `1.04642` | `0.00317` | `95.12%` (`+10.12b`) | `100 / 98.4 / 94.5 / 87.5` | `68.8 / 100 / 81.2 / 100` | `96.9 / 0.0` |
| **`LoopDyn D1`** | `1.03363` | `1.06283` | `1.04822` | `0.00318` | `93.16%` (`+9.95b`) | `100 / 97.7 / 91.4 / 83.6` | `75.0 / 100 / 59.4 / 100` | **`99.2`** `/ 0.0` |
| **`Loop v4 K=8`** | `1.03449` | `1.06372` | `1.04909` | `0.00318` | `95.90%` (**`+11.10b`**) | `99.2 / 98.4 / 96.1 /` **`89.8`** | **`87.5`** `/ 100 / 71.9 / 100` | `98.4 / 0.0` |

---

## 2. Direct Wave 2 (`NL2b-v2`) vs Wave 1 (`NL2b-v1` & `B1-MW`) Delta Table (Iso-FLOP)

| Arm | Wave 1 `B1-MW` BPB / MP | Wave 1 `NL2b-v1` BPB / MP (`gap`) | **Wave 2 `NL2b-v2` BPB / MP (`gap`)** | **Δ Wave 2 vs Wave 1 `NL2b`** | **Δ Wave 2 vs Wave 1 `B1-MW`** |
|---|---|---|---|---|---|
| **`B1`** | `1.02784` / `94.73%` | `1.04062` / `94.92%` (`0.01284`) | **`1.03192`** / `93.16%` (`0.00315`) | **`-0.00870 bpb`** / `-1.76 pp` | `+0.00408 bpb` / `-1.57 pp` |
| **`Loop v4 K=4`** | `1.03438` / `93.55%` | `1.05476` / `92.77%` (`0.01291`) | **`1.04111`** / **`96.09%`** (`0.00316`) | **`-0.01365 bpb`** / **`+3.32 pp`** | `+0.00673 bpb` / **`+2.54 pp`** |
| **`Dyn (v3 → v4)`** | `1.04090` / `95.31%` | `1.05559` / `91.60%` (`0.01287`) | **`1.04583`** / **`95.12%`** (`0.00317`) | **`-0.00976 bpb`** / **`+3.52 pp`** | `+0.00493 bpb` / `-0.19 pp` |
| **`FM v3 K=4` → `LoopFM K=8`** | `1.04162` / `95.90%` | `1.04597` / `93.95%` (`0.01285`) | **`1.04515`** / **`95.31%`** (`0.00317`) | **`-0.00082 bpb`** / **`+1.36 pp`** | `+0.00353 bpb` / `-0.59 pp` |

---

## 3. Two-Clock Internal Audits (`--tc-loop-audit`)

### Manifold Geometry, Dynamic Segmentation & World Model (`d_model = 768`)
| Arm | `PR / 768` | `d90 / d99` | `raw_rms` | `top1_var` | Arm-Specific Diagnostics |
|---|---:|---:|---:|---:|---|
| **`Loop v4 K=4`** | **`446.0`** | `577 / 739` | `6.80` | **`0.0173`** | `LLKV Δ = +0.00017 bpb`, self-spec accept `98.36%` (`4.84 tok/verify`) |
| **`Loop v4 K=8`** | `422.9` | `610 / 747` | `6.62` | `0.0275` | `LLKV Δ = +0.00019 bpb`, self-spec accept `98.56%` (`4.86 tok/verify`) |
| **`LoopFM K=8` (A2)** | `380.9` | `602 / 745` | `6.14` | `0.0313` | `LLKV Δ = +0.00006 bpb`, self-spec accept **`98.94%`** (`4.90 tok/verify`); FM: `persist=0.248 → det_h1=0.294 (mse_raw 1.095, -27%), det_h2=0.204, k8_mean=0.225 (pair=0.102)` |
| **`Dyn v4`** | `377.0` | `556 / 729` | `8.76` | `0.0257` | `mean_span = 3.869`, `clipped = 7.98%`, `p_b = 0.307` *(vs Wave 1 `Dyn v3 × NL2b`: PR `300.5`, clip `9.2%`, EN-PC `80.5% → 93.0%`)* |
| **`LoopDyn D1`** | `355.2` | `547 / 729` | `9.69` | `0.0256` | `mean_span = 3.784`, **`clipped = 4.42%`** *(lowest clip rate!)*, `p_b = 0.306`; `LLKV Δ = +0.00029 bpb`, self-spec accept `98.15%` (`4.82 tok/verify`) |

### Test-Time Loop Scaling (`T = 1 → 2 → 4 → 8` & Zero-Shot `T4_last_kv`)
| Arm (Iso-FLOP) | `T = 1` (sub BPB / MP / L10) | `T = 2` | `T = 4` (train max) | `T = 8` (zero-shot) | `T4_last_kv` (`Δ vs T4`) |
|---|---|---|---|---|---|
| **`Loop v4 K=4`** | `1.05756` / `96.3%` / `90.6%` | `1.05726` / `96.1%` / `89.8%` | **`1.05718`** / `96.1%` / `89.8%` | `1.05736` / `96.1%` / `89.8%` | `1.05735` (`+0.00017`) / `96.3%` / `90.6%` |
| **`Loop v4 K=8`** | `1.06792` / `95.7%` / `90.6%` | `1.06774` / `95.5%` / `90.6%` | **`1.06768`** / **`95.9%`** / **`90.6%`** | `1.06785` / `95.5%` / `89.1%` | `1.06787` (`+0.00019`) / `95.7%` / `89.8%` |
| **`LoopFM K=8`** | `1.06347` / `95.3%` / `88.3%` | `1.06340` / `95.3%` / `88.3%` | **`1.06337`** / `95.3%` / `88.3%` | `1.06342` / `95.3%` / `88.3%` | `1.06343` (**`+0.00006`**) / **`95.5%`** / `89.1%` |
| **`LoopDyn D1`** | `1.06696` / `93.9%` / `85.2%` | `1.06660` / `93.8%` / `85.2%` | **`1.06653`** / `93.8%` / `85.2%` | `1.06698` / `93.4%` / `83.6%` | `1.06682` (`+0.00029`) / `93.8%` / `85.2%` |

---

## 4. Key Takeaways & `0.5B × 10B` Selection

1. **Clean `NL2b-v2` + `20% T = 1` warmup lock was a breakthrough across every architecture:** `gap_bpb` dropped **`4.1×`** (`0.01285 → 0.00316`), `Loop v4 K=4` improved **`-0.01365 bpb`** and **`+3.32 pp` MP** to a **new all-time project record of `96.09%`** (`PR = 446.0`), and all 6 arms achieved **`0.0%` mid-sequence structural errors** across `1,536` free-generated docs (`97.7%–100.0%` full validity, `0.015–0.020` tok buffer lag).
2. **Every single Two-Clock architecture beat `B1` on Minimal Pairs** (`93.75%–96.09%` vs `93.16%`) and at long-range `L = 10` (`85.2%–90.6%` vs `82.8%`), especially `EN-PC L10` (`65.6%–81.2%` vs `B1`'s `50.0%` — **`+15.6` to `+31.2 pp`**).
3. **`Dyn v4` (`072b10d`) completely eliminated Wave 1's `Dyn × NL2b` segmentation conflict:** Moving from `ste_smooth` to crisp `c_raw + real gate_c + sh=0.10` jumped `Dyn` by **`-0.00976 bpb`**, **`+3.52 pp` MP (`91.60% → 95.12%`)**, **`+12.5 pp` `EN-PC` (`80.5% → 93.0%`)**, and **`+76.5 PR` (`300.5 → 377.0`)** while cutting clip rate to `7.98%`.
4. **`LoopFM K=8` (F1a/A2) beats `Loop v4 K=8` on BPB (`-0.00337 bpb`) and adds proven inference-time lookahead:** In eval-only reranking on this exact checkpoint, its `det_h12` world model cut 4-way continuation errors in half (`93.0% → 96.5%`) and hit `31.7%` vs `13.3%` LM-only on hard self-sampled continuations. Lowering `backbone_grad_scale: 0.05 → 0.02` at `0.5B` should preserve `Loop K=8`'s higher `PR` (`423` vs `381`) alongside the `-0.0034 bpb` gain.
5. **`LoopDyn (D1)` trained cleanly (`100%` decode validity, lowest `4.42%` clip rate, strongest `-0.00043 bpb` `T=1→4` loop delta) but trailed both standalone `Loop v4 K=4` and standalone `Dyn v4`:** Jointly optimizing variable-stride boundaries and recurrent looping slightly compressed `PR` (`355.2`) and `EN-PC` (`84.4%`) at `110M × 2B`. Park `LoopDyn` for later investigation (e.g., pre-warming `Dyn` gates before unlocking `T > 1`).
6. **Recommended 4-Arm Lineup for `0.5B × 10B` (`~125–135 GPU-h` vs `152.2 GPU-h` remaining):** **`B1`**, **`Loop v4 K=4`**, **`LoopFM` (`K=8` or `K=4`, `backbone_grad_scale=0.02`)**, and **`Dyn v4`**.
