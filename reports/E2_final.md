# E2 final report: future-state auxiliary losses at 2.5B tokens (closed 2026-12-05)

**Status:** E2 is closed (owner, D-062).
- Three arms ran under the single-seed screening policy (D-057). One is negative, two are neutral; none is a candidate.
- Round 2 closed without testing R2-A at its preregistered trunk dose (§4). H9 (E2-PC) is not approved.

**Sources:**
- prereg `docs/prereg/E2_screen.md` and `docs/prereg/E2_round2.md`, with all amendments;
- arm notes `reports/e2_screen/h{1,2,3}_note.md`;
- A1 report `reports/A1_two_timescale.md`;
- gate log `reports/e2_screen/decisions.jsonl`.

**Dose convention:** every dose names its parameter group, its batch convention and whether λ is included. Unless
stated otherwise, a dose is the trainer's monitor value: backbone group, global-batch mean gradients over 256
sequences, λ included.

## 1. Question and design

**Question:** does adding a multi-horizon future-state prediction loss to pretraining from scratch lower per-document
bits per byte at the 2.5B-token scale, beyond the seed noise floor?

**Protocol (d2.5B):**
- the baseline recipe unchanged: same data and data order, seed 0, global batch 256 × 4,096, peak LR 4e-3, WSD;
- trunk to step 1,907, a 477-step decay to step 2,384, then the H100 eval suite.

### 1.1 Round 1: future-state targets (screen redesign of 2026-12-03)

**Target space:**
- u_t = RMSNorm(h_t) at layer 24;
- c_t = u_t − μ, with μ a bias-corrected running mean (decay 0.99);
- z_t = normalize(P c_t), with P a fixed random orthonormal 1024 → 256 projection.

**Predictions and loss:**
- predictions are normalize(g_k(h^final_t)), with g_k a 2-layer MLP (1024 → 1024 → 256, SiLU);
- loss Σ_k w_k · mean(1 − cos) over horizons k ∈ {1, 2, 4, 8, 16}, weights {1, 1, 1, 1, 0.5}, with same-document
  masks.

**Dose:** λ_ref = 0.07 / 0.736 = **0.0952**.
- 0.736 is the median per-micro-batch ratio |∇aux| / |∇CE| over all backbone parameters, at `s0_2.0B_s`, with
  trained heads (frozen-baseline method), 4-sequence micro-batches.
- A 500-step linear warmup.

**Planned runs:**

| Run | Variant | λ |
|---|---|---|
| 1 | MTP control (t+2) | 0.0239 |
| 2 | shuffled-target control | λ_ref |
| 3 | main, multi-horizon, self-target | λ_ref |
| 4 | main, low dose | λ_ref / 4 |
| 5 | main, high dose | 4 · λ_ref |
| 6 | EMA teacher | λ_ref |
| 7 | next-state only (k = 1) | λ_ref |

### 1.2 Single-seed policy (D-057, owner, 2026-12-04 17:50)

- Each arm runs once (seed 0) and is compared with the 5-seed baseline mean at d2.5B. The comparison is per-document
  bpb on `val_fwe_clean` and `val_web_raw`, with T = 2 × seed SD = 0.00110 and 0.00130.
- **Verdicts:**
  - candidate: Δ ≤ −T on one metric and < +T on the other;
  - negative: Δ ≥ +T on one metric;
  - neutral: otherwise.
- Controls and replications run only for candidates (H7).
- Under the policy, **H1 = run 3** and **H2 = run 4**. Runs 1, 2, 5, 6 and 7 were never run.

### 1.3 Round 2: residual (lookahead) targets

- **Targets:** y = P c; m_t = causal EMA of y (γ = 0.95, reset at document starts).
  - R2-A's target is normalize(mean y_{t+1..t+16} − m_t): the future minus what a running mean already predicts.
- **Realized-dose controller** (ratio smoothing):
  - r̄ ← 0.7 r̄ + 0.3 D̂ / λ, and λ ← λ · clip((D*/λr̄)^0.5, 0.8, 1.25), within [λ_ref / 32, λ_ref];
  - start at λ_ref / 4, active after the 500-step warmup, monitor every 100 steps;
  - D* = 0.07 × k_cal = **0.110**, with flag band 0.077–0.154.
- **H3 = R2-A** with this controller. R2-B and the round-2 shuffled control ran only if R2-A was a candidate.

## 2. Results

### 2.1 Verdicts

| Arm | `val_fwe_clean` | Δ (× T) | `val_web_raw` | Δ (× T) | Δ vs seed 0 | Verdict |
|---|---|---|---|---|---|---|
| Baseline mean (5 seeds) | 0.87757 | T = 0.00110 | 0.91875 | T = 0.00130 | — | — |
| Baseline range | 0.87672–0.87822 | | 0.91765–0.91936 | | | |
| **H1**, run 3 (λ_ref) | 0.88063 | **+0.00305** (2.8) | 0.92201 | **+0.00326** (2.5) | +0.00309 / +0.00323 | **negative** |
| **H2**, run 4 (λ_ref / 4) | 0.87846 | **+0.00089** (0.8) | 0.91969 | **+0.00094** (0.7) | +0.00092 / +0.00091 | neutral |
| **H3**, R2-A + controller | 0.87827 | **+0.00070** (0.6) | 0.91956 | **+0.00081** (0.6) | +0.00073 / +0.00078 | neutral (flagged: dose, benchmarks) |

- **Every arm is above the highest baseline seed on both sets.** H3 exceeds the highest seed on `val_fwe_clean` by only
  0.00005.
- **Pairing check:** each arm's decay-branch gradient-norm peak is at step 2,045, like all five seeds.
- **H100 time:** ≈ 7.9 h (H1), 7.9 h (H2), 8.0 h (H3), including evals.

### 2.2 Cost follows the realized dose (`figures/E2_dose_cost.png`)

| Arm | Target | λ | Trunk dose (monitor mean) | Decay dose | Median per micro-batch | Δ `fwe_clean` | Δ `web_raw` |
|---|---|---|---|---|---|---|---|
| H1 | future state | 0.0952 | **0.109** (steps 500–1,750) | 0.175 (steps 2,000, 2,250) | 0.054 (4-seq., measured, step 1,907) | +0.00305 | +0.00326 |
| H2 | future state | 0.0238 | **0.024** (steps 500–1,750) | 0.038, 0.063 | 0.015 (8-seq., logged, step 1,750) | +0.00089 | +0.00094 |
| H3 | R2-A residual block | 0.024 → 0.0952 (cap from step 1,100) | **0.029** (steps 500–1,900) | 0.077–0.121 (mean 0.103) | 0.003 → 0.036 (8-seq., logged) | +0.00070 | +0.00081 |

- **Same target (H1 vs H2):** a quarter of the λ gives a 4.6× lower realized dose and a 3.4–3.5× smaller cost. The
  cost is roughly proportional to the dose. Two points; descriptive.
- **Across targets (H2 vs H3), descriptive:** at a similar trunk dose, R2-A costs slightly less.
  - On paired documents, H3 − H2 = −0.00019 (`fwe_clean`) and −0.00014 (`web_raw`); the document-bootstrap CIs
    exclude 0.
  - H3's decay dose was twice H2's.
- **Not an arm with a gain:** no point lies below 0.

![E2 dose vs cost](figures/E2_dose_cost.png)

### 2.3 Paired documents and position within the document (S-c)

**Paired vs seed 0** (1,000-sample document bootstrap; it covers documents, not seeds):

| Arm | `val_fwe_clean` Δ (95% CI) | `val_web_raw` Δ (95% CI) | Δ vs seeds 1–4 (`fwe_clean`) |
|---|---|---|---|
| H1 | +0.00309 (+0.00299 … +0.00319) | +0.00323 (+0.00314 … +0.00332) | +0.0039, +0.0030, +0.0024, +0.0028 |
| H2 | +0.00092 (+0.00082 … +0.00101) | +0.00091 (+0.00082 … +0.00101) | +0.0017, +0.0009, +0.0002, +0.0007 |
| H3 | +0.00073 (+0.00064 … +0.00083) | +0.00078 (+0.00068 … +0.00087) | +0.0016, +0.0007, +0.00005, +0.0005 |

**Per-position Δ vs the 5-seed mean:**

| Position bin (bytes `fwe` / `web`) | H1 `fwe` | H2 `fwe` | H3 `fwe` | H1 `web` | H2 `web` | H3 `web` |
|---|---|---|---|---|---|---|
| [0, 32) (3% / 4%) | +0.00232 | +0.00035 | +0.00048 | +0.00229 | +0.00076 | +0.00130 |
| [32, 128) (10% / 12%) | +0.00261 | +0.00093 | +0.00063 | +0.00295 | +0.00097 | +0.00103 |
| [128, 512) (30% / 33%) | +0.00298 | +0.00095 | +0.00062 | +0.00321 | +0.00095 | +0.00085 |
| [512, end) (57% / 51%) | +0.00321 | +0.00087 | +0.00076 | +0.00344 | +0.00094 | +0.00069 |

- **No bin gains** in any arm.
- **H1:** the cost grows slightly with position and is above all five seeds in every bin.
- **H2:** flat at ≈ +0.0009 after 32 tokens.
- **H3:** on `web_raw`, largest at the document start.

### 2.4 Token-equivalent readout (descriptive; `figures/E2_te_curves.png`)

TE = baseline tokens needed to reach the arm's loss ÷ the arm's tokens; > 1 = ahead.

| Arm | Trunk TE @500 | @1,000 | @1,500 | @1,907 | Decayed `fwe_clean` | Decayed `web_raw` | Trunk shape |
|---|---|---|---|---|---|---|---|
| H1 | 0.961 | 0.967 | 0.967 | 0.956 | 0.944 (−5.6% tokens)* | 0.941 (−5.9%)* | below the band throughout, flat: cost |
| H2 | 0.990 | 0.988 | 0.989 | 0.990 | 0.984 (−1.6%)* | 0.982 (−1.8%)* | at or below the band's lower edge, flat |
| H3 | 0.990 | 0.994 | 0.996 | 0.998 | 0.987 (−1.3%)* | 0.985 (−1.5%)* | inside the band: no clear effect |
| Seed band | 0.962–1.026 | 0.990–1.019 | 0.996–1.014 | 0.986–1.010 | 0.985–1.020 | 0.986–1.026 | |

\* extrapolated: the arm is worse than the decayed 2.5B baseline.

- **H3** is the only arm whose trunk stays inside the seed band, while its trunk dose was low. Its decayed point,
  after a decay at D*, sits at the band's lower edge.

![E2 TE curves](figures/E2_te_curves.png)

### 2.5 Benchmarks (no-regression; 8 tasks, HF path; `scripts/bench_flag.py`)

| Arm | 8-task mean (z vs seeds) | Tasks below the baseline mean | Lowest task (z) | Per-task rule | Mean flag (D-062) |
|---|---|---|---|---|---|
| Baseline | 0.4626 ± 0.0038 | — | — | — | — |
| H1 | 0.4637 (+0.3) | 5 of 8 | LAMBADA −1.7 | pass | — |
| H2 | 0.4597 (−0.8) | 4 of 8 | OpenBookQA −1.9 | pass | — |
| H3 | 0.4563 (−1.65) | 7 of 8 | HellaSwag −1.9 | pass | **flagged** |

## 3. Mechanism

**A1: the next-token objective already extracts the predictable future** (`reports/A1_two_timescale.md` §2.5, §5.6).
- On residual targets (the future minus a causal running mean of past states), the current state adds ΔR² 0.021–0.027
  at k = 1 (layers 20–28).
  - It adds ≤ 0.002 at k = 4 and 8, and ≈ 0 at k = 16.
  - This is unchanged from 2.5B to 10B tokens.
- The same holds in all 7 models tested: ours, SmolLM2 135M–1.7B and Qwen3.5 0.8B–2B, at k ≥ 4, up to 2B parameters.
- **So beyond one token, what is predictable about future states is what a running mean already holds.** A
  future-state auxiliary at k ≥ 4 has nothing to add.
  - R2-A's target is exactly that residual.
  - Round 1's targets are mostly the slow document component, which the model already carries.

**Gradient conflict (backbone, global batch, single batches):**
- **Parameter level:**
  - H1: cos(∇aux, ∇CE) = −0.24 at step 1,907, against −0.04 … −0.07 at the calibration point;
  - H2: near zero after step 500 (−0.03 … +0.02);
  - H3: mean −0.01 in the trunk, −0.16 … +0.03 in the decay, more negative as the dose rises.
- **Per token at the head's input (S-f, run 3, step 1,907):** median cos +0.036; 0.3% of tokens below −0.1.
- **Reading:** the conflict appears only after summing over tokens and through the backbone, and it grows with the
  dose. The cost tracks the dose whether or not the conflict is visible.

**Dose drift is mostly a batch-convention effect:**
- In H1, the global ÷ median-per-micro-batch ratio rose from 1.57 (calibration, 256 sequences) to 2.79 (step 1,907).
- CE's gradient noise averages out over the global batch while the aux gradient stays coherent. So the global-batch
  dose rose (0.066 → 0.14 over steps 500–1,500), while the per-micro-batch dose stayed near the calibrated 0.07
  (0.054 at step 1,907).

## 4. What was not tested

- **R2-A at D* through the trunk.**
  - H3's controller was capped at round 1's λ_ref (0.0952). R2-A's own λ_ref (round-2 prereg §3, not calibrated
    before launch) is 0.463, 4.9× larger.
  - The trunk dose averaged 0.029 (26% of D*); only the decay ran at D* (mean 0.103). The in-run flag triggered
    (15 of 19 controller steps outside the band).
  - Round 2 closed on three grounds (prereg note of 2026-12-05 13:15): A1's one-token lookahead; cost tracking dose
    with no bin gaining; H3's decay at D* moving its decayed TE to the band's lower edge.
- **The controls:** MTP-matched (run 1) and shuffled-target (run 2), and R2-A's own shuffled control. Under D-057 they
  run only for a candidate.
- **The high dose** (run 5, 4 · λ_ref): not needed, since the cost rose with the dose.
- **The EMA teacher** (run 6), **next-state-only k = 1 targets** (run 7), **R2-B**, and the iso-FLOP control.
- **k = 1** is where A1 does find a lookahead increment (ΔR² 0.02–0.03). A k = 1 target is close to what next-token
  prediction already trains, and it was not tested.
- **Seeds:** every arm is one seed (seed 0, the same init and data order as baseline seed 0); no replication was
  triggered.
- **EJ's learned-field half:** dropped with E2 (D-062). EJ's baseline-dynamics verdict is reported separately.

## 5. Methods lessons

1. **Dose conventions:**
   - name the parameter group (backbone vs layers), the batch convention (median per micro-batch of n sequences, or
     the global batch of n sequences) and whether λ is included;
   - the global ÷ median ratio grows with the batch size (round 1 at 64 sequences: 0.75; at 256 sequences: 1.57), so
     ratios are compared only at the same batch size.
   - A run-3 "dose drift" that looked like the aux pushing harder was mostly this convention effect (D-053
     Amendment 2).
2. **Per-target calibration (D-062 Q6, now a standing rule):** calibrate the target's own λ_ref and k_cal; set D* from
   that target's own k_cal; cap λ at 4 × its own λ_ref; run a 300-step controller check before the main run.
   - H3 ran with another target's λ_ref, which capped its controller.
   - Its smoke test showed λ rising to the cap, and that was misread as early-training behaviour.
3. **Controller design:** smoothing the realized dose D̂ mixes doses measured at different λ values and overshoots.
   Smoothing the dose per unit λ passes the step, ramp and noise tests (adopted 2026-12-04).
4. **TE vs raw bpb gaps:**
   - Run 3's trunk bpb gap against seed 0 halved between steps 500 and 1,500 (+0.0071 → +0.0031). Its TE stayed flat
     at ≈ 0.96, because the baseline's slope per log token fell at the same rate (0.24 → 0.10 bpb per unit ln
     tokens).
   - A shrinking bpb gap across training stages is not catching up. Read gaps in token terms.
5. **Single-seed screening with paired documents:** per-document totals paired against seed 0 give tight document CIs
   (±0.0001). The seed-to-seed spread (0.0002–0.002 against seeds 1–4) is the real uncertainty, which is why the
   verdicts use the 5-seed band.

## 6. Conclusion

At the 2.5B-token scale, future-state auxiliary losses cost bits per byte roughly in proportion to their realized
dose. The cost is +0.0031 / +0.0033 at the calibrated dose, +0.0009 at a quarter of it and +0.0007 / +0.0008 for the
residual-target variant at a similar low trunk dose. No arm, dose or position within the document shows a gain.
A1's measurements across seven models give the reason: beyond one token, the predictable part of the future hidden
states is what a running mean of the past already contains. The next-token objective already extracts it, so an
auxiliary loss on future states adds no signal, only gradient that competes with the main loss. R2-A at its intended
trunk dose was not tested, and every arm is a single seed. Both limits leave the conclusion in the same direction.

## Provenance

- **Gate log:** `reports/e2_screen/decisions.jsonl`; eval files `reports/eval/e2/{docval,bench,packed}_e2r{3,4}.json`,
  `*_e2h3.json`; training records `reports/e2/<run>/metrics.jsonl`.
- **S-c:** `reports/e2_screen/h{1,2,3}_sc_per_position.json` (per-document totals in `analysis_cache/sc/`).
- **TE:** `reports/{h1_run3,h2_run4,h3_r2a}/te_readout.json`, `reports/te_summary.md`.
- **Figures:** `scripts/e2_final_figs.py`.
- **Calibration:** `reports/e2_lambda_calibration/` (`s0_2.0B_s_fs-final_L24*.json`,
  `s0_2.0B_s_r2a-block16_L24.json`).
- **Benchmarks flag:** `scripts/bench_flag.py`.
