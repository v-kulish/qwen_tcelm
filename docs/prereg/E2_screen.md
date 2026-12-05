# Pre-registration: E2 screen (multi-horizon future-state prediction at 2.5B)

- **Status:** written 2026-12-03, before any E2 training run. No E2 result exists when this is committed.
- **Source:** `docs/TASK_E1_addons_E2_prep.md` §4.6 and §1.3; E1 TASK (`docs/TASK_P6_E1.md`) §11.
- **Amendments:** add a dated section at the end of this file. Never edit the rules above it. Under robustness rule 4,
  the verdict under the original rules is always reported, even if an amendment argues for a different rule.

## 1. Question

Does adding a multi-horizon future-state prediction loss to pretraining from scratch lower per-document bits per byte
at the 2.5B-token scale? The gain must exceed the seed-to-seed noise floor and beat two controls that add the same
parameters or a known auxiliary objective.

## 2. Preconditions (all needed before launch)

1. The G1 verdict and the E2 recommendation (E1 TASK §11) are written, and the owner has accepted the recommendation.
2. The placeholders are filled in from the accepted recommendation:
   - source (target) layer: item 1
   - predictor input: item 2
   - projection dimension and normalization: item 3
   - horizons: item 4

   Regenerate with `scripts/e2_screen_configs.py --layer L --dim K --horizons ... [--alt-dim K2]`. Commit the filled
   values as an amendment to this file (§10) before launch.
3. The owner's go and a budget for the screen. It is not part of the P6 cap.
4. `tests/test_e2.py` passes at the launch commit. That includes bit-identity with every E2 flag off.

## 3. Protocol (fixed)

- **Platform:** H100 (`tcelm-a`) only. No Spark-trained model is compared (robustness rule 6; the optional
  platform-equivalence run in TASK §5 has not been done).
- **Recipe:** `configs/train/baseline.yaml`, unchanged:
  - same data and data order
  - seed 0, with the init loaded through the normal path (the init fingerprint must match the x86 `s0_init` record)
  - global batch 256 × 4,096, peak LR 4e-3, WSD schedule
- **Scale (d2.5B protocol):**
  - trunk to step 1,907 with a hard stop (`train.stop_at_step=1907`)
  - then the 477-step decay branch to step 2,384, compared at its final step
  - then the full H100 eval suite (`scripts/eval_h100.sh`): per-document validation, packed protocol, 8 benchmarks
- **Variants** (`configs/train/e2/run{n}.yaml`, `configs/queues/e2_screen.queue`):

  | Run | Variant | Role |
  |---|---|---|
  | 1 | CE + parameter-matched extra MLP: `extra_mlp_params` equals the largest E2 variant's added parameters (6,822,144 at the placeholder values) | control |
  | 2 | CE + MTP, token t+2 (D-014) | control |
  | 3 | CE + next-state prediction (h = 1), self-target | E2 |
  | 4 | CE + multi-horizon, self-target | E2 |
  | 5 | CE + multi-horizon, EMA teacher (decay 0.999) | E2 |
  | 6 (optional) | The better of runs 4 and 5 (lower mean of the two primary bpb), with E1's alternate projection dimension. Run only if the recommendation names one. | E2 |

- **Fixed E2 hyperparameters** (one value each; nothing is tuned inside the screen):
  - λ cap 0.1, linear warmup from 0 over 500 steps
  - VICReg variance and covariance weights 0.04 each
  - predictor heads: 2-layer MLP with width 1,024 and SiLU
  - L2-normalized projection (unless item 3 of the recommendation says otherwise)
  - cosine loss per horizon with equal horizon weights
  - `same_doc` masks on every pair
- **Monitor:** `train.e2_monitor_every = 250` on the fixed monitor batch, which is the first 64 packed sequences of
  `val_fwe_small`.
- **Baseline:** the P6 seeds at d2.5B, s0–s4 (n = 5), or s0–s2 (n = 3) if the owner cuts s3/s4. The baseline uses the
  same H100 eval suite. "SD" below is the sample SD (ddof 1) over those seeds' per-document bpb at 2.5B, for the set
  in question, as in `reports/E0_tables.md`.

## 4. Primary metrics

Per-document bits per byte at the end of the d2.5B branch on:
- `val_fwe_clean` (val_fwe minus the 1,384 documents with more than 50% 13-gram overlap)
- `val_web_raw`

For a variant v and a set S: improvement Δ_S(v) = mean over baseline seeds of bpb_S − bpb_S(v). Positive is better.

## 5. Promotion rule

The threshold T_S for each primary set S:
- n = 5 baseline seeds: T_S = 2 × SD_S
- n = 3: T_S = max(2 × SD_S, the full range of the 3 seeds on S)

With the 3 seeds available today, that gives T ≈ 0.0010 bpb on `val_fwe_clean` (SD 0.0005, range 0.0009) and
≈ 0.0014 bpb on `val_web_raw` (SD 0.0007, range 0.0012). These values are illustrative. The rule uses the final noise
floor.

An E2 variant (runs 3–6) is **promoted** only if all of the following hold:

1. **Beats the baseline:** Δ_S(v) > T_S on **both** primary sets.
2. **Beats both controls:** for each control c ∈ {run 1, run 2} and each primary set, bpb_S(c) − bpb_S(v) > T_S.

   *This is the strict reading.* The lenient reading only needs bpb_S(v) < bpb_S(c), the point estimate, and it is
   reported alongside. Promotion follows the strict reading.
3. **No regression elsewhere:** on `val_fwe` and `val_cosmo`, bpb(v) ≤ baseline mean + 2 × SD of that set.
4. **Benchmarks:** LAMBADA (openai) and HellaSwag (acc_norm) accuracy ≥ baseline mean − 2 × SE. SE is the lm-eval
   standard error of the variant's accuracy.
5. **EMA variants only (iso-FLOP rule):** the variant must also have lower bpb on both primary sets than a seed-0
   baseline trained on M × the tokens. M = max(1.33, the measured FLOP-per-token ratio of the EMA variant to the
   baseline from the accounting hook), rounded up to 0.01.
   - At M = 1.33 this baseline is 3,179 steps:
     - resume the seed-0 trunk from its permanent `step_001907` checkpoint (the stable phase is the same for every
       decay start)
     - hard stop at step 2,543
     - 636-step decay branch
   - It runs only if an EMA variant passes rules 1–4. Estimated cost ≈ 4.5 GPU-h.
   - An EMA variant that passes rules 1–4 but not rule 5 is reported as "better at iso-token, not at iso-FLOP". It is
     not promoted.

Several variants may pass. They are then ranked by the mean of Δ_S(v) / T_S over the two primary sets. Up to two
proceed to E2 confirm (winners × 2 seeds at 10B), with the owner's go.

**Multiplicity:** there are up to four E2 variants. One variant from the same distribution as the baseline crosses
2 × SD on one set with probability ≈ 2.3% (one-sided, normal). Needing both sets and both controls lowers that. The
report states the number of variants tried.

## 6. Kill criterion

If no E2 variant beats both controls under rule 2, future-state prediction is **dropped from the core architecture at
this scale**. This holds even if a variant beats the baseline.
- The report states how far each variant came (Δ and the control margins in units of T).
- A negative screen applies to the fixed hyperparameters of §3 (λ 0.1 among them). It is reported as such and not
  re-run with other values inside this screen.

Intermediate outcomes are reported as named:
- beats the baseline but not the controls → "gain explained by added parameters / MTP"
- beats the controls but not the baseline threshold → "no gain beyond noise"

## 7. Reported, not gating

- the packed-protocol metrics, frequency-decile losses, ECE and `val_long`
- the other six benchmarks
- the dynamics monitor:
  - predictor smoothness
  - learned-field ρ, persistent-mode fraction and top-5 |λ|
  - erank, PR and anisotropy of the projected states
  - the aux/CE gradient ratio
- whether a collapse alarm fired. Thresholds come from E1 recommendation item 7. A fired alarm is reported. It neither
  stops the run nor changes the verdict.
- matched-compute statements for every variant: parameters added, FLOPs per token (including the EMA teacher's
  forward pass), tokens. These come from the accounting hook and are checked against the Spark smoke-test overheads
  in `reports/e2_prep.md`.

## 8. Run hygiene

- **One variable per comparison.** If a run fails (NaN/Inf, a crash or a check failure), stop and report. There is no
  relaunch with changed settings inside the screen.
- An infrastructure interruption (preemption) resumes from the last checkpoint. Resume exactness is checked as in P6:
  LR, data position and optimizer fingerprint.
- **Provenance on every number:** git commit, environment fingerprint, data manifest hash, model fingerprint,
  platform.

## 9. Budget (estimate)

- ≈ 7.75 GPU-h per run (trunk 5.75 + branch 1.5 + eval 0.5). The EMA run adds the teacher forward pass, measured in
  `reports/e2_prep.md`.
- Runs 1–5 ≈ 40 GPU-h; with run 6 ≈ 48 GPU-h; plus ≈ 4.5 GPU-h for the iso-FLOP baseline if it is triggered.
- Spending needs the owner's approval.

## 10. Amendments

### 2026-12-03 (before any E2 run): measured cost and iso-FLOP multiplier
- The Spark smoke tests and benchmark (`reports/e2_prep.md`) measured the EMA teacher's overhead:
  - +21.6% train FLOPs per token (accounting)
  - +24.8% time per token
- Consequences for this document:
  - Rule 5's multiplier is M = max(1.33, 1.22) = **1.33**, unchanged.
  - The budget estimate in §9 becomes ≈ 9.6 GPU-h for run 5. Runs 1–5 come to ≈ 41 GPU-h, ≈ 50 with run 6.
- No rule changes.
- For the owner (`reports/e2_prep.md` §4): at λ = 0.1 the aux / CE gradient ratio at the shared parameters was
  0.1–0.5% in the smoke tests. Any change to λ must be made as an amendment here before launch.

### 2026-12-03 (before any E2 run): pending proposal, not adopted
- The pre-launch calibration (`reports/e2_prep.md` §6) found three problems with the design as specified:
  - VICReg on the raw residual stream dominates the aux gradient by 3–4 orders of magnitude.
  - With the self-target, P is trained only by VICReg.
  - At λ = 0.1 the prediction gradient is 0.03–0.4% of CE's.
- Proposed: `source_norm: true`, `vicreg_backbone_grad: false`, λ cap 2.0, and the revised collapse-alarm thresholds.
- **This is not adopted.** It needs the owner's decision. The rules above stay as written until a dated amendment
  adopts or rejects the proposal.


### 2026-12-03 (late evening, before any E2 run): screen redesign, ADOPTED
- **Source:** the planning agent's decisions, final for the screen (`docs/E2_design_decisions_2026-12-03.md`). They
  answer `reports/E2_design_questions_2026-12-03.md`.
- **Owner:** approved the run order, the conditional rules, the 55 GPU-h cap and the ~1 GPU-h pilot.
- **Supersedes:** the "pending proposal" above (option B, VICReg on P only, is dropped), §3's variant list and fixed
  hyperparameters, and §5's promotion rule where stated below.

**Target space** (identical for targets, the EMA teacher and the monitor):
1. u_t = RMSNorm_noparam(h^src_t), with h^src the layer-24 output (layer 26 is the alternate).
2. c_t = u_t − μ.
   - μ is a running mean of u, updated once per optimizer step from the global-batch mean (accumulated over
     micro-batches, all-reduced), with EMA decay 0.99.
   - It is bias-corrected, μ / (1 − 0.99ⁿ). Within a step it is fixed at its value from the previous step, with no
     centering before the first update.
   - It is stored in checkpoints and has no gradient.
3. z_t = normalize_L2(P c_t). P is a fixed random matrix with orthonormal rows (1024 → 256), seed 20261203, never
   trained, saved in checkpoints.
4. Targets: stopgrad(z_{t+k}). Predictions: normalize_L2(g_k(h^final_t)), with g_k a 2-layer MLP (1024 → 1024 → 256,
   SiLU).
5. Loss: Σ_k w_k · mean over valid pairs (1 − cos), with `same_doc(k)` masks.
   - Horizons k ∈ {1, 2, 4, 8, 16} with weights {1, 1, 1, 1, 0.5}.
   - **No VICReg.**

Code: `FutureStateLoss(source_norm, center, proj_init="orthonormal", proj_trainable=False, weight_sum_norm=False,
shuffle_targets)`. Tests: running-mean invariance to the micro-batch split; P fixed, saved and outside the optimizer;
shuffled targets never from the same sequence; baseline bit-identity with all flags off.

**Dose (calibrated 2026-12-03, Spark, frozen-baseline method).**
- r = |∇aux| / |∇CE| at all backbone parameters, at weight 1, after 400 head steps. The median per micro-batch is the
  dashboard's definition. Data: `reports/e2_lambda_calibration/*_fs-final_L24.json` and `*_mtp_L24.json`.

| Checkpoint | r, future-state (final design) | r, MTP (t+2) | ratio FS / MTP |
|---|---|---|---|
| `s0_1.0B_s` | 0.534 | 2.195 | 0.243 |
| `s0_2.0B_s` (defines the dose) | **0.736** | **2.935** | 0.251 |
| `s0_2.5B_d` | 1.271 | 4.397 | 0.289 |

- **λ_ref = 0.07 / 0.736 = 0.0952.** The doses are λ_ref/4 = 0.0238, λ_ref = 0.0952, 4·λ_ref = 0.381 (≈ 1.75%, 7%, 28%
  of CE's gradient at 2.0B).
- **MTP weight = 0.07 / 2.935 = 0.0239.** The D-014 weight of 0.3 would be a dose of ≈ 0.88.
- **Drift, documented as asked:**
  - r rises over training, ×1.4 from 1.0B to 2.0B and ×1.7 from 2.0B to the decayed 2.5B: CE's gradient shrinks in
    the decay. So the fixed λ_ref gives ≈ 5% early, 7% in the late stable phase and ≈ 12% at the end of the decay.
  - The ratio of mean gradients is noisier: 0.95 / 0.55 / 3.51.
  - Future-state and MTP drift together (FS/MTP ratio 0.24–0.29), so the matched doses stay matched over the run.
  - Fixed λ, as decided. The adaptive alternative (D) is rejected.
- Warmup: 500 steps from 0 to λ.

**Runs** (d2.5B protocol, seed 0, LR 4e-3, monitor every 250 steps; `configs/train/e2/run{n}.yaml`):

| Run | Variant | Weight |
|---|---|---|
| 1 | MTP control (t+2) | 0.0239 |
| 2 | shuffled-target control: targets from the next sequence of the micro-batch, same offset and masks | λ_ref |
| 3 | main, multi-horizon, self-target | λ_ref |
| 4 | main, low dose | λ_ref/4 |
| 5 | main, high dose | 4·λ_ref |
| 6 | EMA teacher (EMA of layers ≤ 24, decay 0.999) | λ_ref |
| 7 | next-state only (k = 1) | λ_ref |

The parameter-matched MLP control is removed.

**Order and conditions (owner-approved, fixed before any run):** pilot → 3 → 1 → 5 → 2 → 4 → 6 → 7.
- **Run 4** runs only if run 5 is worse than run 3 by > 2 × SD (baseline seeds) on either primary metric.
- **Run 7** runs only if the main variant meets promotion rule 3(a)–(b) at some dose, and only within the cap. If run 4
  also ran, the owner decides.
- **Gates:** `scripts/e2_gate.py`, as queue commands. Each decision is logged with its numbers in
  `reports/e2_screen/decisions.jsonl` before the next job, mirrored into DECISIONS.md, and tested in
  `tests/test_e2_gate.py`.
- **Cap: 55 GPU-h.** The unconditional path is ≈ 41.5 GPU-h including the pilot.
- **Iso-FLOP:** if run 6 beats run 3, it also needs a baseline at 1.25× tokens before promotion. That is not covered
  by the cap; the owner decides.

**Pilot (owner-approved, ~1 GPU-h):**
- 300 steps of run 3 from scratch at full batch, with the monitor and diagnostics every 50 steps
  (`configs/train/e2/pilot.yaml`).
- Checks: no NaN/Inf; the λ warmup; the monitor budget; tokens/s and peak memory; μ moving fast early and then
  settling (logged as `aux/future_state/mu_norm`).
- Reported before the screen. The pilot is not a result.

**Promotion rule (amends §5):**
1. Primary metrics: unchanged.
2. Threshold: T = 2 × SD with n = 5; max(2 × SD, range) if n = 3.
3. Promotable if:
   - (a) at least one dose passes T on both primary metrics;
   - (b) it beats both controls (MTP-matched and shuffled-target) by more than T;
   - (c) no other validation set regresses by more than 2 × SD;
   - (d) LAMBADA and HellaSwag are within 2 SE (unchanged).
4. Dose family: a winner needs the adjacent dose (run 5, or run 4 if it ran) to show an effect in the same direction
   on both primary metrics. No claim is made before 10B confirmation with 2 seeds.
5. Effect sizes are also reported as a percentage of the baseline's 2.5B → 5B gain (≈ 0.037 bpb on `val_fwe_clean`).
6. Kill criterion: no variant, at any dose, beats both controls → latent future-state prediction is dropped from the
   core architecture at this scale. Report it with the dose-response curve.

**Collapse alarms:** erank/k < 0.5, PR < 10, anisotropy > 0.95. Reported, not stopping.

**After the screen (diagnostics, not part of the promotion rule):**
- X2 and X3 on the decayed E2 models, against the 5 baseline seeds
- per-horizon loss curves
- the monitor's ρ for the learned field (input to EJ)

### 2026-12-03 23:40 (before any E2 run): owner confirmation of λ_ref; loss convention
- **Owner:** keeps **λ_ref = 0.0952** for the pilot and the screen. The calibrated quantity is the **dose**,
  λ · r = 0.07 at `s0_2.0B_s`. That raised stop-condition 6.2 of `docs/TASK_spark_queue_E4_E7_R1.md` (r outside
  0.01–0.2) before λ_ref was confirmed; it is resolved by this confirmation.
- **Loss convention:** the future-state loss is the **weighted sum** over horizons, Σ_k w_k · mean(1 − cos), with
  w = {1, 1, 1, 1, 0.5} for k = {1, 2, 4, 8, 16}. It is not the weighted mean.
  - Under the mean convention (dividing by Σw = 4.5) the same measurement is **r = 0.736 / 4.5 = 0.16**, with the
    mean-convention λ_ref = 0.07 / 0.16 = 0.43.
  - Both give the same dose and the same training run; the configs use the sum convention.
- **Drift** (final design, sum convention, median per-micro-batch ratio): r = 0.534 at `s0_1.0B_s`, 0.736 at
  `s0_2.0B_s`, 1.271 at `s0_2.5B_d`. In mean-convention units: 0.119, 0.164, 0.282.
- **MTP weight 0.0239:** a breakdown of both ratios by parameter group (tied embedding/LM-head, layers 1–28, rest) is
  running. If MTP's ratio is dominated by the embedding matrix, the MTP weight is re-matched on the layers' ratio
  before run 1, recorded in a further dated note. This does not block the pilot.

### 2026-12-04 00:40 (before any E2 run): realized dose, MTP group rule, paired analysis (TASK_roadmap_2026-12-04 N1–N3)
- **N1, realized-dose logging** (pilot and every screen run).
  - **When and how:** on every monitor step (every 250 steps), the trainer accumulates the auxiliary gradient
    separately over the micro-batches. That is λ · ∇aux, or the weighted MTP term in run 1. It logs
    `dose/ratio_{backbone, layers, embedding, other}` = |mean ∇aux| / |mean ∇CE| on the **global-batch mean
    gradients**, then adds the auxiliary gradient back before clipping. The update is unchanged up to
    floating-point summation order (test `test_realized_dose_logging`).
  - **Reported per run:** the dose trajectory, and its mean over the stable phase (steps ≤ 1,907) and the decay
    phase.
  - **Dose flag** (reported, not stopping): a run whose realized backbone ratio exceeds 0.5 on more than 10% of
    monitor steps.
  - The dose-response analysis uses realized mean doses as well as the nominal multipliers.
- **N2, MTP weight rule.** From the parameter-group calibration at `s0_2.0B_s`: if MTP's ratio on layers 1–28
  differs by more than ×1.5 from what its total-ratio weight implies, the MTP weight is re-matched on the layers:
  w = λ_ref · r_FS,layers / r_MTP,layers. Otherwise it stays 0.0239. The numbers and the outcome are recorded in the
  next dated note, before run 1.
- **N3, paired analysis** (pre-registered secondary; promotion uses the primary rule unchanged):
  - **Per document:** each E2 run's per-document bpb difference against each baseline seed's d2.5B model on
    identical documents (`val_fwe_clean`, `val_web_raw`). Mean paired difference with a document-bootstrap 95% CI
    (1,000 resamples), per seed and pooled over the seeds.
  - **Per step, descriptive:** the training-loss difference against the baseline seeds on the shared batches (the
    data order is identical).

### 2026-12-04 01:10 (before any E2 run): N2 outcome, MTP weight re-matched on layers 1–28
- **Parameter-group calibration at `s0_2.0B_s`** (median per micro-batch; `reports/e2_lambda_calibration/`):

  | Loss | Layers 1–28 | Embedding | Total |
  |---|---|---|---|
  | future-state | r = 0.982 | 0.056 | 0.736 |
  | MTP | r = 1.370 (1.34–1.48) | 4.4–7.7 | 3.3–4.7 |

  - MTP's gradient is dominated by the tied embedding matrix.
  - The MTP measurement was stopped by the memory guard after 4 of 16 micro-batches. The 4 values are consistent; a
    memory-lean rerun with all 16 confirms before run 1.
- **Rule N2:** at the total-ratio weight 0.0239, MTP's layer dose would be 0.0239 × 1.370 = 0.033, against the
  future-state layer dose 0.0952 × 0.982 = 0.093. That is a factor of 2.85 > 1.5, so MTP is re-matched on the layers:
  **w_MTP = λ_ref · r_FS,layers / r_MTP,layers = 0.0952 × 0.982 / 1.370 = 0.0682.**
- Configs and queue are regenerated with w_MTP = 0.0682. If the full rerun moves the median layer ratio enough to
  change w by more than 10%, the weight is updated in a further dated note before run 1 starts.

### 2026-12-04 03:50 (before any E2 run): N2 confirmation, MTP weight kept at 0.0682
- **Second measurement:** a memory-lean rerun reached 8 measurement micro-batches before memguard stopped it. Other
  projects were using most of the Spark's unified memory (D-049).
- **Result:** MTP layer ratio median 1.343 (range 1.05–1.46). Pooled with the first 4: n = 12, median 1.345, which
  implies w = 0.0695. That is a +2% change against the adopted 0.0682, below the 10% threshold.
- **Decision:** **w_MTP = 0.0682 is kept.** File: `reports/e2_lambda_calibration/s0_2.0B_s_mtp_L24_groups_confirmation.json`.

### 2026-12-04 04:45 (before any screen run; the pilot is running): final noise floor, thresholds fixed
P6 finished with **n = 5** baseline seeds at d2.5B (s0–s4; `reports/E0_stats.json`, `reports/E0_baseline.md`). So
the n = 5 rule applies: T_S = 2 × SD_S. The values below are fixed for the screen.

| Set | Role | Baseline mean (bpb) | SD (n = 5) [95% CI] | Threshold |
|---|---|---|---|---|
| `val_fwe_clean` | primary | 0.87757 | 0.00055 [0.00033, 0.00158] | **T = 0.00110** |
| `val_web_raw` | primary | 0.91875 | 0.00065 [0.00039, 0.00187] | **T = 0.00130** |
| `val_fwe` | no-regression (rule 3) | 0.86849 | 0.00058 | 2 × SD = 0.00115 |
| `val_cosmo` | no-regression (rule 3) | 0.51434 | 0.00095 | 2 × SD = 0.00189 |

- The run-4 gate (run 5 worse than run 3 by > 2 × SD on either primary metric) uses the same 2 × SD values.
- The rules are unchanged; only the numbers are filled in.

### 2026-12-04 11:15: screen launched
- The owner gave the go after the pilot report (`reports/e2_screen/pilot.md`) and the readiness note
  (`reports/e2_screen/readiness.md`).
- The queue is `configs/queues/e2_screen.queue`, in the order 3, 1, 5, 2, [gate] 4, 6, [gate] 7, under the 55 GPU-h
  cap (≈ 2.2 used by the pilot).
- No rule above changes.

### 2026-12-04 16:55 (run 3 still in its trunk; no decayed eval exists): order deviation, D-053
- **New order:** 3 → 1 → 4 → 2 → 6 → [conditional slot]. Run 4 is unconditional; run 5 runs only on the owner's
  request.
- **Runs 6 and 7:** they take the λ of the better of runs 3 and 4 (lower decayed per-document `val_fwe_clean` bpb),
  or λ_ref if the two are within T. Run 6 is compared pairwise with the arm whose λ it uses.
- **Conditional slot:** (a) shuffled-target control at λ_ref / 4 if the better arm is run 4 and meets rule 3(a);
  else (b) run 7 at the better arm's λ if that arm meets rules 3(a)–(b); else (c) no run.
- **Unchanged:** λ values, metrics, thresholds and the promotion and kill rules.
- **Added:** an exploratory table of each arm's mean realized dose over the trunk beside its Δ bpb.
- **Dose convention correction** (D-053):
  - The 0.07 target is an all-backbone, per-micro-batch quantity.
  - Run 3's realized backbone dose is 0.14 at the end of the trunk (2.0×). Its layers group is 0.20–0.23 vs a
    calibrated 0.0935 (2.2–2.5×).

### 2026-12-04 16:50 (run 3 at trunk step ≈ 1,810; no decayed eval exists): D-053 Amendment 1
- **The rationale of the order deviation is corrected.** On the backbone group with global-batch gradients, run 3 is
  at 2× the target, and the target lies between runs 3 and 4.
- **The deviation is kept only if** run 3's dose in the calibration's convention exceeds 0.14. That convention is the
  median over 4-sequence micro-batches, backbone group, λ included, measured at step 1,907. Otherwise, or if not
  measured before run 1 finishes, the pre-registered order returns.
- **Dose reporting:** backbone group in both batch conventions (main), layers group (secondary). MTP vs run 3 is
  compared on the layers group in one convention, flagged if > 1.5× apart.
- **Standing rule:** every dose number names its group, its batch convention and whether λ is included.

### 2026-12-04 17:23 (run 3's decay at step ≈ 2,030; no decayed eval exists): D-053 Amendment 2, deviation withdrawn
- **Run 3's dose at step 1,907 in the calibration's convention** (median per 4-sequence micro-batch, backbone,
  λ included) is **0.054**. Its global-batch dose is 0.152. At the calibration point, k_cal = 1.57.
- **Decision:** 0.054 ≤ 0.14, so the **pre-registered order stands**: 3, 1, 5, 2, [gate] 4, 6, [gate] 7, with λ_ref
  for runs 6 and 7.
- **Gradient conflict:** cos(∇aux, ∇CE) on the global batch is −0.24 for run 3 at step 1,907.
- Numbers: D-053 Amendment 2.

### 2026-12-04 17:55 OWNER DEVIATION (run 3's decay at step ≈ 2,170; no decayed eval exists): single-seed screening
Source: `TASK_master_plan_2026-12-04_v2.md`. The owner decided the policy (17:33); the planning agent settled the
rest on the owner's delegation. This supersedes:
- the screen order and gates, including the order restored by D-053 Amendment 2;
- the rule "controls in every experiment";
- roadmap triggers X-2 and X-3.

**Budget rationale:**
- The pre-registered screen spends ≈ 40 GPU-h on one seed per arm plus fixed controls.
- Under single-seed screening, controls and seeds go only to arms that show a candidate effect. That frees the
  hours for new arms that follow from E1 / A1 (residual targets, slow-context lane, cheaper early mixers, protected
  slow heads).
- The E2 share becomes ≈ 25.5 GPU-h of the 55 cap: pilot, run 3, run 4, R2-A.

**Policy (one run per arm, d2.5B protocol, seed 0 init and data order):**
- **Comparator:** the 5-seed baseline mean at d2.5B, per-document bpb on `val_fwe_clean` and `val_web_raw`.
  - T = 0.00110 and 0.00130; Δ = arm − baseline mean, negative is better.
  - Also reported: Δ vs seed 0 on paired documents, and the arm's place in the 5-seed range.
- **Verdicts:**
  - **candidate:** Δ ≤ −T on at least one primary metric and Δ < +T on the other;
  - **negative:** Δ ≥ +T on at least one metric and not a candidate;
  - **neutral:** everything else, reported as "no effect at single-run resolution (±T)";
  - **efficiency candidate** (A-3 only): neutral and throughput ≥ +3% at equal parameters.
- **Replication (candidates only):** seeds 1 and 2 of the arm (init seeds as baseline seeds 1 and 2; same data
  order) plus the arm's controls. **Promote** if:
  - the 3-seed mean beats the baseline mean by > T on the triggering metric;
  - all three seeds are below the baseline mean;
  - the arm beats its control(s) by > T.
- **Dose and design variants** are separate arms. Controls (MTP-matched, shuffled-target, no-memory, iso-FLOP) run
  only for candidates.
- **Every arm reports:**
  - both Δs;
  - per-position bpb (bins [0, 32), [32, 128), [128, 512), [512, end));
  - realized dose and gradient cosine (aux arms);
  - arm-specific measures;
  - benchmarks as no-regression only.

**E2 runs under the policy:**
- **H1** = run 3 (λ_ref), running.
- **H2** = run 4 (λ_ref / 4), right after H1's verdict if H1 is not a candidate.
  - If H1 is a candidate, its replication runs first (run 3 at seeds 1 and 2, the MTP control run 1, the
    shuffled-target control run 2; ≈ 31 GPU-h), then run 4 as the adjacent dose.
- Runs 5, 6 and 7 are cut. Run 5 runs only on the owner's request.
- **H3** = round-2 R2-A with the dose controller (ratio-smoothing variant), after its preparation (P1–P5).
- **Unchanged:** the thresholds and the metric definitions.

### 2026-12-04 20:15: token-equivalent (TE) readout added to every arm report (owner)
- **Status:** descriptive secondary readout only. It changes no verdict under the single-seed policy (D-057) and gates
  nothing.
- **Definition:** at each evaluation point, TE = (baseline tokens needed to reach the arm's loss) / (tokens the arm
  has trained on). TE > 1 means the arm is ahead; it is also reported as % tokens saved (TE − 1) or lost.
- **Trunk points:**
  - the trunk evals every 250 steps (`val_fwe_small`, `val_web_raw_small`; bpb, which is proportional to the loss);
  - baseline curve = the mean over the seeds available at each step: 5 to step 1,750, 4 at 1,907 (seed 0's 10B run
    has no eval there), 3 to step 3,815 and seed 0 alone to step 7,630 (all at the stable LR);
  - interpolated linearly in log(tokens) between baseline eval points; trunk compared with trunk only.
- **Decayed point:** per-document bpb on `val_fwe_clean` and `val_web_raw`, against the decayed baselines at 2.5B (5
  seeds), 5B (3) and 10B (1), interpolated in log(tokens). If the arm is worse than the decayed 2.5B baseline, the
  value is extrapolated with the 2.5B → 5B slope and marked extrapolated.
- **Noise band:** at every trunk step, each baseline seed's TE against the mean of the other four (leave-one-out).
  The arm's TE is reported with this band.
- **Outputs per arm:**
  - `reports/<arm>/te_readout.json` and `te_<arm>.png` (TE vs tokens, log x, band shaded, decayed point marked);
  - one descriptive line on the curve's shape: head start / durable / late bloomer / cost;
  - a row in `reports/te_summary.md`.
- **Timing:** run 3 (H1) is evaluated retroactively. Run 4 (H2) was **in progress** when this was added (trunk at step ≈ 355 of 1,907); it gets the readout when it lands. H3 has no results yet.

### 2026-12-05 13:15: E2 closed (owner)
- **Verdicts:** H1 (run 3) negative; H2 (run 4) and H3 (round 2, R2-A) neutral. All three are above all five baseline
  seeds on both primary sets, and the cost tracks the realized dose.
- **Closed:** E2 stops. H9 (E2-PC) is not approved, and no further E2 run is planned. The final report is
  `reports/E2_final.md`.
- **TE methods note:**
  - Run 3's trunk bpb gap against seed 0 halved from step 500 to 1,500 (+0.0071 → +0.0031), while its trunk TE stayed
    flat at ≈ 0.96.
  - The baseline's slope per unit log tokens fell at the same rate (0.24 → 0.10 bpb). A shrinking bpb gap is not
    catching up.
  - A gap between arms is read in token-equivalent terms, not in raw bpb across training stages.
