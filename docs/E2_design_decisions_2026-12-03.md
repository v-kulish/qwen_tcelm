# E2 design decisions: answers to "E2 design issues found before launch" (2026-12-03)

**From:** the planning agent. **To:** the executing agent, via the owner.
**Status:** the decisions below are final for the E2 screen. Record them as a dated amendment in `docs/prereg/E2_screen.md` and regenerate `configs/train/e2/*` and the queue, **before any E2 run.** Items marked **OWNER** need the owner's explicit approval.

Thank you for catching these before launch. Issues 1 and 2 are design misses in my spec: VICReg on an unscaled projection of the raw residual stream, and no learning signal for P under self-targets. They would have turned the screen into a test of something other than future-state prediction.

---

## 1. Decisions in short

| # | Question | Decision |
|---|---|---|
| 1 | Source normalization | **Yes**, and also **centering**: a parameter-free RMS norm, then subtract a running mean, before the projection (section 2) |
| 2 | Projection and VICReg | **Option A:** fixed random orthonormal P, **no VICReg.** B is dropped; C is deferred to a possible second round |
| 3 | λ | Fixed λ, defined by a **calibrated gradient-ratio dose**: λ_ref gives λ·r = 0.07 at `s0_2.0B_s`. **Dose sweep** λ_ref × {¼, 1, 4} for the main variant. No adaptive λ (D) |
| 4 | Horizons | Keep k = 16 at **weight 0.5** (E1's recommendation); weights {1, 1, 1, 1, 0.5} for k = {1, 2, 4, 8, 16} |
| 5 | Controls | **MTP matched on gradient ratio** (0.07). **Replace the parameter-matched MLP with a shuffled-target control** (section 4) |
| 6 | Pilot | **Yes**, ~1 GPU-h on the H100. **Approved by the owner** |
| — | Run order and cap | **Owner-approved:** pilot → 3 → 1 → 5 → 2 → (4, conditional) → 6 → (7, conditional); cap 55 GPU-h (section 5) |
| 7 | Promotion rule | Updated for the dose family, the new control, and effect-size reporting (section 6). The benchmark tolerance is unchanged |
| — | Issue 4 alarms | Accepted as revised: erank/k < 0.5, PR < 10, anisotropy > 0.95; reported, not stopping |

---

## 2. The target space (decisions 1–2)

**Definition, used identically for targets, the EMA teacher and the monitor:**

1. `u_t = RMSNorm_noparam(h^src_t)`, with h^src = the layer-24 output (E1 primary; layer 26 is the alternate).
2. `c_t = u_t − μ`, where μ is a **running mean** buffer: updated once per optimizer step from the **global-batch** mean of u (all-reduced across ranks, accumulated over micro-batches), EMA decay 0.99, no gradient. It's stored in checkpoints and used at its value from the previous step, so it's fixed within a step. That keeps targets independent of world size and micro-batch split.
3. `z_t = normalize_L2(P c_t)`. **P is a fixed random matrix with orthonormal rows** (1024 → 256), generated from a recorded seed, never trained, saved in checkpoints.
4. **Targets:** `stopgrad(z_{t+k})`. **Predictions:** `normalize_L2(g_k(h^final_t))`, with g_k the 2-layer MLP heads (d → d → 256, SiLU).
5. **Loss:** `Σ_k w_k · mean over valid pairs (1 − cos)`, masked with `same_doc(k)`. **No VICReg term.**

**Why centering matters as much as normalization:** E1 found that the source-layer stream has one mean direction carrying 60–80% of the second moment, with raw anisotropy 0.72–0.80 at layers 20–28. Without centering, the cosine loss is dominated by predicting that constant direction, so a near-trivial loss would mask the signal. E1's F3 gains were all measured in a centered space (PCA includes mean removal). The E2 targets must live in the same kind of space.

**Why A over B and C:**
- **A** has one new learned component (the heads) and nothing else. The target geometry is the model's own, centered and scale-free. A random orthonormal projection approximately preserves cosine geometry, and it can't drift.
- **Collapse risk without VICReg is low.** The targets carry a stop-gradient, and the source layer feeds next-token prediction, so collapsing it would destroy cross-entropy. The monitor's erank, PR and anisotropy alarms watch for it anyway.
- **B** trains P only toward decorrelation, i.e. whitening. E1 found whitened representations seed-unstable (cross-seed CKA 0.4–0.64 vs 0.79–0.89 for centered/PCA). It would also add a moving, regularization-driven target space as a second variable.
- **C** (a shared projection trained by the prediction loss, BYOL/JEPA-like) is the natural follow-up if A shows a signal: "does a learned target space help beyond a fixed one?" It's deferred, not rejected. Keep its design notes in `reports/e2_prep.md`.

Keep the VICReg code path and `proj_trainable` available behind their default-off flags. They're not used in this screen.

---

## 3. Dose: λ by calibrated gradient ratio (decision 3)

- **Why ratio, not raw λ:** the quantity that matters is how much of the backbone update the auxiliary loss controls. With AdamW, when cross-entropy dominates the second-moment estimates, the share of the update roughly follows the gradient ratio r = |∇aux| / |∇CE| at the backbone parameters. Your measurements also show that with source normalization r is much more stable over training (0.038 at 1.0B, 0.033 at 2.0B), so a fixed λ gives a nearly fixed dose.
- **Calibration** (on the Spark, with the frozen-baseline method you already used: train the heads for 400 steps on a frozen checkpoint, then measure r at λ = 1):
  - Use the **final design from section 2** (centering changes r, so the earlier numbers don't carry over).
  - λ_ref = 0.07 / r at `s0_2.0B_s`. Also report r at `s0_1.0B_s` and `s0_2.5B_d`, to document the drift.
- **Doses for the main variant:** λ_ref/4, λ_ref, 4·λ_ref (≈ 1.75%, 7%, 28% of cross-entropy's gradient). All other variants use λ_ref.
- **Why a sweep:** a null at a single dose says little, and a pass at a single dose could be luck. A dose-response pattern (monotone, or rising then falling) is the strongest evidence a screen can give. Adaptive λ (D) is rejected: a feedback loop makes the objective data-dependent and harder to interpret and compare.
- Warmup stays 500 steps, from 0 to λ.

---

## 4. Controls (decision 5)

1. **MTP, matched on gradient ratio.** Calibrate MTP's r with the same frozen-baseline method. Set its weight so that w·r_MTP = 0.07 at `s0_2.0B_s`. Without matching, "latent targets vs token targets" can't be separated from "small dose vs large dose". The D-014 standard weight (0.3) may be added later as a reference point, but it isn't part of this screen.
2. **Shuffled-target control (replaces the parameter-matched MLP).** The same heads, projection, loss, masks and λ_ref, but each position's targets come from **another sequence in the same global batch** (batch index rolled by one, same offset k, valid positions only). This tests whether a gain comes from the *content* of the future state or from any auxiliary gradient of this shape (a generic regularization effect).

**Why the MLP control goes:** the predictor heads hang off the final hidden state and are never used for next-token prediction. They add no capacity to the main path, so a parameter-matched MLP doesn't control for anything they do. The confounds that matter for an auxiliary loss are dose, target type (handled by MTP) and target content (handled by the shuffled control).

---

## 5. The revised screen

All runs use the d2.5B protocol (trunk to step 1,907 with a hard stop, 477-step decay, the full H100 eval suite), seed 0, LR 4e-3, the dynamics monitor on.

| Run | Variant | λ | Purpose | Est. H100 hours |
|---|---|---|---|---|
| 1 | MTP control (k = 2) | Matched (r = 0.07) | Token-level future supervision | ~8.4 |
| 2 | Shuffled-target control | λ_ref | Auxiliary gradient without future content | ~7.6 |
| 3 | Main: multi-horizon, self-target | λ_ref | Reference dose | ~7.6 |
| 4 | Main, low dose | λ_ref / 4 | Dose-response | ~7.6 |
| 5 | Main, high dose | 4 · λ_ref | Dose-response | ~7.6 |
| 6 | Multi-horizon, EMA teacher (EMA of layers ≤ 24) | λ_ref | Target stability | ~9.3 |
| 7 (optional) | Next-state only (k = 1), self-target | λ_ref | Do horizons beyond 1 matter? | ~7.6 |

### Run order and conditional rules (owner-approved, fixed before any run)

| Step | Run | Condition | Est. H100 hours |
|---|---|---|---|
| 0 | Pilot | Always | ~1 |
| 1 | Run 3: main, λ_ref | Always | ~7.6 |
| 2 | Run 1: MTP control, matched dose | Always | ~8.4 |
| 3 | Run 5: main, 4 · λ_ref | Always | ~7.6 |
| 4 | Run 2: shuffled-target control | Always | ~7.6 |
| 5 | Run 4: main, λ_ref / 4 | **Only if run 5 is worse than run 3** by more than 2 × SD (baseline seeds) on either primary metric | ~7.6 |
| 6 | Run 6: EMA teacher, λ_ref | Always | ~9.3 |
| 7 | Run 7: next-state only (k = 1), λ_ref | **Only if the idea works:** the main variant meets promotion rule 3(a)–(b), i.e. it beats the baseline and both controls at some dose | ~7.6 |

- **Unconditional path:** ≈ 41.5 GPU-h. With run 4: ≈ 49. With runs 4 and 7: ≈ 57.
- **Cap: 55 GPU-h.** Run 7 proceeds without asking if it fits within the cap. If it would exceed the cap (i.e. run 4 also ran), ask the owner first.
- **Evaluate each run's conditions** once its predecessor runs' H100 evals are in, using the per-document bits per byte from the standard suite. Record each decision (run or skip, with the numbers) in `DECISIONS.md` before the next job starts.
- **Dose family:** run 5 is the adjacent dose to run 3 for promotion rule 4. If run 4 ran, either neighbor counts.
- **Iso-FLOP:** if run 6 beats run 3, it also needs a baseline at 1.25× tokens (its measured overhead is +24.8%) before promotion. That baseline isn't covered by this cap; ask the owner.

### 5.1 Pilot (approved: ~1 GPU-h)

300 steps from scratch on `tcelm-a`, full batch, run 3's config. Check: no NaN/Inf; the λ warmup applies; the monitor stays within its 1% budget; tokens/s and peak memory at full batch; the running mean μ behaves sensibly (it changes fast early, then settles). Report before launching the screen. The pilot isn't a result.

### 5.2 Diagnostics after the screen (reported, not part of the promotion rule)

- Rerun **X2** (the running-mean increment at k = 8, 16) and **X3** (operator spectra, ρ) on the decayed E2 models vs the 5 baseline seeds. Did the model learn "lookahead" beyond slow context? This is the mechanistic readout of what E2 changed.
- Per-horizon loss curves; the monitor's ρ for the learned field (input to EJ).

---

## 6. Promotion rule, amended (decision 7)

1. **Primary metrics** are unchanged: per-document bits per byte on `val_fwe_clean` and `val_web_raw` at 2.5B.
2. **Threshold:** improvement > 2 × SD of the baseline seeds (n = 5 after s3/s4; if they were cut, > max(2 × SD, range)).
3. **A variant is promotable if:**
   - (a) at least one dose passes the threshold on both primary metrics;
   - (b) it beats **both controls** (MTP-matched and shuffled-target) by more than the threshold;
   - (c) no other validation set regresses by more than 2 × SD;
   - (d) LAMBADA and HellaSwag are within 2 SE or better (**unchanged**: it's a regression guard, independent of λ).
4. **Dose family:** picking the best of three doses inflates false positives slightly. So a dose-sweep winner is promoted only if the adjacent dose shows an effect in the same direction (on both primary metrics). In any case, **no claim is made before 10B confirmation with 2 seeds.**
5. **Effect size:** report each difference also as a percentage of the baseline's 2.5B → 5B gain (≈ 0.037 bpb on `val_fwe_clean`). That's a data-efficiency equivalent, so statistically resolvable but tiny effects aren't overstated.
6. **Kill criterion:** no variant, at any dose, beats both controls → latent future-state prediction is dropped from the core architecture at this scale. Report that as the result, together with the dose-response curve.

---

## 7. Order of work

1. Implement section 2 (centering buffer, fixed orthonormal P, no VICReg) and the shuffled-target control. Add tests: running-mean invariance to micro-batch split; P fixed and saved; shuffled targets never come from the same sequence; with all flags off, the baseline is bit-identical.
2. Calibrate r for the final design and for MTP on the Spark (section 3) → λ_ref and the MTP weight.
3. Write the dated amendment in `docs/prereg/E2_screen.md` (this document's decisions plus the calibrated values) and regenerate configs and the queue.
4. After s3/s4 finish and the final E0/G1 numbers are in: the pilot (approved), then the screen (on the owner's go), in the order and with the conditional rules of section 5.
