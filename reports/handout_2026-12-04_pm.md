# Handout for the planning agent: progress and preliminary findings (2026-12-04, 16:30 CET)

Supersedes nothing. It updates `reports/digest_2026-12-04.md` (00:10 today) with everything since then.
Labels used below:
- **final**: the experiment's gate or report is done;
- **preliminary**: the result is in, but not all planned measurements are;
- **interim**: an engineering observation during a run, not a result;
- **single-model**: seen in one model or seed only (roadmap §6).

## 1. Status at a glance

| Track | State | Next |
|---|---|---|
| E0 baseline | **final**, tag `e0-final`: n = 5 seeds at d2.5B, 3 at d5B, 1 at 10B; G0 pass | — |
| E1 geometry | **final**, tag `e1-final`: G1 pass with all 10 seed pairs at 2.5B | the A1 track (N6, N7) updates the X3 slow-share section |
| E2 screen | **running** since 11:05: run 3 at step ~1,680 of 1,907 (trunk), ≈ 7.5 of 55 GPU-h used incl. the pilot | run 3 decay + eval ≈ 19:00, then run 1 (MTP control) ≈ 03:00 Sat, then run 5 |
| E4 displacement | **final**: G4 **fails** | — |
| E7 energy reranking | phase A: val / test / OOD candidates sampled; train sampling (8 chunks) running on the Spark | candidate build, V0 log-probs, phase A report; then phase B (code ready and tested) |
| A1 track (N7–N10) | code ready; N10 cross-model smoke tests passed; jobs queued after E7 phase A | N7 → N8 → N10 on the Spark, ≈ 12–15 h of queue |
| R1 head reading | ground truth sealed; reader workspace ready | **owner approval of the reader budget** |

## 2. What is new since the 00:10 digest

1. **N2 confirmed:** MTP control weight **0.0682** kept. 12 pooled micro-batches give 0.0695, +2% < the 10% rule.
2. **P6 complete:** seed 4 at 2.5B. Branch resume bit-exact at step 1908; P6 used 51.0 of 65 GPU-h.
3. **E0 final noise floor (n = 5, d2.5B, per-document bpb):**
   - SD 0.00055 on `val_fwe_clean` and 0.00065 on `val_web_raw`.
   - The E2 thresholds are now fixed by the prereg's n = 5 rule: **T = 0.00110** and **0.00130** bpb.
   - With 5 seeds no benchmark resolves 2 × the seed spread (SD / stderr ≤ 1.0). Benchmarks stay no-regression only.
4. **E1 final:**
   - G1 pass with 10 seed pairs at 2.5B and 3 at 5B; **31 of 66** grid rows pass (28 with 3 pairs).
   - Seeds 3–4 reproduce F3 and X3 of seed 0 within ≈ 0.01.
   - Layer 24's cross-seed CKA is 0.79 (2.5B) and 0.83 (5B).
5. **E2 pilot: PASS** (`reports/e2_screen/pilot.md`).
   - No NaN; the λ warmup is exact; monitor overhead 0.15%.
   - 100.2k tokens/s (−3.5% vs baseline); peak memory 59 GB of 80; no collapse alarm.
6. **Screen launched on the owner's go (11:05).**
   - Order 3, 1, 5, 2, [gate] 4, 6, [gate] 7. Readiness note: `reports/e2_screen/readiness.md`.
7. **E4 complete: G4 fails** (§3.5).
8. **Code ready, tested and queued:**
   - N10 cross-model (SmolLM2-135M / 360M / 1.7B, Qwen3.5-0.8B / 2B base, two of ours through the same HF path);
   - E7 phase B (V1 / V2 energy models with the N11 features, scoring, reranking proxy, G6 metrics);
   - the A1 report compiler.
9. **Incidents** (§5):
   - a Spark out-of-memory crash caused by other processes;
   - an unintended pilot re-run (≈ 1.2 GPU-h lost);
   - an E4 dtype bug, fixed before any result.

## 3. Preliminary findings, all tracks

### 3.1 Baseline and noise (E0, final)

- Per-document bpb is the only metric with resolution at this scale: the seed SD is 0.06–0.08% of the value.
- 2.5B → 5B gains ≈ 67 seed SDs.
- Decayed-branch stability: the largest gradient norm falls on the same step (2,045) in all five seeds. With a shared
  data order this points to hard batches, not instability.

### 3.2 Geometry (E1, final; X1–X5 add-ons)

- **Mean direction:** trained states are dominated by one mean direction (raw participation ratio 2–3 of 1,024);
  centering removes it. Token identity explains 84–87% of variance at layer 4 and 23–30% from layer 22 on.
- **Cross-seed similarity:** U-shaped over depth (R1 CKA 0.77 → 0.66 at layer 16 → 0.87 at 28). Whitened
  coordinates are seed-specific (R3 / R4 CKA 0.38–0.64), which argues against whitened E2 targets.
- **Future states are linearly decodable:** F3 gain over copy is 0.13–0.16 for k = 1–16 from layer 12 on, at every
  scale and in all five seeds.
- **Long-horizon future content is mostly slow context:** for k ≥ 4 a causal running mean of past states predicts the
  future state better than the current state. The current state adds only +0.006–0.009 (k = 8) on top of the mean.
- **Linear dynamics in whitened coordinates are dissipative and gradient-like:** ρ(A₁ − I) 0.24–0.29 at layers 16–28
  (null 0.03, random 0.70), ρ(A₁) 0.23–0.30. They are far from first-order Markov (‖A₈ − A₁⁸‖/‖A₈‖ ≈ 0.75). The same
  holds across scales and five seeds.
- **DeltaNet memory (X4):**
  - Most heads forget within 3–20 tokens.
  - Layers 5, 15 and 17 keep writes for 37–59 tokens. Their decay alone would keep them for 125–360 tokens, so
    overwriting by the delta rule, not the decay, sets the span.
- **Influence (X5, with the N9 threshold-free summary):**
  - Influence of earlier tokens on late states falls off within ≈ 4–5 tokens (mean influence distance at layer 28,
    every trained model).
  - **Correction of the first E1 version:** "the decay localizes influence" was a threshold artifact; it does not
    hold.
  - A small far-distance uptick (128–256 tokens back) is real. The per-target recompute that tests whether it tracks
    the document start is queued (N9).

### 3.3 E2 design inputs (calibration, final)

- **Dose at λ_ref = 0.0952:** λ · r = 0.07 at `s0_2.0B_s` (sum convention; mean-convention r = 0.16).
- **MTP control:** its gradient is dominated by the tied embedding (embedding ratio 4–8 vs 1.3 for the layers), so
  it is dose-matched on the layer ratio: weight 0.0682.

### 3.4 E2 screen, run 3: interim signals (not results)

Run 3 uses the same init seed and data order as baseline seed 0, so the comparison below is paired. It is still the
trunk before the decay, on the packed small validation sets, not the pre-registered decayed per-document metric.

| Step | 250 | 500 | 750 | 1,000 | 1,250 | 1,500 |
|---|---|---|---|---|---|---|
| Δ bpb `val_fwe_small` (run 3 − seed 0) | +0.0033 | +0.0071 | +0.0048 | +0.0046 | +0.0037 | +0.0031 |
| Δ bpb `val_web_raw_small` | +0.0030 | +0.0049 | +0.0042 | +0.0050 | +0.0036 | +0.0034 |
| Seeds 1–4 vs seed 0, `val_fwe_small`, same steps | — | — | — | −0.0010 … +0.0013 | −0.0014 … +0.0007 | −0.0011 … +0.0000 |

- **(a) Behind baseline:** the main variant trails seed 0 by 0.003–0.005 bpb on all three sets, 2–4× the trunk seed
  spread. The gap is narrowing (0.007 at step 500 → 0.003 at 1,500).
  - Promotion needs a gain of > 0.0011 on the decayed metric.
  - Unless the decay reverses the sign, run 3 will not promote. The decay can change the picture; this is not a
    verdict.
- **(b) Realized dose well above the calibrated dose (N1 logging):** the layer gradient ratio |∇aux| / |∇CE| is 0.11
  (step 500), 0.16 (1,000), 0.21 (1,250) and **0.23 (1,500), 3.3× the target 0.07**, and still rising. The
  embedding ratio stays ≈ 0.003–0.005.
  - The calibration measured r on a frozen trained checkpoint with heads trained for 400 steps. During co-training
    from scratch the aux gradient is relatively larger.
  - μ's norm rises with the representation (5.8 → 23.7).
  - Consequence for the screen design:
    - if the ratio scales with λ, run 5 (4 × λ_ref = 0.381) would run at ≈ 13× the intended dose;
    - run 4 (λ_ref / 4) would be close to the intended 0.07;
    - the MTP control is matched on calibrated, not realized, dose (its realized dose is logged when run 1 runs).
- **(c) No collapse:** the projected states are healthy (erank 245 of 256, PR ≈ 157, anisotropy 0.012), and the aux
  loss decreases (2.36 → 1.77).

### 3.5 E4: contextual displacement (final): G4 fails

- **δ = s − b vs s:** δ is not better organized than s for linear probes.
  - Syntax: D is far worse (UPOS macro-F1 −0.13 at 1,000 examples), because δ removes token identity.
  - Coreference: D is better only at layers 4–8, where everything is near chance.
  - WiC, discourse and out-of-context detection: D ≈ S, CIs include 0.
- **Frequency:** regressing frequency out (Dᶠ) lowers scores in 48 of 50 cells. Frequency carries information, not
  nuisance.
- **Self-share add-on:** the share of a state's sensitivity due to its own token falls from 0.91–0.93 (layer 2) to
  ≈ 0.40 (layers 24–28) in both 2.5B and 10B. ‖δ‖/‖s‖ is larger where context dominates (negative correlation at 9
  of 10 layers).
- **Caveats:**
  - The out-of-context task is partly solvable from token identity (B reaches 0.65).
  - WiC's shuffled-label control is slightly off chance at 3 of 11 layers (638 test pairs).

### 3.6 Single-model findings awaiting the A1 track (N7–N10)

- **Slow context, gradient-like late dynamics and the far-distance uptick** are seen in our models only.
  - N7: oracle decomposition of state variance into document context vs residual, at 7 depths.
  - N8: opening anchoring.
  - N10: SmolLM2 and Qwen3.5 through one code path. Our models' HF path matches our own code: layer cosine ≥ 0.99998,
    NLL 2.2175 vs 2.2179.
- **SmolLM2 intermediate checkpoints** exist (135M: 8, 360M: 16, Apache-2.0), so X1 across training is possible
  later. It is not queued yet.

## 4. Questions for the planning agent and owner

1. **Dose (interim §3.4b).** The pre-registered λ values stay fixed, and the run-4 gate already covers "run 5 worse
   than run 3".
   - Should the screen keep its order, or should run 4 (low dose, close to the intended realized dose) move ahead of
     run 5?
   - Any change would be a dated deviation, decided before run 5 starts (≈ 03:00 Sat at the earliest).
   - Default if nothing is decided: keep the pre-registered order.
2. **R1 blind reader:** budget approval (conditions A and B, separate agent session). Pending since 2026-12-03.
3. **Round 2 (R2-A, R2-B):** hours to approve after the screen (≈ 16–24 GPU-h, pre-registered).
4. **Iso-FLOP baseline** (if run 6 beats run 3) and **run 7 beyond the cap** (if needed): owner approval when
   triggered.
5. **X1 on SmolLM2 intermediate checkpoints:** worth queuing after the N10 core results?

## 5. Incidents and process changes (D-049 to D-052)

- **Spark out-of-memory crash, 05:07** (other processes held ~112 GB). The desktop session was killed, and with it
  the H100 watchdog and the Spark queue runner.
  - The preempted H100 stayed stopped until 10:30; nothing was lost except time.
  - After any Spark crash, the H100 VM state is now checked first.
- **Pilot re-run:** `stop_after_steps` counts per process, so the job runner resumed the finished pilot (steps
  301–551, ≈ 1.2 GPU-h).
  - The pilot report uses its 300 steps.
  - Short H100 runs now use absolute `stop_at_step` with markers, as the screen does.
- **Spark queue:**
  - Memory-killed jobs are requeued automatically (up to 6 times). Twelve kills had needed manual requeues.
  - Jobs start only after ≥ 45 GB is free for 3 minutes.
- **E4 dtype bug:** Dᶠ became float64. The WiC job failed in its first minute; it was fixed and rerun before any
  result.

## 6. Schedule (best estimate)

- **H100:**
  - run 3 decayed and evaluated ≈ 19:00 Fri;
  - run 1 ≈ 03:00 Sat, run 5 ≈ 11:00 Sat, run 2 ≈ 19:00 Sat;
  - then the run-4 gate, run 6 and the run-7 gate.
  - Each run takes ≈ 8 GPU-h. The unconditional path is ≈ 40.5 GPU-h plus the pilot's 2.2.
- **Spark:**
  - E7 train sampling ≈ 1.5 h (10 min per 4,000-context chunk), then candidate build and V0 log-probs (≈ 1 h), then the E7 phase A report;
  - N7 (8 models, ≈ 3 h), N9 per-target, N8 (≈ 2 h), N10 (≈ 10–12 h);
  - E7 phase B (≈ 12 h) after the phase A report.
- Memory pressure from other processes on the Spark can stretch all of this.

## Files

- `reports/E0_baseline.md`, `reports/E1_geometry.md`, `reports/E4_displacement.md`, `reports/e2_screen/pilot.md`
- `reports/e2_screen/readiness.md`, `docs/prereg/E2_screen.md` (amendments through 2026-12-04 11:15)
- `DECISIONS.md` D-049 to D-052
- Figures: `reports/figures/E4_*.png`, `reports/E1_figs/`, `reports/digest_figs/`
