# Pre-registration: E2 round 2, residual (lookahead) targets

**Status:** written 2026-12-04, before any E2 screen run (round 1 has not started). Source:
`docs/TASK_roadmap_2026-12-04.md` §2.2.
**Amendments:** add a dated section at the end; never edit the rules above it.

## 1. Rationale

E1 shows that round-1 targets at k ≥ 4 mostly encode slow document context the model already carries:
- X2: a causal running mean beats the state for k ≥ 4; the state's increment is ≈ +0.007 at k = 8 and ≈ 0 at k = 16.
- X3: the Markov residual grows with k.

Round 2 removes the slow context from the targets, so the auxiliary loss can only be met by genuine lookahead.

## 2. Targets

In the round-1 target space (RMS-normed layer-24 states, centered by the running buffer μ, fixed orthonormal P with
seed 20261203), **before** L2 normalization:
- y_t = P c_t;
- m_t = γ · m_{t−1} + (1 − γ) · y_t, causal, reset at each document start, stop-gradient, γ = 0.95;
- **R2-A, next-block residual (primary):** target normalize(mean_{j=1..16} y_{t+j} − m_t);
- **R2-B, per-offset residual (secondary):** targets normalize(y_{t+k} − m_t), k ∈ {2, 4, 8}, equal weights;
- **predictions:** the round-1 head design (2-layer MLP 1024 → 1024 → 256, SiLU, from the final hidden state), L2
  normalized; loss 1 − cos;
- **masks:** a pair counts only if the whole block (R2-A: t+1 … t+16) or the offset (R2-B) lies in t's document.

## 3. Dose

λ for each R2 variant is calibrated with the round-1 frozen-baseline method at `s0_2.0B_s`, for a realized ratio of
**0.07**. Realized-dose logging (round-1 amendment N1) applies.

## 4. Runs and comparison

- **Runs:** R2-A at its λ_ref; R2-B at its λ_ref. d2.5B protocol, seed 0, H100.
- **Comparison:** the 5-seed baseline and the round-1 controls (MTP-matched, shuffled-target), with the round-1
  promotion rule (amendment of 2026-12-03, §6) and the paired analysis (N3).
- **Own control:** if an R2 variant meets the promotion rule, its own shuffled-target control (targets from another
  sequence, same λ) runs before promotion.

## 5. Trigger and budget

- **Trigger:** runs after the round-1 screen, whatever its outcome. That is what makes it a pre-planned test and not a
  rescue.
- **Budget:** about 16 GPU-h, plus 8 if the own control is needed. The owner approves the hours when the screen ends.

## Amendment 2026-12-04 16:55 (before any round-2 run; D-054): realized-dose controller
This replaces §3's fixed λ. A fixed λ does not hold its dose under co-training: round 1's run 3 drifted from 0.11 to
0.23 in the layers group over 1,000 steps (backbone group 0.066 → 0.140).

**Controller**
- **Measurement:** at every monitor step (at least every 100 steps in round 2), measure the realized dose
  D̂ = λ · |∇aux| / |∇CE| on the global-batch mean gradients.
  - The planning agent's text names the layers group.
  - The round-1 target (0.07) is defined on the backbone group per micro-batch (D-053), so D̂ uses the **backbone
    group**. The layers group and the per-micro-batch median are logged beside it.
- **Smoothing:** D̄ ← 0.7 · D̄ + 0.3 · D̂.
- **Update:** λ ← λ · clip((0.07 / D̄)^0.5, 0.8, 1.25).
- **Start and bounds:** start at λ₀ = λ_ref / 4; keep λ within [λ_ref / 32, λ_ref]; log λ_t.
- **Scope:** R2-A, R2-B and round 2's shuffled-target control.

**Tests**
- **Unit test** on synthetic dose sequences (a step change, a ramp, 20% noise): λ settles within 10 monitor steps,
  with < 25% overshoot.
- **In-run flag:** in the first round-2 run, flag it if D̂ stays outside [0.05, 0.10] on more than 10% of monitor
  steps after step 300 (like N1).

**Context (not a gate):** if N7 has reported when round 2 starts, its headline goes in §1: the share of state
variance carried by document context at layers 16–28.

Everything else (targets, comparisons, thresholds) is unchanged.

## Amendment 2026-12-04 16:50 (before any round-2 run; D-053 Amendment 1): controller target and flag band
- **Measurement:** the global-batch backbone dose (what the optimizer applies). The median per-micro-batch ratio is
  logged alongside.
- **Target:** D* = 0.07 × k_cal, where k_cal = global-batch ratio / median 4-sequence micro-batch ratio, measured at
  `s0_2.0B_s` with calibration heads (D-053 Amendment 1, (iii)).
- **In-run flag band:** [0.7 · D*, 1.4 · D*] instead of [0.05, 0.10].
- The rest of the controller section is unchanged.

## Note 2026-12-04 17:23: k_cal measured (D-053 Amendment 2)
- k_cal = 1.57 at `s0_2.0B_s`: global-batch ratio 1.222, median per 4-sequence micro-batch 0.778, backbone group,
  calibration heads.
- So the controller's target is D* = 0.07 × 1.57 = **0.110** (global batch, backbone, λ included), with flag band
  [0.077, 0.154].

## Amendment 2026-12-04 18:00 (before any round-2 run; master plan v2 §2.3 / §8): controller specification
- **Adopted:** the ratio-smoothing rule. r̄ ← 0.7 · r̄ + 0.3 · D̂ / λ (the dose per unit λ); D̄ = λ · r̄;
  λ ← λ · clip((D* / D̄)^0.5, 0.8, 1.25) within [λ_ref / 32, λ_ref]; start at λ_ref / 4.
  - It passes the unit test's criteria (settle ≤ 10 monitor steps, overshoot < 25%) on start-up, step, ramp and 20%
    noise cases.
  - The earlier rule (smoothing D̂) failed 3 cases (`tests/test_dose_controller.py`).
- **Kept:** D* = 0.110 (global batch, backbone, λ included), the flag band [0.077, 0.154] and the test criteria.
- **Round 2 under the single-seed policy (D-057):** R2-A runs once (H3), with this controller. R2-B and its shuffled
  control run only if R2-A is a candidate (H11).

## Amendment 2026-12-04 18:20 (before any round-2 run; master plan v2 P4): H3 = R2-A, run settings
- **One run** (H3): R2-A with the controller (ratio smoothing; D* = 0.110, global batch, backbone, λ included).
  - d2.5B protocol, seed 0; configs `configs/train/e2/h3_r2a.yaml` and `h3_r2a_d2p5B.yaml`.
  - Judged by the single-seed policy (D-057). R2-B and the shuffled control run only if R2-A is a candidate.
- **Warmup and controller:**
  - λ ramps linearly over the first 500 steps to λ₀ = λ_ref / 4 (the round-1 warmup).
  - The controller acts from the first monitor step after the warmup.
  - Monitor (and dose measurement) every 100 steps. λ_t and D̂ are logged at every monitor step (`ctrl/*`).
- **Code:**
  - `tcelm.e2.residual_target`: the targets use a parallel document-reset scan, tested against naive loops.
  - The controller state lives in the aux module's buffers, so it is saved and restored with checkpoints.
- **Smoke test (P5)** on the Spark before launch: `configs/train/e2/h3_smoke.yaml`, checked by
  `scripts/h3_smoke_check.py`.

## Note 2026-12-05 05:40: R2-A's own λ calibration (§3), measured while H3 runs (no H3 result inspected)
- **Why now:** H3 runs with round 1's λ_ref = 0.0952 as its controller's upper bound. §3's per-variant calibration
  for R2-A had not been run (agent's omission).
- **Measurement:** frozen-baseline method at `s0_2.0B_s`, R2-A head from `configs/train/e2/h3_r2a.yaml` without the
  controller, 400 head steps, 16 micro-batches of 4 sequences
  (`reports/e2_lambda_calibration/s0_2.0B_s_r2a-block16_L24.json`):
  - median per-micro-batch ratio (all backbone parameters): **0.151** (round 1's design: 0.736);
  - ratio of the mean gradients (64 sequences): 0.100;
  - global ÷ median: **0.66** (round 1's k_cal: 1.57);
  - cos of the mean gradients: +0.03.
- **So:**
  - R2-A's own λ_ref = 0.07 / 0.151 = **0.463**, 4.9× round 1's.
  - With R2-A's own global ÷ median ratio, the global-batch equivalent of 0.07 is 0.07 × 0.66 ≈ **0.046**, not 0.110.
- **H3 so far:** its logged dose per unit λ (global batch, backbone) is 0.10–0.20 over steps 100–500.
  - Its λ reaches the cap 0.0952 near step 1,100, and its dose stays ≈ 0.01–0.02.
  - The preregistered flag will trigger.
- **Decision:** whether to continue H3 or relaunch it with R2-A's own λ_ref (and which D*) is the owner's /
  planning agent's.

## Correction 2026-12-05 13:10 to the note of 05:40 (agent)
- **The error:** the note compared R2-A's global ÷ median ratio (0.66) with round 1's k_cal (1.57). These are not
  comparable:
  - 0.66 was measured over a 64-sequence global batch (16 micro-batches of 4);
  - k_cal was measured over 256 sequences (64 micro-batches of 4, `s0_2.0B_s_fs-final_L24_kcal64.json`).
- **Like for like at 64 sequences:** round 1's ratio is 0.551 / 0.736 = **0.75** (`s0_2.0B_s_fs-final_L24.json`),
  against R2-A's 0.66.
- **So the "≈ 0.046" global-batch equivalent in that note is withdrawn.** The matching 256-sequence measurement for
  R2-A is queued on the Spark (`e2cal_r2a_kcal64`).
- **Unaffected:** R2-A's median per-micro-batch ratio (0.151) and its λ_ref = 0.463 are per-micro-batch quantities
  and stand.

## Note 2026-12-05 13:15: round 2 closed (owner)
**R2-A at its preregistered trunk dose was not tested:** the H3 controller was capped at round 1's λ_ref. Round 2
closed on three grounds:
- **(i) No lookahead to add.** A1 finds no predictable lookahead beyond the running mean at k ≥ 4, in 7 models up to
  2B parameters. R2-A's target is exactly that residual.
- **(ii) Cost follows dose.** Cost tracks the realized dose across H1–H3, with no gain in any position bin.
- **(iii) No gain at D*.** H3's decay at D* moved its decayed TE to the band's lower edge, not above it.

**Kept in the record:**
- the R2-A calibration (λ_ref = 0.463; `s0_2.0B_s_r2a-block16_L24.json`);
- the correction of 13:10.

The 256-sequence k_cal measurement had not started, so it was dropped. R2-B, the round-2 shuffled control and H9
(E2-PC) do not run.
