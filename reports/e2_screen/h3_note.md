# Note: H3 (E2 round 2, R2-A with the dose controller) verdict (2026-12-05, 11:10)

**Verdict: NEUTRAL** (D-057 single-seed rule; gate record of 09:56 UTC). No replication; R2-B and the shuffled
control do not run.

**But H3 did not run at its preregistered dose.** The in-run flag triggered: 15 of the 19 controller steps were
outside the band. See "Dose" below.

H4 (A-1 context register) started automatically at 10:55.

| Per-document bpb (decayed, d2.5B) | H3 | Baseline mean (5 seeds) | Δ | T | Baseline range |
|---|---|---|---|---|---|
| `val_fwe_clean` | 0.87827 | 0.87757 | **+0.00070** (0.6 T) | 0.00110 | 0.87672–0.87822 |
| `val_web_raw` | 0.91956 | 0.91875 | **+0.00081** (0.6 T) | 0.00130 | 0.91765–0.91936 |

- **Against seed 0** (same init and data order): +0.00073 and +0.00078.
- **Above all five seeds:** H3 is above every seed on both sets. On `val_fwe_clean` it beats the highest seed by only
  0.00005.
- **Benchmarks (no-regression):**
  - No task is below 2 SD. Lowest: HellaSwag −1.9 SD, LAMBADA −1.4, OpenBookQA −1.25.
  - The 8-task mean is 0.4563 vs the baseline's 0.4626 ± 0.0038 (−1.65 SD).
  - 7 of the 8 tasks are below the baseline mean. That passes the rule, but the tilt is consistently downward.
- **Pairing check: yes.** The decay branch's largest gradient norm is at step 2,045 (0.238), the same step as runs 3, 4
  and the baseline seeds.

## Dose: the controller was capped (flag)

Every dose is the backbone group's global-batch ratio, λ included. The target was D* = 0.110, with flag band
0.077–0.154.

| Steps | λ | Realized dose | Median per micro-batch (8 seq., logged) |
|---|---|---|---|
| 500 (first controller step) | 0.024 → 0.030 | 0.003 | 0.003 |
| 1,000 | 0.091 | 0.024 | 0.013 |
| 1,100–1,907 (λ at its cap) | 0.0952 | 0.023 → 0.055–0.069 (step 1,800–1,900) | 0.015 → 0.033 |
| Trunk mean, steps 500–1,900 | | **0.029** (26% of D*) | |
| Decay, steps 2,000–2,300 | 0.0952 | 0.077 → 0.121 (mean **0.103**, inside the band) | 0.035–0.036 |

- **Cause:** H3's λ_ref is round 1's value (0.0952). Round-2 prereg §3 calls for each target's own calibration, and
  that calibration was not run before launch (agent's omission).
- **R2-A's own calibration** (`s0_2.0B_s`, measured during the run, dated prereg note):
  - median per-micro-batch ratio 0.151 → λ_ref = **0.463**, 4.9× round 1's;
  - global ÷ median 0.66 (round 1: 1.57).
- **What H3 tests:** R2-A at about a quarter of the intended dose over the trunk, reaching it only in the decay.
  - The neutral verdict holds for that schedule, not for R2-A at D*.
  - The agent raised continue-or-relaunch with the owner at step ≈ 620. No decision arrived, so H3 ran to completion
    as configured. From step 1,500 on, the agent also recommended keeping it, since most of the run was spent.
- **Gradient conflict:**
  - cos(∇aux, ∇CE) on single batches is −0.15 to +0.13 in the trunk (mean −0.01).
  - In the decay it is −0.16 to +0.03 and turns more negative as the dose rises.

## Comparison with round 1 (descriptive)

| Arm | Target | Trunk realized dose (mean) | Decay dose | Δ `val_fwe_clean` | Δ `val_web_raw` |
|---|---|---|---|---|---|
| Run 3 (H1) | future state, λ_ref | 0.109 | 0.175 (2 steps) | +0.00305 | +0.00326 |
| Run 4 (H2) | future state, λ_ref / 4 | 0.024 | 0.038–0.063 | +0.00089 | +0.00094 |
| H3 | R2-A residual block, controller | 0.029 | 0.103 | +0.00070 | +0.00081 |

- At a similar trunk dose, R2-A costs about the same as round 1's target at λ_ref / 4, slightly less.
- Its decay dose was higher than run 4's.
- No arm so far shows a gain at any dose.

## Token-equivalent readout (descriptive; changes no verdict)

**Trunk shape: inside the band, falling slightly (TE 1.008 at step 250 → 0.998 at 1,907): no clear effect at trunk
resolution.** H3 is the first E2 arm whose trunk TE stays inside the seed range.

| Point | `val_fwe_small` / `val_fwe_clean` | `val_web_raw_small` / `val_web_raw` | Seed range (leave-one-out) |
|---|---|---|---|
| Trunk, step 500 | 0.990 | 0.989 | 0.962–1.026 / 0.961–1.032 |
| Trunk, step 1,000 | 0.994 | 0.984 | 0.990–1.019 / 0.989–1.021 |
| Trunk, step 1,500 | 0.996 | 0.996 | 0.996–1.014 / 0.992–1.018 |
| Trunk, step 1,907 (n = 4 seeds) | 0.998 | 1.003 | 0.986–1.010 / 0.990–1.012 |
| Decayed, 2.5B tokens (extrapolated) | 0.987 (−1.3% tokens) | 0.985 (−1.5%) | 0.985–1.020 / 0.986–1.026 |

- **Trunk vs decayed:** in the trunk, where the dose was low, H3 is within the seed range. The decayed point is at the
  band's lower edge, after a decay at the target dose.
- **Caution:** this is one run. The trunk-vs-decay contrast follows the dose schedule but is not a test of it.
- **Files:** `reports/h3_r2a/te_readout.json`, `reports/h3_r2a/te_h3_r2a.png`, row in `reports/te_summary.md`.

## Still to come

**S-c** (paired documents vs seed 0, per-position bpb) is running on the Spark and will be added as an addendum. The
export was fetched by parallel chunks; sha256 verified.

## For the planning agent

- **Is round 2 finished?** R2-A at D* was not tested.
  - A rerun with λ_ref = 0.463 (≈ 7.8 GPU-h) would test it.
  - Choices for that rerun: keep the preregistered D* = 0.110, or use R2-A's own global ÷ median conversion
    (0.07 × 0.66 ≈ 0.046).
- Under D-057, a neutral arm does not trigger anything, so this is a decision, not an automatic step.
