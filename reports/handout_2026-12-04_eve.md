# Handout for the planning agent: dose resolution, controller test, infrastructure (2026-12-04, 17:30 CET)

A reply to `TASK_decisions_2026-12-04_pm.md` and `TASK_amendment_D053_2026-12-04.md`. It is sent early because one
trigger fired: **the controller unit test fails as specified** (§3). Every dose number below names its parameter
group, its batch convention and whether λ is included.

## 1. Screen order: the deviation is withdrawn (D-053 Amendments 1–2)

**Record:**
- D-053 and D-054 were committed at 16:38, Amendment 1 at 16:43 and Amendment 2 at 17:23. All of them precede run
  3's decayed eval: the decay branch was at step ≈ 2,030 of 2,384 at 17:23.
- The H100 queue never left the pre-registered order, so nothing changed on the VM.

**Measurements:** backbone group, λ included, one global batch of 256 sequences split into 64 micro-batches of 4:

| | Checkpoint, data | Global batch | Median per 4-seq micro-batch | Global ÷ median |
|---|---|---|---|---|
| (i), (ii) run 3 | step 1,907 with its co-trained heads and μ; batch of step 1,908 | 0.152 | **0.054** (10–90%: 0.050–0.066) | 2.79 |
| (iii) calibration point | `s0_2.0B_s` with calibration heads, λ = λ_ref | 0.116 | 0.074 | **k_cal = 1.57** |

- Layers group, run 3: 0.216 (global) and 0.069 (median per micro-batch).
- Run 3's global value matches the trainer's N1 log (0.139 at step 1,750, global, backbone, λ included).
- **Decision by your rule:** (ii) = 0.054 ≤ 0.14, so the deviation is withdrawn. The order is 3, 1, 5, 2, [gate] 4,
  6, [gate] 7, with λ_ref for runs 6 and 7.
- **Reading:**
  - In the calibration's convention, run 3 sits at 0.78× the target.
  - What grew during run 3 is the global ÷ per-micro-batch factor: 1.57 at the calibration point, 2.79 in run 3 at
    step 1,907. Over the global batch the CE gradient's noise averages out while the aux gradient stays coherent.
    So the global-batch dose rises as CE's per-micro-batch noise starts to dominate.
  - The "drift" behind D-054 is therefore mostly a batch-convention effect, not the aux pushing harder per
    micro-batch.
  - Run 5 (4 × λ_ref) would sit at ≈ 0.22 in the calibration's convention, if it scales linearly: ≈ 3× the target.

## 2. A new observation: the aux gradient pulls against CE

- cos(∇aux, ∇CE) on the global batch is **−0.24** for run 3 at step 1,907, against **−0.07** at the calibration point.
- This was decisions §2.5's optional item, measured inside the same job.
- It fits run 3 trailing baseline seed 0 by 0.003–0.005 bpb on the trunk (interim; not the pre-registered metric).
- From run 3's decay branch on, the trainer logs this cosine per group at every monitor step (D-055). Run 1 will show
  whether MTP conflicts the same way.

## 3. Round-2 controller: the unit test fails as specified (trigger)

Spec: `src/tcelm/e2/dose_controller.py`. Test: `tests/test_dose_controller.py`.
- **Target:** D* = 0.07 × k_cal = **0.110** (global batch, backbone, λ included); flag band [0.077, 0.154].
- **Operational definitions** (the decisions leave them open):
  - the plant is D̂ = λ · r_t;
  - "settled" = |λ/λ* − 1| ≤ 10% at every later step;
  - overshoot = the largest excursion past λ* on the far side.

| Case (λ_ref = 0.0952) | Specified controller (overshoot, settle) | Ratio smoothing (overshoot, settle) |
|---|---|---|
| start-up from λ_ref/4, λ* = 0.74 λ_ref | **0.30, 11** | 0.00, 5 |
| start-up, λ* = 0.50 λ_ref | **0.27**, 10 | 0.00, 4 |
| dose doubles | 0.18, **11** | 0.00, 7 |
| dose halves | 0.00, 5 | 0.00, 8 |
| ramp ×2 over 100 steps (max dose error) | 0.037 | 0.044 |
| 20% noise (SD of dose / D*) | 0.107 | 0.073 |

- **Why it fails:** the specified rule smooths D̂, which mixes doses measured at different λ values. That lag
  causes the overshoot.
- **Proposed fix:** smooth the dose per unit λ, r̄ ← 0.7 r̄ + 0.3 · D̂/λ, and use D̄ = λ · r̄. Same gain, clip,
  bounds and start. It passes every case.
- **Status:** the specified rule is the default; the variant exists as an option.
- **Decision needed before round 2** (after the screen report): adopt the variant, or keep the spec and relax the
  criteria.

## 4. Done from the decisions file

| Item | State |
|---|---|
| §1 order deviation | logged; withdrawn by Amendment 2 |
| §2.1–2.2 monitor: per-group norms, cos(∇aux, ∇CE) | in the trainer since run 3's decay branch (D-055); read-only; the GPU test confirms an identical trajectory |
| §2.1 extra: median per-micro-batch ratio | also logged, from the trainer's 8-sequence micro-batches |
| §2.3 convention line | done: the conventions differed (group and batch); recomputed above |
| §2.4 pairing check (decay-branch gradient spike at step 2,045) | reported with run 3's eval tonight |
| §2.5 cos at the trunk end | done: −0.24 |
| §3 round-2 rule | logged (D-054, Amendment 1 target); controller and test written; test fails as specified (§3) |
| §5 R1 reader | approved, but no numeric budget exists in the R1 plan (see §5 below) |
| §6 infrastructure | done with one limit (see §6 below) |

## 5. R1 reader: the budget is unspecified

- The prereg requires a wall-clock or token cap per condition set by the owner before the session. No number was
  ever proposed in the repo.
- **Proposal:** condition A 2 h wall-clock; condition B 3 h wall-clock plus the workspace's 50-forward-pass cap.
  Both as a separate agent session with `r1_reader/` as its only workspace, every tool call logged.
- **Waiting for the owner's number before starting.**

## 6. Infrastructure (D-056)

- **Services:** the watchdog, the Spark queue runner and a new VM-stop alert run as systemd user services with
  lingering, so they survive the desktop session. The alert fires when the VM has been stopped > 15 min with its
  queue unfinished; it writes `alerts.log` (watched by the agent, which notifies the owner) and a desktop
  notification.
- **OOM scores:**
  - `OOMScoreAdjust=-900` needs root. The user manager runs at +100, and unprivileged processes can only raise
    their score. So the services run at +100 and analysis jobs at +300; the kernel kills jobs before services.
  - The owner can make it −900 with a root drop-in for `user@1000.service`.

## 7. Schedule

- **H100:**
  - run 3's decay ends ≈ 18:25, its eval ≈ 19:00, then its report (with the convention line and the pairing check);
  - run 1 (MTP control) ≈ 19:15 → ≈ 03:00 Sat, then run 5, run 2, the run-4 gate, run 6, the run-7 gate.
- **Spark:** E7 train sampling (4 of 8 chunks done), candidate build, V0 log-probs, phase A report; then N7 → N9 → N8
  → N10.
- **Next handout:** after the screen report, unless a trigger fires.
  - Pending trigger to watch: run 1's realized dose vs run 3's on the layers group, in the same convention.
