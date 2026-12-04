# E2 pilot report (2026-12-04)

**Verdict: PASS.** All engineering checks pass on the pilot's 300 steps. This is an engineering check, not a result
(planning-agent decisions §5.1).
- **What ran:** run 3's config (main variant at λ_ref = 0.0952) from scratch, at full batch (256 × 4,096 tokens) on
  `tcelm-a`, from Fri 04:36 to ≈ 05:30 CET.
- **Checks:** `scripts/e2_pilot_report.py`. Numbers: `reports/e2_screen/pilot.json`. Records: `reports/e2/e2_pilot/`.

| Check | Result |
|---|---|
| 1. No NaN / Inf | pass: loss, CE, grad norm, every aux and monitor value finite |
| 2. λ warmup | pass: coefficient = 0.0952 · step/500 at every step (0.0571 at step 300) |
| 3. Monitor budget (≤ 1%) | pass: 0.80 s per 50-step interval in steady state = **0.15%**. The first call includes a one-time setup of 16 s |
| 4. Throughput, memory | **100.2k tokens/s, 3.5% below baseline seed 0** (103.9k), at the same data order. Peak memory 59.2 GB allocated, 59.5 GB reserved (monitor steps), out of 80 GB |
| 5. Running mean μ | pass: ‖μ‖ goes 21.5 (step 25) → 14.5 (100) → 6.6 (300). Its change per 50 steps slows from 25% to 13%: it follows the representation while the model learns fast, and does not blow up |
| 6. N1 dose logging | pass: present and finite at every dose step (every 50) |
| 7. Collapse alarms | none fired: erank 152 → 237 of 256, PR 13 → 136, anisotropy 0.04 → 0.008 |
| 8. CE vs baseline seed 0 | within ±0.08 at every 50-step mark (step 300: 3.672 vs 3.704). Single seed, early training: not a result |

**Realized layer dose (N1) vs its target 0.07 · warmup fraction:**

| Step | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|
| Realized | 0.0040 | 0.0102 | 0.0124 | 0.0220 | 0.0340 | 0.0492 |
| Target | 0.0070 | 0.0140 | 0.0210 | 0.0280 | 0.0350 | 0.0420 |

- The ratio realized/target rises from 0.6 to 1.2 over the pilot.
- λ_ref was calibrated on a trained checkpoint (`s0_2.0B_s`), and early-training gradient ratios differ, so this
  drift is expected.
- Run 3 logs the dose every monitoring interval, so whether it settles near the target at full λ is read off the
  screen itself. It is reported with the screen; the λ rule is unchanged.

## Incident: an unintended re-run after the pilot, and the Spark crash

- **Pilot re-run on the H100:** the pilot was configured with `train.stop_after_steps: 300`.
  - That limit counts from the start of each process, and the pilot's queue entry had no stop marker. So the job
    runner treated the finished run as interrupted, resumed it from step 300 and trained steps 301–546.
  - A preemption then stopped the VM at ≈ 06:24 CET, and the restarted watchdog resumed the run again at 10:31.
    I stopped it at step 551 and marked the pilot done by hand.
  - Steps 301–551 are not part of the pilot; the report uses steps ≤ 300 only.
  - The screen queue is not exposed to this: it uses absolute `train.stop_at_step=1907` with `STOPPED_AT_*` markers
    (the P6 mechanism), and its branches run to completion.
  - Cost: ≈ 2.2 GPU-h for the pilot instead of ≈ 1 (VM up 04:33–06:24 and 10:30–10:50 CET), charged to the 55 GPU-h
    screen cap.
- **Spark crash at 05:07 CET:** a global out-of-memory event on the Spark.
  - The kernel killed the desktop session, including the Claude app, the E2 watchdog and the Spark queue runner.
  - The resident memory at that moment was ~112 GB of other processes. Our queue runner was waiting for memory and
    ran no job.
  - With the watchdog gone, nothing restarted the preempted VM or stopped it after the pilot.
  - Restored at 10:30: watchdog and queue runner restarted (D-052).
