# P4 LR sweep (Nebius, 1× H100, 2026-11-29/30)

**Rule (TASK §9, P4):** peak LR ∈ {1e-3, 2e-3, 4e-3} (+8e-3 by the edge rule), 1B tokens each (WSD, 20% decay), seed 0; pick the lowest
final `val_fwe` loss; if the best is at the edge of the range, add one more point beyond it.

**Setup (D-019):** the production model and batch (476.7M parameters, 256 × 4096 tokens), 954 steps
(1.0003B tokens), the main run's 500-step warmup, 1−sqrt decay over steps 763–954, seed 0, the same data
stream (`ff66050c…`). One preemptible H100 VM (`tcelm-a`) ran the points back to back from job queues
(`configs/queues/lr_sweep.queue`, then `lr_sweep_edge.queue` and the start of `s0_10B.queue` for 8e-3); micro 8 × accum 32. Validation every 250 steps on the `*_small` sets.
Records: `reports/lr_sweep/runs/<run>/` (metrics, resolved config, environment); `summary.json`.
Table: `python scripts/lr_sweep_summary.py`.

## Result

| Peak LR | final val_fwe (bpb) | val_cosmo | val_web_raw | val_fwe @250 / 500 / 750 | train loss (last 10) | loss spikes | max grad norm after warmup | tokens/s | wall |
|---|---|---|---|---|---|---|---|---|---|
| 1e-3 | **3.108** (0.979) | 2.277 | 3.302 | 4.407 / 3.577 / 3.293 | 2.984 | none | 0.33 | 103.9k | 2.85 h |
| 2e-3 | **3.052** (0.961) | 2.204 | 3.243 | 4.191 / 3.506 / 3.252 | 2.922 | none | 0.25 | 103.9k | 2.84 h |
| 4e-3 (**chosen**) | **3.025** (0.952) | 2.169 | 3.216 | 3.965 / 3.470 / 3.234 | 2.890 | none | 0.38 | 103.8k | 2.84 h |
| 8e-3 (edge point) | **3.021** (0.951) | 2.167 | 3.213 | 3.955 / 3.493 / 3.241 | 2.885 | none | 0.26 | 103.9k | 2.85 h |

- **The curve flattens at the top.** Each doubling of the peak LR improves final val_fwe by 0.056, then 0.027,
  then **0.004** (4e-3 → 8e-3). 8e-3 is lowest by 0.004 on val_fwe and by 0.002–0.003 on the other two sets. It
  was behind 4e-3 at steps 500 and 750 and passed it only during the decay. The optimum lies around
  4e-3–8e-3, and the final loss hardly depends on the LR in that range.
- **All four runs are stable:** no loss spikes (none above the trailing-5-step mean + 0.15 after warmup), and the
  gradient norm stays ≤ 0.38 after warmup. Step-1 loss is 11.005869 in all four (same init and data).
- **Noise:** all runs use the same validation tokens, so the comparison is paired. The seed-to-seed spread at 1B
  tokens was not measured. A 0.004 gap is likely within it; the 0.027 and 0.056 gaps are likely not.
  One measured data point on run-to-run noise: `baseline_s0` (P5) has the same init, data and LR schedule as the
  4e-3 point through step 500. Its train loss matches to ≤ 4e-4 through step 20, then drifts apart
  (−0.14 at step 150, +0.08 at step 249), and its step-250 val_fwe is 4.052 vs 3.965. FlashAttention's
  nondeterministic backward (D-013) is amplified while the loss falls fast in warmup. Mid-run values are
  therefore not comparable between runs; only the final, decayed values are.
- **Edge rule:** 4e-3 was at the top of the original range, so 8e-3 was added (TASK P4). 8e-3 is now the
  nominal best and again at the edge. The rule asks for one point beyond the edge; applied literally again, it
  would add 1.6e-2. With the flat 4e-3–8e-3 segment, the range already brackets the region where the loss
  stops improving.

## Decision for P5: peak LR 4e-3 (D-026)

The strict rule ("lowest final val_fwe") picks 8e-3, but the seed-0 10B run uses **4e-3**:
1. The 0.004 margin is within plausible run-to-run noise, so 4e-3 and 8e-3 tie at 1B tokens.
2. The 10B run spends 10× more steps at the peak LR. At a fixed batch size, the best LR tends to fall as the
   training horizon grows, and the risk of late instability grows with the LR. 4e-3 leaves margin on both
   counts. 8e-3 has no loss spikes over 1B tokens; that says nothing about 10B.
3. The owner agreed to 4e-3 when 8e-3 was behind at step 500 (2026-11-30, ~10:50). The run started at 12:12
   at 4e-3. **The owner confirmed 4e-3 on 2026-11-30 (~12:20)** after seeing the 8e-3 result.

## Cost and operations

- 11.4 GPU-hours (4 × 2.85 h of training plus compile and evaluations), at most ~$34 at the $3/GPU-hour spot cap
  (pricing policy "Costsave"); the actual spot price was not recorded. Zero preemptions; the 8e-3 run was stopped and resumed once at step 695 when the queue was switched.
- Overnight incidents (fixed, D-025): the watchdog exited on one failed `nebius` CLI call (03:04); from ~04:50
  the CLI's browser login had expired, so the watchdog could not stop the VM at the end. Monitoring continued
  over SSH via the cached IP.
