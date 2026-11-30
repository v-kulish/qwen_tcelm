# P4 LR sweep (Nebius, 1× H100, 2026-11-29/30)

**Rule (TASK §9, P4):** peak LR ∈ {1e-3, 2e-3, 4e-3}, 1B tokens each (WSD, 20% decay), seed 0; pick the lowest
final `val_fwe` loss; if the best is at the edge of the range, add one more point beyond it.

**Setup (D-019):** the production model and batch (476.7M parameters, 256 × 4096 tokens), 954 steps
(1.0003B tokens), the main run's 500-step warmup, 1−sqrt decay over steps 763–954, seed 0, the same data
stream (`ff66050c…`). One preemptible H100 VM (`tcelm-a`) ran the three points back to back from a job queue
(`configs/queues/lr_sweep.queue`); micro 8 × accum 32. Validation every 250 steps on the `*_small` sets.
Records: `reports/lr_sweep/runs/<run>/` (metrics, resolved config, environment); `summary.json`.
Table: `python scripts/lr_sweep_summary.py`.

## Result

| Peak LR | final val_fwe (bpb) | val_cosmo | val_web_raw | val_fwe @250 / 500 / 750 | train loss (last 10) | loss spikes | max grad norm after warmup | tokens/s | wall |
|---|---|---|---|---|---|---|---|---|---|
| 1e-3 | **3.108** (0.979) | 2.277 | 3.302 | 4.407 / 3.577 / 3.293 | 2.984 | none | 0.33 | 103.9k | 2.85 h |
| 2e-3 | **3.052** (0.961) | 2.204 | 3.243 | 4.191 / 3.506 / 3.252 | 2.922 | none | 0.25 | 103.9k | 2.84 h |
| 4e-3 **(best)** | **3.025** (0.952) | 2.169 | 3.216 | 3.965 / 3.470 / 3.234 | 2.890 | none | 0.38 | 103.8k | 2.84 h |

- **4e-3 is best on all three validation sets**, and its lead holds at every evaluation step. Each doubling of
  the LR helps less: 1e-3 → 2e-3 gains 0.056 in final val_fwe, 2e-3 → 4e-3 gains 0.027. The gains shrink, so
  the optimum is near or somewhat above 4e-3.
- **All three runs are stable:** no loss spikes (none above the trailing-5-step mean + 0.15 after warmup), and the
  gradient norm stays ≤ 0.38 after warmup. Step-1 loss is 11.005869 in all three, which confirms the same init
  and data.
- **Noise:** all runs use the same validation tokens, so the comparison is paired. The ordering
  4e-3 < 2e-3 < 1e-3 holds on all three sets and at every evaluation step, so noise alone is an unlikely
  explanation. The seed-to-seed spread at 1B tokens was not measured.
- **Edge rule:** the best point is the top of the range, so TASK asks for one more point at **8e-3**
  (`configs/train/sweep/lr_8e-3.yaml`, ~2.8 h on one H100). **Status: pending the owner's go-ahead.**

## Cost and operations

- 8.5 GPU-hours (3 × 2.84 h of training plus compile and evaluations), at most ~$26 at the $3/GPU-hour spot cap
  (pricing policy "Costsave"); the actual spot price was not recorded. Zero preemptions.
- Overnight incidents (fixed, D-025): the watchdog exited on one failed `nebius` CLI call (03:04); from ~04:50
  the CLI's browser login had expired, so the watchdog could not stop the VM at the end. Monitoring continued
  over SSH via the cached IP.
