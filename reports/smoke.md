# P3 smoke run: full pipeline on real data (DGX Spark, 2026-11-29)

**Goal (TASK §9, P3):** 300M tokens through train → checkpoint → resume → val → decay → export → HF load → eval
harness, with the production model (476.7M parameters) and the production batch (256 × 4096 tokens), on the
real data stream (`ff66050c…`). **Gate:** every stage works end to end, and the resume test passes on real data.

Script: `scripts/smoke.sh` (stages A–E). Config: `configs/train/smoke.yaml` = `baseline.yaml` with 286 steps
(299.9M tokens), 50 warmup steps, decay over the last 20% (steps 230–286), checkpoints every 50 steps plus a
milestone at step 100, HF exports every 0.1B tokens, validation every 50 steps (2M tokens per `*_small` set).
Run directories: `runs/smoke`, `runs/smoke_d125` (metrics and resolved configs copied to `reports/smoke/runs/`, with T8-real A/B/C/C2). Logs: `runs/_smoke.log`, `runs/_smoke_D.log`, `runs/_smoke_E.log` (froze, D-024), `runs/_smoke_E2.log`.

## Result

**P3 passed: every stage works end to end, and the resume test passes on real data.** The 10B-token run is ready
to start (launch command and open decisions in the summary for the owner).

| Stage | Check | Result |
|---|---|---|
| A | train 0 → 120 (micro 8), checkpoints, stop | pass: no spikes after warmup, checkpoints 5.4 GB |
| B | resume at 120 with micro 4, run to 286 with WSD decay | pass: loss continuous across the resume; val_fwe 3.938 |
| — | validation every 50 steps, HF exports every 0.1B tokens | pass: 7 evaluations, 3 exports |
| C | decay branch from the step-100 milestone | pass: starts from the exact main-run state (Δ loss 3e-6) |
| D | T7 on the trained model (HF load, logits parity) | pass: FP32 3.6e-6, BF16 top-1 agreement 98.6% |
| E | eval harness: packed + per-document val, lm-eval, SmolLM2 reference | pass: export = internal model to 1e-4 |
| T8-real | resume equivalence on real data with the production kernel | pass: 1.5e-4 over steps 51–55, within the noise floor |

Two problems were found and fixed: the smoke script's export lookup, and an eval batching bug that exhausted the
Spark's unified memory and froze the machine (D-024; a GPU memory cap and `scripts/memguard.sh` now prevent this).

## A–B. Training, kill and resume with a different micro-batch split

| Stage | Steps | Micro × accum | Wall | Tokens/s (pure step / incl. val + ckpt) |
|---|---|---|---|---|
| A | 0 → 120, then stopped | 8 × 32 | 3.49 h | 10,399 / 10,024 |
| B | resume at 120 → 286 | 4 × 64 | 5.11 h | 9,826 / 9,461 |

- **Resume:** stage B loaded `step_000120` (model, AdamW, RNG, data position) with a different micro-batch split.
  The loss continues without a step: 5.245 / 5.205 at steps 119 / 120, then 5.210 / 5.176 / 5.138 at 121–123;
  grad norm 0.41 → 0.36. The exact-resume test on real data is T8-real (below).
- **Stability:** no loss spikes after warmup (none above the trailing-5-step mean + 0.15 after step 8). The largest
  grad norm after step 20 is 1.89 (step 21, warmup). The z-loss term (coefficient 1e-4) stays at 0.012–0.016
  (mean logsumexp² 121 → 162).
- **Validation loss** (2M tokens per set; bits per byte in parentheses at the end):

| Step | val_fwe_small | val_cosmo_small | val_web_raw_small |
|---|---|---|---|
| 50 | 6.320 | 6.462 | 6.475 |
| 100 | 5.568 | 5.294 | 5.747 |
| 120 | 5.243 | 4.873 | 5.457 |
| 150 | 4.925 | 4.446 | 5.135 |
| 200 | 4.473 | 3.873 | 4.702 |
| 250 | 4.053 | 3.394 | 4.267 |
| **286** (decayed) | **3.938** (1.240 bpb) | **3.260** (0.905 bpb) | **4.148** (1.292 bpb) |

- **WSD decay** (steps 230–286, 1−sqrt shape): train loss 4.16 → 3.84, grad norm 0.26 → 0.08.
- **Checkpoints:** 5.4 GB each (FP32 model + AdamW + state); `ckpt_keep` pruning keeps the last three plus the
  step-100 milestone. **Exports:** `0.1B_stable_step000095`, `0.2B_stable_step000191`, `0.3B_decayed_step000286`
  (913 MB each, BF16 safetensors + config + tokenizer).

## C. Decay branch from the step-100 milestone

`configs/train/branches/smoke_decay.yaml`: resume `runs/smoke@100`, decay over 25 steps to step 125
(the same "final 20%" rule the 2.5B and 5.0B branches use), export `final_0.131072B_decayed_step000125`.

- **Same data, same state:** the branch's step-101 loss is 5.611147 vs the main run's 5.611144 (Δ 3e-6). The
  branch starts from exactly the main run's model, optimizer and data position.
- **Quality:** the branch is ahead of the stable main run for the first ~10 decay steps (up to −0.04 train loss),
  then falls behind as the LR goes below ~5e-4: at step 125 it is +0.08 in train loss (5.224 vs 5.141) and its
  val_fwe is 5.277 vs the main run's 5.243 at step 120. At 0.1B tokens the model still improves ~0.014 loss per
  step at the peak LR, so 25 low-LR steps forgo more progress than the anneal recovers. This is not a pipeline
  defect, and the P3 gate does not include it. The real branches start from 2B and 4B tokens with 477 and 954
  decay steps, where the loss curve is much flatter.

## D. HF load: T7 on the trained checkpoint

`TCELM_T7_CKPT=runs/smoke/checkpoints/step_000286 pytest tests/test_t7_hf_export.py`: **passed** (19 s).
The BF16 export of the trained step-286 model loads in `transformers` `Qwen3_5ForCausalLM`; on 10 `val_fwe`
documents the FP32 logits match our model to 3.6e-6 relative (max), and BF16 inference gives mean KL 1.2e-4 and
98.6% top-1 agreement with our model (random init: 1.3e-5, 4.7e-4 and 90%, because its logits are nearly flat).
Record: `reports/test_results.jsonl` (T7, 2026-11-29T21:19:10).

## E. Evaluation harness

All on the decayed step-286 model; outputs in `reports/smoke/`. Every eval ran under `scripts/memguard.sh`; peak
GPU memory 2.7–4.2 GB (recorded in each JSON). Re-run after the D-024 fix (see "Fixes" below).

**Packed protocol** (`eval_internal.json`, 478 s): 2M tokens per set, packed 4096-token windows (as in training):
val_fwe 3.938 (1.240 bpb), val_cosmo 3.260 (0.905), val_web_raw 4.148 (1.292), equal to the trainer's own
step-286 validation. Calibration on val_fwe_small: ECE 0.0063 at top-1 accuracy 32.3%. Loss by unigram-frequency
decile (rarest → most frequent): 7.16, 6.22, 5.57, 5.03, 4.33, 3.59, 2.54, 1.95, 1.53, 1.47. Long-context curve
(64 windows of 4096 tokens from 250 books, val_long): 5.16 at positions 0–63, 4.63 by 256, then flat to 4096
(4.57 in the last bin); no degradation at long positions.

**Per-document protocol** (first 500 documents per set, each document on its own, 4096-token windows):

| Model | val_fwe_small | val_cosmo_small | val_web_raw_small |
|---|---|---|---|
| ours, internal model (`eval_doc.json`) | 3.9699 (1.2497 bpb) | 3.2410 (0.8936) | 4.1057 (1.2711) |
| ours, HF export in `transformers` (`eval_doc_hfexport.json`) | 3.9700 (1.2497) | 3.2411 (0.8936) | 4.1057 (1.2711) |
| SmolLM2-135M, 2T tokens (`eval_doc_smollm2_135m.json`) | 2.7499 (0.8656) | 1.8031 (0.4971) | 2.8054 (0.8685) |

The export matches the internal model to 1e-4 in loss on all three sets. SmolLM2-135M (same tokenizer, ~7,000×
more training tokens, trained on Cosmopedia) is far better, as expected; its numbers are plausible for the
reference check (TASK §8).

**Benchmarks** (`lm-evaluation-harness` on the HF export, zero-shot, `--limit 200` per task, so ±0.03–0.035 stderr):

| Task (metric) | ours, 0.3B tokens | SmolLM2-135M | chance |
|---|---|---|---|
| HellaSwag (acc_norm) | 0.355 | 0.465 | 0.25 |
| ARC-Easy (acc_norm) | 0.385 | 0.560 | 0.25 |
| ARC-Challenge (acc_norm) | 0.220 | 0.275 | 0.25 |
| PIQA (acc_norm) | 0.555 | 0.685 | 0.50 |
| WinoGrande (acc) | 0.510 | 0.490 | 0.50 |
| OpenBookQA (acc_norm) | 0.290 | 0.365 | 0.25 |
| LAMBADA-OpenAI (acc) | 0.020 | 0.430 | 0 |
| SciQ (acc_norm) | 0.430 | 0.810 | 0.25 |

The harness runs end to end on both models (46 s and 27 s). At 0.3B tokens our model is near chance on most
tasks, which is expected; SmolLM2-135M lands close to its published zero-shot numbers (e.g. PIQA ~0.68,
HellaSwag ~0.42–0.46, WinoGrande ~0.51), which validates the pipeline. Full runs (no `--limit`) are for the
decayed 2.5B / 5B / 10B models.

## Resume test on real data (T8-real)

`scripts/t8_real_data.sh` (D-023): full 477M model, real data, global batch 32 × 4096, production varlen
FlashAttention (non-deterministic `dq`). A runs 0–100 at micro 8 with a checkpoint at step 50; B resumes A@50
with micro 4 / accum 8; C and C2 resume A@50 with A's own split (micro 8) and measure the kernel's run-to-run
noise. Records: `reports/test_results.jsonl` (T8-real, T8-real-replicate).

| Loss difference vs A | B (other split) | C (noise floor) | C2 (noise floor) |
|---|---|---|---|
| step 51 (first step after the resume) | 2.4e-6 | 0 | 0 |
| max, steps 51–55 | **1.5e-4** | 5.8e-5 | 1.2e-4 |
| mean, steps 51–58 | 7.7e-5 | 4.0e-5 | 7.9e-5 |
| loss at step 100 (A: 6.2044) | 6.2377 | 6.2383 | 6.2066 |

**Pass:** after the resume, the different micro-batch split stays within 1e-3 of A (1.5e-4 by step 55) and
within the spread of the two noise-floor runs. From step 59 all runs drift by up to ~0.1–0.5 at single steps:
at this small test batch one batch spikes the loss to 9.6–10.2 in every run, which amplifies the kernel noise.
The step-100 values show that this is noise: the identical controls C and C2 end 0.032 apart. Strict 1e-3 at
every step is a deterministic-mode requirement (TASK T8); T8 with `sdpa_math` meets it (5.6e-5, D-017).

## Throughput

See `reports/systems.md` §5. In short: 11.1–11.6k tokens/s in quiet stretches, 8.7–9.7k in others, with no
change in GPU clock, temperature, power or throttle flags between them. The GB10 also drives the desktop:
gnome-shell and a browser GPU process were measured at ~5% SM time each during training.

## Fixes made during P3

- `scripts/smoke.sh` looked for the final export as `exports/final_*`. The trainer names the last step's export
  `final_<tokens>B_…` only when that step is not already on the `export_every_tokens` schedule; at 0.3B tokens
  it is, so the export is `0.3B_decayed_step000286`. The script now selects the export by step.
- The first T8-real failed because two identically configured runs already diverge (FlashAttention's
  non-deterministic dq accumulation). T8-real now measures that noise floor with a control run (D-023).
- **The first stage-E run froze the Spark (D-024).** `hfval` padded up to 25 documents to 4096 tokens per batch and
  built the whole batch's FP32 logits (~47 GB) on unified memory; the machine stalled until a hard reset. Fixed:
  batches bounded by padded tokens, per-row log-probs, a 75% PyTorch memory cap on GB10 in the trainer and eval
  entry points, and `scripts/memguard.sh` around every eval. Stage E was re-run (`runs/_smoke_E2.log`); the two
  evals finished before the freeze (`eval_internal.json`, `eval_doc.json`) were kept.
