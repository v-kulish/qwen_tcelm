# swe training plan, costed with measured H100 throughput (integration §4; addendum §3)

**For:** the owner and the planning agent.
**Approval status:**
- Stage 1 is pre-approved (addendum §3) and was launched 2026-12-07 12:34 (D-080).
- Stages 2–4 need decisions, as staged by the addendum.

**Protocol:** `docs/prereg/swe_stage1.md` (Stage 1); the same screen shape applies to every Stage-2 arm.

## 1. Measured throughput (H100 80 GB, `configs/train/swe/tput_*`, 50 steps, full batch 2^20 tokens, compiled)

| Config | Stream | tokens/s | s/step | MB/s of text | GPU memory | Status |
|---|---|---|---|---|---|---|
| 0.5B @ 128k | A_128k | **91,150** | **11.50** | 0.41 | 60 GB (micro 8) | measured |
| 1B @ 128k | A_128k | **50,716** | **20.68** | 0.23 | 60 GB (micro 4) | measured |
| 0.5B @ 128k | B_128k | **90,702** | **11.56** | 0.37 | 59 GB (micro 8) | measured 2026-12-07, Stage-1 queue |
| 0.5B @ 64k | B_64k | **98,445** | **10.65** | 0.39 | 55 GB (micro 8) | measured 2026-12-07, Stage-1 queue |

**Reference points:**
- TCELM's 0.5B @ 49k ran at 103,941 tokens/s (10.1 s/step). The 128k LM head costs ≈ 12%.
- The planner's estimates assumed 11 s/step scaled by parameter count.

**Bytes per token** (training stream, over each stream's screen region to `screen_25`): A_128k 4.570, B_128k 4.117,
B_64k 3.966. Data parity means every arm reads the same bytes
per screen, about 11.33 GB.

## 2. Cost per item (GPU-h, at the measured or expected step times)

| Item | Steps | GPU-h | Planner estimate |
|---|---|---|---|
| Screen A (seed 0) | 2,364 | **7.6** | 8.4 |
| A seeds 1–2 (noise floor) | 2 × 2,364 | **15.1** | 17 |
| Screen B | 2,624 | **8.4** (measured step time) | 9.4 |
| Screen A-cap | 2,544 | 8.1 | 9.1 |
| Screen B-cap | 2,816 | 9.0 | 10.1 |
| Screen B64 (D) | 2,724 | **8.1** (measured step time) | 8.6 |
| Screen C (metadata, on B) | 2,624 | 8.4 | 9.4 |
| Eval per screen (`scripts/swe_eval_h100.sh`: loader check, docval on val / val_sv and 15 subsets, packed val) | | ≈ 0.25 (measured on A s0: decay end ≈ 20:24 to DONE ≤ 20:39) | |
| Swedish benchmarks per screen (18 + 2 tasks, both paths) | | on the Spark, from the fetched export; no H100 time | |
| Full 10B from the trunk: A (1,891 → 9,456) | 7,565 | 24.2 | 27 |
| Full 10B from the trunk: B (2,099 → 10,497) | 8,398 | 26.8 | 30 |
| Full 10B from the trunk: B-cap (2,252 → 11,264) | 9,012 | 28.8 | 32 |
| Full 10B from step 0, for comparison: A / B / B-cap | 9,456 / 10,497 / 11,264 | 30.2 / 33.5 / 36.0 | 34 / 38 / 40 |
| 1B / 20B, A_128k | 19,149 | **110** | 142 |
| 1B / 20B, B_128k (assuming B's step time = A's) | 21,290 | **122** | 158 |

## 3. Stages: GPU-h and wall time (one H100, back to back)

| Stage | Contents | GPU-h | Wall | Approval |
|---|---|---|---|---|
| **1** | A × 3 seeds + B; B throughput runs | ≈ 31 training + ≈ 2 eval + 0.3 throughput ≈ **33** | ≈ 33 h: started 2026-12-07 12:34, ends ≈ 2026-12-08 21:30 | pre-approved, running |
| **2** | A-cap, B-cap, B64, C (C on B, or on B-cap if B-cap beats B: D-027) | ≈ 33.5 training + ≈ 1.6 eval ≈ **35** | ≈ 1.5 days | after Stage 1's verdict |
| **3** | Full 10B for A and at most two arms, continuing their trunks (e.g. B and B-cap) | ≈ **80** (A 24.2 + B 26.8 + B-cap 28.8) + evals | ≈ 3.4 days | after Stage 2. SAG enters here: the owner confirmed D-047 on 2026-12-07 |
| **4** | 1B / 20B, two runs (A, B) | ≈ **232** | ≈ 9.7 days | separate budget decision; needs storage (20B streams 79–87 GiB, 13.4 GiB checkpoints) |

**Cheapest path to a first verdict on B against A** is Stage 1 as queued, ≈ 33 h. It needs all of A's 3 seeds,
because T comes from their SD. A descriptive look (B against A s0 on paired documents, byte-TE against A s0's curve)
is available after ≈ 17 h, when B s0 finishes.

## 4. The head-start list's swe_llm items (owner's `headstart_ideas.md`)

| Arm / option | HS item | Stage | Note |
|---|---|---|---|
| B (morphology-aware tokenizer) | **HS-4** | 1 | the core question |
| A-cap, B-cap (case markers) | **HS-5** | 2 | |
| C (genre and era embedding, untagged final 10%) | **HS-3** | 2 | the cooldown is built into the screen's decay (`train.meta_zero_after`) |
| B64 (D: 64k vocabulary) | (HS-4 variant: vocabulary size) | 2 | separates "morphology" from "more embedding capacity per token" |
| Per-language frequency prior / output bias | **HS-1** (per language) | not planned | S1 (TCELM) cost 0.979 TE at 1B. The planner's reading: a frequency head start can matter only where a language's data is too small to learn its frequencies early (Nynorsk 0.4%, Icelandic 1.5%). Cheapest test: one screen on A with a per-language output bias (≈ 7.6 h), read on `val_nn` / `val_is` with bootstrap CIs |
| Early-phase distillation from an open multilingual teacher | **HS-8** | not planned | needs a teacher whose terms allow training on its outputs, plus teacher inference (offline logits for ≈ 2.5B tokens, or online). Cost dominated by the teacher; to be costed only if wanted |
| Embedding init from outside knowledge (stem vectors for B) | **HS-9** | not planned | one screen on B (≈ 8.4 h) once an embedding source is chosen |

## 5. Risks and notes

- **Storage:** Stages 1–2 fit under the approved plan (D-079: data on the boot disk, runs on `tcelm-fs` with 81 GiB
  free). Stage 3 needs ≈ 45 GiB more for the three runs' milestones; Stage 4 needs its own storage decision.
- **Threshold:** settled by the planner (prereg amendment 1, D-081): T = max(2 × SD of A's 3 seeds, 0.0011 bpb); for
  n = 3, max(2 × SD, range) = 2 × SD.
- **The planner's figures overestimated** by ≈ 10% (screens) to ≈ 25% (1B). The 1B config fits at micro-batch 4 in
  60 GB.
