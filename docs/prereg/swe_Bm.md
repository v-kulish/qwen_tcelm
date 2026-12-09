# swe screen: tokenizer Bm_128k, seed 0 (registered before launch, 2026-12-09)

**Source:** the planner's task `TASK_tcelm_swe_2026-12-09_eve.md` (§3, §4), forwarded by the owner, which approves the
H100 queue up to 12 GPU-h. The swe_llm data agent's `BM_TOKENIZER_REPORT.md` describes the tokenizer.

**Status:** registered before any Bm training output exists. Code commit 3d959f4. This file and its DECISIONS entry are
committed before the queue that trains Bm is loaded.

## 1. The arm

| | |
|---|---|
| Arm | Bm_128k, seed 0 (`train.init_seed=0`, the same data order as every arm) |
| Tokenizer | `frozen/tokenizers/Bm_128k` (swe_llm D-059, selected by swe_llm's D-058 rule) |
| Hand-off | `frozen/ADDENDUM_bm.json` sha256 `c085e79296a62f1707a928cf58dddbe954a57e2a251c00df9880a262ba1627f9`; `frozen/checksums/ADDENDUM_bm.sha256` sha256 `96d7f71bcf2f7241135f158604122e48d2676209d90a8de4ddf945ecad1f949f` (314 lines, all OK on the Spark; the 156 Bm_128k and addendum lines re-verified on the VM) |
| swellm | 0.2.0 at swe_llm 561d6b4 (`swe-data-v1-3-g561d6b4`), a pinned copy of `src/` and `configs/` (not the data agent's live tree); the VM's swe_llm copy uses it |
| Stream | `data/tokenized/Bm_128k/10B_screen25` (partial: the 10B list's first 2,249,903 documents; 2,580,845,503 tokens; 26 shards) |
| Recipe and model | A128's: `configs/train/swe/Bm128.yaml` and `screen_d25_Bm128.yaml`; model `swe_0p5b_v128k` (557M) |
| Steps | trunk 0 → 1,912 (`train.stop_at_step=1912`, a kept milestone); decay branch 1,912 → 2,390 (1-sqrt to 0, 478 steps) |
| Device | the H100 (`tcelm-a`), as every Stage-1 arm |

**The step function** is the one that gave A 2,364, B 2,624 and B64 2,724: the decay end is the stream manifest's
screen_25 step, `floor(tokens to screen_25 / 2^20)` = floor(2,390.91) = **2,390**; the trunk end is round(0.8 × 2,390) =
**1,912**. Rounding would give 2,391 and 1,913; for A, B and B64 floor and round agree
(`reports/swe/bm/steps.json`). The branch reads 2,390 × 2^20 tokens, 0.95M short of the marker (A: 0.41M), so every arm
has read the same documents to within one step.

**The configs** resolve to A128's in every field except the name, tokenizer, stream and step fields:
`data.{train_dir, val_dir, manifest, tokenizer}`, `run.name` (and `run.branch_of`), `train.{total_steps, decay_start,
ckpt_milestones}`. The partial manifest carries no 10B schedule, so the trunk's schedule is the screen's (decay_start
1,912, total 2,390). The learning rate of every update up to the trunk's last (1,912) equals A128's trunk (500 warmup
steps, then 4e-3); checked update by update.

## 2. The verdict rule [owner]: Stage 1's registered rule, unchanged

- Δ = Bm − mean(A s0, s1, s2) on docval `val` and `val_sv` (bits per byte).
- T = 0.00275 (`val`) and 0.00312 (`val_sv`), Stage 1's thresholds from A's three seeds (amendment 1: max(2 SD, 0.0011)).
- **Candidate:** Δ ≤ −T on one set and Δ < +T on the other. **Negative:** Δ ≥ +T on a set. **Otherwise neutral.**

## 3. The benchmark rule: two pools, a stricter threshold

- The two-pool no-regression rule (prereg amendment 3), against A's three seeds, gated cells as in Stage 1.
- Bm is the fourth arm judged against A's seeds (after B128, the control and B64). At z < −3 each arm has a simulated
  false-alarm rate of 0.166 (two pools; 0.254 single).
- **Registered threshold: z < −3.65**, the least strict value on a 0.05 grid from −3 whose simulated two-pool
  false-alarm rate is at most 0.10: 0.0989 (single pool at that threshold: 0.187). 20,000 simulations, seed 0, computed
  from A's k = 0 and k = 5 results alone, before any Bm output (`scripts/swe_bench_rule.py --calibrate-fa 0.10`;
  `reports/swe/bm/bench_threshold.json`).
- Both thresholds are reported: the verdict uses −3.65; the cells under −3 are listed descriptively.

Everything else is descriptive.

## 4. Outputs

- B128's set: docval `val` and `val_sv`; packed `val`; `val_small`; the 15 language and genre subsets; byte TE, decayed
  and on the trunk; the benchmarks at k = 0 and k = 5 with the rule and the calibration; gated swe_blimp and DaLAJ
  pairs; spikes, clipping and grad-norm statistics with each spike step's documents (for the spike report); scored
  bytes on `val` next to A's and B's.
- The undertrained-token readout (d7afaca, bd1b658) for Bm, A s0 and B128.
- Bm − B, descriptive: one seed against one (noise SD ≈ 0.002); only differences beyond ≈ 0.004 are read.
- Kept on the VM: Bm's trunk milestone (step 1,912), its final checkpoint and its export.

## 5. The smoke before the run (queue job 2; `scripts/swe_bm_smoke_h100.sh`)

Pass criteria, fixed here:
1. **A's config on this commit,** 20 steps, seed 0: the step-0 batch hash and the initial-parameter fingerprint equal A
   s0's logged ones; the step-309 batch hash equals A s0's resume record; loss within 1e-3 and grad norm within 1% of A
   s0's log at every step. (The attention backward is not bitwise deterministic run to run; the compatibility check
   gets identity only on `sdpa_math`.)
2. **Bm_128k,** 20 steps, seed 0: finite losses; step-1 loss within 0.05 of A s0's; median time per step (steps 6–19)
   within 2% of the A smoke's on the same device in the same session.
3. **Export round trip:** the export carries Bm's tokenizer directory (`tokenizer_swe/`, with `tokb_lexicon.pkl`) with
   the hand-off's sha256; reloaded, docval on 50 `val_small` documents passes the tokenizer check (50 / 50 tokens and
   bytes) with a finite loss; the embedded directory loads as `TokBm` and encodes the 50 documents as packed.
4. **Scoring path:** through `TokBm`, gated minimal pairs on the first 50 swe_blimp pairs and one benchmark task at
   k = 5 (`swe_swesat_synonyms`, 50 items) complete with finite scores.

A failure stops the queue before training.

## 6. Readings, set before the run (descriptive; the planner's §4.4)

- **Bm − A ≈ B − A (≈ −0.003):** B's gain came from the stems of rare forms, and Bm gets it at A's compute.
- **Bm − A ≈ 0:** B's gain came from splitting frequent forms, or from its extra tokens and decay steps.
- **Bokmål is the sharpest probe.** B gained −0.0109 there (≈ 13 A SD) with 7.7% more tokens; Bm has A's token count on
  Bokmål (4.032 bytes per token against 4.038).
- **English:** Bm makes 1.5% more tokens than A there, where B made 0.5% fewer. A small English loss would not surprise.
- **Benchmarks:** B's distinctive gains were SweSAT synonyms (+0.055 at k = 0, +0.073 at k = 5) and DaLAJ (gated pairs
  0.912, against A's 0.901–0.902).
- **The planner's prediction, for the record:** Bm − mean A on `val` ≈ −0.0015 (range −0.0035 to +0.0005); Bokmål keeps
  at least half of B's gain; about one chance in three of a candidate.

## 7. After the screen

Report, and queue nothing further. The owner chooses between Bm s1 (D-057's replication, if Bm s0 is a candidate) and
closing the tokenizer study with a write-up. Bm_64k is prepared (configs, stream and eval-set checks on the Spark) and
not uploaded or trained.
