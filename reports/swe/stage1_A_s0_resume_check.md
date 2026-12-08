# swe Stage 1: A s0's stop and resume at step 309 (records only; 2026-12-08 18:00)

**Asked by:** the planner's answers `TASK_answers_2026-12-08_eve.md` §2, before the control (which continues A s0's
trunk) starts.

**Result: the data and continuity checks pass. The code check passes in substance, though the commit hash
changes.** Nothing changes for the control.

## 1. Data

- **Batch hashes, recomputed on the Spark** from A_128k's 10B stream with A s0's resolved config, using the trainer's
  `batch_sha256`:
  - step 0: `27941c7c…`, equal to A s0's and A s1's logged step-0 hash;
  - step 309: `5fe6ca76…`, equal to the start-step hash A s0 logged at its resume.
- **The resume record:**
  - `ckpt_next_logical_seq` 79,104 = 309 × 256;
  - `data_position_match`, `optim_match` and `lr_match` are all true;
  - the optimizer fingerprints of the checkpoint and the loaded state are equal.
- **A s0's and A s1's resolved configs are identical** apart from the run name, `init_seed` and `run.resume`. The
  batch for every step is a deterministic function of the stream and the config, so both runs read the same batch at
  every step.
- **Not logged:** per-step batch hashes for steps 280–340 (only steps 0 and the start step are recorded). The tokens
  counter matches A s1's at every one of the 1,891 logged steps.

## 2. Continuity

- **Steps 1–1,891 are each logged once,** with no gap or duplicate around 309.
- **LR and the tokens counter equal A s1's at every logged step.**
- **The loss gap A s0 − A s1 (`ce`, 10-step means) runs straight through the resume:** −0.060, −0.066, −0.058, −0.048
  for steps 270–309, then −0.058, −0.032, −0.038, −0.026 for 310–349.
  - The change across 309 (+0.012) sits at the 64th percentile of all 10-step changes between steps 160 and 999.
  - For the seed pair A s2 − A s1, which has no resume, the change across 309 is −0.034 (85th percentile).
- **The gap later reverses around steps 350–390,** during a loss spike in A s0:
  - grad norm 2.37 at step 368 and 1.51 at step 376, against 0.26–1.09 for A s1 and A s2 at the same steps;
  - `ce` +0.27 above A s1 at step 368.
  - That is 59 steps after the resume, with the state restored exactly. It goes into the seed-noise diagnostics, not
    here.
- **A s0's final deficit forms in the decay, not in the trunk.**
  - At the trunk end (step 1,891), A s0's `val_small` is 1.0670, 0.0010 *below* A s1's 1.0680.
  - After the decay it is 1.0057 against 1.0031.
  - Both decay branches ran uninterrupted, at the same clean commit (f587e35), from the same start batch (`a7f2bb14…`).

## 3. Code

- **The commit changes across the resume:**
  - steps 0–308 ran at 7384391 (clean);
  - steps 309–1,891 at f587e35 (clean);
  - A s1 and both decay branches ran entirely at f587e35.
- **Between the two commits, nothing on the training path changes:**
  - the model, trainer, data loader, tokenizer and config code are identical;
  - so are `configs/train/swe/A128.yaml` and its includes.
- **What did change:**
  - the benchmark path (`eval/run.py`: a `--softmax-dtype` option for benchmarks; the trainer imports only
    `export_state_dict` from that file, and it is unchanged);
  - the benchmark task files, scripts and queue files;
  - the new control config.

**Outcome (§2's rule):** all three hold in substance. The control runs as queued. The verdict report repeats this.
