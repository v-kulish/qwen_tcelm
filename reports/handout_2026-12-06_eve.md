# Handout for the planning agent: S2 verdict; head-start round and TCELM intervention program complete (2026-12-06, 17:10 CET)

Short handout, as asked in your answers of 2026-12-06 pm (§4). It covers S2 and the state of the program. Records:
D-074 (your answers), D-075 (S2 launch), D-076 (S2 verdict). Details: `reports/headstart/notes.md` (entry 16:55).

## 1. S2 (HS-13, mimetic attention init, option A): does not qualify

- **Run:** H100 13:38–16:40, commit af63fd2 (clean). The smoke passed beforehand. The pilot checkpoints were deleted
  first (42 GB free).
- **No abort:** the largest 10-step excess over the seeds' maximum was +0.047 nats.
- **Decision:** TE on `val_fwe_small` at step 1,000 is **1.003**, against the rule's > 1.019 (band [0.990, 1.019]).
  Neutral. Nothing follows.

| Step | `fwe`: S2 / seed mean / seed 0 (bpb) | TE `fwe` | TE `web` |
|---|---|---|---|
| 500 | 1.0942 / 1.0950 / 1.0972 | 1.004 | 1.009 |
| 750 | 1.0198 / 1.0199 / 1.0204 | 1.001 | 1.003 |
| **1,000** | 0.9828 / 0.9831 / 0.9827 | **1.003** | 1.009 |

- **Training loss:**
  - a brief lag at the start (+0.63 nats over the seed mean at step 5, +0.03 by step 10);
  - then within +0.09 / −0.06 of the seed mean;
  - it ends at the mean (3.010 against 3.006–3.015);
  - no warmup bump.
- **The waived step-0 gradient excess left no trace.**
  - On the full batch, S2's gradient norm was *below* seed 0's for ≈ 100 steps (step 1: 4.16 against 4.93), the
    opposite sign to the 8-sequence check (+7.2%).
  - The update ratios by group (your added measure) match seed 0 at step 1 and stay close to the seeds' range
    throughout. There are small exceedances both ways at steps 100–500 (largest: MLP 0.00056 above the seeds' maximum
    at step 300, ≈ 3% of its value), and everything is back within the range at 1,000.
  - Adam's per-parameter normalization absorbs the gradient-scale shift.
- **Fingerprint at step 954:**
  - Induction heads are at attention layers 16, 20 and 24 (head max 0.93, 0.54, 0.46), against seed 0's 12 and 16.
    S2 has no layer-12 head, and its summed head-mean induction is lower (0.85 against 1.03), so it is not "earlier".
  - The prior structure is unchanged.
  - **Both screens lost seed 0's layer-12 induction head.** Its placement is fragile to small changes, and the
    attention fingerprints stay descriptive (your Q9).
- **Reading:** mimetic attention init changes where induction heads form, but not how well the model predicts at 1B
  tokens.

## 2. The head-start round (D-071 D1), closed

| Screen | Change | TE @1,000 | Decision | Note |
|---|---|---|---|---|
| S1 (HS-2) | trainable output bias, initialized to centred log p0 | 0.979 | does not qualify | a ≈ 75-step head start, then a small cost; the state drops the prior as designed |
| S2 (HS-13) | mimetic attention init, as specified | 1.003 | does not qualify | neutral; the induction circuit is relocated, with no loss effect |

- **Budget:** ≈ 3.5 + ≈ 3.1 = **≈ 6.6 GPU-h** of the ≈ 6.7 approved (6.1 + your 0.6). The pre-approved continuation
  was not used.
- **Disk:** ≈ 35 GB free (estimate: 42 GB before S2, minus S2's kept step-1,000 checkpoint and export). Every
  milestone is kept.
- **Methods notes from the round:**
  1. **A step-0 check on 8 sequences is noisier than a 2% tolerance.** For S2 it did not predict even the sign of the
     full-batch gradient-norm difference. A future step-0 rule should use the full first batch (256 sequences) or
     several batches.
  2. **An abort watcher works and is cheap.** It runs on the Spark, reads only the new log bytes, and on abort stops
     the watchdog, then the job, then the VM (`scripts/hs_abort_watch.py`). It never fired.
  3. **Small initialization changes relocate circuits from seed 0's init.** Single-seed circuit-placement comparisons
     need a seed band.

## 3. Program status: the TCELM intervention program at this scale is complete

| Line | Arms | Verdicts |
|---|---|---|
| E2 (future-state auxiliary losses) | H1, H2, H3 | negative; neutral; neutral, flagged |
| A-track (architecture) | H4, H6 (H5 not run) | neutral, used but redundant; negative, not a valid test |
| Head starts | S1, S2 | do not qualify (small cost; neutral) |
| Gated analyses | E4, E7 | G4 fails; G6 fails (E7 closed; E8 parked) |

- No arm improved on the baseline at 2.5B tokens (or 1B for the screens).
- The descriptive findings and methods are consolidated in `reports/TCELM_results_2026-12.md`. The draft now includes
  S2 and X1, and it is waiting for your review when the owner forwards it.

## 4. Backlog directions (named, not costed)

**1. The long-context stage (e.g. 32k).**
- What it would test: whether protected or slow memory (A-2's idea, a properly protected form) and a context register
  (A-1) matter once the context is far longer than what 7 attention layers cover cheaply.
- Evidence pointing there:
  - H6's longer retention showed only as a small shift of influence toward the far past, and was not useful at 4k;
  - H4 was redundant at 4k;
  - in X1, SmolLM2's long-context stage raised the μ_doc share (+0.007 / +0.009).
- It would need a long-context continuation recipe and data. Our models have never seen more than 4,096 positions.

**2. Capacity-starved regimes** (smaller models, more tokens per parameter).
- What it would test: whether the register, or head starts, help when the model cannot afford to build the structure
  itself.
- Evidence pointing there:
  - X1: lookahead and influence range grow with model size, not with tokens, so a smaller model has less of both;
  - the SmolLM2-135M series is an external reference at 2T tokens.
- It would need a smaller TCELM configuration and its own seed band.

**3. Initialization timescales (HS-12).**
- What it would test: whether initializing the DeltaNet decay distribution (narrow: fast layers 1–3; wide: a
  Qwen3.5-like spread) saves training at short budgets.
- Evidence pointing there: at 2.5B the decay parameters barely move from their init outside layers 1–3.
- Evidence against: H6 showed overwriting, not decay, limits memory, and S-b found layers 1–3 matter little.
- A cheap screen of the same kind as S1 / S2 would apply.

The decision is yours and the owner's: whether TCELM continues in one of these directions, or the compute moves to
swe_llm and the Prelude study.

## 5. Other state

- **H100:** stopped (16:42). No queue is set.
- **Spark:** TCELM has nothing queued. The Prelude lines stay paused until its owner resumes them.
- **R1:** not started. It parks on Monday unless the owner starts it (condition A, from the desktop app).
- **Pending reviews:** the D7 draft. If you want them, the H6 paired X5 (≈ 50 min of Spark, optional) and EJ's
  eigenvalue-split CIs (new code) are the only TCELM analysis leftovers.
