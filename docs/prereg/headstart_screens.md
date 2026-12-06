# Pre-registration: head-start screens S1 (HS-2) and S2 (HS-13) at ≈ 1B tokens

**Status:** written 2026-12-06, before any implementation result or run of either screen.
- **Source:** the planning agent's answers of 2026-12-06 (owner decisions, D-071 D1), and the head-start list
  (HS-2, HS-13; methodology §3b: soft, variance-preserving, analysis-informed initializations).
- **Amendments:** add a dated section at the end; never edit the rules above it.

## 1. Question

A head start hands the model something it would otherwise learn from data, so it shows early. Do either of two
initialization changes put the model ahead of the baseline at ≈ 1B tokens, by more than the seed noise?
- **S1 (HS-2):** a trainable output bias initialized to log unigram frequency.
  - S-e (D-069) found the baseline learns this prior by 2.5B (slope 1.11, r 0.84) and spends ≈ 0.77 of its
    final-state norm on that mean direction.
  - The final state is RMS-normalized, so the magnitude spent on a constant prior is unavailable for
    context-dependent logits. An explicit bias could take that job over.
- **S2 (HS-13):** mimetic attention initialization (W_Q W_Kᵀ ∝ I, W_V W_O ∝ −I; Trockman & Kolter, 2023) in the 7
  attention layers: "attend to similar tokens", a precursor of induction heads.

## 2. Arms

**S1, output bias** (`configs/train/headstart/s1_output_bias.yaml`; code `ModelConfig.output_bias`,
`TCELM.init_output_bias`):
- A trainable vector b of 49,152 entries, added to the logits in the loss and in evaluation: logits = h W_embᵀ + b.
- Init: b = log((c + 1) / Σ(c + 1)) − its mean over the vocabulary, with c = `data/unigram_counts.npz` `all` (10.5B
  training tokens).
- No weight decay (1-D, like other biases). Everything else is identical to the baseline; with the option off the
  model is bit-identical (tested).
- The export stores b in `tcelm_extra.safetensors` and is marked `hf_complete: false`.

**S2, mimetic attention init:** the exact construction and its scale constants are added by a dated amendment
before S2 launches, with:
- **the step-0 check:** loss and the global gradient norm within 2% of the baseline's at step 0, on a fixed training
  batch, at full size;
- **the stop rule:** if the construction cannot meet the check, the agent reports back before launching.

## 3. Protocol (both arms)

- **Recipe:** single seed, seed 0 init and data order, the baseline recipe otherwise (LR, schedule, batch).
- **Length:** trunk to step 1,000 (≈ 1.05B tokens) by `train.stop_at_step=1000`. No decay.
- **Kept:**
  - the step-1,000 checkpoint (a milestone);
  - the baseline's 1B-token export at step 954 (the fingerprint model, at the same step as seed 0's `s0_1.0B_s`).
- **Order:** S1 first, then S2, one at a time on the H100, pruned after each (D-071 D2).
- **Evaluation:** the trainer's trunk evals every 250 steps (`val_fwe_small`, `val_web_raw_small`), against the 5
  seeds' trunk evals.

## 4. Decision rule (owner)

- **A screen qualifies** if its TE on `val_fwe_small` at step 1,000 is > 1.019, the upper edge of the seeds'
  leave-one-out TE band at step 1,000. TE is computed with `scripts/te_readout.py`.
- **Only step 1,000 decides.** Early TE is noisy, and warmup spikes occur.
- **The first qualifying screen** continues from its step-1,000 checkpoint to step 1,907 and then decays to step 2,384
  (≈ 4.2 h plus eval), judged under D-057 at d2.5B.
  - One continuation is pre-approved; the owner is notified at launch.
  - A screen that does not qualify is reported descriptively; nothing follows.

## 5. Reported (descriptive)

- TE at steps 250, 500, 750 and 1,000 on both small sets, with the seed bands, and the frozen shape descriptor.
- Training-loss curves against the 5 seeds, noting any warmup spike.
- **Fingerprints,** at the step-954 export against seed 0's `s0_1.0B_s` (same step):
  - **S1:**
    - the mean-direction share of the final-state norm;
    - the slope (and r) of the mean logits against log p0, for the state part alone (W h̄) and with the bias.
    - If the bias works as intended, the state's share and slope fall.
  - **S2:** per-layer attention entropy and the induction score of the attention layers.
- Benchmarks are not run for screens (trunk only).

## 6. Budget

| Item | GPU-h |
|---|---|
| Two screens | ≈ 3 each, ≈ 6.1 committed |
| One continuation (pre-approved) | ≈ 5 |
| **Maximum** | **≈ 11** |

Before S1, the service account's VM start is tested (D-071 D6), and `e2_pilot`'s rolling checkpoints are deleted
after the export check (D-071 D2).

## Amendment 2026-12-06 03:10 (before S1's smoke result and before any screen run; tooling and one reading)

- **Decision constant:** the written 1.019. The unrounded leave-one-out band edge at step 1,000 is 1.0193. A TE in
  (1.0190, 1.0193] qualifies under the rule as written. `scripts/te_readout.py` (`SCREENS`, `SCREEN_TE`) records the
  decision as `screen_decision` and in a table in `reports/te_summary.md`.
- **Records:**
  - `scripts/e2_fetch.sh` also fetches `runs/hs_*` (exports with their `tcelm_extra.safetensors`);
  - committed copies go to `reports/headstart/<run>/`;
  - each screen runs from its own H100 queue (`configs/queues/headstart_s1.queue`, later `headstart_s2.queue`), and
    the VM stops after each.
- **Continuation config** (used only if S1 qualifies): `configs/train/headstart/s1_output_bias_d2p5B.yaml`. The trunk
  continues with `train.stop_at_step=1907 --resume-from runs/hs_s1_output_bias/checkpoints/step_001000`.
- **Fingerprints:** `scripts/hs_fingerprints.py`, models `hs_s1_1.0B_s` / `hs_s2_1.0B_s` (`configs/e1.yaml`, step 954)
  against `s0_1.0B_s`.
  - **S1 measures:** computed on S-e's own val_fwe sample and CPU path. They reproduce S-e's `s0_2.5B_d` values to
    1e-9 (share 0.759, slope 1.078, r 0.849).
  - **Baseline reference, measured now:** `s0_1.0B_s` has share 0.661 and state slope 1.022 (r 0.865).
  - **S2 measures:** attention entropy on 64 probe_id documents × 512, absolute and divided by log(t + 1); R1's
    induction, previous-token, sink and gate scores, by the same construction as `tcelm.analysis.r1_truth`.
