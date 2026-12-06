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

## Owner amendment 2026-12-06 13:50: S2's construction, the step-0 waiver, an abort rule, and S2's measures

Source: the planning agent's answers of 2026-12-06 pm (owner decisions; D-074). Written before the S2 smoke and before
any S2 training.

**Construction** (`docs/headstart_S2_construction.md`; `MimeticAttnConfig`, `TCELM._init_mimetic_attn`, commit cf16733).
S2 runs **option A, the construction as specified**:
- QK: α₁ 0.9014, β₁ 0.4330 (normalized), a shared random key subspace per KV group; self-logit gap 6.93;
- VO: α₂ = β₂ = 0.7071 (W_V,g W_O,h ∝ P′_g(a₂Z′ − b₂I));
- v_scale 0.28, o_scale 0.66 (the attention sublayer's output RMS matches the baseline's, 1.00–1.02× at step 0);
- its own RNG stream (init_seed + 4,000,003); everything else at the base init.

The config is `configs/train/headstart/s2_mimetic.yaml`.

**Step-0 check (§2):**
- On the GPU (`reports/headstart/s2_step0_A.json`): loss +0.04%, global gradient norm **+7.2%**, init check ok.
- **The 2% gradient-norm rule is waived for the VO half** (owner).
- **Rationale:** the rule was meant to keep the comparison about structure, not scale.
  - A preserves the sublayer's output variance.
  - Its excess gradient norm *is* the mechanism under test: the −I term damps the small step-0 residual stream, and
    the later RMSNorms scale the gradients up.
  - Every early step is clipped (the baseline's step-1 norm ≈ 4.9, clip 1.0), so the excess changes the clip factor,
    not the update size.
  - What remains is a shift in update shares between parameter groups (at step 0: DeltaNet +17%, MLPs and embedding
    +7%), which is reported with the result.
- **Variants considered:**
  - D (the full structure at o_scale 0.27) meets the rule's letter, but it shrinks the attention output to 0.41× and
    so confounds scale with structure.
  - B (the QK half) is the fallback if the rule is kept as written, and the dissection if A qualifies.

**Abort rule.** Stop the run and report if either holds:
- any training loss is non-finite;
- after step 50, the 10-step-window training loss stays more than 0.5 nats above the 5 seeds' maximum for 100
  consecutive steps. The window mean is over steps s − 9 … s, and the seeds' maximum is of their own 10-step windows
  at the same step.

Shorter bumps are reported, as S1's at step ≈ 105 was. The check runs on the Spark during the run
(`scripts/hs_abort_watch.py`). On abort, it stops the watchdog, the job and the VM, after fetching the records.

**Measures** (unchanged from §5, plus the update shares):
- TE at steps 250, 500, 750 and 1,000 on both small sets against the seed bands; the decision is at step 1,000 (§4).
- Training loss against the 5 seeds.
- Fingerprints at step 954 against `s0_1.0B_s`: attention entropy, induction, previous-token and sink scores per
  attention layer.
- **The update shares by parameter group:** the trainer's existing diagnostic `diag/update_ratio/<group>`
  (‖ΔW‖ / ‖W‖ per group, for embedding, attention, DeltaNet, DeltaNet decay, MLP and norms), logged at steps 1, 100,
  200, …, against seed 0 and the 5 seeds' range at the same steps. No new logging; the diagnostic cadence stays the
  baseline's (every 100 steps).
