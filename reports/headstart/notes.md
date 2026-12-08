# Head-start round: notes for the planning agent

Running notes for the 2026-12-06 round (D-071 D1). Newest last. Details are in `DECISIONS.md` (D-072 onward) and
`docs/prereg/headstart_screens.md`.

## 2026-12-06 03:40: S1 launched

- **Prereg:** `docs/prereg/headstart_screens.md`, committed before any run. Its amendment of 03:10 pins:
  - the decision constant: 1.019 as written; the unrounded band edge is 1.0193;
  - the tooling: TE decision in `scripts/te_readout.py`, fetch of `runs/hs_*`, fingerprints in
    `scripts/hs_fingerprints.py`.
- **S1 implementation:**
  - a trainable 49,152-entry output bias, initialized to the mean-centred log((c + 1)/Σ(c + 1)) and added to the
    logits; no weight decay;
  - exported as an extra (`hf_complete: false`);
  - with the option off, the model is bit-identical to the baseline (tested).
- **Smoke (Spark, 100 steps):** pass.
  - The first loss was 7.85, against ≈ 10.8 for a uniform output: the head start at step 0.
  - The bias trains, while staying almost exactly at its init (correlation 0.99997).
  - The export reloads with cosine 0.99999.
- **VM start through the service account (D6):** passed (32 s).
- **Disk (D2):**
  - Every export on the shared filesystem (163 files) now has a byte-identical copy on the Spark. The 4 LR-sweep exports
    were missing and have been fetched.
  - The pilot's 3 rolling checkpoints are named only in the pilot's own logs.
  - The deletion is held for the owner's confirmation of that reading. Not needed for S1 (32 GB free, peak ≈ 23 GB).
    It is needed before S2 if a continuation follows.
- **S1 run:** on the H100 since 03:29 (seed 0, trunk to step 1,000, ≈ 100k tok/s). Step 1,000 is due ≈ 06:25. The
  decision is read from the fetched trunk evals. S2 goes on the H100 after S1 (one run at a time).
- **Fingerprint reference** (`s0_1.0B_s`, the baseline at the same step):
  - mean-direction share of the final state: 0.661 (0.759 at 2.5B);
  - mean state logits vs log p0: slope 1.022, r 0.865 (2.5B: 1.078, r 0.849).
  - So the baseline is already most of the way to its 2.5B prior structure at 1B tokens.
- **S2:** the construction (GQA, gated query, partial RoPE, QK-norm) and the step-0 check are being built. It goes to the
  prereg as an amendment before its launch.

## 2026-12-06 04:55: S2 step-0 check: the construction as specified fails; decision needed before S2 launches

The prereg (§2, from the planning agent's answers §2.1) requires loss and global gradient norm within 2% of the
baseline's at step 0, and a report back if the construction can't meet that.

**Construction:** `docs/headstart_S2_construction.md`; code in `MimeticAttnConfig` / `TCELM._init_mimetic_attn`
(commit cf16733).
- **Keys and queries:** per KV group, a shared random 256-dim key subspace. Each of the group's 4 query heads gets the
  identity on that subspace plus its own noise: W_Q,h W_K,gᵀ = s²(a₁Z_h + b₁I)P_g.
  - b₁ is transferred through the paper's diagonal-to-noise ratio, because QK-norm removes the raw scale. The result is
    a self-logit gap of 6.93, the paper's √48.
  - The identity is applied on the RoPE dimensions as well; at distance 0 the rotation cancels.
- **Values and outputs:** W_V,g W_O,h = P′_g(a₂Z′_h − b₂I), with a₂ = b₂ as in the paper.
- **Left at the base init:** the gate half of the query projection, the norms, and everything outside the 7 attention
  layers.
- **v/o scales:** chosen so that the gated attention output and the sublayer output match the baseline's RMS at step 0.
- **At step 0** each query attends to its own position with probability 0.64–0.71, against 0.02 in the baseline. The
  attention entropy is 2.0–2.1 nats against 4.64.

**Full-size check on the Spark GPU** (seed 0, the first 8 sequences of step 0 = 32,768 tokens, bf16 like the trainer;
`scripts/s2_step0_check.py`; outputs in `reports/headstart/s2_step0_*.json`):

| Option | VO part | Attention sublayer output RMS (× baseline) | Δ loss | Δ global grad norm | 2% check |
|---|---|---|---|---|---|
| **A: as specified** (−I at the baseline's output size) | a₂ = b₂, o 0.66 | 1.00–1.02 | +0.04% | **+7.2%** | **fail** |
| B: QK only (the paper's "init only W_Q, W_K" ablation) | noise only, o 1.0 | 1.00–1.02 | −0.01% | −1.6% | pass |
| C: weak −I (b₂/a₂ = 0.025) | o 1.0 | 1.00–1.02 | −0.01% | −1.3% | pass |
| D: full structure, smaller | a₂ = b₂, o 0.033 | 0.05 | +0.01% | −1.3% | pass |
| D | a₂ = b₂, o 0.066 | 0.10 | +0.01% | −0.9% | pass |
| D | a₂ = b₂, o 0.20 | 0.31 | +0.02% | +0.5% | pass |
| **D: full structure, the largest size checked** | a₂ = b₂, o 0.27 | 0.41 | +0.02% | +1.4% | pass |

All arms keep the same QK half. The init check passes in every arm: only the attention q (query half), k, v and o
tensors differ from the baseline.

**Why A fails.**
- At step 0 the residual stream is small (the embedding std is 0.02). An output aligned with −I shrinks it at first
  order, whereas a random output grows it only at second order.
- Every later RMSNorm then scales the gradients up: DeltaNet +17%, the MLPs +7%, the embedding +7%.
- The loss doesn't move, because the final norm removes the scale.
- This damping is the paper's own reading of the −I term, so it is the mechanism itself, not a numerical accident.
- The step-0 gradient is clipped in both arms (the baseline's step-1 norm is about 4.9, the clip 1.0), so the excess
  changes the clip factor of the first updates rather than their size.

**Decision for the owner** (S2 is not cleared until it is made; S1 is still running, and S2 can launch when S1 ends at
≈ 06:30):
- **D at o 0.27 (my recommendation):** keeps both halves of the construction and passes the rule as written (+1.4%).
  The attention layers start at about 40% of the baseline's output size; the QK half is unchanged.
- **B:** QK half only, at the baseline's variance (−1.6%). It is the paper's ablation, in which QK alone carried about
  half of the full gain.
- **A with the 2% rule waived for the VO half** (+7.2%): the construction as specified.

Whichever is chosen goes into the prereg as an amendment with its exact constants, before S2 launches. The S2 smoke
(Spark, 100 steps) runs on the chosen constants first.

## 2026-12-06 06:55: S1 verdict: does not qualify (TE 0.979 at step 1,000; a small cost)

Run `hs_s1_output_bias`: H100, 03:29–06:38 (≈ 3.15 h including startup and the final fetch); commit 65c3bac, clean. The
VM stopped at 06:40. Fetched and verified (sha256 of the step-954 export).

**Decision (prereg §4):**
- TE on `val_fwe_small` at step 1,000 is **0.979**, against the rule's > 1.019. The seeds' band there is
  [0.990, 1.019], so S1 is below it.
- **Does not qualify.** Reported descriptively; nothing follows. The pre-approved continuation is not used.

| Step | `val_fwe_small` bpb: S1 / seed mean / seed 0 | TE [seeds' band] | `val_web_raw_small` TE [band] |
|---|---|---|---|
| 250 | 1.2679 / 1.2585 / 1.2760 | — (worse than the seeds' mean at the first eval) | — |
| 500 | 1.0970 / 1.0950 / 1.0972 | 0.991 [0.962, 1.026] | 0.984 [0.961, 1.032] |
| 750 | 1.0218 / 1.0199 / 1.0204 | 0.990 [0.992, 1.027] | 0.991 [0.990, 1.024] |
| 1,000 | 0.9857 / 0.9831 / 0.9827 | **0.979** [0.990, 1.019] | 0.984 [0.989, 1.021] |

- **Trunk shape** (frozen descriptor): "ends below the band, falling (TE 0.991 → 0.979): cost".
- **Paired with seed 0** (same init and data order): S1 is ahead at step 250 (−0.008 bpb), level at 500, and behind at
  750 (+0.0014) and 1,000 (+0.0030 `fwe`, +0.0018 `web`).

**Training loss against the 5 seeds** (10-step windows):
- **The head start is real but brief:** −3.2 nats at step 1 (7.85 against 11.0), −0.8 at step 20, −0.14 at step 75.
- **A bump during warmup** (warmup is 500 steps): +0.37 above the seed mean at step ≈ 105, above every seed, back inside
  the seeds by step 200.
- **From step 750 on,** S1 sits slightly above every seed: +0.012 at step 1,000 (3.026 against 3.009–3.019).

**Fingerprint at step 954** (S-e's sample; against seed 0 at the same step):

| | S1 | Seed 0 (`s0_1.0B_s`) |
|---|---|---|
| Share of the final state on the mean direction | **0.571** | 0.661 |
| Mean state logits W h̄ vs log p0: slope (r) | **0.022 (0.04)** | 1.022 (0.865) |
| With the bias: slope (r) | 1.011 (0.874) | — |
| The bias vs log p0: slope (r); correlation with its init | 0.989 (0.9997); 0.9997 | — |
| Sample loss (nats) | 3.139 | 3.131 |

- **The mechanism worked as intended.** The bias kept the log-unigram prior: it moved 12 in L2 from an init of 355.
  The final state stopped encoding the prior; its mean logits are now uncorrelated with log p0. The mean-direction
  share fell by 0.09.
- **But the freed capacity did not pay at 1B tokens.** The model is slightly behind seed 0, and the share is still 0.57.
  So most of the final state's mean direction is not the unigram prior. It serves something else, possibly a
  norm-related offset.
- **Reading:** HS-2's head start lasts about 75 steps (≈ 80M tokens) and then turns into a small cost by 1B. At this
  scale, the log-unigram prior is learned so early (S-e) that handing it over saves nothing measurable. Whether the
  cost persists is not tested: there is no continuation.
- **For the head-start list:** HS-2 tested, does not qualify, with a small cost at 1B. The fingerprint confirms the
  mechanism (the state drops the prior).

**Budget:** the VM ran 03:08–06:40, ≈ 3.5 GPU-h of the ≈ 6.1 committed. That includes ≈ 20 min before the launch for
the start test, the export check and the sync. S2 remains (≈ 3 GPU-h), pending the owner's choice of variant.
**Disk:** S1's rolling checkpoints were pruned on the VM; the step-1,000 checkpoint is kept.

**S1 addendum (07:35), attention fingerprint at step 954 against seed 0** (`reports/headstart/fingerprints.md`):

| Measure (head max) | Seed 0 | S1 |
|---|---|---|
| Induction heads | layers 12 and 16 (0.80, 0.87) | layers 16 and 24 (0.73, 0.84) |
| Previous-token head | layer 8 (0.16) | layer 16 (0.11); none at layer 8 (0.03) |
| Attention entropy at layers 8–12 | lower | higher (1.0–1.2 of seed 0, normalized) |

- S1's induction circuit sits one attention layer deeper.
- **Caveat:** seed 0 is the only baseline with a 1B export, so seed variation in circuit placement is unknown.
- Descriptive only; it doesn't change the verdict. If it is not seed noise, it would be a way in which an early,
  explicit prior delays or relocates circuit formation, which fits the small cost.

## 2026-12-06 13:40: S2 launched (option A; owner amendment 13:50 in the prereg, D-074 / D-075)

- **Smoke:** pass.
- **Disk:** the pilot's rolling checkpoints were deleted; 42 GB free.
- **Launch:** clean sync at af63fd2; S2 on the H100 since 13:38. Step 1 loss 11.011, about the baseline's (11.006),
  as expected for an init that changes structure, not scale.
- **Abort watcher:** running on the Spark.
- **Verdict:** due ≈ 16:40, after the step-1,000 evals and the fetch.

## 2026-12-06 16:55: S2 verdict: does not qualify (TE 1.003 at step 1,000; neutral)

Run `hs_s2_mimetic` (option A, owner amendment 13:50): H100, 13:38–16:40; commit af63fd2, clean. No abort: the largest
10-step excess over the seeds' maximum was +0.047 nats, at step 167. The VM stopped at 16:42; the step-954 export was
fetched and verified.

**Decision (prereg §4):**
- TE on `val_fwe_small` at step 1,000 is **1.003**, against the rule's > 1.019. The seeds' band is [0.990, 1.019].
- **Does not qualify.** Reported descriptively; nothing follows.

| Step | `val_fwe_small` bpb: S2 / seed mean / seed 0 | TE `fwe` [band] | TE `web` [band] |
|---|---|---|---|
| 250 | 1.2630 / 1.2585 / 1.2760 | — (above the seeds' mean at the first eval) | — |
| 500 | 1.0942 / 1.0950 / 1.0972 | 1.004 [0.962, 1.026] | 1.009 [0.961, 1.032] |
| 750 | 1.0198 / 1.0199 / 1.0204 | 1.001 [0.992, 1.027] | 1.003 [0.990, 1.024] |
| **1,000** | 0.9828 / 0.9831 / 0.9827 | **1.003** [0.990, 1.019] | **1.009** [0.989, 1.021] |

- **Trunk shape:** "inside the band, flat (TE 1.004 → 1.003): no clear effect".
- **Paired with seed 0** (same init and data order) at step 1,000: +0.0001 (`fwe`), −0.0010 (`web`).

**Training loss against the 5 seeds** (10-step windows after step 30):
- **A brief early lag:** +0.63 nats over the seed mean at step 5, +0.03 by step 10.
- **Then inside or near the seed range,** within +0.09 / −0.06 of the seed mean from step 10 on. The largest excess
  over the seeds' maximum is +0.047 nats (step 167).
- **It ends at the seed mean:** 3.010 against 3.006–3.015 at step 1,000. **No warmup bump** (S1 had +0.37 at step
  ≈ 105).

**The step-0 gradient norm on the full batch:** the step-0 check measured +7.2% on 8 sequences. On the full batch, at
step 1, S2's norm was 4.16 against seed 0's 4.93 (−16%), and it stayed below seed 0 for the first ≈ 100 steps
(step 5: 3.01 against 3.93). **So the 8-sequence check did not predict even the sign of the full-batch difference.**
A 2% rule on 8 sequences is noisier than its tolerance.

**Update shares by parameter group** (`diag/update_ratio`, ‖ΔW‖/‖W‖; S2 / seed 0 / 5 seeds' range):

| Step | Attention | DeltaNet | MLP | Embedding |
|---|---|---|---|---|
| 1 | 0.00046 / 0.00045 / [0.00045] | 0.00042 / 0.00041 / [0.00040–0.00041] | 0.00048 (all equal) | 0.00039 (all equal) |
| 100 | 0.00736 / 0.00610 / [0.00610–0.01000] | 0.00710 / 0.00722 / [0.00722–0.00828] | 0.00635 / 0.00625 / [0.00625–0.00827] | 0.00865 / 0.00881 / [0.00845–0.00882] |
| 300 | 0.01623 / 0.01385 / [0.01385–0.01609] | 0.01665 / 0.01567 / [0.01521–0.01635] | 0.01738 / 0.01575 / [0.01546–0.01682] | 0.01439 / 0.01429 / [0.01421–0.01434] |
| 500 | 0.01552 / 0.01705 / [0.01597–0.01705] | 0.01671 / 0.01761 / [0.01712–0.01761] | 0.01871 / 0.01940 / [0.01915–0.01940] | 0.01591 / 0.01590 / [0.01580–0.01595] |
| 1,000 | 0.00983 / 0.00985 / [0.00978–0.00991] | 0.01048 / 0.01048 / [0.01048–0.01052] | 0.01101 / 0.01107 / [0.01102–0.01107] | 0.00894 / 0.00892 / [0.00888–0.00893] |

- The step-0 gradient shift (DeltaNet +17%, MLPs and embedding +7%, on 8 sequences) **does not become an update
  redistribution**.
- The update ratios equal seed 0's at step 1 and stay close to the seeds' range throughout.
- Small exceedances in both directions appear at steps 100–500:
  - DeltaNet 0.00710 against a minimum of 0.00722 at step 100, and DeltaNet decay slightly below at 200;
  - attention, DeltaNet and MLP slightly above at 300, below at 500.
- Everything is back within the range at 1,000.
- Adam normalizes each parameter's update, so the gradient scale barely moves the updates.

**Fingerprints at step 954** (against `s0_1.0B_s`):

| Measure | S2 | Seed 0 |
|---|---|---|
| Induction, head max (head mean): layer 12 | 0.017 (0.006) | 0.796 (0.161) |
| layer 16 | **0.932** (0.441) | 0.873 (0.677) |
| layer 20 | **0.544** (0.188) | 0.201 (0.121) |
| layer 24 | **0.455** (0.188) | 0.081 (0.037) |
| Previous-token, head max: layer 8 | 0.124 | 0.158 |
| Attention entropy / log(t + 1), layers 12 / 20 / 24 / 28 | 0.640 / 0.608 / 0.523 / 0.657 | 0.587 / 0.565 / 0.571 / 0.570 |
| Share of the final state on the mean direction; slope vs log p0 | 0.654; 1.021 | 0.661; 1.022 |

- **Induction-type heads:** at step 954 S2 has them in three attention layers (16, 20, 24; head max ≥ 0.45), against
  two in seed 0 (12, 16). Its strongest head (0.93 at layer 16) is stronger than seed 0's strongest, but there is none
  at layer 12.
- **Not "earlier":** the head-mean induction summed over layers is lower than seed 0's (0.85 against 1.03).
- **The unigram-prior structure** is unchanged (as expected).
- **Both screens lost seed 0's layer-12 induction head.** S1 and S2 both start from seed 0's init and data order with a
  small change, and neither has it:
  - S1's induction heads are at 16 and 24;
  - S2's are at 16, 20 and 24.

  So that head's placement is fragile to small perturbations, and S1's "one layer deeper" is not specific to S1. This
  supports keeping both observations descriptive (D-074 Q9).

**Reading:**
- The mimetic init (HS-13, as specified) does nothing measurable for loss by 1B tokens: TE ≈ 1.00 throughout, ending at
  the seed mean.
- It changes where induction heads form (deeper, spread over more layers), but not how well the model predicts.
- The −I damping and the excess step-0 gradient norm left no trace in loss or in the update shares.

**Budget:** the VM ran 13:36–16:42, ≈ 3.1 GPU-h. The round is ≈ 6.6 GPU-h, within the ≈ 6.7 approved (6.1 + 0.6).
**Disk:** S2's rolling checkpoints were pruned; the step-1,000 checkpoint is kept.

## 2026-12-08: S1 in the K-3 depth fingerprint (kernel checks 4a; descriptive)

- **The planner's hypothesis is falsified at 1B** (one seed, stable phase). It was: "the large, mean-dominated final step
  is mostly the last block carrying the unigram prior for the linear head".
  - S1 removed the prior from the final state (mean-logit slope against log p0: 0.022, against seed 0's 1.022).
  - Yet its final step 27 → 28 is 5.4 × seed 0's (BW² 122.3 against 22.5).
- **S1 moves work from the first layers to the last:**
  - its early steps are smaller (9 of the 10 steps from 1 → 2 to 10 → 11, by 2.3–20 × floor);
  - its build-up of the mean direction is deferred to the last step: norm share 0.476 → 0.622 at L27 → L28, against
    seed 0's 0.611 → 0.666.
- **What the step is remains open.** Untested candidates: reformatting into the tied-embedding geometry; a scale channel
  through the final RMSNorm; an effect of the LR decay.
- Source: `reports/kernel_checks.md` (K-3 fingerprints, 4a); `reports/planner_report_2026-12-08.md` Tables T4, T6.

