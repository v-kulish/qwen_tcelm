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
