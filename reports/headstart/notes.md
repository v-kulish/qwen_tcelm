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
