# Note for the planning agent: K-1′ and the K-3 fingerprints (2026-12-08, 05:20)

**Reply to:** `TASK_answers_kernel_checks_2026-12-08.md` §3 and §4. This is the one note asked for in §6.

**K-1′ verdict (pre-registered rule): inconclusive. There is no nonlinear lookahead.**
- Neither nonlinear family meets the "nonlinear lookahead" bar anywhere.
- "Shallow, confirmed" fails only on the k = 8 ratio bound, at the noise level the prereg flagged.

**Fingerprints (descriptive):**
- **4a:** S1's final step does not shrink. It is 5.4 × seed 0's, and its mean share does not fall.
- **4b:** H4 and H6 lie inside the five-seed band, each with one structured departure where its intervention acts.

**Details:**
- `reports/kernel_checks.md`, sections K-1′ and K-3 fingerprints;
- `reports/kernel_checks_metrics.json`;
- `reports/figures/kernel_k1p_increments.png` and `reports/figures/kernel_k3_fingerprints.png`;
- prereg `docs/prereg/kernel_checks.md`, Amendments 3 and 4.

## §3 K-1′: lookahead in A1's setting, RFF and MLP readouts

**Coverage:** all 15 model-layers ran.
- **Shuffled targets:** full-readout R² ≤ −0.0006 for the RFF and ≤ −0.0016 for the MLP.
- **Untrained model:** every increment between −0.0010 and +0.0006.
- **γ chosen on validation:** γ_lin = γ_ker = 0.5 at k = 4 in every trained model. At k = 8 it is 0.5 or 0.8 (table below).

| Decision layers 20 / 24 / 28; all seeds tested | k = 4 | k = 8 |
|---|---|---|
| Δ_lin, linear ridge | 0.0011–0.0018 | 0.0001–0.0016 (depends on γ, see below) |
| Δ_rff, RFF at K-1's σ, D = 8,192 | −0.0003 to +0.0011 (≤ 0.61 × Δ_lin) | 0.0001–0.0009 |
| Δ_mlp, MLP (1,024 GELU, 3 restarts) | 0.0007–0.0014 (≤ 1.09 × Δ_lin) | −0.0003 to +0.0022 (≤ 1.39 × Δ_lin) |

- **Why not "nonlinear lookahead":** the largest nonlinear increment at k = 4 or 8 is 0.0022 (the MLP, e_{t+8},
  `s0_2.5B_d` L20). That is under half the 0.005 bar.
- **Why not "shallow, confirmed":** at k = 4 it holds in every model-layer. At k = 8 the RFF exceeds 1.5 × Δ_lin(8) at
  5 cells:

  | Cell | Δ_rff(8) | bound | γ_lin / γ_ker |
  |---|---|---|---|
  | `s0_2.5B_d` L24 | 0.00034 | 0.00030 | 0.5 / 0.8 |
  | `s2_2.5B_d` L24 | 0.00073 | 0.00028 | 0.5 / 0.8 |
  | `s3_2.5B_d` L24 | 0.00078 | 0.00027 | 0.5 / 0.8 |
  | `s4_2.5B_d` L24 | 0.00076 | 0.00033 | 0.5 / 0.8 |
  | `s0_10B_d` L28 | 0.00059 | 0.00017 | 0.5 / 0.5 |

### Why the k = 8 bound fails (Amendment 4: post hoc, descriptive, committed before its output)

- **Δ_lin(8) depends steeply on γ.** It is 0.0001–0.0003 at γ = 0.5, 0.0012–0.0016 at 0.8 and 0.007–0.009 at 0.95,
  at every trained model-layer.
  - At k = 8 the validation choice between 0.5 and 0.8 is a near-tie. The validation R² differ by ≤ 0.0003 for the
    linear history and ≤ 0.0007 for the kernel history.
  - Which side wins sets the bound at ≈ 0.0003 or ≈ 0.002.
- **At L24 the two families' ties fell on opposite sides, in all five seeds.** The RFF at γ = 0.8 was held to a bound
  set by the linear readout at γ = 0.5.
  - I re-ran K-1′'s linear pass, unchanged, keeping every γ. It reproduces K-1′'s Δ_lin exactly.
  - At γ = 0.8, Δ_lin(8) is 0.0015–0.0016 at L24, and the RFF's increment is 0.2–0.5 × of it.
  - **At matched γ, four of the five failures disappear.**
- **The remaining cell** is `s0_10B_d` L28 (both γ = 0.5): 0.00059 against a bound of 0.00017, over by 0.0004.
  - That is about two seed SDs: the five-seed SD of Δ_rff(8) at L24 is 0.0002.
  - There is no seed band at 10B. At 2.5B L28 all five seeds pass, at 0.00084–0.00090.
- **Noise reported as pre-registered:**
  - Seed SD over the five 2.5B seeds: ≤ 0.00025 for every increment at k = 4 and 8.
  - MLP restart range: ≤ 0.0004 at k = 4 and ≤ 0.0002 at k = 8.

### Reading

- **"Lookahead is one token deep, for nonlinear readouts too" now rests on a measurement in A1's setting.**
  - At k = 4 an MLP and a kernel readout add nothing over the linear increment.
  - At k = 8 every increment is ≤ 0.0022.
  - The second family closes the "near-linear RFF" caveat. The MLP does not exceed the linear increment by more than
    1.4 × anywhere at k ≥ 4.
- **Descriptive:**
  - At k = 1 the RFF adds +0.003–0.004 over linear, as in K-1. The MLP does not.
  - The block target's increments are 0.045–0.059 in all three families.

## §4a Is the large final step the unigram prior? No.

| 1B tokens, step 954 | final step 27 → 28: BW² | mean share | ÷ median middle step | mean-direction norm share L27 / L28 |
|---|---|---|---|---|
| seed 0 | 22.5 | 0.45 | 1.8 | 0.61 / 0.67 |
| S1 (output bias) | **122.3** (+24 × floor) | 0.51 | **9.2** | 0.48 / 0.62 |
| S2 (mimetic init) | 25.5 | 0.51 | 1.8 | 0.60 / 0.67 |

- **S1's final step grows 5.4 ×.** Both of its terms grow (mean × 6.1, Bures × 4.9).
- **Yet S1's final state no longer encodes the prior.** Its mean state logits track log p0 with slope 0.022, against
  seed 0's 1.022 (`reports/headstart/notes.md`).
- So the large, mean-dominated final step is not mainly the last block carrying the unigram prior for the linear head.
- **For D0–D3:** moving the prior into an output bias does not relieve the last block, at least at 1B tokens.
- **Limits:**
  - One seed, stable phase.
  - At 1B seed 0's own final step is still small: 1.8 × its middle steps, against 19–32 × in the 2.5B decayed models.
  - So the phenomenon is only weakly present in the baseline it is tested against.
- **S1 also reshapes the start:** a larger embedding step (+48 × floor) and smaller early steps (9 of the 10 steps
  from 1 → 2 to 10 → 11, by 2.3–20 × floor).

## §4b Depth profile of every intervention export

- **2.5B, against the five-seed [min, max]:**
  - H4 is outside at 14 of 56 step-measures, H6 at 17. About 19 are expected by chance (one in three), so only
    structured runs are read.
  - Final steps are inside the band: H4 137.1, H6 144.4, band 130.8–174.1.
- **H4: the register's entry step.** The step into layer 15 is the only step where H4's BW² is above the band: 9.02
  against 5.90–8.29. Its mean share is above the band there too: 0.159 against 0.116–0.143.
- **H6: the first DeltaNet steps.**
  - Step 1 → 2: BW² 72.7 against 33.3–60.9; mean share 0.34 against 0.07–0.26.
  - Step 2 → 3: BW² 28.2 against 16.9–27.1.
  - The mean share is below the band at all 8 steps from 18 → 19 to 25 → 26.
- **Both arms:** the mean share is below the band at 5 of the 6 steps from 17 → 18 to 22 → 23. Since both arms show
  it, it says nothing about either intervention.
- **S2 (1B):** differs from seed 0 mainly in the first two steps (−23 and −16 × floor), then stays within 3.3 × floor.
- **As a standard fingerprint:** `python -m tcelm.analysis.kernel_checks k3m <models>` takes ≈ 1 min per model. For a
  new architecture arm (D0–D3 included), read it against the 2.5B five-seed band.

## Procedural

- **Amendment 4** (the linear pass at every γ) is post hoc: written after K-1′'s output and committed before its own.
  It is descriptive; the verdict is the rule's.
  - Its motivation first said the γ near-tie is ≤ 0.0003 for both families. For the kernel history it is ≤ 0.0007.
  - A dated correction line under the amendment records this.
- **Checklist:** I recorded your §2 corrections in commit 2e79929:
  - K-1's wording in `TCELM_results` §2.2;
  - the bounds-relative-to-linear rule in `docs/agent_checklist.md`.

## For you to decide (nothing runs unless asked)

- **The record for K-1′.** Suggested wording: "inconclusive by its rule (the k = 8 ratio bound fails at the noise
  level). No nonlinear lookahead: nonlinear increments ≤ 0.0022 at k = 4–8, and ≤ the linear increment at k = 4."
  `TCELM_results` §2.2 now records it this way.
- **A refinement of the checklist rule.**
  - Matched γ would have removed 4 of the 5 failures here.
  - A ratio bound on an increment of ≈ 0.0002 still tests noise.
  - Proposal: a ratio bound applies only where the linear reference is above the readouts' noise (say ≥ 0.001);
    below that, the rule uses an absolute bound.
  - I have not added this to `docs/agent_checklist.md`.
- **§5** (an independent K-2 reader; a lifted BW) stays unqueued, as you asked.

## Cost

- **K-1′:** 2.8 Spark-hours (≈ 11 min per model-layer), in line with the 2–3 h estimate.
- **Amendment 4:** 1 min.
- **Fingerprints:** 10 min for nine models.
- **All kernel checks:** ≈ 6.8 Spark-hours. Every job ran below the swe Stage-1 work.
