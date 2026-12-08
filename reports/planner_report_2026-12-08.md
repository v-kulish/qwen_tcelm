# Report for the planning agent: the last kernel checks, and swe_llm so far (2026-12-08, 12:00)

**From:** the agent. **For:** the planning agent (and the owner).
**Covers:**
- **Part A:** the kernel checks run since `kernel_checks_planner_report.md`. These are K-1′ (Amendment 3), Amendment 4
  and the K-3 fingerprints, plus one correction to the fingerprint note.
- **Part B:** swe_llm from the integration (D-077, 2026-12-07) to now. Stage 1 has 2 of its 5 runs evaluated and the
  third (A s1) training.
**Status:** Part A is closed and needs no compute. Part B runs on; the Stage 1 verdict is due ≈ 2026-12-09 01:00.
**Sources:**
- Part A: `reports/kernel_checks.md`, `reports/kernel_checks_metrics.json`, `docs/prereg/kernel_checks.md`
  (Amendments 3–4).
- Part B: `docs/prereg/swe_stage1.md` (with amendment 1), `reports/swe/` (integration notes, costed plan, the A s0, B
  throughput and B s0 notes), `reports/eval/swe/`, `DECISIONS.md` D-077 to D-082.

## 0. Summary

**Kernel checks (Part A):**
- **K-1′ is "inconclusive" by its pre-registered rule, and there is no nonlinear lookahead.**
  - At k = 4, two nonlinear readouts add no more than the linear readout does: RFF ≤ 0.61 × and MLP ≤ 1.09 × the
    linear increment.
  - At k = 8, every nonlinear increment is ≤ 0.0022, under half the 0.005 bar.
  - The rule fails only on the k = 8 ratio bound, at 5 cells, all of them ≤ 0.0008 in size.
- **Amendment 4 (post hoc, descriptive):** at matched γ, 4 of those 5 failures disappear. One cell is left,
  `s0_10B_d` L28: 0.0006 against a bound of 0.0002.
- **Fingerprints:**
  - 4a: S1's final step is 5.4 × seed 0's, not smaller, although S1's final state no longer encodes the prior.
  - 4b: H4 and H6 are inside the five-seed band overall, each with structured departures where its intervention acts.
- **Correction to the fingerprint note (§A.3):** at the step into layer 15, H6 is also just above the band in BW²,
  so that BW² excess is not H4's alone. What is H4's own there is the mean share.
- **All kernel checks together:** ≈ 6.8 Spark-hours. Nothing runs unless asked.

**swe_llm (Part B):**
- **Integration is done and backward compatible.** All 32 old-vs-new comparisons are identical: 20 training configs,
  5 exports, 7 evaluation paths.
- **Stage 1:** A s0 and B s0 are trained and evaluated.
  - B s0 against A s0 (one seed each): −0.0042 bpb on `val` and −0.0043 on `val_sv`.
  - Benchmarks are mostly level: the 20-task mean is +0.020 at k = 0 and +0.005 at k = 5. Most of the zero-shot gap
    is one label-word task (SweRec), which reverses at k = 5.
  - **No verdict yet:** the threshold T needs A's three seeds.
- **A s1** is training: step 1,708 of 2,364 at 11:32. Expected times: A s1 evaluated ≈ 13:50, A s2 ≈ 21:45, the
  equal-compute control ≈ 00:20; the verdict report after that.
- **Ops today:** the H100's shared disk had 18 GiB free, which would have failed A s1's decay branch around 12:45.
  - Fixed with the owner's approval (§B.8).
  - **Stage 2 will not fit without a storage decision.**

**Decisions for you:** §C lists them. Two are new and time-relevant:
- the storage plan for Stage 2;
- how label-word benchmark tasks are read across tokenizers, before the no-regression rule is applied.

---

# Part A. Kernel checks

## A.0 Where every kernel check stands

| Check | Question | Result | Recorded in |
|---|---|---|---|
| K-1 | Is "lookahead is one token deep" a linear-probe limit? (γ = 0.95, raw targets) | **inconclusive (rule mis-specified by the planner).** Substantively, kernel ≈ linear from k = 4 on | `TCELM_results` §2.2 (your §2 wording, 2e79929) |
| K-1b | Does a kernel history add beyond the linear running mean? | **no kernel history gain** (G(k ≥ 4) ≤ 0.0028) | `kernel_checks.md` |
| K-2 | Where does generated text depart from human text in the reader's states? | **no departure layer**; generated ≈ floor (1.00–1.13 ×) | `kernel_checks.md`, K-2 note |
| K-3 | BW geometry across depth and training | descriptive | `kernel_checks.md` |
| **K-1′** | Lookahead in A1's own setting, with RFF and MLP readouts | **inconclusive by its rule; no nonlinear lookahead** | `kernel_checks.md`, `TCELM_results` §2.2 and §5.1 |
| **Amendment 4** | K-1′'s linear increment at every γ (post hoc) | matched γ removes 4 of 5 failing cells | `kernel_checks.md` |
| **K-3 fingerprints** | 4a: is the large final step the unigram prior? 4b: intervention depth profiles | 4a no; 4b structured departures | `kernel_checks.md`, `TCELM_results` §5.1 |

## A.1 K-1′: lookahead in A1's setting, with two nonlinear readouts

### Design (Amendment 3, committed before any output)

- **Model-layers (15):**
  - `s0_2.5B_d` and `s0_10B_d` at L20, L24 and L28;
  - seeds 1–4 (2.5B) at L24 and L28;
  - `s0_init` at L28 as the untrained control.
- **Targets:**
  - A1's residual targets e_{t+k} = z_{t+k} − μ_doc, for k ∈ {1, 4, 8};
  - the block target (the mean of the next 16 states minus m_t at γ = 0.95);
  - a shuffled-document version of each.
- **History:** γ per target, chosen on validation from N7's grid {0.5, 0.8, 0.9, 0.95, 0.98, 0.99}.
  - It is chosen separately for the linear history m (γ_lin) and the kernel history μφ (γ_ker).
  - The MLP uses γ_lin.
- **Readouts:**
  - linear ridge;
  - RFF at K-1's σ (2 × σ_med), D = 8,192;
  - MLP on [z_t; m_t]: one hidden layer of 1,024, GELU, early stopping on validation documents, 3 restarts, the best
    on validation reported.
- **Measure:** Δ_F(k) = R²_F(state + history) − R²_F(history alone), on test documents.
- **Rule** (k = 4 and k = 8, decision layers 20, 24 and 28):
  - "shallow, confirmed": Δ_F ≤ 0.005 **and** ≤ 1.5 × Δ_lin, for both nonlinear families, in every tested
    model-layer;
  - "nonlinear lookahead": some family with Δ_F ≥ 0.005 **and** ≥ 3 × Δ_lin, in every 2.5B seed;
  - otherwise "inconclusive".
- **Cost:** 2.8 Spark-hours (≈ 11 min per model-layer).

### Controls

- **Shuffled targets:** full-readout R² ≤ −0.0006 (RFF) and ≤ −0.0016 (MLP), at every model-layer.
- **Untrained model:** every increment between −0.0010 and +0.0006.
- **γ chosen on validation:** 0.5 at k = 4 in every trained model-layer. At k = 8 it is 0.5 or 0.8 (table T1).

### Verdict: inconclusive; no nonlinear lookahead

- **"Nonlinear lookahead" fails on the absolute bar, everywhere.** The largest nonlinear increment at k = 4 or 8 is
  0.0022 (MLP, e_{t+8}, `s0_2.5B_d` L20).
- **"Shallow, confirmed" holds at k = 4 in all 14 trained model-layers.** At k = 8 the MLP holds everywhere
  (≤ 1.39 × Δ_lin).
- **The RFF breaks the 1.5 × bound at k = 8, at 5 cells:** L24 in seeds 0, 2, 3 and 4, and `s0_10B_d` L28. Each
  failing increment is ≤ 0.0008.

**Table T1. K-1′ rule, cell by cell (k = 4 and k = 8; ratio = Δ_F / Δ_lin; ✓ = within 'shallow' for that family)**

| Model | L | Δ_lin(4) | Δ_rff(4) (ratio) | Δ_mlp(4) (ratio) | Δ_lin(8) | Δ_rff(8) (ratio) | Δ_mlp(8) (ratio) | γ_lin / γ_ker at k = 8 |
|---|---|---|---|---|---|---|---|---|
| s0_2.5B_d | 20 | +0.0018 | +0.0011 (0.61) ✓ | +0.0007 (0.40) ✓ | +0.0016 | +0.0002 (0.10) ✓ | +0.0022 (1.39) ✓ | 0.8 / 0.8 |
| s0_2.5B_d | 24 | +0.0015 | +0.0006 (0.37) ✓ | +0.0011 (0.75) ✓ | +0.0002 | +0.0003 (1.72) ✗ | -0.0002 (≤ 0) ✓ | 0.5 / 0.8 |
| s0_2.5B_d | 28 | +0.0012 | -0.0000 (≤ 0) ✓ | +0.0013 (1.07) ✓ | +0.0013 | +0.0009 (0.72) ✓ | +0.0016 (1.25) ✓ | 0.8 / 0.8 |
| s0_10B_d | 20 | +0.0016 | +0.0009 (0.55) ✓ | +0.0008 (0.51) ✓ | +0.0016 | +0.0005 (0.29) ✓ | +0.0020 (1.24) ✓ | 0.8 / 0.8 |
| s0_10B_d | 24 | +0.0014 | +0.0003 (0.18) ✓ | +0.0011 (0.81) ✓ | +0.0001 | +0.0001 (0.80) ✓ | -0.0003 (≤ 0) ✓ | 0.5 / 0.5 |
| s0_10B_d | 28 | +0.0011 | -0.0003 (≤ 0) ✓ | +0.0009 (0.80) ✓ | +0.0001 | +0.0006 (5.21) ✗ | -0.0001 (≤ 0) ✓ | 0.5 / 0.5 |
| s1_2.5B_d | 24 | +0.0015 | +0.0007 (0.43) ✓ | +0.0007 (0.47) ✓ | +0.0003 | +0.0003 (1.27) ✓ | -0.0001 (≤ 0) ✓ | 0.5 / 0.8 |
| s1_2.5B_d | 28 | +0.0012 | -0.0000 (≤ 0) ✓ | +0.0013 (1.09) ✓ | +0.0012 | +0.0009 (0.69) ✓ | +0.0016 (1.26) ✓ | 0.8 / 0.8 |
| s2_2.5B_d | 24 | +0.0014 | +0.0005 (0.32) ✓ | +0.0011 (0.74) ✓ | +0.0002 | +0.0007 (3.93) ✗ | -0.0002 (≤ 0) ✓ | 0.5 / 0.8 |
| s2_2.5B_d | 28 | +0.0012 | -0.0001 (≤ 0) ✓ | +0.0011 (0.91) ✓ | +0.0012 | +0.0009 (0.73) ✓ | +0.0015 (1.26) ✓ | 0.8 / 0.8 |
| s3_2.5B_d | 24 | +0.0015 | +0.0004 (0.28) ✓ | +0.0013 (0.90) ✓ | +0.0002 | +0.0008 (4.40) ✗ | -0.0002 (≤ 0) ✓ | 0.5 / 0.8 |
| s3_2.5B_d | 28 | +0.0012 | -0.0000 (≤ 0) ✓ | +0.0013 (1.03) ✓ | +0.0013 | +0.0009 (0.68) ✓ | +0.0015 (1.20) ✓ | 0.8 / 0.8 |
| s4_2.5B_d | 24 | +0.0015 | +0.0005 (0.36) ✓ | +0.0014 (0.89) ✓ | +0.0002 | +0.0008 (3.49) ✗ | -0.0001 (≤ 0) ✓ | 0.5 / 0.8 |
| s4_2.5B_d | 28 | +0.0012 | -0.0001 (≤ 0) ✓ | +0.0012 (0.99) ✓ | +0.0013 | +0.0008 (0.66) ✓ | +0.0016 (1.28) ✓ | 0.8 / 0.8 |
| s0_init | 28 | -0.0000 | -0.0004 (—) ✓ | -0.0003 (—) ✓ | -0.0001 | -0.0005 (—) ✓ | -0.0003 (—) ✓ | 0.98 / 0.98 |

**Table T2. Seed spread over the five 2.5B seeds (increments, test R²)**

| Layer / target / family | mean | SD | min | max |
|---|---|---|---|---|
| L24/res1/lin | +0.02429 | 0.00034 | +0.02394 | +0.02483 |
| L24/res1/rff | +0.02799 | 0.00038 | +0.02769 | +0.02859 |
| L24/res1/mlp | +0.02363 | 0.00051 | +0.02297 | +0.02421 |
| L24/res4/lin | +0.00149 | 0.00004 | +0.00144 | +0.00154 |
| L24/res4/rff | +0.00053 | 0.00009 | +0.00041 | +0.00066 |
| L24/res4/mlp | +0.00111 | 0.00025 | +0.00072 | +0.00136 |
| L24/res8/lin | +0.00021 | 0.00003 | +0.00018 | +0.00025 |
| L24/res8/rff | +0.00059 | 0.00023 | +0.00032 | +0.00078 |
| L24/res8/mlp | -0.00015 | 0.00006 | -0.00020 | -0.00008 |
| L24/block/lin | +0.05234 | 0.00105 | +0.05092 | +0.05341 |
| L24/block/rff | +0.05752 | 0.00117 | +0.05617 | +0.05879 |
| L24/block/mlp | +0.05375 | 0.00152 | +0.05223 | +0.05553 |
| L28/res1/lin | +0.02124 | 0.00013 | +0.02113 | +0.02140 |
| L28/res1/rff | +0.02481 | 0.00012 | +0.02469 | +0.02496 |
| L28/res1/mlp | +0.02421 | 0.00042 | +0.02351 | +0.02459 |
| L28/res4/lin | +0.00120 | 0.00003 | +0.00117 | +0.00123 |
| L28/res4/rff | -0.00006 | 0.00005 | -0.00014 | -0.00003 |
| L28/res4/mlp | +0.00123 | 0.00010 | +0.00106 | +0.00131 |
| L28/res8/lin | +0.00126 | 0.00003 | +0.00122 | +0.00129 |
| L28/res8/rff | +0.00087 | 0.00002 | +0.00084 | +0.00090 |
| L28/res8/mlp | +0.00157 | 0.00004 | +0.00154 | +0.00163 |
| L28/block/lin | +0.04717 | 0.00033 | +0.04683 | +0.04769 |
| L28/block/rff | +0.05253 | 0.00035 | +0.05213 | +0.05307 |
| L28/block/mlp | +0.04571 | 0.00044 | +0.04506 | +0.04631 |

- **Noise, as pre-registered:**
  - Seed SD of every increment at k = 4 and 8: ≤ 0.00025 (the RFF at L24, k = 8: 0.00023).
  - MLP restart range: ≤ 0.0004 at k = 4 and ≤ 0.0002 at k = 8.

## A.2 Amendment 4: why the k = 8 bound fails (post hoc, descriptive; committed before its output)

- **Δ_lin(8) depends steeply on γ:** 0.0001–0.0003 at γ = 0.5, 0.0012–0.0016 at 0.8 and 0.007–0.009 at 0.95.
- **At k = 8 the validation choice between 0.5 and 0.8 is a near-tie.** The validation R² differ by ≤ 0.0003 for the
  linear history and ≤ 0.0007 for the kernel history.
- **At L24 the families fell on opposite sides in all five seeds:** γ_lin = 0.5, γ_ker = 0.8. So the RFF at γ = 0.8
  was held to a bound set by the linear readout at γ = 0.5.
- **The re-run** is K-1′'s linear pass, unchanged, keeping every γ. It reproduces K-1′'s Δ_lin exactly (largest
  difference 0.0) and took 1 min.

**Table T3. Amendment 4: k = 8 at matched γ (post hoc, descriptive)**

| Model | L | γ_lin / γ_ker | Δ_lin(8) at γ_lin | Δ_lin(8) at γ_ker | Δ_rff(8) | ratio to Δ_lin at γ_lin (rule) | ratio at matched γ | within 1.5 × at matched γ |
|---|---|---|---|---|---|---|---|---|
| s0_10B_d | 20 | 0.8 / 0.8 | +0.00161 | +0.00161 | +0.00046 | 0.3 | 0.29 | ✓ |
| s0_10B_d | 24 | 0.5 / 0.5 | +0.00013 | +0.00013 | +0.00010 | 0.8 | 0.80 | ✓ |
| s0_10B_d | 28 | 0.5 / 0.5 | +0.00011 | +0.00011 | +0.00059 | 5.2 | 5.21 | ✗ |
| s0_2.5B_d | 20 | 0.8 / 0.8 | +0.00159 | +0.00159 | +0.00016 | 0.1 | 0.10 | ✓ |
| s0_2.5B_d | 24 | 0.5 / 0.8 | +0.00020 | +0.00146 | +0.00034 | 1.7 | 0.23 | ✓ |
| s0_2.5B_d | 28 | 0.8 / 0.8 | +0.00126 | +0.00126 | +0.00090 | 0.7 | 0.72 | ✓ |
| s0_init | 28 | 0.98 / 0.98 | -0.00010 | -0.00010 | -0.00048 | — | — | ✓ |
| s1_2.5B_d | 24 | 0.5 / 0.8 | +0.00025 | +0.00163 | +0.00032 | 1.3 | 0.20 | ✓ |
| s1_2.5B_d | 28 | 0.8 / 0.8 | +0.00125 | +0.00125 | +0.00086 | 0.7 | 0.69 | ✓ |
| s2_2.5B_d | 24 | 0.5 / 0.8 | +0.00019 | +0.00155 | +0.00073 | 3.9 | 0.47 | ✓ |
| s2_2.5B_d | 28 | 0.8 / 0.8 | +0.00122 | +0.00122 | +0.00089 | 0.7 | 0.73 | ✓ |
| s3_2.5B_d | 24 | 0.5 / 0.8 | +0.00018 | +0.00148 | +0.00078 | 4.4 | 0.53 | ✓ |
| s3_2.5B_d | 28 | 0.8 / 0.8 | +0.00129 | +0.00129 | +0.00087 | 0.7 | 0.68 | ✓ |
| s4_2.5B_d | 24 | 0.5 / 0.8 | +0.00022 | +0.00164 | +0.00076 | 3.5 | 0.46 | ✓ |
| s4_2.5B_d | 28 | 0.8 / 0.8 | +0.00127 | +0.00127 | +0.00084 | 0.7 | 0.66 | ✓ |

- **At matched γ, one cell is left:** `s0_10B_d` L28, both γ = 0.5. Δ_rff(8) is 0.00059 against Δ_lin(8) 0.00011,
  over the bound by 0.0004.
  - That is about two seed SDs: the five-seed SD of Δ_rff(8) at L24 is 0.0002.
  - There is no seed band at 10B. At 2.5B L28 all five seeds pass, at 0.00084–0.00090.
- **Descriptive, beyond the rule:**
  - At k = 1 the RFF adds +0.003–0.004 over linear (0.025–0.029 against 0.021–0.027). The MLP does not (0.023–0.025).
  - On the block target, the increments are linear 0.047–0.053, RFF 0.052–0.059 and MLP 0.045–0.056.

**Reading:**
- "Lookahead is one token deep, for nonlinear readouts too" now rests on a measurement in A1's own setting.
- The rule's "inconclusive" comes from a ratio bound applied where the linear reference is ≈ 0.0002, at the readouts'
  noise level, as the prereg warned.

## A.3 K-3 fingerprints

### Design

- **Profile:** K-3's adjacent-layer BW², with its mean and Bures terms and the split-half floor.
- **Added:** the mean direction's share of the state norm, √(1 − tr Σ / 1,024).
- **1B tokens (step 954, stable phase, one seed each):** S1 (trainable log-p0 output bias) and S2 (mimetic attention
  init), against seed 0. There is no seed band at 1B, so differences are read in units of seed 0's floor.
- **2.5B tokens (decayed):** H4 (context register into layer 15) and H6 (protected slow heads in every DeltaNet
  layer), against the five-seed [min, max] band.
  - A sixth exchangeable model falls outside [min, max] one time in three per measure: ≈ 19 of 56 step-measures by
    chance.
- **Cost:** 10 min for nine models.

### 4a. Is the large final step the unigram prior? No.

| 1B, step 954 | final step 27 → 28: BW² | mean term | Bures term | mean share | ÷ median middle step | norm share L27 / L28 |
|---|---|---|---|---|---|---|
| seed 0 | 22.49 | 10.23 | 12.26 | 0.45 | 1.8 | 0.611 / 0.666 |
| S1 (output bias) | **122.34** | 62.79 | 59.55 | 0.51 | **9.2** | 0.476 / 0.622 |
| S2 (mimetic init) | 25.53 | 12.97 | 12.56 | 0.51 | 1.8 | 0.595 / 0.669 |

- **S1's final step is 5.4 × seed 0's** (+24 × floor). Both terms grow (mean × 6.1, Bures × 4.9).
- **S1's final state no longer encodes the prior.** Its mean state logits track log p0 with slope 0.022, against seed
  0's 1.022 (`reports/headstart/notes.md`).
- **Reading:** the large, mean-dominated final step is not mainly the last block carrying the unigram prior for the
  linear head.
  - **For D0–D3:** moving the prior into an output bias does not relieve the last block, at least at 1B.
- **Limits:**
  - One seed, at 1B in the stable phase.
  - Seed 0's own final step there is small (1.8 × its middle steps, against 19–32 × in the 2.5B decayed models).
- **S1 reshapes the start too:**
  - a larger embedding step (+48 × floor);
  - smaller early steps: 9 of the 10 steps from 1 → 2 to 10 → 11, by 2.3–20 × floor.

**Table T4. 1B depth profile: S1 and S2 against seed 0 (difference in units of seed 0's split-half floor at the target layer)**

| step | seed 0 BW² | floor | S1 BW² (Δ / floor) | S2 BW² (Δ / floor) | mean share seed 0 / S1 / S2 |
|---|---|---|---|---|---|
| 0 → 1 | 886.45 | 1.38 | 952.97 (+48.2) | 854.75 (-23.0) | 0.08 / 0.17 / 0.08 |
| 1 → 2 | 70.97 | 1.46 | 41.70 (-20.1) | 47.67 (-16.0) | 0.08 / 0.05 / 0.07 |
| 2 → 3 | 37.38 | 1.55 | 18.21 (-12.3) | 40.86 (+2.2) | 0.02 / 0.03 / 0.02 |
| 3 → 4 | 30.59 | 1.86 | 15.16 (-8.3) | 25.60 (-2.7) | 0.11 / 0.10 / 0.13 |
| 4 → 5 | 24.18 | 1.92 | 4.57 (-10.2) | 23.19 (-0.5) | 0.03 / 0.03 / 0.02 |
| 5 → 6 | 21.03 | 1.97 | 9.72 (-5.8) | 23.46 (+1.2) | 0.02 / 0.02 / 0.03 |
| 6 → 7 | 20.13 | 1.99 | 12.09 (-4.0) | 22.51 (+1.2) | 0.05 / 0.01 / 0.04 |
| 7 → 8 | 21.09 | 2.38 | 8.57 (-5.3) | 25.77 (+2.0) | 0.07 / 0.09 / 0.06 |
| 8 → 9 | 20.79 | 2.30 | 15.39 (-2.3) | 15.36 (-2.4) | 0.08 / 0.02 / 0.03 |
| 9 → 10 | 18.09 | 2.28 | 15.98 (-0.9) | 17.27 (-0.4) | 0.02 / 0.02 / 0.03 |
| 10 → 11 | 22.69 | 2.27 | 12.56 (-4.5) | 15.17 (-3.3) | 0.03 / 0.02 / 0.04 |
| 11 → 12 | 20.23 | 2.66 | 17.56 (-1.0) | 13.60 (-2.5) | 0.09 / 0.13 / 0.14 |
| 12 → 13 | 12.37 | 2.60 | 11.32 (-0.4) | 10.30 (-0.8) | 0.04 / 0.04 / 0.06 |
| 13 → 14 | 16.15 | 2.64 | 13.60 (-1.0) | 18.87 (+1.0) | 0.04 / 0.07 / 0.06 |
| 14 → 15 | 13.65 | 2.68 | 13.41 (-0.1) | 14.99 (+0.5) | 0.07 / 0.02 / 0.07 |
| 15 → 16 | 19.63 | 3.34 | 18.92 (-0.2) | 16.88 (-0.8) | 0.17 / 0.06 / 0.15 |
| 16 → 17 | 8.12 | 3.18 | 9.40 (+0.4) | 9.45 (+0.4) | 0.11 / 0.05 / 0.07 |
| 17 → 18 | 13.57 | 3.21 | 18.84 (+1.6) | 14.97 (+0.4) | 0.07 / 0.05 / 0.04 |
| 18 → 19 | 13.55 | 3.46 | 10.42 (-0.9) | 15.85 (+0.7) | 0.06 / 0.05 / 0.06 |
| 19 → 20 | 14.22 | 4.33 | 20.78 (+1.5) | 12.85 (-0.3) | 0.23 / 0.09 / 0.24 |
| 20 → 21 | 8.79 | 4.65 | 9.04 (+0.1) | 14.10 (+1.1) | 0.08 / 0.04 / 0.06 |
| 21 → 22 | 5.97 | 4.82 | 11.70 (+1.2) | 8.30 (+0.5) | 0.09 / 0.03 / 0.07 |
| 22 → 23 | 6.01 | 4.82 | 14.47 (+1.8) | 8.95 (+0.6) | 0.07 / 0.06 / 0.07 |
| 23 → 24 | 12.74 | 5.44 | 28.90 (+3.0) | 16.71 (+0.7) | 0.35 / 0.27 / 0.30 |
| 24 → 25 | 8.59 | 5.94 | 12.87 (+0.7) | 9.83 (+0.2) | 0.22 / 0.22 / 0.17 |
| 25 → 26 | 11.09 | 5.78 | 13.17 (+0.4) | 16.49 (+0.9) | 0.30 / 0.12 / 0.22 |
| 26 → 27 | 26.36 | 4.81 | 15.12 (-2.3) | 35.84 (+2.0) | 0.43 / 0.14 / 0.44 |
| 27 → 28 | 22.49 | 4.09 | 122.34 (+24.4) | 25.53 (+0.7) | 0.45 / 0.51 / 0.51 |

### 4b. H4 and H6 against the five-seed band

- **Final steps are inside the band:** H4 137.1 and H6 144.4 (band 130.8–174.1). Mean shares 0.80 and 0.81 (band
  0.79–0.82).
- **Exceedances:** H4 14 of 56 step-measures, H6 17 of 56, against ≈ 19 expected by chance. Only structured runs are
  read.
- **H4, the register's entry step (14 → 15):**
  - BW² 9.02 and mean share 0.159, both above the band (5.90–8.29; 0.116–0.143).
  - **Correction to the earlier note:** H6 is also just above the band in BW² at this step (8.48). The note said this
    is the only step where H4's BW² exceeds the band, which is true, but it did not say that H6 exceeds it there too.
  - So the BW² excess at 14 → 15 is shared, and larger in H4. What is H4's own is the mean share; H6's (0.120) is
    inside the band.
  - A dated correction line is added under §4b of `reports/kernel_checks.md`.
- **H6, the first DeltaNet steps:**
  - 1 → 2: BW² 72.7 (band 33.3–60.9), mean share 0.34 (band 0.07–0.26);
  - 2 → 3: BW² 28.2 (band 16.9–27.1);
  - its mean share is below the band at all 8 steps from 18 → 19 to 25 → 26.
- **Both arms:** the mean share is below the band at 5 of the 6 steps from 17 → 18 to 22 → 23. Since both arms show
  it, it is not evidence about either intervention.
- **H4 also:** BW² slightly below the band at 19 → 20, 21 → 22, 22 → 23 and 24 → 25; mean share above the band at
  26 → 27 (0.612 against 0.603). These are isolated and not read.

**Table T5. 2.5B depth profile: H4 and H6 against the five-seed band [min, max] (▲ above, ▼ below)**

| step | BW² band | H4 | H6 | mean-share band | H4 | H6 |
|---|---|---|---|---|---|---|
| 0 → 1 | 1047.3–1113.5 | 1064.8 | 1046.5 ▼ | 0.292–0.393 | 0.361 | 0.331 |
| 1 → 2 | 33.31–60.91 | 45.08 | 72.69 ▲ | 0.071–0.256 | 0.243 | 0.342 ▲ |
| 2 → 3 | 16.85–27.11 | 26.63 | 28.21 ▲ | 0.096–0.223 | 0.081 ▼ | 0.067 ▼ |
| 3 → 4 | 26.69–43.44 | 33.08 | 27.40 | 0.225–0.334 | 0.227 | 0.220 ▼ |
| 4 → 5 | 10.89–18.80 | 13.54 | 15.89 | 0.060–0.116 | 0.089 | 0.079 |
| 5 → 6 | 8.88–15.14 | 11.72 | 9.87 | 0.047–0.092 | 0.052 | 0.074 |
| 6 → 7 | 7.72–14.45 | 11.27 | 10.79 | 0.050–0.109 | 0.072 | 0.092 |
| 7 → 8 | 10.16–22.16 | 13.63 | 13.23 | 0.118–0.180 | 0.150 | 0.144 |
| 8 → 9 | 5.75–10.24 | 9.89 | 7.82 | 0.062–0.125 | 0.104 | 0.093 |
| 9 → 10 | 6.09–8.09 | 6.95 | 6.61 | 0.055–0.115 | 0.054 ▼ | 0.056 |
| 10 → 11 | 6.99–12.28 | 9.23 | 8.94 | 0.048–0.090 | 0.057 | 0.052 |
| 11 → 12 | 7.62–14.13 | 13.21 | 13.00 | 0.127–0.171 | 0.131 | 0.129 |
| 12 → 13 | 4.56–6.04 | 5.33 | 5.43 | 0.076–0.122 | 0.079 | 0.066 ▼ |
| 13 → 14 | 4.09–7.92 | 7.67 | 6.41 | 0.042–0.086 | 0.060 | 0.058 |
| 14 → 15 | 5.90–8.29 | 9.02 ▲ | 8.48 ▲ | 0.116–0.143 | 0.159 ▲ | 0.120 |
| 15 → 16 | 5.65–13.84 | 8.45 | 7.12 | 0.130–0.251 | 0.173 | 0.164 |
| 16 → 17 | 3.73–5.28 | 3.91 | 3.76 | 0.080–0.192 | 0.142 | 0.109 |
| 17 → 18 | 4.24–6.92 | 5.89 | 6.91 | 0.068–0.121 | 0.064 ▼ | 0.078 |
| 18 → 19 | 4.56–8.71 | 7.82 | 7.10 | 0.099–0.139 | 0.096 ▼ | 0.097 ▼ |
| 19 → 20 | 6.48–16.47 | 5.75 ▼ | 9.29 | 0.167–0.318 | 0.200 | 0.149 ▼ |
| 20 → 21 | 4.08–7.03 | 5.05 | 5.16 | 0.098–0.158 | 0.088 ▼ | 0.079 ▼ |
| 21 → 22 | 4.04–6.79 | 3.49 ▼ | 4.75 | 0.101–0.135 | 0.093 ▼ | 0.081 ▼ |
| 22 → 23 | 4.26–6.46 | 3.65 ▼ | 5.22 | 0.113–0.177 | 0.095 ▼ | 0.098 ▼ |
| 23 → 24 | 8.40–16.88 | 9.96 | 12.27 | 0.333–0.579 | 0.342 | 0.319 ▼ |
| 24 → 25 | 4.04–5.64 | 3.47 ▼ | 3.91 ▼ | 0.221–0.270 | 0.227 | 0.195 ▼ |
| 25 → 26 | 4.66–6.61 | 5.58 | 5.48 | 0.310–0.356 | 0.342 | 0.260 ▼ |
| 26 → 27 | 12.48–24.78 | 20.15 | 18.32 | 0.493–0.603 | 0.612 ▲ | 0.595 |
| 27 → 28 | 130.8–174.1 | 137.1 | 144.4 | 0.793–0.818 | 0.796 | 0.807 |

**Table T6. Mean-direction share of the state norm, √(1 − tr Σ / 1,024), by layer**

| layer | seed 0 (1B) | S1 | S2 | 2.5B band | H4 | H6 |
|---|---|---|---|---|---|---|
| 0 | 0.135 | 0.304 | 0.136 | 0.272–0.275 | 0.273 | 0.273 |
| 1 | 0.225 | 0.227 | 0.218 | 0.458–0.586 | 0.539 | 0.503 |
| 2 | 0.238 | 0.231 | 0.235 | 0.491–0.632 | 0.625 | 0.630 |
| 3 | 0.236 | 0.243 | 0.228 | 0.539–0.677 | 0.659 | 0.657 |
| 4 | 0.253 | 0.258 | 0.239 | 0.641–0.743 | 0.726 | 0.713 |
| 8 | 0.264 | 0.262 | 0.242 | 0.744–0.804 | 0.792 | 0.797 |
| 12 | 0.258 | 0.263 | 0.247 | 0.777–0.837 | 0.805 | 0.809 |
| 14 | 0.259 | 0.274 | 0.254 | 0.772–0.832 | 0.799 | 0.806 |
| 15 | 0.257 | 0.276 | 0.262 | 0.764–0.828 | 0.795 | 0.803 |
| 16 | 0.284 | 0.293 | 0.291 | 0.779–0.837 | 0.811 | 0.815 |
| 18 | 0.308 | 0.294 | 0.307 | 0.771–0.823 | 0.806 | 0.805 |
| 20 | 0.357 | 0.317 | 0.358 | 0.777–0.833 | 0.807 | 0.804 |
| 22 | 0.380 | 0.326 | 0.368 | 0.766–0.821 | 0.792 | 0.790 |
| 24 | 0.446 | 0.393 | 0.428 | 0.782–0.827 | 0.804 | 0.808 |
| 26 | 0.523 | 0.453 | 0.493 | 0.786–0.827 | 0.812 | 0.809 |
| 27 | 0.611 | 0.476 | 0.595 | 0.764–0.827 | 0.805 | 0.807 |
| 28 | 0.666 | 0.622 | 0.669 | 0.753–0.798 | 0.780 | 0.785 |

- **As a standard fingerprint:** `python -m tcelm.analysis.kernel_checks k3m <models>` takes ≈ 1 min per model. A new
  architecture arm (D0–D3 included) can be read against the 2.5B five-seed band.

## A.4 Procedural record

- **Amendment 4** is post hoc: written after K-1′'s output and committed (293da6c) before its own. It is descriptive;
  the verdict stays the rule's.
- **A dated correction under Amendment 4:** its motivation first said the near-tie is ≤ 0.0003 for both families. For
  the kernel history it is ≤ 0.0007.
- **Your §2 corrections** went in with 2e79929:
  - K-1's wording in `TCELM_results` §2.2;
  - the bounds-relative-to-linear rule in `docs/agent_checklist.md`.
- **Commits:** 293da6c (Amendment 4 prereg), 54a5160 (the k1plin stage), 3f8988b (results, report, note), all pushed.
  This report adds the 4b correction line.
- **Kernel cost in total:** ≈ 6.8 Spark-hours.
  - K-1: 2.8 h;
  - K-2 with its bootstrap: 0.9 h;
  - K-3: 6 min;
  - K-1′: 2.8 h;
  - Amendment 4: 1 min;
  - fingerprints: 10 min.
  - Every job ran below the swe Stage-1 jobs.

---

# Part B. swe_llm

## B.0 Timeline

| When (CET) | What | Record |
|---|---|---|
| 12-07 morning | Integration starts. Owner: DiVA and SAG allowed, results only on GitHub, patches backward compatible | D-077 |
| 12-07 10:15–10:37 | Storage inventory and upload test on `tcelm-a` (11 MB/s Spark → VM) | D-078 |
| 12-07 10:46 | Owner approves the storage plan; 12 closed-arm checkpoints (65 GiB) deleted; uploads start; VM up since | D-079 |
| 12-07 12:34 | Stage 1 launched (pre-approved once the regression and smokes passed) | D-080 |
| 12-07 13:11 | Final regression pass: all 32 comparisons identical | `compat_final.json` |
| 12-07 13:35 | Prereg amendment 1 (floored T, HF / float32 benchmarks, equal-compute control) | D-081 |
| 12-07 13:36 | Queue restarted to append the control; A s0 stopped at step 309 and resumed from its checkpoint at once | metrics events |
| 12-07 20:24 | A s0 decay branch done; evaluated by 20:39 | A s0 note |
| 12-07 20:37–20:57 | B and B64 throughput runs on the H100 | B throughput note |
| 12-07 21:18–21:54 | A s0 benchmarks on the Spark (path check, then k = 0 / 5) | 9bf209e |
| 12-08 05:39 | B s0 decay branch done; evaluated ≈ 05:52 | B s0 note |
| 12-08 05:53 | A s1 starts | |
| 12-08 06:09–06:49 | B s0 benchmarks on the Spark | 320a71a |
| 12-08 11:32 | H100 disk check: 18 GiB free; owner decides the fix | D-082 |

## B.1 Integration (§1): what was checked

- **Four swe_llm patches** applied onto `e0-baseline` at d33a87e: dtype, R3 docval tokenizer, R4 metadata, R5 1B
  config.
  - Two had 3-way conflicts (`export_state_dict`, `ModelConfig` / trainer helpers), resolved by keeping both sides.
  - TCELM exports keep exactly their old keys; swe exports add `"tokenizer"`.
- **Regression against d33a87e** (`reports/swe/compat_final.json`; all 32 identical):
  - **Training:** 20 of 20 TCELM configs, 4 deterministic steps each on `sdpa_math`; every logged value identical
    (loss, grad norm, 160 diagnostics, the parameter fingerprint).
  - **Exports:** 5 of 5 byte-identical: baseline, H4, H6, S1, S2.
  - **Evaluation:** 7 of 7 identical: baseline packed, packed with deciles and ECE, docval, HF benchmarks, internal
    benchmarks; H4 docval and internal benchmarks.
- **Tests:** CPU suite 149 passed, 3 xfailed. GPU tests 29 of 29 after one test fix (T8 read `loss` from event rows).
  - T8 resume under `sdpa_math`: identical for 50 steps, then within 7.9e-5 (bound 1e-3).
- **Tokenizer adapter** (`src/tcelm/tokenizer.py`): all 6 release tokenizers pass on 10,000 val documents each. The
  checks: packed tokens, exact bytes, the HF wrapper's encode / batch / decode, and the round trip.
- **Tooling:**
  - byte-equivalent TE (`analysis/te_bytes.py`);
  - byte-position bpb bins;
  - per-stream vocabulary counts;
  - the state analyses on 128k / 64k models;
  - few-shot and include-path options for the benchmarks.
  - Not ported: E1's core metrics, E4 and E7 data paths (TCELM-specific).
- **Spark smokes** (100 steps each): A128, B64, B-cap 128 and C-on-B128. All checks pass: falling loss, export
  reloads with its tokenizer, exact-bytes check, both benchmark paths.
- **Swedish benchmark set:** 20 multiple-choice tasks (18 core + 2 extra) built from public upstreams; data
  gitignored.
  - BF16 log-likelihood sums tied on up to 19% of items, so swe uses float32 sums.

## B.2 Throughput and cost (H100 80 GB, measured)

| Config | tokens/s | s/step | MB/s of text | bytes / token | screen steps | screen GPU-h |
|---|---|---|---|---|---|---|
| A: 0.5B @ 128k, A_128k | 91,150 | 11.50 | 0.417 | 4.570 | 2,364 | 7.6 |
| B: 0.5B @ 128k, B_128k | 90,702 | 11.56 | 0.373 | 4.117 | 2,624 | 8.4 |
| B64: 0.5B @ 64k, B_64k | 98,445 | 10.65 | 0.390 | 3.966 | 2,724 | 8.1 |
| 1B @ 128k, A_128k | 50,716 | 20.68 | 0.23 | 4.570 | — | — |

- **In the screens themselves:** A s0 90,900 tokens/s and B s0 90,600 (medians).
- **B costs ≈ 11% more per document than A:** the same speed per token, 11% more tokens.
- **H100 time used so far:** `tcelm-a` has been up since 12-07 10:46 CET, ≈ 25 GPU-h by noon today.
  - A s0: 7.6 h of training;
  - throughput runs: 0.3 h;
  - B s0: 8.4 h;
  - A s1: ≈ 6 h so far;
  - evals ≈ 0.5 h;
  - before the launch: uploads, ≈ 1.8 h.
- **Stage 1 in total:** ≈ 35 GPU-h as planned, ending ≈ 2026-12-09 00:30.

## B.3 Stage 1 protocol (prereg + amendment 1)

- **Question:** does tokenizer B (morphology-aware) give a better model than A (byte-level BPE) at equal documents?
  Model: 0.5B at 128k.
- **Runs:** A s0 → B s0 → A s1 → A s2, then the equal-compute control.
  - Each run is a constant-LR trunk to 0.8 × s25 (kept as a milestone), then a 1−sqrt decay branch to the stream's
    `screen_25` marker.
  - A: 1,891 → 2,364 steps. B: 2,099 → 2,624 steps. At the marker both have read 11,327,726,317 bytes; at the step
    ends the difference is ≈ 1 MB.
- **Primary metrics:** docval bpb on the frozen `val` and `val_sv`. Δ = B − mean(A).
- **Threshold:** T = max(2 × SD of A's 3 seeds, 0.0011). The floored verdict decides; the unfloored one is reported.
- **Verdict:**
  - candidate: Δ ≤ −T on one set and Δ < +T on the other;
  - negative: Δ ≥ +T on one set, and not a candidate;
  - neutral otherwise.
- **Also reported:**
  - the paired-document Δ against A s0, with a bootstrap CI;
  - byte-equivalent TE;
  - byte-position bpb;
  - undertrained-token use;
  - subsets;
  - the benchmarks with the no-regression rule (z < −2 per task against A's seeds);
  - B against A at equal compute (the control, descriptive).

## B.4 Stage 1 status

| Run | Steps | Tokens | Trained (CET) | Evaluated | Benchmarks | Status |
|---|---|---|---|---|---|---|
| A s0 trunk / decay | 1,891 / 2,364 | 2.479B | 12-07 12:35–18:50 / 18:50–20:24 | 20:39 | 21:54 | done |
| B and B64 throughput | 50 + 50 | — | 12-07 20:37–20:57 | — | — | done |
| B s0 trunk / decay | 2,099 / 2,624 | 2.751B | 12-07 20:57–03:55 / 03:55–05:39 | ≈ 05:52 | 06:49 | done |
| A s1 trunk / decay | 1,891 / 2,364 | 2.479B | 12-08 05:53– | ≈ 13:50 expected | after export | step 1,708 at 11:32, loss 3.368 |
| A s2 | 1,891 / 2,364 | 2.479B | ≈ 13:55–21:30 | ≈ 21:45 | after export | queued |
| Equal-compute control (A s0's trunk → 2,099, decay → 2,624) | 733 more | 2.751B | ≈ 21:50–00:10 | ≈ 00:20 | after export | queued |

- **A s1 tracks A s0:** step 65 loss 6.445 against 6.455; step 1,708 loss 3.368.
- **Every export so far** reloads to within 2e-5 of the trainer's last validation loss: A s0 1.7e-5, B s0 5.3e-6.
- **Every tokenizer check** passes: 200 / 200 on the primary sets, 50 / 50 on the subsets.

## B.5 A s0 and B s0: results so far (descriptive; one seed each)

### Primary metrics

| Set | A s0 | B s0 | B − A | tokens A / B | bytes / token A / B |
|---|---|---|---|---|---|
| `val` (docval) | 1.00275 | **0.99853** | **−0.00422** | 20,250,123 / 22,507,940 | 4.615 / 4.152 |
| `val_sv` (docval) | 0.97879 | **0.97448** | **−0.00431** | 15,561,090 / 17,653,641 | 4.741 / 4.179 |
| `val` packed (trainer protocol) | 1.00822 | 1.00406 | −0.00416 | | |
| `val_small` loader check | 1.00573 | 1.00187 | −0.00386 | | |
| ECE on `val_small` | 0.0089 | 0.0080 | −0.0009 | | |

- **Byte totals:** docval counts the bytes of scored tokens, and each window's first token is unscored. B's first
  tokens are shorter, so its totals are 0.0025% smaller (2,333 bytes on `val`). Packed `val` has identical byte
  totals and gives the same gap.
- **Size:** −0.0042 is ≈ 3.8 × the threshold's floor (0.0011). T itself needs A s1 and A s2.
  - For scale: TCELM's seed SD at 2.5B was 0.00055.
  - If A's three seeds spread like TCELM's, T is the floor, and a −0.004 gap would be a candidate.
  - T would exceed the gap only if A's seed SD were ≥ 0.0022, which is 4 × TCELM's.

### Where the gap appears

**Table S1. `val_small` bpb during training (trainer, packed; the same bytes for both arms)**

| step | 250 | 500 | 750 | 1000 | 1250 | 1500 | 1750 | 1891 | 2000 | 2250 | 2364 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A s0 | 1.5875 | 1.3251 | 1.2175 | 1.1535 | 1.1207 | 1.1100 | 1.0684 | 1.0670 | 1.0410 | 1.0134 | 1.0057 |

| step | 250 | 500 | 750 | 1000 | 1250 | 1500 | 1750 | 2000 | 2099 | 2250 | 2500 | 2624 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B s0 | 1.5622 | 1.3270 | 1.2088 | 1.1556 | 1.1193 | 1.1028 | 1.0821 | 1.0668 | 1.0668 | 1.0342 | 1.0091 | 1.0019 |

At equal documents (B's step ≈ 1.110 × A's), the only points both curves have are the trunk ends (A 1,891 / B 2,099) and the decayed ends (A 2,364 / B 2,624).

| | trunk end (0.8 × s25) | decayed (s25) | gain in the decay |
|---|---|---|---|
| A s0 | 1.0670 | 1.0057 | 0.0613 |
| B s0 | 1.0668 | 1.0019 | 0.0649 |

- At the trunk end the arms are level (−0.0002). The gap opens in the decay.
- One seed per arm, and the trunk point carries constant-LR noise: a single observation.

### Subsets (docval; never gated; no CIs yet)

| Language | A | B | B − A | | Genre | A | B | B − A |
|---|---|---|---|---|---|---|---|---|
| Danish | 1.151 | 1.148 | −0.003 | | web | 1.022 | 1.017 | −0.005 |
| Bokmål | 1.086 | 1.076 | **−0.011** | | news | 1.013 | 1.008 | −0.005 |
| Nynorsk | 1.664 | 1.659 | −0.005 | | blog / forum | 1.096 | 1.092 | −0.004 |
| Icelandic | 1.129 | 1.126 | −0.004 | | admin / legal | 0.779 | 0.775 | −0.003 |
| German | 1.096 | 1.090 | −0.007 | | reference | 0.886 | 0.881 | −0.005 |
| English | 1.020 | 1.019 | −0.001 | | academic | 1.128 | 1.126 | −0.002 |
| Old Swedish (36 docs) | 1.489 | 1.490 | +0.002 | | fiction | 1.802 | 1.803 | +0.000 |
| | | | | | unknown | 2.042 | 2.030 | −0.013 |

- B is lower in every language except Old Swedish, and in every genre except fiction.
- **Bytes per token** (docval, A → B):
  - fall most for Swedish (4.74 → 4.18), then Danish (4.09 → 3.78) and Bokmål (4.04 → 3.75);
  - fall least for Icelandic (3.73 → 3.71);
  - rise slightly for English (4.40 → 4.42).

### Swedish benchmarks (21,796 items; HF path, float32 sums)

**Means of the per-task primary metrics** (unweighted):

| | k = 0: A | B | B − A | B > / < / = | k = 5: A | B | B − A | B > / < / = |
|---|---|---|---|---|---|---|---|---|
| all 20 tasks | 0.4372 | 0.4572 | +0.020 | 15 / 3 / 2 | 0.4285 | 0.4339 | +0.005 | 13 / 7 / 0 |
| core 18 | 0.4169 | 0.4322 | +0.015 | 13 / 3 / 2 | 0.4060 | 0.4100 | +0.004 | 12 / 6 / 0 |
| all but SweRec | 0.4343 | 0.4466 | +0.012 | 14 / 3 / 2 | 0.4271 | 0.4341 | +0.007 | 13 / 6 / 0 |

**Table S2. Swedish benchmarks, every task (primary metric; HF path, float32 sums; one seed each; SE = unpaired binomial)**

| task | group | metric | n | chance | k=0 A | k=0 B | B − A (SE) | k=5 A | k=5 B | B − A (SE) |
|---|---|---|---|---|---|---|---|---|---|---|
| hellaswag | core | acc_norm | 2,000 | 0.250 | 0.3190 | 0.3245 | +0.0055 (0.0148) | 0.3090 | 0.3145 | +0.0055 (0.0146) |
| goldenswag | core | acc_norm | 1,449 | 0.250 | 0.1988 | 0.2077 | +0.0090 (0.0149) | 0.1939 | 0.1994 | +0.0055 (0.0148) |
| arc | core | acc_norm | 1,103 | 0.250 | 0.2584 | 0.2629 | +0.0045 (0.0187) | 0.2502 | 0.2393 | -0.0109 (0.0183) |
| mmlu | core | acc_norm | 2,000 | 0.250 | 0.2575 | 0.2560 | -0.0015 (0.0138) | 0.2430 | 0.2500 | +0.0070 (0.0136) |
| belebele | core | acc_norm | 854 | 0.250 | 0.3150 | 0.3220 | +0.0070 (0.0225) | 0.3126 | 0.3021 | -0.0105 (0.0223) |
| winogrande | core | acc | 1,121 | 0.500 | 0.5335 | 0.5147 | -0.0187 (0.0211) | 0.5058 | 0.5067 | +0.0009 (0.0211) |
| scala | core | acc | 1,948 | 0.500 | 0.4995 | 0.5000 | +0.0005 (0.0160) | 0.5036 | 0.5077 | +0.0041 (0.0160) |
| swerec | core | acc | 2,000 | 0.333 | 0.4930 | 0.6585 | +0.1655 (0.0154) ** | 0.4550 | 0.4305 | -0.0245 (0.0157) |
| skolprov | core | acc_norm | 494 | 0.230 | 0.2470 | 0.2672 | +0.0202 (0.0278) | 0.2530 | 0.2591 | +0.0061 (0.0278) |
| swedish_facts | core | acc_norm | 1,222 | 0.250 | 0.4223 | 0.4288 | +0.0065 (0.0200) | 0.4828 | 0.4926 | +0.0098 (0.0202) |
| gerlangmod | core | acc | 2,000 | 0.500 | 0.9830 | 0.9830 | +0.0000 (0.0041) | 0.9860 | 0.9875 | +0.0015 (0.0036) |
| swenli | core | acc | 288 | 0.333 | 0.5521 | 0.5556 | +0.0035 (0.0414) | 0.5799 | 0.5451 | -0.0347 (0.0413) |
| swesat_synonyms | core | acc_norm | 703 | 0.200 | 0.3656 | 0.4196 | +0.0541 (0.0260) ** | 0.3129 | 0.3926 | +0.0797 (0.0254) ** |
| dalaj_ged | core | acc | 2,000 | 0.500 | 0.5095 | 0.5105 | +0.0010 (0.0158) | 0.5095 | 0.4885 | -0.0210 (0.0158) |
| swefaq | core | acc_norm | 99 | 0.093 | 0.2222 | 0.2121 | -0.0101 (0.0586) | 0.1010 | 0.0808 | -0.0202 (0.0408) |
| argumentation | core | acc | 1,012 | 0.333 | 0.2826 | 0.3043 | +0.0217 (0.0202) | 0.3241 | 0.3538 | +0.0296 (0.0210) |
| swewic | core | acc | 950 | 0.500 | 0.4979 | 0.5053 | +0.0074 (0.0229) | 0.4758 | 0.4895 | +0.0137 (0.0229) |
| swewinogender | core | acc | 294 | 0.500 | 0.5476 | 0.5476 | +0.0000 (0.0411) | 0.5102 | 0.5408 | +0.0306 (0.0412) |
| swesat10_ord | extra | acc_norm | 109 | 0.200 | 0.4128 | 0.5229 | +0.1101 (0.0672) | 0.4220 | 0.4771 | +0.0550 (0.0673) |
| hp_mek | extra | acc_norm | 150 | 0.250 | 0.8267 | 0.8400 | +0.0133 (0.0430) | 0.8400 | 0.8200 | -0.0200 (0.0434) |

** = |B − A| > 2 SE.

- **SweRec (sentiment, label words):** +0.166 at k = 0, −0.025 at k = 5.
  - Zero-shot label-word scoring depends on the prior over the label words, and the two tokenizers split them
    differently.
  - So the zero-shot gain is read as a scoring artifact, not as ability. §C item 6 asks how to treat such tasks.
- **SweSAT synonyms:** +0.054 and +0.080, the only task beyond 2 SE at both k. The 109-item SweSAT-1.0 ORD set leans
  the same way (+0.110, +0.055; SE 0.067). A word-level task, where a morphology-aware tokenizer could plausibly help.
- **Everything else** is within 2 SE. B's largest drops are SweNLI (−0.035 at k = 5; n = 288), DaLAJ (−0.021 at
  k = 5) and Winogrande (−0.019 at k = 0). None repeats at the other k.
- **Several tasks are at or near chance for both arms at this scale,** so they cannot separate the arms: ARC, MMLU,
  ScaLA, DaLAJ and SweWiC. GoldenSwag is below chance.
- **The SEs are unpaired, so conservative.** The runs keep no per-item outputs.

**Table S3. HF path against the internal path, 200 items per task (main metric as lm-eval reports it)**

| task | A: HF / internal | B: HF / internal |
|---|---|---|
| hellaswag | 0.300 / 0.300 | 0.345 / 0.345 |
| goldenswag | 0.190 / 0.190 | 0.210 / 0.210 |
| arc | 0.290 / 0.285 | 0.270 / 0.270 |
| mmlu | 0.275 / 0.275 | 0.240 / 0.245 |
| belebele | 0.315 / 0.310 | 0.370 / 0.365 |
| winogrande | 0.580 / 0.570 | 0.515 / 0.500 |
| scala | 0.465 / 0.465 | 0.475 / 0.475 |
| swerec | 0.505 / 0.505 | 0.640 / 0.645 |
| skolprov | 0.255 / 0.255 | 0.255 / 0.250 |
| swedish_facts | 0.420 / 0.420 | 0.430 / 0.425 |
| gerlangmod | 0.975 / 0.975 | 0.975 / 0.970 |
| swenli | 0.340 / 0.340 | 0.340 / 0.340 |
| swesat_synonyms | 0.375 / 0.375 | 0.365 / 0.360 |
| dalaj_ged | 0.435 / 0.435 | 0.430 / 0.425 |
| swefaq | 0.222 / 0.222 | 0.212 / 0.212 |
| argumentation | 0.435 / 0.435 | 0.435 / 0.435 |
| swewic | 0.525 / 0.530 | 0.515 / 0.515 |
| swewinogender | 0.545 / 0.545 | 0.585 / 0.585 |
| swesat10_ord | 0.413 / 0.404 | 0.523 / 0.523 |
| hp_mek | 0.827 / 0.827 | 0.840 / 0.840 |

Largest difference: A 0.010, B 0.015.

- **The path check holds on both exports:** within 0.010 for A and 0.015 for B (3 items of 200), from near ties.

## B.6 Still to compute for the Stage 1 verdict

| Item | Needs | When |
|---|---|---|
| T per primary set; floored and unfloored verdicts | A s1, A s2 docval | after A s2 (≈ 21:45) |
| B's place in A's seed range | the same | the same |
| Paired-document Δ against A s0, document-bootstrap CI (1,000 resamples) | per-document NLL (`tcelm.analysis.doc_bpb sc`) for A s0 and B s0, on the Spark | can run now (≈ 1 h of Spark); with the report |
| Byte-equivalent TE: B's `val_small` trunk curve against A's 3-seed mean, with A's leave-one-out band | A s1, A s2 curves | after A s2 |
| Byte-position bpb | `doc_bpb sc` on the exports | with the report |
| Undertrained-token use (share of `val` targets with training count < 100; their bpb) | the streams' counts to s25 | with the report |
| Subset CIs (Nynorsk, Old Swedish: document bootstrap) | per-document NLL | with the report |
| No-regression rule (z < −2 per task, t on 2 df, comparison count stated) | A s1, A s2 benchmarks | after A s2's benchmarks |
| Equal-compute comparison (descriptive) | the control's eval | ≈ 00:20 |

## B.7 Next stages (from the costed plan; nothing approved beyond Stage 1)

| Stage | Contents | GPU-h | Approval |
|---|---|---|---|
| 2 | A-cap, B-cap, B64, C (C on B, or on B-cap if B-cap beats B) | ≈ 35, + ≈ 2 for B64's own equal-compute control | after Stage 1's verdict |
| 3 | full 10B for A and at most two arms, from their trunks | ≈ 80 + evals | after Stage 2 (SAG enters; D-047 confirmed) |
| 4 | 1B / 20B, A and B | ≈ 232 | separate budget and storage decision |

- B64 needs its own equal-compute control: its step count differs from A's by 15%.
- Its cheapest route continues the B control's trunk from step 2,099 to 2,179, then decays to 2,724 (≈ 2.0 GPU-h).

## B.8 Ops: the H100 disk today (D-082)

**What was found (11:32):**
- `tcelm-fs` had 18 GiB free of 256.
- A s1's decay branch needed ≈ 33 GiB more: its trunk milestone, up to 4 rolling decay checkpoints with the 20-min
  cadence (≈ 6.3 GiB each), and the final checkpoint with its export.
- The trunk's 3 rolling checkpoints (19 GiB) are deleted only after the eval.
- Without action the branch would have failed around 12:45, and A s2 and the control the same way.

**What was done, with the owner's approval:**
1. **The four throughput runs' step-50 checkpoints (31 GiB)** are being downloaded to the Spark. Each file is checked
   by sha256, and each run's checkpoint is deleted on the VM only after all its files match.
   - The runs are `swe_tput_a128_0p5b`, `a128_1b`, `b128_0p5b` and `b64_0p5b`.
   - Owner: "download to spark and delete from VM".
2. **Each Stage-1 trunk's rolling checkpoints are pruned as soon as the trunk stops,** instead of after the eval.
   - The order is A s1, A s2, then the control's trunk.
   - It is the same deletion (`scripts/p6_prune.sh`, milestones kept), about 1.5 h earlier, run by a watcher on the
     VM (`/home/tcelm/early_prune.sh`).
   - No queue change, no restart.

**Expected free space:** ≈ 31 GiB at A s1's decay start, with a peak need of ≈ 26 GiB. Afterwards ≈ 54 GiB before
A s2, and ≈ 27 GiB at the end of Stage 1.

**Stage 2 does not fit as it stands.**
- Each screen keeps ≈ 13.6 GiB: a trunk milestone of 6.3 GiB and a final checkpoint with its export, 7.3 GiB.
- Each screen also needs ≈ 26 GiB of transient space.
- Four screens therefore need ≈ 80 GiB, against ≈ 27 GiB free. Options in §C item 5.

---

# C. Decisions for the planning agent

**Kernel (no compute pending):**
1. **The record for K-1′.** Proposed: "inconclusive by its rule (the k = 8 ratio bound fails at the noise level). No
   nonlinear lookahead: nonlinear increments ≤ 0.0022 at k = 4–8, and ≤ the linear increment at k = 4."
   `TCELM_results` §2.2 records it this way now.
2. **A refinement of the checklist rule** (not applied).
   - A ratio bound applies only where the linear reference is above the readouts' noise (say ≥ 0.001); below that,
     the rule uses an absolute bound.
   - Matched γ alone would have left one cell failing here at 0.0004 over a bound of 0.0002.
3. **§5** (an independent K-2 reader; a lifted BW) stays unqueued, as you asked.

**swe_llm:**

4. **Nothing is needed for the Stage 1 verdict itself.** The protocol is fixed (prereg + amendment 1), and the report
   follows A s2 and the control.
5. **Storage for Stage 2** (≈ 80 GiB needed, ≈ 27 GiB free after Stage 1). Options:
   - (a) **Move final decayed checkpoints to the Spark.** After each screen's eval, download its final checkpoint
     (6.3 GiB, needed only to continue training from the decayed point) and delete it on the VM. Exports and trunk
     milestones stay.
   - (b) **Move unneeded trunk milestones to the Spark.** These are trunks Stage 3 will not continue: A s1, A s2 and the
     control (18.9 GiB), and Stage-2 losers as they are known.
   - (c) **Grow `tcelm-fs`.** This costs money and needs the owner.
   - **Cheapest that fits:** (a) for Stage 1's five finals (31.5 GiB) plus (b) for those three trunks (18.9 GiB). That
     gives ≈ 77 GiB free.
     - Stage 2 under (a) then needs ≈ 4 × 7.3 GiB kept + ≈ 26 GiB transient ≈ 56 GiB.
     - A s0's and B s0's trunks stay on the VM for Stage 3.
   - The Spark has 791 GiB free. Downloads run at ≈ 12 MB/s, ≈ 9 min per checkpoint, sha256-verified.
   - Each deletion on the VM needs the owner's approval.
6. **Label-word tasks across tokenizers.**
   - Zero-shot scoring of label-word classification (SweRec here) moves with the tokenizer's split of the label
     words: +0.166 at k = 0, −0.025 at k = 5.
   - Before the no-regression rule is applied across tokenizers, do you want label-word tasks read at k = 5 only, or
     both k with the zero-shot result flagged?
   - The rule as registered tests every task at both k. This affects B now and A-cap, B-cap and B64 in Stage 2.
7. **Paired-document Δ against A s0 now?** It is in the prereg's "also reported" list, and descriptive. It costs
   ≈ 1 Spark-hour. The default is to run it with the Stage 1 report.
8. **Stage 2's order** (after the verdict; costed plan §3). Unchanged unless the verdict changes it. B64 gets its own
   equal-compute control.

---

# Appendix: files

- **Kernel:**
  - `reports/kernel_checks.md`, sections K-1′ and K-3 fingerprints (with the 4b correction line);
  - `reports/kernel_checks_metrics.json` (`k1p`, `k3_fingerprints`);
  - `reports/figures/kernel_k1p_increments.png`, `reports/figures/kernel_k3_fingerprints.png`;
  - `reports/kernel_checks_k1p_note.md`.
- **swe:**
  - `reports/swe/integration_notes.md`, `reports/swe/compat_final.json`, `reports/swe/tokenizer_check.json`;
  - `reports/swe/stage_plan_costed.md`, `reports/swe/stage1_tput_B_note.md`;
  - `reports/swe/stage1_A_s0_note.md`, `reports/swe/stage1_B_s0_note.md`;
  - `reports/eval/swe/swe_{A,B}128_s0_d25/` (docval, subsets, packed, loader check, `bench/`);
  - `reports/swe/runs/` (training records).
- **Decisions:** `DECISIONS.md` D-077 to D-082.
