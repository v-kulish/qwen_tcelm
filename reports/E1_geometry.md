# E1: representation geometry of the E0 baseline (first version, 5B milestone, 2026-12-03)

> **Status: first version at the 5B milestone (2026-12-03 14:30).**
> - G1 is a **PASS, provisional only at 2.5B**: criterion (b) has all 3 seed pairs at 5B but 3 of the 10 planned
>   pairs at 2.5B. Seeds 3–4 (2.5B) are running; the final verdict follows them (≈ Fri 05:00).
> - X1–X5 are complete (X3 redone with half-sampling CIs, D-040).
> - Everything marked *provisional* may change. Numbers come from `reports/E1_tables.md` (generated) and
>   `reports/E1_metrics.json`. Figures are in `reports/E1_figs/`.

## 0. Summary

1. **Trained states are dominated by one mean direction, and centering removes it.**
   - Raw states (R0) have tiny participation ratios: 2–3 dimensions out of 1,024. One mean direction carries 60–80%
     of the second moment (more at 10B than at 2.5B), and raw anisotropy is 0.6–0.8.
   - After centering (R1), the effective rank is 86–93% of the dimension and anisotropy is ≈ 0. The participation
     ratio peaks in the middle-to-late layers (R1 PR/dim 0.25–0.26 at layer 16, ~0.23 at 22) and drops to ~0.01–0.02
     at layer 28.
   - The untrained model is near-isotropic (PR/dim 0.5–0.7), so training creates the concentration.
2. **Context takes over from token identity with depth.**
   - Token identity explains 84–87% of state variance at layer 4 (η²) and 23–30% from layer 22 on.
   - Self-similarity of a token type across contexts falls from 0.85 to 0.32 (2.5B).
   - Within-document cosine rises from 0.15 to 0.41–0.46. Across-document cosine is ≈ 0.
   - The context component is as large as the static one: |δ|/|s| ≈ 1.
3. **Velocity artifacts are strong early and weak late.**
   - The held-out R² of ‖v_t‖ on surface features is 0.47–0.53 at layer 4 (OLS) and 0.11–0.22 from layer 22 on.
   - Gradient-boosted trees add 0.1–0.2 throughout.
   - Criterion (c) passes from layer 12 or 14 on, at both scales.
4. **Cross-seed similarity is U-shaped over depth.**
   - Linear CKA between seeds at 2.5B is 0.75 at layer 4, has its minimum of 0.64 at layer 16, and reaches 0.89 at
     layer 28 (R1, 3 pairs).
   - Whitened representations (R3, R4) are much less similar across seeds: CKA 0.38–0.64.
   - Within one run, the stable phase drifts at a near-constant held-out Procrustes residual of ≈ 0.23 per billion
     tokens (CKA ≈ 0.90–0.92). Drift slows to 0.16 in the decay.
5. **Future content is linearly decodable well beyond the baselines.**
   - F2 bag-of-future-tokens mAP has a context gain over the embedding-only probe of 0.022–0.028 at layers 20–26,
     about 4× the unigram mAP of 0.006. CIs exclude 0 at every layer.
   - F3 cosine gains over the copy baseline are 0.13–0.16 for every horizon k ∈ {1, …, 16} from layer 12 on, at
     2.5B, 5B and 10B.
   - Seed 1 reproduces these within ≈ 0.005. The untrained control is ≈ 0.
6. **Long-horizon future states are mostly slow context (X2).**
   - For k ≥ 4, a causal running mean of past states (γ 0.8–0.95) predicts the future state *better* than the current
     state does: F3 − running mean = −0.03 to −0.05 at k = 8 and 16.
   - Added to the running mean, the current state contributes +0.006 to +0.009 at k = 8 and ≈ 0 at k = 16 (CIs touch
     0 at 2.5B).
7. **The linear dynamics is dissipative and gradient-like in whitened coordinates (X3).**
   - ρ of J = A₁ − I is 0.10 at layer 4 and 0.24–0.29 at layers 16–28. The shuffled null is 0.03 and a random
     Gaussian matrix gives 0.70.
   - The predictable part is also mostly symmetric at the late layers: ρ(A₁) = 0.23–0.30 at layers 20–28, so the
     "small A₁" caveat of `docs/prereg/EJ_conservative_dynamics.md` §5 does not overturn the call there.
   - Early layers are closer to the mixed band: ρ(A₁) = 0.49–0.56 at layers 4–8.
   - Persistent modes are rare: 0–4 of the 256.
   - The dynamics is far from first-order Markov: ‖A₈ − A₁⁸‖/‖A₈‖ ≈ 0.72–0.79.
   - All of this is the same at 2.5B, 5B and 10B and in seed 1, to ±0.01.
   - The untrained model shows why ρ(A₁) is needed: ρ(J) ≈ 0.04, yet ρ(A₁) ≈ 0.68, which is random-like.
8. **G1: PASS** (final at 5B with all 3 seed pairs; at 2.5B, 3 of the 10 planned pairs so far). 25 of the 66
   (layer, representation) rows pass all four criteria on both models:
   - layer 8 in R2-k
   - layer 20 in R2-128 and R2-256 (5B CKA 0.711 and 0.704, just above 0.7)
   - layers 12, 22, 24, 26 and 28 in R1 and R2-k

   No R3/R4 row passes. With s0–s1 alone at 5B, layer 20 had briefly dropped out (CKA 0.697–0.699). Seeds 3–4
   at 2.5B can still move rows whose 2.5B CKA is near 0.7 (layers 12 and 20–22).

## 1. Setup (as pre-registered in `docs/TASK_P6_E1.md` §5–§8)

**Models:**
- seed 0: `s0_init`, the stable-phase checkpoints `s0_1.0B_s` … `s0_8.0B_s`, `s0_9.0B_m`, and the decayed
  `s0_2.5B_d`, `s0_5B_d`, `s0_10B_d`
- seeds 1–2: `s1_2.5B_d`, `s2_2.5B_d`, `s1_5B_d`, `s2_5B_d` (core, post, formatting, pairs; probes for s1 at
  2.5B; F3 for s2 at 2.5B)
- `s0_init` is the x86 export, fingerprint-checked (D-035)

**Probe sets:** `probe_id` (in-distribution) and `probe_ood` (`reports/E1_probe_sets.json`).

**Layers:** all 29 states (0 = embedding). The F3 / G1 target layers are TL = {4, 8, 12, 14, 16, 18, 20, 22, 24, 26,
28}. Attention layers are 4, 8, …, 28 (marked ᴬ); the others are GatedDeltaNet.

**Representations:**

| Code | Representation |
|---|---|
| R0 | raw |
| R1 | centered |
| R2-k | PCA-k |
| R3 | whitened |
| R4 | whitened PCA-256 |
| R5 | random-projection control |
| R6 | — |

All are fitted on the fit half.

**Statistics:**
- percentile bootstrap over documents for per-position means
- half-sampling over documents for mAP-based statistics and operator statistics (D-037, D-040)
- spectral metrics without CIs (the gate uses point thresholds)

**Compute:** Spark (GB10), BF16 forward passes, FP32/FP64 statistics. Tests A1–A8 and J1–J6 pass.

## 2. Degeneracy (`E1_tables.md` §2)

- **Raw states are not usable as geometry.** From layer 4 on, the top direction carries 43–63% (2.5B) and 61–80%
  (10B) of the second moment. R0 participation is 0.2–0.5% of the dimension.
  - The mean-direction share grows with training: 0.77–0.79 at 2.5B, 0.86–0.89 at 10B in layers 12–28.
  - So does raw anisotropy: 0.57–0.62 at 2.5B, 0.72–0.80 at 10B.
- **Centered states are full-rank but unevenly spread.**
  - R1 erank/dim is 0.86–0.93 at every layer.
  - R1 PR/dim peaks in the middle (0.25–0.26 at layers 16–18 at 2.5B; ~0.20 at layers 20–22 at 10B).
  - At layer 28 it falls to 0.018 (2.5B) and 0.011 (10B): the last layer concentrates on a few output-relevant
    directions.
  - The 10B model is more concentrated than the 2.5B model at most layers.
- **PCA-k:** erank/dim of R2-128/256/512 is 0.91–0.95 at layers 22–26, so none of these dimensions is degenerate.
  PR/dim of R2-256 is 0.18–0.34 (2.5B) and 0.12–0.26 (10B).
- **G1(a)** (erank ≥ 0.25 dim on both probe sets) holds for every row of the grid at both scales.
- Figures: `erank_by_layer_<model>.png`.

## 3. Contextuality and displacement (`E1_tables.md` §3)

**Token identity versus context:**
- η² of the state by token type falls from 0.87 / 0.84 at layer 4 (2.5B / 10B) to 0.23–0.30 at layers 22–28.
- Self-similarity (mean cosine of the same token type across contexts, anisotropy-corrected) falls from 0.85 to 0.32
  (2.5B) and from 0.79 to 0.28 (10B).

**Documents:**
- Within-document cosine rises with depth: 0.15 → 0.41 at 2.5B, 0.15 → 0.46 at 10B.
- Across-document cosine is ≤ 0.004 everywhere.
- So late layers carry a document-level component shared by all positions of a document.

**Displacement** (state minus the token's static embedding-side component):
- |δ|/|s| is 0.95–1.2: the contextual part is as large as the static part.
- cos(s, b) falls from 0.65 to 0.30.
- The Spearman correlation of |δ| with log frequency is strongly negative early (frequent tokens are displaced less;
  −0.75 to −0.83 at layer 4) and turns slightly positive after layer 22.

## 4. Velocity artifacts (`E1_tables.md` §4; G1(c))

- **Held-out R² of ‖v_t‖ on the artifact features:**
  - OLS: 0.47–0.53 at layer 4, 0.39–0.40 at 16, 0.18–0.22 at 22, 0.11–0.13 at 26–28 (R1).
  - Gradient-boosted trees add 0.1–0.2 at every layer: 0.70 → 0.20–0.31. The nonlinear dependence on surface features
    is real, but it is small in late layers.
- **η² of velocity variance:**
  - by token type: 0.28–0.48
  - by token pair: 0.50–0.92. This is inflated by the number of groups and is reported, not gated.
- **Turning angles:** ≈ 113° inside sentences at every trained layer. Successive velocities are anti-correlated,
  which is the signature of the J ≈ −I part of the dynamics in §8.
- **G1(c)** fails at layers 4–8 in R1 at 2.5B, and in R2 at 10B (OLS R² ≥ 0.5 or η² ≥ 0.5). It passes from layer
  12/14 on, except R3/R4 at layers 4–12.

## 5. Stability (`E1_tables.md` §5; G1(b))

- **Across seeds (2.5B, 3 pairs, R1):**
  - CKA: 0.745 (L4), 0.717 (L12), 0.637 (L16), 0.693 (L20), 0.733 (L22), 0.787 (L24), 0.820 (L26), 0.889 (L28).
  - At 5B (3 pairs): 0.882 (L4), 0.835 (L12), 0.695 (L16), 0.700 (L20), 0.762 (L22),
    0.827 (L24), 0.850 (L26), 0.873 (L28). Same U shape, higher than at 2.5B in every layer
    except 28: the seeds converge with more training, mostly in early and middle layers.
  - Held-out Procrustes residual: 0.54–0.72.
  - The layer-by-layer CKA heatmap of s0 vs s1 is diagonal (`cka_layer_heatmap_s0_s1.png`), so layers correspond
    one to one across seeds.
- **Whitening destroys cross-seed similarity:** R3 CKA is 0.38–0.42 and R4 0.50–0.64. Whitening gives low-variance
  directions equal weight, and those directions are seed-specific. This argues against whitening-like normalization
  of E2 targets (§9 item 3).
- **Within a run (seed 0):**
  - In the stable phase, consecutive 1B-token checkpoints have held-out residuals of 0.23–0.25 (CKA 0.89–0.92 at
    layers 22–26), nearly constant from 3B to 8B tokens.
  - 1B → 2B is faster: 0.40.
  - The decay slows the drift: 8.0B → 9.0B_m has 0.16.
  - Over 4B tokens (4.0B → 8.0B) the residual is 0.22–0.36. That rules out the checkpoint-drift form of the G1(b)
    alternative (≤ 0.1 needed), so (b) rests on cross-seed CKA.
- CKA to the untrained model is 0.05–0.15.

## 6. Formatting robustness (reported, not gating; `E1_tables.md` §6)

- Aligned words far from a formatting edit move by 1–11% of the distance to an unrelated document's word (R1,
  median).
  - V2 is the smallest (≤ 2.6%).
  - V1 is the largest (5–11%, rising with depth).
- Representations are robust to formatting at every layer. The 10B model is slightly more robust than the 2.5B one in
  early layers.

## 7. Predictive content (`E1_tables.md` §7; G1(d))

- **F1** (next-token CE at k = 1): falls from 3.63 (L4) to 2.37 (L26–28) at 2.5B, against a unigram baseline of
  4.89.
- **F2** (bag of future tokens, mAP):
  - 0.014 at L4 → 0.034 (2.5B) / 0.038 (10B) at L24–26, against a unigram mAP of 0.006.
  - The context gain over the embedding-only probe is positive with the CI excluding 0 at every trained layer. It
    peaks at layer 24–26 on the TL grid and at layer 25 over all layers, in both seeds.
- **F3** (future state, cosine gain over copying the current state):
  - k = 1: 0.15–0.27, largest early, where states change least.
  - k ≥ 4: 0.13–0.16 from layer 12 on, at every scale.
  - The gains hardly depend on the layer between 16 and 28. Layer 28 is slightly higher at k = 8 and 16 (0.150).
  - All CIs exclude 0, so **G1(d)** holds at every layer of the grid on both models.
- **F3 inputs:** predicting a layer's future from the final layer (input 28) instead of the layer itself costs
  0.01–0.03 at k = 1 and ≈ 0.01 at k ≥ 4 (layers 22–26).
- **Controls:**
  - The untrained model gives F2 context gains ≤ 0 and F3 gains ≈ 0 for k ≥ 4.
  - Shuffled-label probes are at the unigram baseline.
- **Robustness:** `s1_2.5B_d` matches `s0_2.5B_d` within ≈ 0.005 on F2 and F3. `s2_2.5B_d` has F3 (S4). `s0_5B_d`
  lies between 2.5B and 10B.

## 8. Add-ons X1–X5 (reported, not gating; `E1_tables.md` §8)

**X1, F3 over training:**
- F3 gains at k = 8 appear early. X1 for all stable-phase checkpoints is running (S1).
- The untrained model is ≈ 0.

**X2, causal running mean** (k = 8 at layers 22–26, both scales):
- The running mean with γ = 0.9 reaches test cosine 0.41–0.47, and the state ridge (F3) reaches 0.38–0.44.
- State plus running mean adds +0.006 to +0.009 over the running mean alone.
- At k = 16 the increment is 0.0004–0.0015. The CI includes 0 at 2.5B for layers 22–26 and is barely above 0 at 10B.
- So the predictable part of the state 8–16 tokens ahead is mostly the slow document-level component of §3, which a
  running average carries.
- Limitation: X2 is linear and works in R4's 256 dimensions (D-040).

**X3, linear dynamics in whitened coordinates.** All models use the half-sampling CIs of D-040, and `s0_2.5B_d`
and `s0_10B_d` were re-fitted.
- ρ = 0.10 (L4) rising to 0.29 (L20), then 0.24 (L28).
  - Every layer is in the gradient-like band, and every CI (width ≈ 0.003) excludes the shuffled null (0.03).
  - The numbers are identical within ±0.01 across `s0_2.5B_d`, `s0_5B_d`, `s0_10B_d` and `s1_2.5B_d`.
- **ρ(A₁)**, the supplement: 0.54–0.56 at L4, 0.39–0.42 at L14–18, and 0.23–0.32 at L20–28.
  - Under the pre-registered interpretation rule (EJ §5), no layer reads "rotational in the predictable part".
    That reading needs ρ(A₁) ≥ 0.6.
  - The untrained model has ρ(J) ≈ 0.04–0.06 and ρ(A₁) ≈ 0.67–0.68. It would pass the primary rule as
    "gradient-like" only because its A₁ is near zero; the supplement exposes that.
- Persistent modes (|λ| > 0.9): 0 to 4 of the 256 at every layer.
- Rotational modes (|Im λ| > 0.05): 30–55%. Complex eigenvalues are common, but they are small in modulus.
- Markov inconsistency: 0.22–0.26 at k = 2 and 0.72–0.79 at k = 8 (layers 20–28).
- Raw-coordinate ρ is 0.03–0.19 higher than whitened ρ. The gap is largest at layer 28, where the raw spectrum is
  most concentrated.
- **Slow-context share (X3 sense):** restricted to the 2–4 persistent directions, the k = 8 operator does worse than
  copying, with a gain of −0.03 to −0.14 against a full gain of 0.12–0.14. The persistent linear modes carry none of
  the F3 gain.
  - So the "slow context" X2 finds (the running mean) is not a few slowly decaying linear modes of A₁. It is spread
    over many directions with moderate eigenvalues, consistent with the large Markov inconsistency: the future
    depends on a longer history than z_t.

**X4 (DeltaNet retention) and X5 (influence curves, depth Jacobians):** queued on the Spark (S2, S3). Section to be
filled in.

## 9. E2 recommendation (TASK_P6_E1 §11, add-ons §3.8): provisional

G1 passes (5B final; 2.5B provisional on 3 of 10 seed pairs).

1. **Target layer.** Primary **24ᴬ** (attention); alternate **26** (GatedDeltaNet).
   - F3 gains are flat over layers 20–28 (k ≥ 4: 0.13–0.14), so the choice rests on stability and artifacts. Both
     improve monotonically toward the top.
   - At layer 24:
     - cross-seed CKA 0.79 (2.5B) and 0.83 (5B, 3 pairs)
     - OLS artifact R² 0.12–0.16
     - R1 PR/dim 0.09–0.15
     - F2 context gain at its peak
   - Layer 26 is more stable (CKA 0.82, artifacts 0.11–0.13) with a lower PR.
   - Layer 22 has the highest PR, but its CKA of 0.73 is borderline.
   - Layer 28 is excluded: it is the predictor's input, and its PR collapses (0.01–0.02).
   - *Confidence: moderate.* The ranking among 22–26 is driven by smooth trends; layer 24 is stable at both scales.
2. **Predictor input:** the **final layer** (the TASK default).
   - It costs ≈ 0.01 F3 gain at k ≥ 4 compared with the target layer itself, and it makes the whole stack carry the
     future information.
   - *Confidence: moderate.*
3. **Projection:** **k = 256**, alternate **128** (run 6), with **L2 normalization** and no whitening.
   - PCA-256 is non-degenerate (erank/dim 0.92–0.95), and its PR (31–88) sits well inside 256.
   - The R1 PR at 24 (89–150 dims) argues against going below 128.
   - Whitened representations are seed-unstable (R3/R4 CKA 0.4–0.64).
   - *Confidence: high* for "no whitening", *moderate* for 256 vs 128.
4. **Horizons:** all of {1, 2, 4, 8, 16} beat the copy baseline (CIs exclude 0 at every scale), so none is dropped by
   the E1 criterion. See item 9 for the weighting.
5. **Artifact controls:** none. Artifacts are low at layers 22–26 (OLS R² ≤ 0.22, η² by type 0.28), so position
   masks or frequency residualization are not justified.
6. **Self-target vs EMA:** **self-target** as the primary E2 variant; EMA stays in the screen (run 5).
   - Stable-phase drift is moderate and steady: residual ≈ 0.23 per 1B tokens, CKA ≈ 0.91 between consecutive
     checkpoints.
   - An EMA with decay 0.999 averages over ~1,000 steps (≈ 1B tokens), so its targets lag about half that.
   - *Confidence: moderate.* No direct evidence that self-targets destabilize.
7. **Collapse alarms** for the projected states s = P(h²⁴), k = 256:
   - Baseline references, measured with the monitor's own code on its monitor batch (`reports/e2_prep.md` §6.1):
     - erank/k ≥ 0.89 for every projection and trained model
     - PR 22–98, the lowest for PCA-256 at 5B/10B
     - uncentered anisotropy 0.6–0.84, rising with training. An earlier draft used centered PCA numbers, which put
       anisotropy at ≈ 0.
   - Alarm if erank(s)/k < 0.5, PR(s) < 10, or the uncentered anisotropy exceeds 0.95.
   - Alarms are reported, not stopping (`docs/prereg/E2_screen.md` §7).
8. **Confidence overall:** moderate.
   - The evidence is consistent across seeds 0/1 and across 2.5B/5B/10B.
   - Open item: the 2.5B cross-seed pairs with seeds 3–4 (final G1(b) at 2.5B).
11. **Design issues found by the pre-launch calibration** (`reports/e2_prep.md` §6). They come from the E2 prep, not
    from E1, and the proposal there is not adopted:
    - VICReg on the raw residual stream dominates the aux gradient.
    - With the self-target, P is trained only by VICReg.
    - At λ = 0.1 the prediction gradient is 0.03–0.4% of CE's.
    - Proposed: normalize h^src before P, keep VICReg off the backbone, and set the λ cap to 2.0.
9. **Slow-context share (X2, X3):** at the candidate layers, the k = 8 and k = 16 targets are predicted at least as
   well by a running mean of past states as by the current state (§8). Their extra state information is ≈ 0.007 and
   ≈ 0.001 respectively.
   - So the long horizons would mostly train the model to encode a slow document summary, which it already carries
     (§3).
   - Recommendation: **downweight k = 16** (weight 0.5) or drop it, and keep k = 8 at full weight.
   - The screen as configured uses equal weights. Changing this needs an amendment to `docs/prereg/E2_screen.md`
     before launch.
   - *Confidence: moderate.* The evidence is linear and in 256 dimensions; a nonlinear predictor might use more.
10. **Dynamics character (X3):**
    - At layers 22–26:
      - ρ ≈ 0.26–0.29 (gradient-like band), and ρ(A₁) ≈ 0.24–0.30, so the predictable part is symmetric too
      - 0–4 persistent modes of 256
      - identical across scales and seeds
    - The Markov inconsistency at k = 8 is ≈ 0.72–0.77, so A₈ ≠ A₁⁸.
    - A single-step predictor rolled forward would not reproduce the multi-step operators. **Keep separate horizon
      heads.**
    - The X3 slow-subspace analysis adds to item 9: the long-horizon signal is not a few persistent linear modes. A
      fixed low-rank "slow" target would not capture it.
    - *Confidence: moderate to high.* The results are consistent across 4 models; they rest on linear operators.

## 10. Limitations

- Linear probes and linear dynamics only. X2/X3 work in R4 (256 dimensions).
- Seed 0 alone has stable-phase checkpoints, and the 10B scale has one seed.
- η² by token pair is inflated by group count.
- Spark (GB10) forward passes. The cross-platform check showed H100 vs Spark per-document differences ≤ 4.9e-6, but
  E1 statistics were not re-run on the H100.

## 11. Provenance

- Per-model JSON files under `analysis_cache/e1/<model>/` carry the git commit, environment fingerprint and model
  export path.
- `reports/E1_metrics.json` is regenerated by `scripts/e1_report.py`, and `reports/E1_tables.md` by
  `scripts/e1_tables.py`.
