# E4: contextual displacement (2026-12-04)

> **Status: complete. G4 FAILS** (`docs/prereg/E4.md` §5).
> - The displacement δ = s − b(x) is not better organized than the contextual state s for linear probes. It is
>   clearly worse for syntax, and indistinguishable from s for word sense, discourse and out-of-context detection.
>   It is slightly better for coreference at early layers only.
> - Numbers: `reports/E4_metrics.json` (`scripts/e4_report.py`). Figures: `reports/figures/E4_*.png`.

## 1. Question and framing

Does δ = s − b(x) organize contextual information better than s?
- s is the contextual state; b(x) is the token's context-free state (E1's R6 table: the state of the one-token sequence
  [x] at position 0).
- For linear probes δ is a linear function of s and the token's identity. So E4 asks whether δ is more linearly
  accessible, more sample-efficient and less frequency-driven, not whether it holds new information (prereg §1).

## 2. Data (D-047)

| Family | Data (license) | Train / val / test units | Target, metric |
|---|---|---|---|
| Word sense | WiC from SuperGLUE (CC BY-NC 4.0, research use) | 4,885 / 543 / 638 pairs | same sense; accuracy |
| Syntax | UD English-EWT (CC BY-SA 4.0) | 20,000 / 5,000 / 10,000 words | **UPOS** (primary); dependency relation, top 20 + other (reported); macro-F1 |
| Coreference | GAP (Apache-2.0) | 4,000 / 908 / 4,000 pronoun–candidate pairs | refers or not; accuracy |
| Discourse | Discovery (Apache-2.0), 20 most frequent markers | 9,598 / 1,134 / 5,000 sentence pairs | removed connective; macro-F1 |
| Out-of-context | eval half of `probe_id`, a word swapped in from another document, same frequency decile | 7,176 / 1,788 / 3,036 words | swapped or not; accuracy |

**Representations:**
- S = s, D = s − b, B = b, ST = [s ; e(x)].
- Dᶠ = D with log training frequency regressed out per dimension, fitted on train.
- Probes standardize their inputs, so the R1 centering of the prereg cancels and is not applied (D-048).

**Probes:**
- Linear, L2-regularized, λ ∈ {1e-4, …, 1e-1} chosen on val.
- Sizes 100 and 1,000 (5 resamples) and full (capped at 20,000).
- Layers 0, 2, …, 28 (11 layers).
- Models: `s0_10B_d` (primary), `s0_2.5B_d`, `s1_2.5B_d`, `s0_init` (control).

**CIs:** percentile bootstrap over test units (1,000), paired for differences.

At layer 0, δ is identically 0, because the embedding output does not depend on position. Layer 0 is in the grid but
D carries nothing there.

## 3. Results, `s0_10B_d` (1,000 training examples; full size in brackets)

| Family | Best S (layer) | Best D (layer) | D − S at S's best layer [95% CI] | D − ST | B |
|---|---|---|---|---|---|
| WiC | 0.585 (26) [0.592] | 0.591 (16) | −0.010 [−0.032, +0.012] | −0.008 | 0.52–0.55 |
| UPOS | 0.727 (16) [0.831] | 0.607 (6) | **−0.133 [−0.139, −0.127]** | −0.145 | 0.69–0.70 |
| Dependency relation | 0.571 (16) [0.730] | 0.502 (16) | **−0.070 [−0.076, −0.064]** | −0.048 | 0.44–0.45 |
| Coreference | 0.719 (20) [0.742] | 0.706 (20) | −0.013 [−0.022, −0.006] | +0.005 | 0.51 |
| Discourse | 0.335 (16) [0.439] | 0.336 (16) | +0.000 [−0.003, +0.004] | +0.032 | 0.18–0.20 |
| Out-of-context | 0.957 (16) [0.962] | 0.955 (16) | −0.002 [−0.005, +0.001] | +0.004 | 0.61–0.65 |

Chance: WiC 0.50, UPOS 0.06, dependency relation 0.05, coreference 0.44–0.56, discourse 0.05, out-of-context 0.50.
Per-layer profiles: `E4_probe_by_layer_{family}.png`.

- **Syntax:** D loses most of what S has. UPOS is largely token identity, which δ subtracts; B alone reaches 0.69–0.70.
  ST is the best representation for syntax at every layer.
- **Coreference:** D is ahead of S only at layers 4–8 (+0.016, CIs exclude 0), where every representation is close to
  chance (0.54–0.60). It is behind or equal at the useful layers 16–28 (0.69–0.72).
- **WiC, discourse, out-of-context:** D ≈ S at every layer; the CIs include 0.
- **Dᶠ** (frequency regressed out) is below D at 48 of 50 (family, layer) cells, by up to 0.06; the other 2 are within
  0.008. So removing the frequency direction removes useful information rather than a nuisance.
- **Sample efficiency** (`E4_sample_efficiency.png`): D's gap to S has the same sign at 100, 1,000 and full size. δ is
  not more sample-efficient.
- **Scale and seeds:**
  - `s0_2.5B_d` and `s1_2.5B_d` show the same pattern. Best layers agree across the two seeds (16–20 for coreference,
    discourse and out-of-context), and their scores are within 0.01–0.02 of each other.
  - 10B is 0.01–0.03 above 2.5B on coreference, discourse and out-of-context, and equal on syntax and WiC.
- **Untrained control:** every family near chance. There D sometimes beats S (e.g. syntax at layers 20–28), but both
  are tiny; the control shows the probes do not create structure.
- **WiC without training** (AUROC of cos(r₁, r₂)):
  - S 0.60–0.63 at layers 8–24 (untrained model 0.56). D 0.59–0.65.
  - 45 of 638 test pairs are excluded for D: their word is the first token of its sentence, where s = b.

## 4. G4 verdict: FAIL

| Layer | (a) D > S at 1,000 (CI excludes 0) | (b) Dᶠ > S, same families | (c) D not beaten by ST |
|---|---|---|---|
| 0 | coref | coref | coref |
| 2 | ooc | — | — |
| 4 | coref | — | — |
| 6 | coref, ooc | — | — |
| 8 | coref | — | — |
| 12–28 | — | — | — |

- G4 needs ≥ 2 families at one layer, passing (a), (b) and (c).
- Only layer 6 has two families under (a). There Dᶠ falls below S, so (b) fails.
- At layer 0, D ≡ 0: "D beats S" means the S probe falls below the constant predictor at 1,000 examples.
- **Conclusion:** subtracting the context-free state does not make contextual information more linearly accessible
  in this model. δ is a re-coordinatization of s that drops token identity: neutral for context-level tasks, harmful
  for token-level ones.

## 5. Jacobian token-vs-context share (add-on; `E4_self_share_by_layer.png`)

c(ℓ) = ‖∂h^ℓ_t/∂e_t‖²_F / Σ_{t′ ≤ t} ‖∂h^ℓ_t/∂e_{t′}‖²_F.
- Hutchinson estimator, R = 8.
- 2,000 tokens: 250 probe_id eval-half documents × 8 positions in 64–511.

| Layer | 2 | 4 | 6 | 8 | 12 | 16 | 20 | 24 | 26 | 28 |
|---|---|---|---|---|---|---|---|---|---|---|
| `s0_10B_d`: mean c | 0.93 | 0.86 | 0.79 | 0.74 | 0.63 | 0.56 | 0.47 | 0.41 | 0.38 | 0.41 |
| `s0_10B_d`: Spearman(c, ‖δ‖/‖s‖) | −0.46 | −0.46 | −0.40 | −0.06 | −0.33 | −0.19 | −0.23 | −0.37 | −0.42 | 0.00 |
| `s0_2.5B_d`: mean c | 0.91 | 0.83 | 0.76 | 0.71 | 0.60 | 0.52 | 0.45 | 0.41 | 0.38 | 0.39 |
| `s0_2.5B_d`: Spearman(c, ‖δ‖/‖s‖) | −0.42 | −0.26 | −0.33 | −0.20 | −0.43 | −0.21 | −0.13 | −0.17 | −0.22 | +0.12 |

- With depth, a state's sensitivity moves from its own token to the context: from 93% self at layer 2 to ~40% at
  layers 24–28.
- The spread is wide (10–90% range at layer 24: 0.03–0.83).
- `s0_2.5B_d` has the same profile, 2–5 points lower in the early layers. So the shift from token to context is
  set by 2.5B tokens and changes little to 10B.
- Displacement is larger where context dominates: the correlation is negative at 9 of 10 layers in both models.
  Layer 28 is the exception (0.00 and +0.12), and layer 8 is weak at 10B (−0.06).
- ‖δ‖/‖s‖ is 0.5–0.7 even at layer 2, where c ≈ 0.93: b is the position-0 state, so δ also contains position effects
  (position 0 is special). The correlation, not the size of δ, is the informative quantity.

## 6. Sanity checks and caveats (prereg §4)

- **Shuffled labels:** within chance ± 0.03 for every family except WiC.
  - WiC goes up to 0.534–0.542 at 3 of 11 layers (limit 0.53), in all three trained models.
  - WiC's test set has 638 pairs (SE ≈ 0.02), so 3 of 11 layers beyond 1.5 SE is consistent with noise. It is
    reported as a deviation.
- **B on WiC:** up to 0.55 at full size, not chance. WiC pairs share a lemma, not always a token (inflected forms), so
  b differs between the two words and carries some signal.
- **B on out-of-context:** 0.61–0.65, above the 0.60 limit. Token identity partly separates swapped words from
  originals even within a frequency decile, for example by part of speech. So the out-of-context family is partly
  solvable without context. It does not change G4: D ≈ S there.

**Not done** (reported-only items of prereg §5):
- the subword-mean variant (features were built from the last subword only).

## 7. Implications

- For E2: no reason to predict displacement targets instead of states.
- For E8-type work: none from E4.
- The informative E4 findings are the negative G4 and the depth profile of the self-share. Context takes over a
  state's sensitivity between layers 8 and 20, the same range where E1 found token identity giving way to context.
