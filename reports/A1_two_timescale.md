# A1: two-timescale analysis, N7–N10 (2026-12-05)

> **Status: complete for N7, N8, N9 and N10 as queued** (2026-12-05).
> - Agent checks: the builder reproduces `A1_metrics.json` exactly (apart from its timestamp), and N7 values match
>   the raw stage outputs. A planning-agent review is pending.
> - X1 on the SmolLM2 intermediate checkpoints was not run (§8).
> - Numbers: `reports/A1_metrics.json` (`scripts/a1_report.py`). Figures: `reports/figures/A1_*.png`.
> - Code: `tcelm.analysis.two_timescale` (N7, with the S-d source probe), `tcelm.analysis.anchoring` (N8),
>   `tcelm.analysis.jacobians` via `run_stage influence_pt` (N9), `tcelm.analysis.cross_model` (N10).
> - Decisions: D-050 (N10 models, versions, documents), D-051 (N7 and N8 choices). Roadmap:
>   `docs/TASK_roadmap_2026-12-04.md` §2.4. "A1" means analysis track 1, not an experiment number.

## 0. Summary

1. **The document mean is a minority of the state variance, and its share grows with depth.**
   - In whitened PCA-256 coordinates (R4), μ_doc carries 0.03 of the variance at layer 4 and 0.18 at layer 28
     (2.5B tokens, 5 seeds: 0.176–0.178). The untrained model gives 0.006 at every layer.
   - All 7 N10 models show the same rise and end at 0.20–0.24 at the last layer (probe_ood).
   - So "context-dominated" does not hold in these coordinates. E1's within-document cosine (0.41–0.46 at late
     layers, across-document ≤ 0.004) points to a larger document component in unwhitened coordinates, which N7 did
     not measure.
2. **The residual e = z − μ_doc loses most of its correlation in 1–2 tokens but keeps a long tail.**
   - Lag-1 autocorrelation is 0.40–0.42 at layers 20–28, 0.18–0.19 at lag 4 and 0.11–0.12 at lag 8. It falls below
     0.1 only at 9–11 tokens.
   - A single exponential with the same lag-1 value would be at 0.001 by lag 8.
   - Same in all 7 N10 models (below 0.1 at 8–11 tokens at the last layer).
3. **The residual is further from first-order Markov than the state, not closer.** ‖A₈ − A₁⁸‖/‖A₈‖ rises from
   0.75–0.79 (z) to 0.86–0.90 (e) at layers 24–28, in every trained model and every N10 model. This prediction fails.
4. **Removing μ_doc removes the near-persistent real modes, but not the real/complex split.**
   - The largest real |λ| of A₁ drops from 0.92–0.94 to 0.82–0.86 at layers 24–28. No trained model has a residual
     eigenvalue above 0.9 at any layer.
   - Real eigenvalues remain the majority (146–176 of 256 at layers 24–28). The complex count changes by −2 to +16
     (mostly up), with unchanged moduli.
   - So the complex eigenvalues persist in the residual, as predicted; the real ones do not vanish.
5. **Lookahead beyond a running mean is one token deep.**
   - On residual targets, the current state adds ΔR² = 0.021–0.027 to the running mean at k = 1 (layers 20–28),
     ≤ 0.002 at k = 4 and 8, and ≈ 0 at k = 16. Training from 2.5B to 10B tokens does not change it.
   - Across models the k = 1 gain grows with size within each family (last layer, probe_ood: SmolLM2 0.018 → 0.020,
     Qwen3.5 0.029 → 0.034). The k ≥ 4 gain stays ≤ 0.002 (probe_ood) up to 2B parameters.
6. **N8: the slow context is not anchored in the opening.**
   - Replacing tokens 0–15 changes the states at 300–511 about as much as replacing tokens 200–215: opening/middle
     ratio 0.79–1.30 for layer-28 cosine distance, 1.08–1.49 for m₅₁₁, 0.94–1.12 for |ΔNLL| (2 checkpoints × 2 sets).
   - The middle span ends 85 tokens before the window and the opening 285. Equal effects mean either that a span's
     influence does not fade over that range, or that the start is special and offsets its larger distance. The
     design cannot tell these apart.
   - Our models do not attend to the opening: attention from 300–511 onto 0–31 is 0.42–1.36× uniform (head mean per
     layer) and no head exceeds 1.9×. SmolLM2 has sinks (85–92% of heads above 2×).
7. **N9: "the decay localizes influence" does not hold.**
   - Mean influence distance at layer 28: stable checkpoints 4.3–5.0 tokens, decayed 4.5–4.8 (probe_id); 3.7–4.2 vs
     3.5–4.3 (probe_ood).
   - In our models the far uptick is a first-token effect seen on probe_id only. For target 256 (where k = 256 is the first token) the
     influence at k = 256 is 10× its 16–64 minimum (`s0_10B_d`, layer 28). Targets 384 and 511 show ≤ 1.5×.
   - On probe_ood no seed-0 checkpoint shows an uptick at any layer ≥ 4.
8. **N10: symmetric late dynamics and the eigenvalue split replicate across scale and architecture.**
   - ρ(A₁) is 0.24–0.26 at the last layer in all 7 models.
   - Influence distance grows with model size (last layer, probe_ood: SmolLM2 5.2 → 14.4 tokens, Qwen3.5 4.9 → 6.6).
     Ours is the most local (3.1–3.3).

## 1. Setup

**Models:**
- N7: `s0_init`, `s0_2.5B_d`, `s1_2.5B_d` … `s4_2.5B_d` (5 seeds), `s0_5B_d`, `s0_10B_d`. The roadmap listed s1–s3;
  s4 was added.
- N8: `s0_2.5B_d`, `s0_10B_d`.
- N9: the stored X5 curves of `s0_init`, `s0_2.0B_s`, `s0_2.5B_d`, `s0_4.0B_s`, `s0_5B_d`, `s0_8.0B_s`, `s0_10B_d`,
  plus a per-target recompute for `s0_10B_d`.
- N10: §5.1.

**Data:**
- probe_id: 2,000 documents (1,000 FineWeb-Edu, 1,000 Cosmopedia, from our validation split). E1's probe split is
  train 1,200 / val 300 / test 500.
- probe_ood: 1,000 `val_web_raw` documents (newer crawl).
- 512 tokens per document, starting at the document's first token (no BOS).

**Coordinates and fits (N7, and N10's N7 / X3 / X2):**
- E1's R4: whitened PCA-256 of the layer state, fitted on the probe_id fit half. N10 refits it per model.
- μ_doc is the mean of z over the document's 512 positions. It is non-causal and used for analysis only.
- A_k is a ridge fit of z_{t+k} (or e_{t+k}) on z_t (or e_t). Fits use train documents; λ is chosen by val R².
- ρ(J) = ‖(J − Jᵀ)/2‖_F / ‖J‖_F. Eigenvalues with |Im λ| ≤ 0.05 count as "real", the others as "complex" (D-051).
- Lookahead (e) is ridge R² on test documents, for positions t ≥ 32. The running mean m_t uses the γ chosen on val
  from {0.5, 0.8, 0.9, 0.95, 0.98, 0.99}.
- The roadmap asked for "F3 and X2 on residual targets". The code measures ridge R² (an X2-type comparison), not
  F3's cosine.

**Derived here (`scripts/a1_report.py`):**
- Decorrelation lengths τ(1/e) and τ(0.1): the lag at which the residual autocorrelation first falls below 1/e or
  0.1, interpolated in log₂(lag).
- The N9 summaries for probe_ood, which `reports/A1_x5_summary.json` covered for probe_id only.
- The far uptick split by grid point (k = 128 vs k = 256) on the per-target curves.
- N8 opening/middle ratios.

**No CIs** for N7 and N10. The 5 seeds at 2.5B give the noise scale for our model. N8 stores only per-document
spreads (§3).

## 2. N7: direct test of the two-timescale picture (probe_id, 2,000 documents)

### 2.1 (a) Variance share of μ_doc (`A1_variance_share_by_depth.png`)

| Model | L4 | L8 | L12 | L16 | L20 | L24 | L28 |
|---|---|---|---|---|---|---|---|
| untrained | 0.006 | 0.006 | 0.006 | 0.006 | 0.006 | 0.006 | 0.006 |
| 2.5B, 5 seeds (range) | 0.026–0.029 | 0.038–0.047 | 0.050–0.060 | 0.051–0.090 | 0.089–0.116 | 0.151–0.164 | 0.176–0.178 |
| 5B (seed 0) | 0.028 | 0.047 | 0.056 | 0.066 | 0.109 | 0.166 | 0.185 |
| 10B (seed 0) | 0.028 | 0.049 | 0.056 | 0.070 | 0.110 | 0.171 | 0.192 |

- The share rises with depth in every trained model.
  - Three of the five seeds dip slightly from layer 12 to 16 (by 0.002–0.009).
  - The steepest rise is from layer 16 to 24.
- **Layer 28, 2.5B → 10B** (roadmap item): 0.177 → 0.185 → 0.192. The rise of 0.015 is 7× the seed range at 2.5B.
  **Single-model:** only seed 0 has 5B and 10B. On probe_ood (N10, HF path) the same two checkpoints give
  0.203 → 0.207.

### 2.2 (b) Residual autocorrelation (`A1_residual_autocorr.png`)

Autocorrelation of e at lag k, the mean over positions of ⟨e_t, e_{t+k}⟩ / mean |e_t|². Ranges are over the 5 seeds
at 2.5B.

| Layer | lag 1 | lag 2 | lag 4 | lag 8 | lag 16 | lag 64 | τ(1/e) (tokens) | τ(0.1) (tokens) |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.031–0.037 | 0.019–0.020 | 0.011–0.012 | 0.008–0.009 | 0.005–0.006 | 0.000 | < 1 | < 1 |
| 12 | 0.18–0.23 | 0.09–0.13 | 0.047–0.066 | 0.027–0.036 | 0.016–0.020 | 0.001–0.002 | < 1 | 1.9–2.7 |
| 20 | 0.38–0.41 | 0.24–0.27 | 0.13–0.16 | 0.071–0.091 | 0.039–0.051 | 0.002–0.003 | 1.0–1.2 | 5.8–7.3 |
| 24 | 0.41–0.42 | 0.28–0.29 | 0.18–0.19 | 0.107–0.115 | 0.064–0.068 | 0.006–0.007 | 1.2–1.3 | 9.0–10.0 |
| 28 | 0.40 | 0.27–0.28 | 0.18–0.19 | 0.114–0.115 | 0.069–0.070 | 0.008 | 1.2 | 9.9–10.1 |

- 5B and 10B sit at or just above the seed range (10B, layer 28: 0.40 / 0.19 / 0.12 at lags 1 / 4 / 8;
  τ(0.1) = 10.8).
- The untrained residual is white: |autocorrelation| ≤ 0.002 at every lag and layer.
- The decay is not a single exponential. One with lag-1 value 0.42 would give 0.03 at lag 4 and 0.001 at lag 8; the
  measured values are 0.19 and 0.11.
  - A mixture of slow and fast linear modes could also produce such a tail. The Markov test in §2.3 separates the two,
    and it points to memory beyond z_t.

### 2.3 (c) X3 on the residual vs the state

Ranges are over the 5 seeds at 2.5B. 5B and 10B fall in or at the edge of these ranges.

| Measure | fit on | L4 | L12 | L20 | L24 | L28 |
|---|---|---|---|---|---|---|
| ρ(A₁ − I) | z | 0.092–0.102 | 0.185–0.241 | 0.284–0.291 | 0.267–0.272 | 0.235–0.237 |
| | e | 0.092–0.102 | 0.182–0.238 | 0.278–0.286 | 0.262–0.264 | 0.229–0.231 |
| ρ(A₁) | z | 0.54–0.55 | 0.42–0.47 | 0.31–0.35 | 0.26–0.27 | 0.23 |
| | e | 0.65–0.66 | 0.48–0.51 | 0.35–0.38 | 0.31–0.32 | 0.30 |
| ‖A₂ − A₁²‖/‖A₂‖ | z | 0.54–0.59 | 0.31–0.37 | 0.22–0.24 | 0.22–0.23 | 0.25 |
| | e | 0.63–0.69 | 0.33–0.41 | 0.25–0.26 | 0.28 | 0.31–0.32 |
| ‖A₈ − A₁⁸‖/‖A₈‖ | z | 0.93–0.98 | 0.80–0.85 | 0.72–0.75 | 0.75–0.76 | 0.79 |
| | e | 0.99–1.00 | 0.83–0.90 | 0.78–0.81 | 0.86–0.87 | 0.90 |

- ρ(A₁ − I) barely changes when μ_doc is removed (0 to −0.008).
- ρ(A₁) rises by 0.04–0.11, so the residual dynamics is slightly more rotational. It stays in the symmetric band at
  layers 12–28 (≤ 0.51).
  - At layer 4 the residual's ρ(A₁) of 0.65–0.66 is near the untrained model's 0.67–0.69. A₁ is weak there (largest
    |λ| 0.42–0.55), so this is the weak-predictability case of EJ §5, not rotation.
- Markov inconsistency rises at every layer and horizon: the residual is less first-order Markov than the state.

### 2.4 (d) Eigenvalue populations (`A1_eigen_split_s0_2.5B_d.png`, `A1_eigen_split_s0_10B_d.png`)

Counts are of 256. Ranges are over the 5 seeds at 2.5B.

| Layer | real, z | real, e | complex, z | complex, e | largest real \|λ\|, z | e | median complex \|λ\|, z | e |
|---|---|---|---|---|---|---|---|---|
| 4 | 218–230 | 210–222 | 26–38 | 34–46 | 0.65–0.78 | 0.42–0.55 | 0.10–0.13 | 0.10–0.11 |
| 12 | 144–176 | 138–168 | 80–112 | 88–118 | 0.88–0.91 | 0.83–0.86 | 0.22–0.29 | 0.19–0.28 |
| 20 | 132–140 | 128–138 | 116–124 | 118–128 | 0.92–0.93 | 0.87–0.90 | 0.37–0.42 | 0.36–0.40 |
| 24 | 156–162 | 146–156 | 94–100 | 100–110 | 0.92–0.93 | 0.84–0.86 | 0.38–0.39 | 0.36–0.38 |
| 28 | 178–182 | 166–174 | 74–78 | 82–90 | 0.93 | 0.82 | 0.34–0.37 | 0.32–0.34 |

- The median real |λ| also drops, from 0.66–0.67 to 0.54–0.56 at layer 24.
- No eigenvalue of the residual dynamics exceeds 0.9 in any trained model at any layer (maximum 0.898, `s0_10B_d`
  layer 16).
  - E1 found 0–4 persistent modes (|λ| > 0.9) of 256 on z. N7 shows they are the document mean.
- The real/complex split itself is nearly unchanged.
- The untrained model: 244–252 real and 4–12 complex eigenvalues, all with |λ| ≤ 0.30.
- The counts are sensitive to the |Im λ| = 0.05 threshold. The HF-path refit of `s0_10B_d` (§7), identical to 4
  decimals on every other N7 number, gives 90 / 70 complex eigenvalues at layers 24 / 28 instead of 94 / 72.

### 2.5 (e) Lookahead on residual targets

Ridge R² on 500 test documents, positions t ≥ 32. The table pools layers 20–28 over the 5 seeds at 2.5B.

| Horizon k | from z_t | from m_t | from [z_t; m_t] | gain of z_t over m_t | γ chosen |
|---|---|---|---|---|---|
| 1 | 0.19–0.25 | 0.18–0.23 | 0.20–0.26 | **+0.021 to +0.027** | 0.5 |
| 4 | 0.047–0.056 | 0.051–0.062 | 0.053–0.064 | +0.001 to +0.002 | 0.5 |
| 8 | 0.018–0.025 | 0.022–0.029 | 0.023–0.029 | 0.000 to +0.0015 | 0.5–0.8 |
| 16 | 0.007–0.010 | 0.009–0.013 | 0.009–0.013 | \|gain\| ≤ 0.0002 | 0.8 |

- Residual targets are hard to predict linearly beyond one token: R² ≤ 0.06 at k = 4 and ≤ 0.03 at k = 8.
- The chosen γ is short (0.5 averages about 2 tokens), so at k ≤ 4 the baseline is a smoothed recent state, not a
  slow summary. It still beats z_t alone at k ≥ 4.
- 5B and 10B equal 2.5B within 0.001 (layer 24, k = 1: 0.0245 and 0.0247 vs 0.024–0.025). Training does not deepen
  lookahead.
- The untrained model: R² ≤ 0.006 at k = 1 and ≈ 0 beyond.

### 2.6 S-d: document source from the slow and fast parts (added to N7 before it ran)

The target is the source (FineWeb-Edu vs Cosmopedia). Logistic probes give test accuracy on 500 documents; chance is
0.5. Ranges cover layers 16–28 and the 5 seeds at 2.5B.

| Representation | position 8 | 32 | 128 | 511 | untrained (same layers) |
|---|---|---|---|---|---|
| μ_doc (one vector per document) | 0.998–1.000 | — | — | — | 0.92–0.95 |
| m_t (causal, γ 0.95) | 0.99–1.00 | 0.99–1.00 | 0.99–1.00 | 0.99–1.00 | 0.91–0.92 → 0.76–0.80 |
| e_t = z_t − μ_doc | 0.92–0.97 | 0.80–0.90 | 0.60–0.69 | 0.65–0.80 | 0.61–0.63 → 0.46–0.48 |
| z_t | 0.93–0.99 | 0.95–0.98 | 0.93–0.98 | 0.94–0.97 | 0.65 → 0.52–0.55 |

- Source identity sits in the slow component. The causal running mean decodes it at ≥ 0.99 from position 8 on.
- The residual carries it at the start (0.92–0.97 at position 8) and little in mid-document (0.60–0.69 at 128).
  - A likely reason, not tested: at position 8 the state has not yet converged to μ_doc, so e_8 still contains
    μ_doc's source-specific part.
  - The rise again at position 511 (0.65–0.80) is unexplained.
- The untrained model decodes the source from μ_doc at 0.92–0.95, so source identity is partly a token-statistics
  property. It does not by itself show learned context.
- Replicated across the 5 seeds and at 5B / 10B. Not measured in N10.

### 2.7 Verdict on the roadmap's predictions

| Prediction | Result | Status |
|---|---|---|
| Context share rises with depth | 0.03 → 0.18 (L4 → L28) in every trained model; all 7 N10 models | **holds**, replicated |
| Residual decorrelates within ~2–4 tokens | below 1/e by 1.0–1.3 tokens, but 0.18–0.19 at lag 4 and below 0.1 only at 9–11 tokens | **partly**: fast initial drop, long tail |
| Residual is closer to first-order Markov | inconsistency at k = 8 rises: 0.75–0.79 → 0.86–0.90 (L24–28) | **fails**, replicated |
| Residual carries the complex eigenvalues | complex count −2 to +16 (mostly up), moduli unchanged | **holds** |
| Slow real eigenvalues vanish in the residual | real count falls by 0–16 of 256; only the near-persistent tail (\|λ\| > 0.9) vanishes | **fails** as stated |
| L28 share rises from 2.5B to 10B | 0.177 → 0.185 → 0.192 | holds, **single-model** (seed 0) |

## 3. N8: document-opening anchoring (`A1_opening_anchoring.png`)

**Design** (D-051):
- 500 probe_id documents (eval half) and 300 probe_ood documents.
- The donor is another document of the same set.
- Perturbations: positions 0–15 / 0–31 (opening) or 200–215 / 200–231 (middle) are replaced by the donor's tokens at
  the same positions.
- Measurement at positions 300–511 against the unperturbed run.
- Values are means over documents.

| Measure | Span | 2.5B, id | 10B, id | 2.5B, ood | 10B, ood |
|---|---|---|---|---|---|
| cosine distance at layer 28 (×10⁻³) | open16 / mid16 | 1.84 / 1.76 | 1.53 / 1.18 | 1.23 / 1.56 | 0.84 / 0.98 |
| | open32 / mid32 | 3.15 / 3.13 | 2.48 / 2.04 | 2.15 / 2.71 | 1.40 / 1.65 |
| relative change of m₅₁₁ (layer 24, R4, γ 0.95) | open16 / mid16 | 0.079 / 0.053 | 0.072 / 0.049 | 0.065 / 0.059 | 0.061 / 0.056 |
| | open32 / mid32 | 0.105 / 0.074 | 0.095 / 0.067 | 0.091 / 0.082 | 0.081 / 0.077 |
| \|ΔNLL\| (nats/token) | open16 / mid16 | 0.088 / 0.079 | 0.093 / 0.083 | 0.080 / 0.085 | 0.083 / 0.086 |
| | open32 / mid32 | 0.123 / 0.116 | 0.128 / 0.120 | 0.111 / 0.127 | 0.113 / 0.128 |
| mean ΔNLL (nats/token) | open16 / mid16 | +0.012 / +0.012 | +0.013 / +0.013 | +0.012 / +0.010 | +0.012 / +0.011 |
| | open32 / mid32 | +0.022 / +0.023 | +0.025 / +0.026 | +0.019 / +0.023 | +0.019 / +0.024 |

- The cosine distance is computed on raw states. These share one dominant mean direction (E1 §0 item 1), so its
  absolute size is compressed; the ratios are the informative part.
- m₅₁₁ (γ = 0.95) weights the last ~60 positions (e-folding 20 tokens), so its change measures how much the states
  near position 511 moved.

**Opening/middle ratios** (16-token spans; 32-token spans in brackets):
- layer-28 cosine distance: 1.04 [1.01] and 1.30 [1.22] on probe_id (2.5B, 10B); 0.79 [0.79] and 0.86 [0.85] on
  probe_ood.
- m₅₁₁: 1.49 [1.42] and 1.47 [1.41] on probe_id; 1.11 [1.11] and 1.08 [1.06] on probe_ood.
- |ΔNLL|: 1.11–1.12 [1.06] on probe_id; 0.94–0.96 [0.87–0.89] on probe_ood.

**Uncertainty:**
- The outputs keep the mean and the 2.5 / 97.5 percentiles of per-document values, not the values themselves, so no
  paired test is possible.
- A rough unpaired standard error from that spread (normal approximation, in the JSON):
  - m₅₁₁ on probe_id: the opening excess is ≈ 12 SE, which is clear;
  - m₅₁₁ on probe_ood: 1.9–3.4 SE;
  - layer-28 cosine on probe_ood: the opening is *smaller* by 2.8–4.4 SE;
  - layer-28 cosine on probe_id: 2.5B is within noise (≤ 0.8 SE), 10B larger by 4–5 SE.

**Attention from 300–511 onto 0–31** (unperturbed run, attention probabilities). Uniform causal attention would put
0.081 there.
- Head mean per layer, relative to uniform (2 checkpoints × 2 sets):

  | L4 | L8 | L12 | L16 | L20 | L24 | L28 |
  |---|---|---|---|---|---|---|
  | 0.42–0.67 | 0.58–0.64 | 0.67–0.72 | 0.83–0.91 | 0.88–0.97 | 0.97–1.36 | 0.58–0.65 |

- The largest single head is 1.5–1.8× uniform, and no head exceeds 2×.
- Per-head values stay in `analysis_cache/` (not in git): they are close to the R1 "sink" ground truth.

**Reading:**
- The late states do not depend on the opening in a special way. A 16- or 32-token span at the start moves them about
  as much as the same span at 200, which is 200 tokens closer to the window.
- The loss cost of losing that context is the same at both places (mean ΔNLL for 16 tokens: +0.012 to +0.013
  nats/token at the opening vs +0.010 to +0.013 in the middle).
- Two readings remain open, because D-051's control separates them only partly:
  - the slow context integrates the whole document with little fading over 85–285 tokens;
  - or the start has a special role that is offset by its larger distance.
- The probe_id excess in m₅₁₁ (1.4–1.5×) appears in every N10 model (1.16–1.51×, §5.4), so it is a property of the
  probe_id documents, not of our model. One possibility: openings carry the source/genre, and the donor comes from
  the other source half the time.
- No attention concentration on the opening (head means ≤ 1.4× uniform, no head above 1.9×).
- **Seed 0 only** for our architecture (2.5B and 10B tokens). The pattern is replicated in kind by all 5 external
  models (§5.4).

## 4. N9: threshold-free X5 summary

Curves are the stored normalized means I(k)/I(0) on k ∈ {0, 1, 2, 4, …, 256}. They pool 64 probe_id / 32 probe_ood
documents × 3 targets (positions 256 / 384 / 511), with Hutchinson R = 8. Formulas:
- mean distance = Σ k·I / Σ I;
- area = the mean of I over k ≥ 1. It exceeds 1 when earlier tokens outweigh the current one (I(1) ≈ 2.2 at
  layer 28 of `s0_10B_d`).
- plateau: |I − 0.5| < 0.1 at ≥ 2 consecutive grid points;
- far uptick = max(I(128), I(256)) / min I(16–64).

### 4.1 Mean influence distance (tokens) and the decay-localization claim

| Checkpoint | phase | L20, id | L24, id | L28, id | L20, ood | L24, ood | L28, ood | L28 half-distance (old), id / ood |
|---|---|---|---|---|---|---|---|---|
| `s0_init` | — | 0.73 | 0.75 | 0.76 | 0.74 | 0.77 | 0.78 | 0.4 / 0.4 |
| `s0_2.0B_s` | stable | 3.16 | 4.15 | 5.00 | 2.59 | 3.67 | 4.02 | 3.4 / 12.1 |
| `s0_4.0B_s` | stable | 3.22 | 3.99 | 4.31 | 2.96 | 3.76 | 4.24 | 23.8 / 13.1 |
| `s0_8.0B_s` | stable | 2.96 | 4.01 | 4.71 | 2.73 | 3.38 | 3.72 | 9.3 / 4.0 |
| `s0_2.5B_d` | decayed | 3.22 | 3.89 | 4.64 | 2.77 | 3.50 | 3.85 | 3.6 / 3.9 |
| `s0_5B_d` | decayed | 3.14 | 4.14 | 4.82 | 2.95 | 3.77 | 4.34 | 4.0 / 13.9 |
| `s0_10B_d` | decayed | 2.77 | 3.92 | 4.48 | 2.45 | 3.18 | 3.50 | 3.9 / 3.5 |

- **The claim does not hold.** Stable and decayed checkpoints overlap at every late layer on both sets. For example,
  layer 28 is 4.3–5.0 (stable) vs 4.5–4.8 (decayed) on probe_id, and 3.7–4.2 vs 3.5–4.3 on probe_ood.
- The threshold-based half-distance, which produced the claim, jumps between 3.4 and 24 tokens across checkpoints on
  both sets. The curve hovers near 0.5 over several grid points: the plateau flag is set at layer 28 in 5 of the 6
  trained checkpoints on probe_id.
- Mean distance grows with depth (layer 12: 0.9–1.4; layer 20: 2.5–3.2; layer 28: 3.5–5.0) and is 0.5–0.8 in the
  untrained model.
- Area at layer 28 (probe_id) is 0.51–1.09 trained and 0.02 untrained, with no stable/decayed pattern.
- **Single-model by construction:** only seed 0 has stable-phase checkpoints.
- Noise: two independent X5 runs of the same model and documents differ by up to 11% (probe_id) and 24% (probe_ood)
  in mean distance (§7). The differences in this table are within that.

### 4.2 The far-distance uptick (`A1_cross_model_far_uptick.png`)

**Size and layers** (pooled curves):
- probe_id: ratio > 1 at 19–28 of the 28 layers in every trained checkpoint, from layer 4–8 on (from layer 1 at 5B,
  8B and 10B).
  - layer 28: 1.2–5.3 (`s0_4.0B_s` 1.16, `s0_10B_d` 4.56, `s0_8.0B_s` 5.34);
  - layers 20–28: 1.1–6.2.
- **probe_ood: no uptick.** The ratio is < 1 at every layer ≥ 4 in every seed-0 checkpoint (layer 28: 0.38–0.56).
  Only layers 1–3 exceed 1: `s0_4.0B_s` layer 2 (1.17), and `s0_8.0B_s` / `s0_10B_d` (up to 1.47 / 2.05).
- The untrained model: 0.35 everywhere.

**Per target** (`s0_10B_d`, probe_id, 64 documents per target). Each entry is I(k)/min I(16–64); the source position
is the target minus k.

| Layer | t 256, k 128 (pos 128) | t 256, k 256 (**pos 0**) | t 384, k 128 (pos 256) | t 384, k 256 (pos 128) | t 511, k 128 (pos 383) | t 511, k 256 (pos 255) |
|---|---|---|---|---|---|---|
| 4 | 0.7 | **4.2** | 1.2 | 0.5 | 0.5 | 0.3 |
| 12 | 1.3 | **4.9** | 0.5 | 0.4 | 1.6 | 0.4 |
| 20 | 2.1 | **4.9** | 0.5 | 0.7 | 0.9 | 2.2 |
| 24 | 7.3 | **7.7** | 0.6 | 0.9 | 0.8 | 1.5 |
| 28 | 6.1 | **10.3** | 0.5 | 1.4 | 0.9 | 1.4 |

- **The uptick tracks the document start.** Influence from the first token (target 256, k = 256) is 4–13× the 16–64
  minimum at every layer from 4 on. At the same lag from targets 384 and 511 it is 0.3–2.2×.
- At layers 24–28, position 128 also has elevated influence on target 256 (6–8×), but not on target 384 (0.9–1.6×).
  So the effect depends on the target being near the start, not only on the source position. A pure first-token
  explanation does not cover this part.
- On probe_ood the first-token effect is weak (1.4–2.0× at layers 8–20, 0.8–1.0 at 22–28) and absent elsewhere.
- The per-target run reproduces the pooled `influence.json` curves (layer 28 mean distance 4.476 in `influence.json`
  vs 4.477, probe_id). BF16 vs FP32: max relative difference 4.3% on 4 documents (the 5% rule passes).
- The per-target recompute is single-model (`s0_10B_d`). N10 repeats it for 7 models (§5.3): the first-token uptick
  is there in all of them on probe_id, and in all but ours on probe_ood.

## 5. N10: cross-model replication

### 5.1 Models, versions, licenses, documents

| Model | Repository @ revision | License | Layers (type) | d | Documents kept, id / ood |
|---|---|---|---|---|---|
| ours, 2.5B tokens | `s0_2.5B_d` export (Qwen3_5ForCausalLM layout) | own | 28 (21 Gated DeltaNet, 7 gated attention) | 1,024 | 2,000 / 1,000 |
| ours, 10B tokens | `s0_10B_d` export | own | same | 1,024 | 2,000 / 1,000 |
| SmolLM2-135M | HuggingFaceTB/SmolLM2-135M @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | Apache-2.0 | 30 (attention, 9 heads, 3 KV) | 576 | 2,000 / 1,000 |
| SmolLM2-360M | HuggingFaceTB/SmolLM2-360M @ `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | Apache-2.0 | 32 (attention, 15 / 5) | 960 | 2,000 / 1,000 |
| SmolLM2-1.7B | HuggingFaceTB/SmolLM2-1.7B @ `effd688a12921b4cc83e3312b6feb579f70f9c71` | Apache-2.0 | 24 (attention, 32 / 32) | 2,048 | 2,000 / 1,000 |
| Qwen3.5-0.8B-Base | Qwen/Qwen3.5-0.8B-Base @ `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` | Apache-2.0 | 24 (18 Gated DeltaNet, 6 gated attention) | 1,024 | 1,969 / 971 |
| Qwen3.5-2B-Base | Qwen/Qwen3.5-2B-Base @ `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` | Apache-2.0 | 24 (18 / 6) | 2,048 | 1,969 / 971 |

**Sources and processing:**
- Licenses and revisions come from `data/external/download_log.jsonl`, written by `scripts/download_n10.py`. The model
  cards say the same.
- Qwen3.5 checkpoints are multimodal; only the text tower is used.
- SmolLM2 shares our tokenizer, so it sees E1's exact 512 tokens. Qwen3.5 re-tokenizes each document and keeps the
  first 512 tokens; shorter documents are dropped.
- Layers are chosen by relative depth 0.25 / 0.5 / 0.6 / 0.75 / 0.86 / 1.0. Depth 0 (embedding output) is skipped.
- probe_ood is primary.

**Check of the HF path** (`check.json`, `ours_2.5B_d`, 4 documents): the cosine to our own model code is ≥ 0.99998
at every layer, and the NLL is 2.4705 vs 2.4706 nats/token.

### 5.2 N7, X3 and X2 across models (probe_ood; `A1_cross_model_{variance_share,rho,eigen_split,markov,lookahead}.png`)

Last layer (relative depth 1.0):

| Model | μ_doc share | autocorr. lag 1 / 8 | τ(0.1) | ρ(A₁ − I) | ρ(A₁) | Markov k=8, z → e | complex z / e | largest real \|λ\|, z → e | lookahead gain: e, k=1 | z, k=8 |
|---|---|---|---|---|---|---|---|---|---|---|
| ours, 2.5B | 0.203 | 0.39 / 0.108 | 9.2 | 0.256 | 0.263 | 0.78 → 0.91 | 70 / 82 | 0.98 → 0.77 | 0.021 | 0.0043 |
| ours, 10B | 0.207 | 0.39 / 0.111 | 9.5 | 0.257 | 0.260 | 0.77 → 0.91 | 72 / 78 | 0.98 → 0.78 | 0.021 | 0.0043 |
| SmolLM2-135M | 0.211 | 0.35 / 0.100 | 8.1 | 0.219 | 0.244 | 0.78 → 0.91 | 54 / 54 | 0.97 → 0.79 | 0.018 | 0.0025 |
| SmolLM2-360M | 0.225 | 0.36 / 0.106 | 8.9 | 0.229 | 0.239 | 0.77 → 0.91 | 48 / 56 | 0.98 → 0.80 | 0.019 | 0.0029 |
| SmolLM2-1.7B | 0.242 | 0.37 / 0.112 | 9.8 | 0.241 | 0.237 | 0.75 → 0.90 | 44 / 52 | 0.98 → 0.81 | 0.020 | 0.0034 |
| Qwen3.5-0.8B | 0.216 | 0.42 / 0.111 | 9.5 | 0.265 | 0.249 | 0.69 → 0.85 | 62 / 68 | 0.98 → 0.83 | 0.029 | 0.0045 |
| Qwen3.5-2B | 0.240 | 0.43 / 0.122 | 11.1 | 0.284 | 0.247 | 0.65 → 0.82 | 68 / 68 | 0.99 → 0.84 | 0.034 | 0.0055 |

"Lookahead gain" is the R² gain of [z_t; m_t] over m_t for target e_{t+1} (residual) and z_{t+8} (raw, the X2-type
measure).

- **The μ_doc share rises with depth in every model**: 0.02–0.06 at depth 0.25, 0.04–0.08 at 0.5, 0.20–0.24 at
  1.0.
  - Within each family it is larger in the larger model at the last layer (SmolLM2 0.211 → 0.225 → 0.242, Qwen3.5
    0.216 → 0.240).
  - No model is context-dominated in these coordinates.
- **Residual autocorrelation**: the same long tail everywhere (lag 8: 0.100–0.122; below 0.1 at 8–11 tokens).
- **Symmetric late dynamics**: ρ(A₁) = 0.24–0.26 and ρ(A₁ − I) = 0.22–0.28 at the last layer in all 7 models. The
  depth profiles are similar too (ρ(A₁) falls from 0.40–0.58 at depth 0.25). No model reaches EJ's "rotational" bar
  of 0.6.
- **Eigenvalue split**: complex eigenvalues are 17–28% of A₁'s at the last layer (z). Removing μ_doc keeps or raises
  their count and cuts the largest real |λ| from 0.97–0.99 to 0.77–0.84.
  - At depth 0.5–0.75 the external models keep near-persistent residual modes (largest real |λ| on e 0.90–0.95 for
    SmolLM2-360M / 1.7B and Qwen3.5); ours drop to 0.84–0.86.
- **Markov**: the residual is less first-order Markov than the state in every model (k = 8, last layer: z 0.65–0.78,
  e 0.82–0.91).
  - The hybrids (Qwen3.5 and ours) are not alike here: Qwen3.5's state is the most Markov (0.65–0.69); ours is like
    SmolLM2's (0.77–0.78 vs 0.75–0.78).
- **Lookahead and model size** (roadmap question):
  - Residual target, k = 1: the gain grows within each family. At the last layer SmolLM2 goes 0.018 → 0.019 → 0.020
    and Qwen3.5 0.029 → 0.034; at depth 0.86, 0.021 → 0.024 → 0.026 and 0.030 → 0.037.
  - Ours: 0.021–0.024, unchanged from 2.5B to 10B tokens.
  - Residual targets at k ≥ 4: ≤ 0.002 in every model on probe_ood (≤ 0.003 on probe_id), ≈ 0 at k = 8.
  - Raw target z_{t+8} ([z; m] − m, the X2 increment): 0.0025–0.0055, weakly larger in the larger model of each family
    (SmolLM2 0.0025 → 0.0034, Qwen3.5 0.0045 → 0.0055).
  - No CIs. The residual k = 1 gain varies by 0.001–0.002 across the 2.5B seeds at layers 20–28, which sets the
    noise scale.
- probe_id gives the same picture (last-layer μ_doc share 0.18–0.22, ρ(A₁) 0.20–0.23; JSON).

### 5.3 X5 across models (`A1_cross_model_influence_distance.png`, `A1_cross_model_far_uptick.png`)

| Model | mean distance, last layer, ood / id (tokens) | depth 0.86, ood | uptick at first token (t 256, k 256), ood / id | t 384 and t 511, k 256, ood |
|---|---|---|---|---|
| ours, 2.5B | 3.05 / 4.82 | 2.70 | 0.8 / 7.2 | 0.75, 0.07 |
| ours, 10B | 3.25 / 4.98 | 2.96 | 1.0 / 11.3 | 0.70, 0.13 |
| SmolLM2-135M | 5.21 / 6.42 | 4.07 | 6.7 / 5.0 | 0.15, 0.31 |
| SmolLM2-360M | 10.76 / 8.72 | 8.42 | 15.6 / 17.7 | 0.67, 1.75 |
| SmolLM2-1.7B | 14.44 / 10.45 | 10.78 | 7.6 / 21.7 | 0.51, 0.36 |
| Qwen3.5-0.8B | 4.94 / 6.37 | 3.08 | 8.7 / 13.7 | 0.51, 0.54 |
| Qwen3.5-2B | 6.61 / 8.34 | 4.51 | 4.4 / 16.6 | 0.47, 1.40 |

- **Influence distance grows with model size** within each family, on both sets (SmolLM2 5.2 → 10.8 → 14.4 tokens on
  probe_ood; Qwen3.5 4.9 → 6.6). Ours is the most local (3.1–3.3 on probe_ood). Training from 2.5B to 10B tokens
  barely changes it.
- **The first-token uptick replicates**: 4.4–21.7× for target 256 in every external model on both sets, and in ours
  on probe_id. Ours shows none on probe_ood (0.8–1.0). For targets 384 and 511 the k = 256 point is 0.07–2.6×.
  - In SmolLM2 this fits its attention sinks (§5.4). Qwen3.5 has no strong sinks and still shows it.
- Noise floor: two runs of our models (E1 path vs HF path, different Hutchinson probes) differ by up to 24% in mean
  distance on probe_ood (§7). The model ordering above is larger than that, except within ±25% pairs (for example,
  ours vs Qwen3.5-0.8B on probe_ood at depth 0.86).

### 5.4 N8 across models (`A1_cross_model_anchoring.png`, `A1_cross_model_attention_opening.png`)

| Model | opening/middle, cosine at last layer, ood / id | m₅₁₁, ood / id | \|ΔNLL\|, ood / id | attention on 0–31, head mean / largest head (× uniform, ood) | heads > 2× uniform |
|---|---|---|---|---|---|
| ours, 2.5B | 0.79 / 1.04 | 1.11 / 1.49 | 0.94 / 1.12 | 0.73 / 1.47 | 0 of 56 |
| ours, 10B | 0.86 / 1.30 | 1.08 / 1.47 | 0.97 / 1.12 | 0.76 / 1.55 | 0 of 56 |
| SmolLM2-135M | 0.71 / 0.68 | 1.14 / 1.23 | 0.91 / 0.94 | 4.90 / 12.4 | 85% of 270 |
| SmolLM2-360M | 0.81 / 0.81 | 1.15 / 1.24 | 0.99 / 0.98 | 5.67 / 12.4 | 88% of 480 |
| SmolLM2-1.7B | 0.54 / 0.68 | 0.94 / 1.16 | 0.93 / 0.98 | 6.22 / 12.4 | 91% of 768 |
| Qwen3.5-0.8B | 1.00 / 0.93 | 1.25 / 1.39 | 1.03 / 1.07 | 1.14 / 3.5 | 4 of 48 |
| Qwen3.5-2B | 0.92 / 0.94 | 1.19 / 1.51 | 1.02 / 1.13 | 1.16 / 3.1 | 4 of 48 |

(16-token spans. m₅₁₁ is at depth 0.86, cosine at depth 1.0.)

- **In no model does the opening dominate.** The opening/middle ratios are 0.54–1.30 (cosine), 0.94–1.51 (m₅₁₁) and
  0.91–1.13 (|ΔNLL|).
- The probe_id excess in m₅₁₁ appears in all 7 models, so it is a data property.
- **Attention sinks:**
  - SmolLM2 puts 4.9–6.2× uniform attention on positions 0–31, averaged over all heads.
  - Its largest heads put all their attention there (12.4× uniform = mass 1.0).
  - Ours (≤ 1.8×) and Qwen3.5 (≤ 3.6×, 4 heads of 48 above 2×) do not. Both use gated attention.
- Even SmolLM2, with nearly all attention on the opening, shows no larger late-state change from replacing the
  opening than from replacing the middle (cosine ratio 0.54–0.81). Attention mass on the opening is not the same as
  dependence on it.

### 5.5 X4 for the hybrids (`A1_cross_model_retention.png`)

**Measure:** the key-side half-life n½ per Gated DeltaNet head (writes at t₀ ∈ {16, 64, 128}, censored at 512),
200 probe_id + 100 probe_ood documents. Per-layer medians over heads only, for the R1 reason in §3.

**Kernel check:** the naive FP32 recurrence driven by the captured gates reproduces the HF kernel output within 0.39%
(ours), 0.42% (Qwen3.5-0.8B) and 0.42% (Qwen3.5-2B), maximum relative error. The gate formulas match ours (D-050).

**Results:**
- Most Gated DeltaNet layers have short memories in all three hybrids: head-median n½ of 1–24 tokens.
  - Exceptions: ours at layers 5, 15 and 17 (37–59 tokens); Qwen3.5 at layer 1 (50–67 tokens).
- **Overwriting, not decay, sets the span, in Qwen3.5 as in ours.** The decay alone would keep writes far longer in
  many layers:
  - Qwen3.5-0.8B, layers 19 and 21: n½ 1 token vs decay-only 98–143;
  - Qwen3.5-2B, layer 13: 14.5–16.5 vs 198–268;
  - ours, layer 17: 55–59 vs 340–384.
- Censoring at 512 tokens: ≤ 1.9% of writes.
- The ours (10B) numbers reproduce E1's X4 for `s0_10B_d` (layers 5 / 15 / 17: 37–59 tokens; layer 26: 4 vs
  decay-only 362 on probe_id).

### 5.6 The roadmap's questions

| Question | Answer |
|---|---|
| Does slow-context dominance hold across scale and architecture? | **The rise with depth holds** in all 7 models. **Dominance does not**: the μ_doc share at the last layer is 0.20–0.24 (probe_ood) in R4. |
| Does the eigenvalue split hold? | **Yes.** Complex eigenvalues are 17–28% at the last layer and up to 52% at depth 0.6. Removing μ_doc removes the near-persistent real modes in every model. |
| Are late dynamics symmetric? | **Yes.** ρ(A₁) 0.24–0.26 and ρ(A₁ − I) 0.22–0.28 at the last layer, in all 7. |
| Does genuine lookahead grow with model size? | **At k = 1, modestly** (residual target, last layer: +14% across SmolLM2 135M → 1.7B, +15% across Qwen3.5 0.8B → 2B). **At k ≥ 4, no:** ≤ 0.002 R² (probe_ood) in every model up to 2B. The X2-type raw increment at k = 8 is 0.0025–0.0055, weakly larger in larger models. |

### 5.7 Contamination note

- probe_id is drawn from FineWeb-Edu and Cosmopedia, which are in SmolLM2's training corpus. SmolLM2 may have seen
  these exact documents, so its probe_id numbers may be optimistic.
- probe_ood is a newer crawl and the primary set for cross-model claims. Every cross-model statement above holds on
  probe_ood. Where probe_id differs (the far uptick for ours, the m₅₁₁ excess), both are given.
- We have no document-level information on Qwen3.5's training data, so overlap with either set cannot be ruled out.

## 6. Replication status (roadmap §6: single-model until confirmed)

| Finding | Seeds (2.5B) | Our scales | N10 models | Label |
|---|---|---|---|---|
| μ_doc share rises with depth; 0.18–0.24 at the last layer | 5 of 5 | 2.5B / 5B / 10B | 7 of 7 | replicated |
| Layer-28 share rises from 2.5B to 10B tokens | — | seed 0 only | (0.203 → 0.207, same checkpoints) | **single-model** |
| Residual autocorrelation: fast drop, tail to 9–11 tokens | 5 of 5 | yes | 7 of 7 | replicated |
| Residual less Markov than the state | 5 of 5 | yes | 7 of 7 | replicated |
| Near-persistent modes vanish in e; split stays | 5 of 5 | yes | 7 of 7 (last layer) | replicated |
| Lookahead beyond the running mean only at k = 1 | 5 of 5 | yes | 7 of 7 | replicated |
| Source identity in the slow part (S-d) | 5 of 5 | yes | not measured | replicated across seeds only |
| Opening ≈ middle for late-state change (N8) | seed 0 only | 2.5B, 10B | 5 of 5 external | replicated across models; single seed for ours |
| No attention concentration on the opening in ours | seed 0 only | 2.5B, 10B | Qwen3.5 similar, SmolLM2 not | **single-model** for our architecture |
| Decay does not localize influence (N9) | — | seed 0 only | — | **single-model** (only seed 0 has stable checkpoints) |
| Far uptick = first-token effect, probe_id | — | `s0_10B_d` per target | 7 of 7 (probe_id) | replicated |
| No far uptick on probe_ood in ours | — | 7 seed-0 checkpoints | ours only; all external models show it | **single-model** (seed 0) |
| Influence distance grows with model size | — | — | 2 of 2 families | replicated across families |

## 7. Consistency checks and noise floors (`checks` in the JSON)

- **N7, HF path vs E1 path** (our two models, probe_id, layers 24 and 28): the μ_doc share, autocorrelation, ρ,
  Markov and lookahead agree to 4 decimals. Complex counts differ by 2–4 (§2.4).
- **N8, HF path vs E1 path:** m₅₁₁ and layer-28 cosine agree to 4 decimals (same documents and donors).
- **X5:**
  - Rerunning the E1 path on `s0_10B_d` with the same probe seeds reproduces mean distances to 0.1%.
  - The HF path with different probe seeds differs by up to 11% (probe_id, 64 documents) and 24% (probe_ood,
    32 documents) at layers 14–28 (`ours_2.5B_d`). This is the practical noise floor of X5 summaries.
- **Provenance flags:**
  - Most N10 outputs carry `dirty: true`. The only uncommitted change at their commit (42d49ef) was one untracked
    report file (`reports/e2_lambda_calibration/…json`), which `git status --porcelain` counts.
  - No analysis source file changed between the provenance commits of the N7, N8, N9 and N10 outputs (3a764bc,
    6c570c6, fb03b8e, f8ce5dd, e54ef17, 42d49ef).

## 8. Limitations and gaps

- **Coordinates:** every N7 / N10 number is in R4 (whitened PCA-256), which weights the 256 directions equally. The
  μ_doc share in unwhitened coordinates was not measured. It is probably larger: E1's within-document cosine of
  0.41–0.46 (across-document ≤ 0.004) suggests so.
- **Linear only:** A_k, the lookahead ridge and the S-d probes are linear. A nonlinear reader might find more
  lookahead.
- **N8:** no per-document values were stored, so there are no paired CIs (only the rough unpaired SE above). The
  opening control cannot separate distance from "being the start".
- **N9 / X5:** 32–64 documents and R = 8 probes give 10–25% noise in the summaries (§7). The per-target recompute on
  our own path covers `s0_10B_d` only; N10 covers the others on the HF path.
- **N10 gaps:**
  - X1 on the SmolLM2 intermediate checkpoints was not run (planned in D-050, never queued).
  - S-d was not run for the external models.
  - X4 was not run for `ours_2.5B_d` (not queued).
- **Seeds:** 5B and 10B, the stable-phase checkpoints and N8 exist for seed 0 only.

## 9. Provenance

- Inputs and the git commit of each are listed under `meta.inputs` in `reports/A1_metrics.json`, which is
  regenerated by `.venv/bin/python scripts/a1_report.py` (CPU, < 1 min, ~110 MB RSS). The script also writes every
  `reports/figures/A1_*.png`.
- Spark job logs: `runs/_spark_queue/{n7_*,n8_*,n9_influence_pt_s0_10B_d,n10_*}.log`. Every queued N7–N10 stage has
  a DONE marker. The one memguard kill, in the N10 smoke test, was requeued.
- `reports/A1_x5_summary.json` (probe_id only, 2026-12-04) is kept unchanged. The E1 report cites it, and
  `A1_metrics.json` supersedes it with both sets.

## Addendum 2026-12-05 13:40: corrections to the planning picture (planning agent's answers, D-062)

The planning agent's answers of 2026-12-05 list three working assumptions that A1 corrects. They are recorded here
and in `reports/E2_final.md`.
1. **"Late states are context-dominated" does not hold in whitened coordinates.**
   - The document mean is a large and growing minority of the state variance: 0.18 at layer 28 (5 seeds) and
     0.20–0.24 at the last layer in all 7 models.
   - In raw coordinates the document component looks larger: E1's within-document cosine of late states is 0.41–0.46,
     against ≤ 0.004 across documents.
   - Both views describe the same states. A plausible reading, not tested here, is that a few high-variance directions
     carry most of the raw cosine and lose that weight after whitening.
2. **The residual is not closer to first-order Markov, and the slow real eigenvalues do not vanish** (§2.7). Only the
   near-persistent tail (|λ| > 0.9) vanishes.
3. **The opening does not anchor context in our models** (§3).
   - The far-distance influence uptick is a first-token effect on probe_id.
   - It appears in all external models, which have attention sinks (SmolLM2 strongly).

**Consequence for E2** (`reports/E2_final.md` §3): lookahead beyond a running mean is one token deep in all 7 models,
so future-state auxiliaries at k ≥ 4 have no predictable signal to add.
