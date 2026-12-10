# Weight-spectrum audit: swe against TCELM (the planner's addendum 2026-12-09 evening §1; CPU, descriptive)

**Tool:** `tcelm.analysis.weight_spectra` (tag `weight-spectra-v1`, WeightWatcher 0.7.7, `reports/weights/README.md`).
**Inputs:** 19 models (exports; trunks without one were exported on a CPU first, bf16 like the others), 176 matrices
each (the 42 DeltaNet gate projections with M = 8 are skipped). Bm s0 (decayed and trunk) was added after its run;
see the addendum at the end. The tables below cover the first 19.
**Numbers:** `reports/weights/models/*.json`, `audit.json`, `neuron_pairs.json`.

## 1. Reading against §1.5

- **α < 2: swe has more, all in attention k / v.**

  | | matrices with α < 2 (mean per model) |
  |---|---|
  | swe decayed (A s0–s2, the control, B128, B64) | 5.0 (4–6) |
  | TCELM at 2.5B (s0–s4) | 2.6 (2–4) |
  | TCELM at 10B | 0 |

  - Almost all of them are attention value or key projections (512 × 1,024) in the 7 full-attention layers.
  - In swe they recur: v3, v7, v23 (or v27), k11 (or k15), k27. In TCELM: mainly v7, sometimes v3, v11, k15, k27.
  - The median α is lower too: 3.44–3.56 against 3.59–3.69 at 2.5B and 3.90 at 10B.
- **Correlation traps: no difference.** 0 or 1 per model in both programmes; where there is one, it is in the
  embedding (swe A s2, B128; TCELM s0 at 2.5B and 10B).
- **Near-duplicate cancelling MLP neuron pairs (§1.4): none in any model.** Among each layer's top-1% units by output
  norm, the largest input cosine is 0.48–0.78 (threshold 0.95), and the most negative output cosine is −0.38 to −0.72
  (threshold −0.9).
- **So, by §1.5's readings, a weak tilt toward "the learning rate is too high for this data".** It amounts to about
  2.4 more heavy-tailed attention matrices out of 176, with no extra traps.
  - **Confounds:** the two programmes differ in data, language, tokenizer and vocabulary (the embedding's α is 2.5 in
    swe against 3.7 in TCELM, a 128k against a 49k vocabulary), not only in how training went.
  - **Against this reading:** the spike investigation (`reports/swe/spike_sources.md`) traces the swe spikes to batch
    composition, namely large shares of `swedish_pd`. That explains the spike excess without the learning rate.
  - **My read:** this does not move the parked lower-LR A seed up.
- **The decay does not concentrate its change in the last layers.**

  | Pair | mean \|Δα\|, layers 0–8 | 9–18 | 19–27 |
  |---|---|---|---|
  | swe A s0 trunk → decayed | 0.11 | 0.15 | 0.10 |
  | swe A s1 | 0.10 | 0.11 | 0.10 |
  | swe A s2 | 0.17 | 0.26 | 0.12 |
  | swe B128 | 0.12 | 0.13 | 0.14 |
  | swe B64 | 0.12 | 0.35 | 0.26 |
  | TCELM s0, 2B trunk → 2.5B decayed | 0.37 | 0.28 | 0.11 |
  | TCELM s0, 8B trunk → 10B decayed | 0.31 | 0.29 | 0.27 |

  - The largest single changes are α-fit jumps in single k / v / up matrices (|Δα| up to 9–16). On 512 eigenvalues
    the power-law fit's xmin can move between two regimes, so these are fit fragility as much as weight change.
  - The embedding's α hardly moves under the decay (|Δα| ≤ 0.04).
- **A against B128 and B64:**
  - The overall statistics are within A's seed range: median 3.44 (B128) and 3.56 (B64) against 3.46–3.48.
  - The attention v / o medians differ (B128 v 3.6, o 4.4; A v 2.0–2.1, o 2.8–3.6). They rest on 7 matrices each and
    move by several units between a trunk and its decayed model (B64's v: 2.2 → 4.2), so they are not read.
- **Caveats (as the addendum notes):** α ≈ 2 as a boundary is a draft theory without LLM validation, and the DeltaNet
  projections (dn_qkv, dn_z, dn_out: α 2.8–3.5, no α < 2 anywhere) may not follow the attention / MLP pattern.

## 2. Tables (generated: `scripts/weight_audit.py table`)


| Model | matrices | α median | share α < 2 | share α > 6 | traps | matrices with traps |
|---|---|---|---|---|---|---|
| swe A s0 d | 176 | 3.455 | 0.028 | 0.023 | 0 | 0 |
| swe A s1 d | 176 | 3.473 | 0.023 | 0.034 | 0 | 0 |
| swe A s2 d | 176 | 3.476 | 0.034 | 0.023 | 1 | 1 |
| swe B128 s0 d | 176 | 3.443 | 0.028 | 0.023 | 1 | 1 |
| swe B64 s0 d | 176 | 3.560 | 0.028 | 0.034 | 0 | 0 |
| swe control d | 176 | 3.458 | 0.028 | 0.023 | 0 | 0 |
| swe A s0 trunk | 176 | 3.439 | 0.028 | 0.023 | 0 | 0 |
| swe A s1 trunk | 176 | 3.502 | 0.028 | 0.023 | 0 | 0 |
| swe A s2 trunk | 176 | 3.469 | 0.028 | 0.023 | 1 | 1 |
| swe B128 s0 trunk | 176 | 3.421 | 0.034 | 0.028 | 0 | 0 |
| swe B64 s0 trunk | 176 | 3.522 | 0.034 | 0.017 | 0 | 0 |
| TCELM s0 d2.5B | 176 | 3.691 | 0.011 | 0.045 | 1 | 1 |
| TCELM s1 d2.5B | 176 | 3.670 | 0.017 | 0.062 | 0 | 0 |
| TCELM s2 d2.5B | 176 | 3.585 | 0.023 | 0.057 | 0 | 0 |
| TCELM s3 d2.5B | 176 | 3.688 | 0.011 | 0.085 | 0 | 0 |
| TCELM s4 d2.5B | 176 | 3.650 | 0.011 | 0.057 | 0 | 0 |
| TCELM s0 trunk 2B | 176 | 3.715 | 0.017 | 0.051 | 1 | 1 |
| TCELM s0 trunk 8B | 176 | 3.944 | 0.000 | 0.108 | 1 | 1 |
| TCELM s0 d10B | 176 | 3.895 | 0.000 | 0.131 | 1 | 1 |

**α median by matrix type**

| Model | embed | q | k | v | o | dn_qkv | dn_z | dn_out | gate | up | down |
|---|---|---|---|---|---|---|---|---|---|---|---|
| swe A s0 d | 2.49 | 2.74 | 2.67 | 2.12 | 2.84 | 3.10 | 2.80 | 3.39 | 3.43 | 3.79 | 4.11 |
| swe A s1 d | 2.50 | 2.71 | 2.63 | 2.09 | 3.07 | 3.23 | 2.83 | 3.49 | 3.52 | 3.84 | 4.29 |
| swe A s2 d | 2.49 | 2.74 | 2.39 | 1.95 | 3.62 | 3.23 | 2.79 | 3.46 | 3.49 | 3.77 | 3.92 |
| swe B128 s0 d | 2.47 | 2.84 | 2.63 | 3.63 | 4.39 | 3.02 | 2.81 | 3.44 | 3.45 | 3.68 | 3.89 |
| swe B64 s0 d | 2.54 | 2.24 | 2.61 | 4.19 | 4.00 | 3.14 | 2.87 | 3.43 | 3.60 | 3.94 | 4.16 |
| swe control d | 2.51 | 2.30 | 2.62 | 2.16 | 2.88 | 3.16 | 2.80 | 3.46 | 3.48 | 3.87 | 4.00 |
| swe A s0 trunk | 2.47 | 2.73 | 2.66 | 2.11 | 2.81 | 3.17 | 2.78 | 3.43 | 3.47 | 3.76 | 4.02 |
| swe A s1 trunk | 2.47 | 2.70 | 2.66 | 2.04 | 3.03 | 3.11 | 2.82 | 3.60 | 3.57 | 3.84 | 4.16 |
| swe A s2 trunk | 2.46 | 2.71 | 2.63 | 1.99 | 3.64 | 3.17 | 2.82 | 3.51 | 3.50 | 3.76 | 3.89 |
| swe B128 s0 trunk | 2.45 | 2.83 | 2.57 | 3.43 | 4.35 | 3.07 | 2.80 | 3.41 | 3.49 | 3.79 | 3.91 |
| swe B64 s0 trunk | 2.51 | 2.53 | 2.14 | 2.16 | 3.85 | 3.14 | 2.87 | 3.40 | 3.58 | 4.11 | 4.09 |
| TCELM s0 d2.5B | 3.68 | 2.95 | 2.87 | 3.80 | 3.08 | 3.28 | 2.99 | 3.83 | 3.51 | 4.43 | 4.63 |
| TCELM s1 d2.5B | 3.68 | 2.84 | 2.82 | 2.83 | 3.50 | 3.40 | 2.98 | 3.87 | 3.57 | 4.41 | 4.53 |
| TCELM s2 d2.5B | 3.67 | 2.94 | 2.95 | 2.53 | 3.37 | 3.31 | 2.96 | 4.01 | 3.48 | 4.39 | 4.64 |
| TCELM s3 d2.5B | 3.67 | 2.78 | 2.88 | 2.58 | 3.49 | 3.27 | 3.01 | 3.95 | 3.59 | 4.29 | 4.66 |
| TCELM s4 d2.5B | 3.77 | 2.84 | 3.17 | 4.20 | 3.64 | 3.33 | 2.98 | 3.86 | 3.50 | 4.48 | 4.43 |
| TCELM s0 trunk 2B | 3.66 | 2.95 | 2.98 | 4.30 | 3.09 | 3.27 | 2.95 | 3.88 | 3.56 | 4.42 | 4.69 |
| TCELM s0 trunk 8B | 3.96 | 2.97 | 2.94 | 6.97 | 3.78 | 3.51 | 3.01 | 4.17 | 3.61 | 5.07 | 4.66 |
| TCELM s0 d10B | 4.01 | 2.94 | 2.97 | 6.53 | 4.03 | 3.46 | 2.98 | 4.11 | 3.61 | 5.32 | 4.68 |

**α by layer (mean over the layer's matrices)**

| Model | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| swe A s0 d | 4.52 | 3.95 | 3.83 | 3.16 | 3.77 | 3.75 | 3.60 | 3.07 | 3.46 | 3.88 | 3.73 | 3.24 | 3.32 | 3.30 | 3.17 | 4.31 | 3.37 | 3.29 | 3.36 | 3.68 | 3.61 | 3.66 | 3.56 | 3.75 | 3.59 | 3.48 | 3.44 | 2.73 |
| swe A s1 d | 4.76 | 4.06 | 3.92 | 3.26 | 3.82 | 3.74 | 3.91 | 3.09 | 3.62 | 3.53 | 3.67 | 3.85 | 3.58 | 3.38 | 3.27 | 3.58 | 3.32 | 3.24 | 3.19 | 5.40 | 3.61 | 3.57 | 3.66 | 3.48 | 3.65 | 3.52 | 3.43 | 2.71 |
| swe A s2 d | 4.55 | 4.14 | 3.84 | 3.16 | 3.76 | 3.75 | 3.55 | 3.04 | 3.22 | 3.12 | 3.15 | 3.67 | 3.51 | 3.39 | 3.42 | 3.85 | 3.37 | 3.41 | 3.46 | 4.67 | 3.44 | 3.48 | 3.45 | 3.11 | 3.67 | 3.38 | 3.27 | 2.68 |
| swe B128 s0 d | 4.31 | 3.80 | 3.65 | 3.00 | 3.62 | 3.72 | 3.67 | 2.99 | 3.30 | 3.12 | 3.57 | 3.69 | 3.35 | 3.23 | 3.19 | 4.41 | 3.36 | 3.40 | 3.54 | 4.84 | 3.38 | 3.42 | 3.71 | 3.70 | 3.44 | 3.37 | 3.28 | 2.67 |
| swe B64 s0 d | 4.52 | 4.48 | 4.20 | 3.22 | 3.60 | 3.89 | 3.99 | 2.88 | 3.31 | 3.15 | 3.12 | 5.45 | 3.56 | 3.76 | 3.61 | 4.01 | 3.58 | 3.38 | 3.48 | 3.67 | 3.66 | 3.59 | 3.67 | 4.82 | 3.62 | 3.56 | 3.40 | 2.75 |
| swe control d | 4.74 | 4.00 | 3.87 | 3.24 | 3.85 | 3.86 | 3.70 | 3.02 | 3.61 | 3.96 | 3.70 | 3.27 | 3.24 | 3.33 | 3.17 | 4.27 | 3.35 | 3.27 | 3.43 | 3.64 | 3.66 | 3.75 | 3.60 | 3.75 | 3.72 | 3.68 | 3.37 | 2.78 |
| swe A s0 trunk | 4.41 | 3.94 | 3.71 | 3.01 | 3.69 | 3.73 | 3.65 | 3.04 | 3.49 | 3.82 | 3.74 | 3.18 | 3.18 | 3.40 | 3.54 | 4.13 | 3.38 | 3.32 | 3.32 | 3.57 | 3.59 | 3.63 | 3.52 | 3.54 | 3.54 | 3.43 | 3.40 | 2.64 |
| swe A s1 trunk | 4.54 | 4.10 | 3.92 | 3.09 | 3.84 | 3.82 | 3.86 | 3.08 | 3.62 | 3.50 | 3.65 | 3.79 | 3.63 | 3.37 | 3.23 | 3.51 | 3.21 | 3.28 | 3.40 | 5.33 | 3.69 | 3.58 | 3.62 | 3.41 | 3.60 | 3.57 | 3.35 | 2.66 |
| swe A s2 trunk | 4.44 | 4.04 | 3.66 | 3.08 | 3.65 | 3.59 | 3.47 | 2.98 | 3.26 | 3.16 | 3.12 | 4.97 | 3.46 | 3.44 | 3.49 | 4.01 | 3.36 | 3.39 | 3.32 | 4.44 | 3.46 | 3.39 | 3.41 | 3.11 | 3.53 | 3.32 | 3.27 | 2.65 |
| swe B128 s0 trunk | 4.18 | 3.77 | 3.69 | 2.85 | 3.62 | 3.48 | 3.63 | 2.97 | 3.46 | 3.31 | 4.00 | 3.72 | 3.36 | 3.20 | 3.19 | 4.24 | 3.40 | 3.42 | 3.51 | 4.42 | 3.35 | 3.41 | 3.59 | 3.62 | 3.53 | 3.35 | 3.27 | 2.63 |
| swe B64 s0 trunk | 4.45 | 4.44 | 4.08 | 3.25 | 3.58 | 3.82 | 3.94 | 2.92 | 3.26 | 3.14 | 3.58 | 4.01 | 3.82 | 3.59 | 3.56 | 3.96 | 3.56 | 3.40 | 3.48 | 3.69 | 3.62 | 3.58 | 3.59 | 3.26 | 3.54 | 3.50 | 3.33 | 2.74 |
| TCELM s0 d2.5B | 5.92 | 5.10 | 4.46 | 3.43 | 3.95 | 4.01 | 3.95 | 3.28 | 3.91 | 4.01 | 3.55 | 3.27 | 3.41 | 3.55 | 3.45 | 6.01 | 3.69 | 3.72 | 3.70 | 4.41 | 3.80 | 3.81 | 3.83 | 4.06 | 3.92 | 4.00 | 3.96 | 3.04 |
| TCELM s1 d2.5B | 7.61 | 5.07 | 4.53 | 3.63 | 4.32 | 4.17 | 4.34 | 3.52 | 3.86 | 3.71 | 3.82 | 6.06 | 3.42 | 3.61 | 3.56 | 4.21 | 3.54 | 3.49 | 3.59 | 5.70 | 3.87 | 3.92 | 3.91 | 3.79 | 3.94 | 3.92 | 3.86 | 3.31 |
| TCELM s2 d2.5B | 8.44 | 5.24 | 4.74 | 3.56 | 4.52 | 4.59 | 4.33 | 3.49 | 4.16 | 3.92 | 3.84 | 3.17 | 3.44 | 3.91 | 3.87 | 3.24 | 3.33 | 3.21 | 3.30 | 5.35 | 3.60 | 3.81 | 3.91 | 4.78 | 3.87 | 3.80 | 3.83 | 3.38 |
| TCELM s3 d2.5B | 7.84 | 5.08 | 4.83 | 3.73 | 4.79 | 4.47 | 4.39 | 3.54 | 3.92 | 3.91 | 3.88 | 3.14 | 3.68 | 3.49 | 4.94 | 4.82 | 3.31 | 3.34 | 3.28 | 6.54 | 4.07 | 4.03 | 4.07 | 4.63 | 4.10 | 3.94 | 3.66 | 3.39 |
| TCELM s4 d2.5B | 9.41 | 4.97 | 4.23 | 3.61 | 4.21 | 3.97 | 4.02 | 3.42 | 3.93 | 3.72 | 3.55 | 4.52 | 3.41 | 3.34 | 3.27 | 9.95 | 3.73 | 3.68 | 3.63 | 6.38 | 3.85 | 3.80 | 4.22 | 4.04 | 4.00 | 4.00 | 3.90 | 3.32 |
| TCELM s0 trunk 2B | 8.64 | 5.03 | 4.43 | 3.42 | 3.95 | 4.06 | 3.98 | 3.48 | 3.92 | 3.94 | 3.55 | 4.40 | 3.51 | 3.53 | 3.42 | 6.12 | 3.60 | 3.65 | 3.75 | 4.51 | 3.94 | 3.96 | 3.81 | 3.99 | 3.99 | 3.95 | 3.92 | 3.00 |
| TCELM s0 trunk 8B | 6.38 | 5.19 | 4.45 | 3.87 | 4.34 | 4.41 | 3.87 | 4.80 | 3.93 | 4.14 | 3.67 | 4.03 | 4.47 | 4.43 | 3.66 | 6.29 | 3.82 | 4.33 | 3.96 | 4.50 | 4.38 | 4.12 | 4.15 | 4.57 | 4.52 | 4.46 | 4.46 | 3.75 |
| TCELM s0 d10B | 6.95 | 5.24 | 4.55 | 4.89 | 4.43 | 4.42 | 3.90 | 4.97 | 3.88 | 4.25 | 3.64 | 3.93 | 3.39 | 4.21 | 3.59 | 6.35 | 3.80 | 3.86 | 3.94 | 4.86 | 4.48 | 4.17 | 4.24 | 4.90 | 4.68 | 4.59 | 4.65 | 3.91 |

## Addendum: Bm s0 (2026-12-10)

Bm's decayed export (step 2,390) and its trunk (step 1,912, exported on the VM's CPU and fetched, sha256 checked) went
through the same pipeline; `audit.md` and `audit.json` now list 21 models.

| | matrices | α median | α < 2 | α > 6 | traps |
|---|---|---|---|---|---|
| swe Bm s0, decayed | 176 | 3.538 | 4 (v3, v7, k11, k27) | 5 | 0 |
| swe Bm s0, trunk | 176 | 3.526 | 3 (v3, v7, k27) | 4 | 0 |
| swe A s0, decayed, for comparison | 176 | 3.455 | 5 (v3, v7, k11, v23, k27) | 4 | 0 |

- **Same pattern as the other swe models:** the heavy-tailed matrices are the same attention value and key projections,
  4 against the swe range of 4–6, and there are no traps.
- **Neuron pairs:** none, in either model (largest input cosine 0.47 / 0.46, most negative output cosine −0.62 /
  −0.73).
- **Nothing here separates Bm from A.** That matches its docval result (neutral, `reports/planner_report_2026-12-10_Bm_s0.md`).

