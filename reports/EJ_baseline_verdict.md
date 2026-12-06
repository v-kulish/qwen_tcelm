# EJ: is the baseline sequence dynamics conservative? Baseline verdict (2026-12-05)

> **Status: complete for the baseline half. Verdict: CONSERVATIVE** (`docs/prereg/EJ_conservative_dynamics.md` §5).
> - **Scope of the call (D-066):** conservative (gradient-like) in whitened coordinates. In raw coordinates layer 28
>   reads "mixed" (ρ 0.41–0.43), so the claim depends on the coordinates.
> - Every X3 layer (4–28) of all 9 trained checkpoints is gradient-like. ρ(A₁ − I) is 0.088–0.294, and every 95% CI
>   excludes the shuffled control (0.029–0.030).
> - The interpretation rule never overturns the call: ρ(A₁) ≤ 0.560. The rule needs ≥ 0.6.
> - At the E2 layer 24: ρ(A₁ − I) = 0.271 / 0.272 / 0.273 at 2.5B / 5B / 10B tokens (seed 0). The 5 seeds at 2.5B
>   give 0.270–0.275.
> - The identity-term caveat bears on layers 4–18. It does not drive the call at 20–28.
> - EJ's learned-field half is dropped with E2 (D-062). The decision rests on the baseline object alone (§2.4, §5).
> - CPU only, from existing numbers; no new fits. Sources: §7.

## 1. Question, object and data

**Question (prereg §1):** in whitened state coordinates, is the lag-1 linear operator symmetric, i.e. time-reversible
and gradient-like? **Decision it informs (§2):** can E7/E8 use one object as both field and energy (field = −∇E)?

**Primary measure:** ρ(J) = ‖(J − Jᵀ)/2‖_F / ‖J‖_F, with J = A₁ − I.
- 0 = symmetric, 1 = antisymmetric.
- A random Gaussian matrix gives ≈ 0.707.

**Object: the baseline F3 operators (E1 add-on X3, D-040):**
- **Coordinates:** R4, the whitened PCA-256 of the layer state, fitted on the probe_id fit half. Centered, no L2
  normalization.
- **Operators:** ridge fits z_{t+k} ≈ A_k z_t, k ∈ {1, 2, 4, 8, 16}.
  - no intercept;
  - λ ∈ {1e-4, 1e-3, 1e-2, 1e-1} × the mean eigenvalue of XᵀX, chosen by val R².
- **Data:** probe_id, 512-token documents.
  - train: 1,200 documents, 120,000 sampled positions (t = 1–495);
  - val: 300 documents, 30,000 positions.
- **CIs:** 95%, from 200 half-samples of the 1,200 training documents (600 each, without replacement).
- **Controls:**
  - (a) shuffled pairs: z_t paired with z_{t+1} of another document, one permutation of the training pairs;
  - (b) 20 random 256 × 256 Gaussian matrices: ρ = 0.705 (SD 0.002);
  - (c) raw (unwhitened) PCA-256 coordinates;
  - (d) `s0_init`.
- **Layers:** 4, 8, 12, 14, 16, 18, 20, 22, 24, 26, 28. ᴬ marks attention layers; the others are Gated DeltaNet.
- **Decision layers:** **24ᴬ** (the layer E2 used, E1's primary) and **26** (E1's alternate).

**Models:**

| Role | Checkpoints | Source |
|---|---|---|
| primary (prereg §3) | `s0_2.5B_d`, `s0_5B_d`, `s0_10B_d` | X3 |
| robustness | `s1_2.5B_d` (prereg); also `s2`, `s3`, `s4_2.5B_d`, `s1_5B_d`, `s2_5B_d` | X3 |
| control | `s0_init` | X3 |
| oracle decomposition (N7) | the 5 seeds at 2.5B, `s0_5B_d`, `s0_10B_d`, `s0_init` | A1, N7 |
| replication (N10; not in the prereg) | ours at 2.5B and 10B (HF path), SmolLM2-135M / 360M / 1.7B, Qwen3.5-0.8B / 2B Base | A1, N10 |

- **N7:** the same R4 coordinates and documents, but all 512 positions (≈ 613,000 training pairs). Layers 4–28 in
  steps of 4. No CIs.
- **N10:** R4 refitted per model; six relative depths, 0.25–1.0.
  - probe_ood is primary: 1,000 documents, split 600 / 150 / 250 (Qwen3.5: 579 / 145 / 247 after re-tokenization).
  - No CIs and no shuffled control.

## 2. The pre-registered verdict

### 2.1 Rule (prereg §5, unchanged)

- **Bands on ρ(J):** gradient-like ≤ 0.35; mixed 0.35–0.6; rotational ≥ 0.6.
- **Null:** a band call needs the 95% CI of ρ(J) to exclude the shuffled control's ρ. Otherwise the call is "not
  distinguishable from the null".
- **Interpretation rule:** if ρ(J) ≤ 0.35 but ρ(A₁) ≥ 0.6, the reading is mixed.
- **Verdict per object and layer:**
  - **conservative:** gradient-like and not overturned;
  - **non-conservative:** rotational;
  - **mixed:** otherwise.

### 2.2 Primary checkpoints

probe_id; fits on 1,200 training documents (120,000 positions); ρ(J) with its 95% half-sampling CI.

| Layer | `s0_2.5B_d` | `s0_5B_d` | `s0_10B_d` | shuffled ρ | ρ(A₁): 2.5B / 5B / 10B | Verdict |
|---|---|---|---|---|---|---|
| 4ᴬ | 0.097 [0.096, 0.098] | 0.095 [0.094, 0.095] | 0.096 [0.095, 0.097] | 0.030 | 0.560 / 0.551 / 0.541 | conservative |
| 8ᴬ | 0.154 [0.153, 0.155] | 0.154 [0.153, 0.155] | 0.153 [0.152, 0.154] | 0.030 | 0.490 / 0.470 / 0.447 | conservative |
| 12ᴬ | 0.227 [0.226, 0.228] | 0.222 [0.221, 0.223] | 0.217 [0.216, 0.217] | 0.029–0.030 | 0.442 / 0.418 / 0.398 | conservative |
| 14 | 0.267 [0.266, 0.268] | 0.262 [0.261, 0.263] | 0.255 [0.254, 0.256] | 0.030 | 0.417 / 0.399 / 0.385 | conservative |
| 16ᴬ | 0.274 [0.273, 0.275] | 0.268 [0.267, 0.269] | 0.263 [0.262, 0.264] | 0.030 | 0.403 / 0.385 / 0.367 | conservative |
| 18 | 0.288 [0.287, 0.289] | 0.287 [0.286, 0.288] | 0.285 [0.284, 0.286] | 0.029–0.030 | 0.393 / 0.388 / 0.387 | conservative |
| 20ᴬ | 0.293 [0.292, 0.294] | 0.294 [0.293, 0.295] | 0.292 [0.291, 0.293] | 0.030 | 0.316 / 0.307 / 0.305 | conservative |
| 22 | 0.288 [0.286, 0.289] | 0.289 [0.288, 0.291] | 0.289 [0.288, 0.291] | 0.030 | 0.296 / 0.286 / 0.282 | conservative |
| **24ᴬ** | 0.271 [0.269, 0.272] | 0.272 [0.271, 0.273] | 0.273 [0.271, 0.274] | 0.030 | 0.267 / 0.260 / 0.258 | **conservative** |
| **26** | 0.258 [0.257, 0.259] | 0.258 [0.257, 0.260] | 0.260 [0.259, 0.261] | 0.030 | 0.244 / 0.238 / 0.235 | **conservative** |
| 28ᴬ | 0.241 [0.239, 0.242] | 0.239 [0.238, 0.240] | 0.241 [0.239, 0.242] | 0.030 | 0.234 / 0.229 / 0.227 | conservative |

- The ρ(A₁) CIs are at most 0.008 wide in every trained checkpoint (widest: `s3_2.5B_d`, layer 4,
  [0.554, 0.561]).

### 2.3 Robustness seeds and the untrained control

Same set, n and CI method. Seed ranges; the CI column is the envelope of the seeds' CIs.

| Layer | `s1`–`s4_2.5B_d`: ρ(J) [CI envelope] | ρ(A₁) | `s1`, `s2_5B_d`: ρ(J) [CI envelope] | ρ(A₁) | `s0_init`: ρ(J) [CI] | `s0_init`: ρ(A₁) [CI] |
|---|---|---|---|---|---|---|
| 4ᴬ | 0.088–0.095 [0.087, 0.096] | 0.545–0.558 | 0.090–0.093 [0.089, 0.094] | 0.542–0.552 | 0.057 [0.056, 0.058] | 0.681 [0.678, 0.684] |
| 8ᴬ | 0.143–0.155 [0.142, 0.156] | 0.469–0.510 | 0.143–0.153 [0.142, 0.154] | 0.466–0.482 | 0.052 [0.051, 0.053] | 0.677 [0.673, 0.680] |
| 12ᴬ | 0.186–0.240 [0.185, 0.241] | 0.420–0.471 | 0.185–0.223 [0.184, 0.224] | 0.407–0.410 | 0.049 [0.048, 0.049] | 0.677 [0.674, 0.681] |
| 14 | 0.232–0.261 [0.231, 0.261] | 0.435–0.460 | 0.240 [0.239, 0.241] | 0.418–0.440 | 0.048 [0.047, 0.048] | 0.679 [0.676, 0.682] |
| 16ᴬ | 0.262–0.277 [0.261, 0.279] | 0.369–0.447 | 0.260–0.261 [0.259, 0.262] | 0.405–0.422 | 0.046 [0.046, 0.047] | 0.677 [0.674, 0.680] |
| 18 | 0.274–0.289 [0.273, 0.290] | 0.376–0.429 | 0.275–0.279 [0.274, 0.280] | 0.386–0.405 | 0.045 [0.045, 0.046] | 0.679 [0.676, 0.683] |
| 20ᴬ | 0.286–0.289 [0.285, 0.291] | 0.319–0.347 | 0.286–0.290 [0.285, 0.291] | 0.308–0.327 | 0.044 [0.044, 0.045] | 0.676 [0.673, 0.679] |
| 22 | 0.286–0.291 [0.284, 0.293] | 0.288–0.318 | 0.288–0.289 [0.287, 0.290] | 0.291–0.292 | 0.044 [0.043, 0.044] | 0.677 [0.673, 0.680] |
| 24ᴬ | 0.270–0.275 [0.268, 0.276] | 0.259–0.269 | 0.271–0.272 [0.270, 0.273] | 0.262 | 0.043 [0.043, 0.043] | 0.673 [0.670, 0.676] |
| 26 | 0.254–0.258 [0.253, 0.259] | 0.244–0.245 | 0.258–0.259 [0.257, 0.261] | 0.238–0.241 | 0.042 [0.042, 0.043] | 0.674 [0.671, 0.677] |
| 28ᴬ | 0.238–0.239 [0.237, 0.240] | 0.233–0.234 | 0.238–0.239 [0.237, 0.240] | 0.228–0.229 | 0.041 [0.041, 0.042] | 0.671 [0.668, 0.674] |

- **Null:** the shuffled ρ is 0.029–0.030 in every model and layer, and every CI excludes it.
  - The lowest trained CI bound is 0.087 (`s2_2.5B_d`, layer 4). The lowest `s0_init` bound is 0.041.
- **Extremes:**
  - largest trained ρ(J): 0.294 [0.293, 0.295] (`s0_5B_d`, layer 20);
  - largest trained ρ(A₁): 0.560 [0.556, 0.564] (`s0_2.5B_d`, layer 4).
- **Trained checkpoints: conservative in 99 of 99 cells** (9 checkpoints × 11 layers).
- **`s0_init`: mixed in 11 of 11 cells.**
  - It is gradient-like by the primary rule (ρ(J) 0.041–0.057) and overturned by the interpretation rule (ρ(A₁)
    0.671–0.681).
  - Its A₁ is near zero (largest |λ| 0.20–0.30). Its ρ(A₁) sits at the level of the shuffled control (0.701–0.710)
    and the random matrices (0.705).
  - This is the weak-predictability case the rule was written for, not a mixed field.
- **Seeds versus CIs:** a CI (width ≤ 0.003) measures document sampling for one checkpoint. Seeds spread further:
  - up to 0.055 in ρ(J) (layer 12: 0.186 for `s2` and `s3_2.5B_d`, 0.240 for `s4_2.5B_d`);
  - up to 0.078 in ρ(A₁) (layer 16, 2.5B seeds; 0.080 over all 9 checkpoints);
  - at layers 20–28, the 9 checkpoints agree within 0.008 in ρ(J) and 0.042 in ρ(A₁).

  No band call depends on the seed.

### 2.4 Decision (prereg §5)

- **Baseline half:** the F3 operators at the E2 layer 24 are conservative at 2.5B (5 seeds), 5B (3 seeds) and 10B
  (seed 0). The alternate layer 26 gives the same.
- **Both halves required:** the prereg's decision needs the baseline object and the E2 learned field. The learned
  field was not measured (§5).
- **Fallback:** §5 says that with "no E2 variant with an h = 1 head, or the screen not run", the decision rests on the
  baseline object alone, and the report says so.
  - Here the screen ran with h = 1 heads (runs 3 and 4), and the owner dropped the measurement.
  - The fallback is applied by analogy (§6, choice 5).
- **On the baseline object alone:** E7/E8 may use a single energy whose negative gradient is the field, for the
  lag-1 linear part of the dynamics.
- **Limits that stand:**
  - linear analysis only (prereg §6);
  - the lag-1 operator does not generate the multi-step operators (Markov check, §3.2).

### 2.5 Replication across models (N10; point estimates, no band call)

N10 has no CIs and no shuffled control, so it cannot carry a pre-registered band call.

probe_ood; last layer; fits on 600 training documents (Qwen3.5: 579).

| Model | Layer | ρ(J) | ρ(A₁) | D = ‖A₁‖/‖J‖ | complex, of 256 | ρ(J), 6 depths | ρ(A₁), 6 depths |
|---|---|---|---|---|---|---|---|
| ours, 2.5B (`s0_2.5B_d`, HF path) | 28 | 0.256 | 0.263 | 0.97 | 70 | 0.155–0.286 | 0.263–0.584 |
| ours, 10B (`s0_10B_d`, HF path) | 28 | 0.257 | 0.260 | 0.99 | 72 | 0.153–0.288 | 0.260–0.547 |
| SmolLM2-135M | 30 | 0.219 | 0.244 | 0.90 | 54 | 0.171–0.289 | 0.244–0.509 |
| SmolLM2-360M | 32 | 0.229 | 0.239 | 0.95 | 48 | 0.192–0.265 | 0.239–0.445 |
| SmolLM2-1.7B | 24 | 0.241 | 0.237 | 1.02 | 44 | 0.217–0.297 | 0.237–0.484 |
| Qwen3.5-0.8B-Base | 24 | 0.265 | 0.249 | 1.07 | 62 | 0.233–0.301 | 0.249–0.411 |
| Qwen3.5-2B-Base | 24 | 0.284 | 0.247 | 1.15 | 68 | 0.247–0.341 | 0.247–0.404 |

- **Gradient-like range everywhere:** at every depth of every model, ρ(J) ≤ 0.341 (Qwen3.5-2B, depth 0.6) and
  ρ(A₁) ≤ 0.584 (ours at 2.5B, depth 0.25). No point value reaches the rule's 0.6.
- **Depth profile:** in every model ρ(A₁) is highest at depth 0.25 (0.40–0.58) and lowest at depth 1.0 (0.24–0.26).
  The fall is not monotone in every model (SmolLM2-135M: 0.403 at depth 0.5, 0.447 at 0.6).
- **probe_id** (1,200 training documents; Qwen3.5: 1,180):
  - last layer: ρ(J) 0.197–0.269, ρ(A₁) 0.203–0.232;
  - all depths: ρ(J) ≤ 0.340, ρ(A₁) ≤ 0.560.

## 3. Mandatory accompanying measures (N5) and the identity-term caveat

### 3.1 The caveat

- **Mechanism:** J = A₁ − I. When A₁ is small, J ≈ −I, which is symmetric, so ρ(J) → 0 whatever A₁'s structure.
- **Exact link:** I is symmetric, so J and A₁ have the same antisymmetric part. The two ratios share their
  numerator, and ρ(J) = D · ρ(A₁), with the dilution factor D = ‖A₁‖_F / ‖J‖_F (prereg §4).
  - D < 1: the identity term lowers ρ(J).
  - D > 1: it raises ρ(J).
- **D was not stored.** It is computed here as ρ(J) / ρ(A₁) from the stored values. This is exact, but it is a point
  value without a CI.
- **Reading ρ:** the symmetric and antisymmetric parts are orthogonal in the Frobenius inner product. So ρ² is the
  antisymmetric share of the squared norm. For a random Gaussian matrix, ρ² ≈ 0.50.

### 3.2 Per-layer measures (X3)

Ranges over the 9 trained checkpoints; probe_id; 1,200 training documents.

| Layer | D | ρ(A₁) | persistent (\|λ\| > 0.9), of 256 | complex (\|Im λ\| > 0.05), of 256 | largest \|λ\| | Markov k = 2 / 4 / 8 / 16 | raw ρ(J) |
|---|---|---|---|---|---|---|---|
| 4ᴬ | 0.16–0.18 | 0.541–0.560 | 0 | 28–44 | 0.60–0.71 | 0.63–0.69 / 0.86–0.91 / 0.97–0.99 / 1.00 | 0.151–0.209 |
| 8ᴬ | 0.28–0.34 | 0.447–0.510 | 0 | 58–78 | 0.82–0.88 | 0.45–0.49 / 0.69–0.76 / 0.88–0.93 / 0.97–0.99 | 0.180–0.237 |
| 12ᴬ | 0.43–0.54 | 0.398–0.471 | 0–1 | 78–116 | 0.87–0.91 | 0.34–0.40 / 0.59–0.66 / 0.80–0.86 / 0.94–0.97 | 0.217–0.307 |
| 14 | 0.52–0.66 | 0.385–0.460 | 0 | 110–136 | 0.87–0.90 | 0.29–0.35 / 0.54–0.63 / 0.78–0.84 / 0.93–0.96 | 0.256–0.323 |
| 16ᴬ | 0.59–0.75 | 0.367–0.447 | 1–2 | 116–138 | 0.91–0.93 | 0.27–0.32 / 0.53–0.59 / 0.76–0.80 / 0.90–0.94 | 0.275–0.321 |
| 18 | 0.64–0.77 | 0.376–0.429 | 0–2 | 130–146 | 0.90–0.92 | 0.27–0.31 / 0.52–0.59 / 0.75–0.81 / 0.90–0.95 | 0.286–0.330 |
| 20ᴬ | 0.83–0.96 | 0.305–0.347 | 1–4 | 110–130 | 0.92–0.93 | 0.22–0.25 / 0.46–0.51 / 0.72–0.76 / 0.90–0.92 | 0.302–0.337 |
| 22 | 0.91–1.03 | 0.282–0.318 | 2–4 | 104–118 | 0.92–0.94 | 0.22–0.24 / 0.46–0.48 / 0.72–0.74 / 0.90–0.92 | 0.310–0.334 |
| **24ᴬ** | 1.00–1.06 | 0.258–0.269 | 2–3 | 86–100 | 0.92–0.94 | 0.23–0.24 / 0.48–0.50 / 0.74–0.76 / 0.92–0.93 | 0.313–0.342 |
| **26** | 1.04–1.10 | 0.235–0.245 | 2–4 | 78–94 | 0.92–0.94 | 0.23–0.25 / 0.50–0.52 / 0.76–0.77 / 0.93–0.94 | 0.316–0.351 |
| 28ᴬ | 1.02–1.06 | 0.227–0.234 | 2–4 | 68–80 | 0.93–0.94 | 0.25–0.26 / 0.52–0.54 / 0.77–0.79 / 0.93–0.94 | 0.408–0.432 |

- **Controls:**
  - `s0_init`: D 0.06–0.08; 8–22 complex eigenvalues; largest |λ| 0.20–0.30; Markov 0.92–0.97 at k = 2 and 1.00 at
    k ≥ 4.
  - shuffled control: D 0.04; largest |λ| 0.042–0.048; no complex eigenvalues.
- **Markov consistency** is ‖A_k − A₁^k‖_F / ‖A_k‖_F. At layers 20–28, A₈ differs from A₁⁸ by 0.72–0.79 of its norm.
  The lag-1 operator does not generate the multi-step operators.
- **Raw coordinates** (control (c); robustness rule 7: coordinates are part of the claim):
  - raw ρ(J) is 0.01–0.19 above the whitened value;
  - at layer 28 it is 0.408–0.432, which lies in the 0.35–0.6 range;
  - at layer 26 one checkpoint reaches 0.351 (`s0_5B_d`); everywhere else raw ρ(J) ≤ 0.342.
  - Raw coordinates have no CI and no shuffled control, so this is a contrast, not a call.
  - The gradient-like statement at layer 28 holds in whitened coordinates only.

### 3.3 Eigenvalue split of A₁ (N7)

- Fits on all positions; 7 trained checkpoints (5 seeds at 2.5B, `s0_5B_d`, `s0_10B_d`); probe_id, 1,200 training
  documents.
- "Real" means |Im λ| ≤ 0.05 (D-051); "complex" means the rest.
- Each cell gives the count of 256, the |λ| range (envelope over the 7 checkpoints) and the median |λ|.
- z is the state; e = z − μ_doc is the residual (§3.4).

| Layer | real, z | complex, z | real, e | complex, e |
|---|---|---|---|---|
| 4ᴬ | 218–230; 0.00–0.78; med 0.05–0.06 | 26–38; 0.06–0.44; med 0.10–0.13 | 210–222; 0.00–0.59; med 0.04–0.05 | 34–46; 0.05–0.44; med 0.10–0.12 |
| 8ᴬ | 182–198; 0.00–0.89; med 0.09–0.14 | 58–74; 0.05–0.60; med 0.15–0.19 | 180–200; 0.00–0.82; med 0.07–0.11 | 56–76; 0.06–0.60; med 0.13–0.19 |
| 12ᴬ | 144–176; 0.00–0.91; med 0.19–0.29 | 80–112; 0.06–0.79; med 0.22–0.30 | 138–174; 0.00–0.86; med 0.16–0.25 | 82–118; 0.06–0.79; med 0.19–0.30 |
| 16ᴬ | 122–142; 0.00–0.94; med 0.32–0.51 | 114–134; 0.06–0.81; med 0.31–0.35 | 116–136; 0.00–0.898; med 0.27–0.43 | 120–140; 0.05–0.81; med 0.30–0.34 |
| 20ᴬ | 132–144; 0.00–0.93; med 0.58–0.64 | 112–124; 0.06–0.81; med 0.37–0.42 | 128–144; 0.00–0.895; med 0.49–0.58 | 112–128; 0.06–0.81; med 0.36–0.40 |
| **24ᴬ** | 156–168; 0.01–0.94; med 0.66–0.68 | 88–100; 0.06–0.75; med 0.37–0.39 | 146–162; 0.00–0.86; med 0.54–0.57 | 94–110; 0.06–0.75; med 0.36–0.38 |
| 28ᴬ | 178–184; 0.00–0.94; med 0.63–0.64 | 72–78; 0.06–0.67; med 0.33–0.37 | 166–176; 0.00–0.83; med 0.51–0.52 | 80–90; 0.07–0.64; med 0.31–0.34 |

- **Complex moduli:** no complex eigenvalue reaches 0.82 at any N7 layer (maximum 0.810 on z, 0.814 on e), so every
  |λ| > 0.9 is real.
- **The "slow" label:** the roadmap calls the real population "real slow". That fits layers 20–28, where the real
  median |λ| (0.58–0.68 on z) is above the complex median (0.33–0.42). At layers 4–12 most real eigenvalues are small
  (median 0.05–0.29).
- **Removing μ_doc:**
  - the largest real |λ| falls from 0.92–0.94 to 0.82–0.86 at layers 24–28;
  - no residual eigenvalue exceeds 0.9 at any layer (maximum 0.898, `s0_10B_d`, layer 16);
  - the complex count changes by −2 to +16.
- **`s0_init`:** 244–252 real and 4–12 complex eigenvalues, all with |λ| ≤ 0.30.
- **Threshold sensitivity:** the HF-path refit of `s0_10B_d` gives 90 / 70 complex eigenvalues at layers 24 / 28,
  against 94 / 72 on the E1 path (`reports/A1_two_timescale.md` §2.4).
- **N10, last layer** (probe_ood, 7 models): complex eigenvalues are 44–72 of 256 (17–28%) on z. Removing μ_doc cuts
  the largest real |λ| from 0.97–0.99 to 0.77–0.84.
- **Layers 14, 18, 22 and 26 have no N7 fit.** For them only X3's complex count (§3.2) and the quantiles over all
  eigenvalues exist (§6, gap 1).

### 3.4 Oracle-context decomposition (N7)

- e_t = z_t − μ_doc, where μ_doc is the mean of z over the document's 512 positions (non-causal).
- 7 trained checkpoints; probe_id; 1,200 training documents.

| Layer | μ_doc variance share | ρ(J): z / e | ρ(A₁): z / e | D: z / e | Markov k = 8: z / e |
|---|---|---|---|---|---|
| 4ᴬ | 0.026–0.029 | 0.092–0.102 / 0.092–0.102 | 0.535–0.554 / **0.625–0.660** | 0.17–0.19 / 0.14–0.16 | 0.93–0.98 / 0.98–1.00 |
| 8ᴬ | 0.038–0.049 | 0.140–0.154 / 0.138–0.152 | 0.443–0.507 / 0.524–0.592 | 0.28–0.34 / 0.23–0.28 | 0.88–0.93 / 0.88–0.94 |
| 12ᴬ | 0.050–0.060 | 0.185–0.241 / 0.182–0.238 | 0.395–0.469 / 0.440–0.511 | 0.43–0.55 / 0.37–0.48 | 0.80–0.85 / 0.83–0.90 |
| 16ᴬ | 0.051–0.090 | 0.261–0.276 / 0.258–0.270 | 0.364–0.445 / 0.401–0.481 | 0.59–0.75 / 0.54–0.66 | 0.75–0.79 / 0.79–0.81 |
| 20ᴬ | 0.089–0.116 | 0.284–0.292 / 0.278–0.287 | 0.302–0.345 / 0.338–0.382 | 0.83–0.96 / 0.74–0.84 | 0.72–0.75 / 0.78–0.81 |
| **24ᴬ** | 0.151–0.171 | 0.267–0.272 / 0.262–0.264 | 0.255–0.267 / 0.311–0.323 | 1.00–1.06 / 0.82–0.84 | 0.74–0.76 / 0.86–0.87 |
| 28ᴬ | 0.176–0.192 | 0.235–0.237 / 0.229–0.231 | 0.224–0.232 / 0.290–0.297 | 1.02–1.06 / 0.77–0.79 | 0.78–0.79 / 0.90 |

- **ρ(J) barely moves:** it changes by −0.008 to 0.000 when μ_doc is removed.
- **ρ(A₁) rises** by 0.035–0.113, most at layer 4. D falls: the identity term weighs more in the residual.
- **The rule applied to e, descriptively:**
  - ρ(J) ≤ 0.35 at every layer;
  - ρ(A₁) ≥ 0.6 only at layer 4 (0.625–0.660), which would read "mixed";
  - there A₁(e) is weak (largest |λ| 0.42–0.59, D 0.14–0.16), and the untrained model gives 0.671–0.687 on e.
  - This is not a pre-registered call: N7 has no CI and no shuffled control.
- **`s0_init`:** variance share 0.006 at every layer; ρ(J) 0.032–0.051; ρ(A₁) 0.643–0.687 on z and e.
- **N10** (probe_ood, last layer, 7 models): ρ(A₁) rises from 0.237–0.263 (z) to 0.297–0.319 (e), and ρ(J) falls
  by 0.014–0.023.

### 3.5 How the caveat bears on the verdict, by depth

| Layers | D | ρ(A₁) | Reading |
|---|---|---|---|
| 4–8 | 0.16–0.34 | 0.447–0.560 | Conservative by the rule, but ρ(J) is low mainly because J ≈ −I: ‖J‖_F is 3–6× ‖A₁‖_F. A₁ is weak (largest \|λ\| 0.60–0.88). ρ(A₁) stays below 0.6 on z; on e at layer 4 it does not (0.625–0.660). |
| 12–18 | 0.43–0.77 | 0.367–0.471 | Conservative. The identity term multiplies ρ(J) by 0.43–0.77. Read on A₁ alone, the value would fall in 0.35–0.6; that reading is not pre-registered. |
| 20–28 | 0.83–1.10 | 0.227–0.347 | Conservative, and not an identity artefact: ‖A₁‖_F ≈ ‖J‖_F, and both ρ values are ≤ 0.35. At layers 24–28, D ≥ 1.00, so the identity term slightly raises ρ(J). |
| `s0_init` (control) | 0.06–0.08 | 0.671–0.681 | The caveat case. The interpretation rule turns it to mixed. |

## 4. Interpretation

In whitened R4 coordinates, the lag-1 linear operator of every trained checkpoint is mostly symmetric. At layers
20–28 this holds for A₁ itself. There ρ(A₁) is 0.227–0.347 and ‖A₁‖_F ≈ ‖J‖_F (D 0.83–1.10), so the antisymmetric
part carries 5–12% of ‖A₁‖²_F, against ≈ 50% for the shuffled control and for random matrices. At layers 4–18 the low
ρ(J) comes partly (12–18) or mostly (4–8) from the identity term. A₁'s own value there, 0.367–0.560, lies between the
late layers and the null. The near-persistent modes are real and vanish when μ_doc is removed. The complex
eigenvalues (27–57% of 256 at layers 12–28) have moduli below 0.82 at the N7 layers. Without μ_doc, ρ(J) is unchanged and ρ(A₁) rises to
0.29–0.51 at layers 12–28: the within-document dynamics is somewhat less symmetric than the state's, still below
0.6. The verdict covers one-step linear prediction only. A₈ differs from A₁⁸ by 0.72–0.79 of its norm (z, layers
20–28) and by 0.86–0.90 (e, layers 24–28), so z_t is not a first-order linear state. The OU reading that ties a
symmetric lag operator to a potential therefore applies to this operator, not to the sequence dynamics as a whole.
Nonlinear curl was not tested. The values do not change from 2.5B to 10B tokens and agree across 5 seeds at layers
20–28 (ρ(J) within 0.008). Five external models from two families give last-layer point values in the same range.

## 5. What was dropped: the learned-field half

- **Decision:** the owner closed E2 on 2026-12-05 (D-062, Q2), and EJ's learned-field half was dropped with it. No
  learned-field analysis was done before the decision.
- **What it would have measured** (prereg §3.2 and the N5 amendment):
  - **Object:** the ridge operator from the projected state s_t = P(h^src_t) (layer 24) to the predicted next state
    ŝ_{t+1} = head₁(h^final_t).
  - **Data:** the fixed monitor batch (64 × 4,096-token sequences of `val_fwe_small`), in coordinates whitened by
    the running covariance of s.
  - **Runs:** each E2 run with an h = 1 head. Of the prereg's runs 3–6, runs 3 and 4 ran (H1, H2); runs 5 and 6 never
    ran.
  - **When:** at the end of the d2.5B branch, plus the trajectory over training.
  - **Multi-step:** A_k for k > 1 from the multi-horizon heads, for the Markov check.
  - **Measures:** ρ(J) with the same bands, ρ(A₁), the eigenvalue split and the N7 decomposition.
- **What it would have decided:**
  - E7/E8 may use one energy only if both objects are conservative at the E2 layer;
  - if either is non-conservative, a separate field model is needed.

  Without the learned field, §2.4 rests on the baseline object.
- **There is no E2 variant to measure:** E2 produced no candidate (one negative arm, two neutral;
  `reports/E2_final.md`), so there is no "promoted or best E2 variant".
- **What exists and is not used:**
  - The dynamics monitor logged `e2_monitor/field_rho` (ρ(A − I) of the learned field), the persistent fraction and
    the top-5 |λ| every 250 steps. They are in the local metrics of runs 3 and 4 (trunk and d2.5B branch) and the
    pilot.
  - These scalars have no CI, no shuffled control, no ρ(A₁) and no eigenvalue split, and they use a different
    whitening basis (prereg §6).
  - They are not read as an EJ result.

## 6. Gaps, inconsistencies and choices

**Missing numbers (not computed; no GPU used):**
1. **Eigenvalue split and N7 decomposition at layers 14, 18, 22 and 26**, including the alternate E2 layer 26.
   - These layers have only X3's complex count and the quantiles over all eigenvalues. There are no per-population
     |λ| ranges and no fit on e.
   - For e, μ_doc needs all 512 positions, while the X3 cache holds about 100 sampled positions per document. Closing
     this needs the N7 stage on the Spark with those layers added:
     - about 2 minutes per model at today's 7 layers (`s0_2.5B_d`: 123 s), for 8 models;
     - written to a new file, because the stage skips models whose `two_timescale.json` exists.
   - For z alone, a CPU refit of A₁ from the X3 cache would give the ranges.
     - Input: `analysis_cache/e1/<model>/dyn/z_{train,val}.npy`, about 60 MB per layer and offset (offsets 0 and 1
       needed).
     - `fit_x3` is CUDA-only, so this needs a CPU variant.
2. **N7 for `s1_5B_d` and `s2_5B_d`.** They were not in the roadmap's N7 list. Their verdict rests on X3 alone.
3. **CIs for anything other than ρ(J) and ρ(A₁).**
   - The eigenvalue fractions, Markov ratios, raw ρ and D are point values.
   - D-040 asked for half-sampling CIs on "ρ and the other operator statistics", but `fit_x3` kept only ρ(J) and
     ρ(A₁).
   - A CI for D needs both ρ values per half-sample, and those were not stored.
   - The loop (200 half-samples × 11 layers × 10 models) could be rerun from the X3 cache.
4. **N7 and N10 have no CI and no shuffled control.** Their values are descriptive, not band calls.
5. **Raw coordinates have no CI and no shuffled control** (§3.2).

**Inconsistencies with earlier reports.** None changes a verdict.
- **Seed agreement:** `reports/E1_geometry.md` §0 item 7 says X3 is the same "in seeds 1–4, to ±0.01".
  - That holds at layers 4–8 and 20–28.
  - At layers 12–18 the 2.5B seeds spread up to 0.055 in ρ(J) (layer 12) and 0.078 in ρ(A₁) (layer 16).
- **ρ(A₁) ranges:** E1 §8 gives ρ(A₁) "0.39–0.42 at L14–18".
  - The X3 tables give 0.367–0.460 over the 9 trained checkpoints, and 0.367–0.417 over the three seed-0 checkpoints.
  - E1 §0 gives "0.49–0.56 at layers 4–8"; the tables give 0.447–0.560.
- **Complex share:** E1 §8 gives 30–55% complex eigenvalues. The tables give 11–17% at layer 4, 23–30% at layer 8,
  and up to 57% at layer 18.
- **X3 vs N7:** the two fit the same operator on different samples (120,000 sampled pairs vs all positions). For the
  trained checkpoints they differ by up to 0.006 in ρ(J), 0.009 in ρ(A₁) and 14 in the complex count (`s1_2.5B_d`,
  layer 8: 76 vs 62).

**Choices the prereg left open:**
1. **Decision layers:** 24 (the layer E2 used) and 26 (E1's alternate). All 11 X3 layers are reported.
2. **Band from the CI bounds**, as `fit_x3` assigns it, rather than from the point value. No cell differs.
3. **Interpretation rule on the point value of ρ(A₁).** No trained cell is near 0.6 (maximum 0.560, CI upper bound
   0.564).
4. **D computed as ρ(J) / ρ(A₁)**, which is exact (§3.1).
5. **The §5 baseline-only fallback applied to an owner's drop.** The prereg lists it only for "no h = 1 head" or
   "screen not run".
6. **`s0_init` reported as mixed**, as the rule reads literally, with the weak-predictability reading.
7. **Checkpoints beyond the prereg's list** (`s2`–`s4_2.5B_d`, `s1`–`s2_5B_d`) are treated as robustness. N10 is
   reported as replication, without band calls.
8. **Eigenvalue split taken from N7**, the only source of per-population ranges. X3's counts cover all 11 layers.

## 7. Provenance

**Pre-registration and decisions:**
- `docs/prereg/EJ_conservative_dynamics.md`, with its amendment of 2026-12-04 (N5);
- `docs/TASK_roadmap_2026-12-04.md` §2.3 (N5, N6) and §2.4 (N7);
- D-040 (X3 method), D-051 (N7 choices), D-061 (A1 report), D-062 (Q2: E2 closed, learned-field half dropped).

**§2.2, §2.3, §3.2 (X3):** `analysis_cache/e1/<model>/dynamics.json`, key `x3_linear_dynamics`, for 10 models.
- **Per layer, `layers.<L>.whitened`:**
  - `rho`, `rho_ci95`, `rho_A1`, `rho_A1_ci95`;
  - `control_shuffled.{rho, rho_A1, eig_A1}`, `band`, `band_ci_excludes_shuffled`;
  - `eig_A1.{frac_abs_gt_0.9, frac_imag_gt_0.05, top5_abs}`, `markov.{2, 4, 8, 16}`.
- **Raw contrast:** `layers.<L>.raw_pca256.{rho, rho_A1}`.
- **Random control:** `control_random_gaussian_rho`.
- **CI method:** `x3_ci` = "half-sampling v2" in all 10 files.
- **Derived here:** counts = fraction × 256; D = `rho` / `rho_A1`.
- **Code:** `src/tcelm/analysis/dynamics.py` (`fit_x3`).
- **Git:** `analysis_cache/` is git-ignored. The committed copy is `reports/E1_tables.md` §8 X3, generated by
  `scripts/e1_tables.py`. It has ρ, its CI, the shuffled ρ, the band, ρ(A₁), the persistent and rotational fractions,
  Markov at k = 2 and 8, and raw ρ. These values are only in the cache:
  - the CI of ρ(A₁);
  - the shuffled ρ(A₁);
  - Markov at k = 4 and 16;
  - the top-5 |λ|;
  - raw ρ(A₁).
- **Provenance block of each file** (`provenance.git`; Spark `spark-e63b`, GB10). It records the file's last write;
  the same file also holds X1 and X2.

  | Model | Commit |
  |---|---|
  | `s0_init` | cb5b485 (dirty) |
  | `s0_2.5B_d` | 7da1746 (dirty) |
  | `s1_2.5B_d` | f2a29e9 (dirty) |
  | `s2_2.5B_d` | 2cabdb9 (dirty) |
  | `s3_2.5B_d` | aadbf6f (dirty) |
  | `s4_2.5B_d` | 6df3edd (dirty) |
  | `s0_5B_d` | 908ac0a (clean) |
  | `s1_5B_d` | 2cabdb9 (dirty) |
  | `s2_5B_d` | 2cabdb9 (dirty) |
  | `s0_10B_d` | 7da1746 (dirty) |

**§3.3, §3.4 (N7):** `reports/A1_metrics.json`, `n7.models.<model>`.
- **Per layer, `layers.<L>`:**
  - `variance_share_context`;
  - `x3_z` and `x3_e`, each with `rho_J`, `rho_A1` and `markov`;
  - `eigen.{n_real_slow, n_complex, abs_real, abs_complex}`, where the last two are [min, median, max] |λ|.
- **Split sizes:** `n_docs`.
- **Inputs:** commit 3a764bc (clean) for all 8 models (`meta.inputs`).
- **Raw stage output:** `analysis_cache/e1/<model>/two_timescale.json`.
- **Code:** `src/tcelm/analysis/two_timescale.py`.

**§2.5 and the N10 lines (N10):** `reports/A1_metrics.json`.
- **Keys:** `n10.models.<model>.n7.{probe_ood, probe_id}.layers.<L>.{x3_z, x3_e, rel_depth}` and `.n_docs`.
- **Commits:**
  - 42d49ef (flagged dirty by one untracked report file; `reports/A1_two_timescale.md` §7);
  - f8ce5dd (clean) for `ours_10B_d` and `smollm2_360m`.

**§5:** the monitor scalars.
- **Files:** `reports/e2/e2_r3_main_lref{,_d2p5B}/metrics.jsonl` and `reports/e2/e2_r4_main_low{,_d2p5B}/metrics.jsonl`.
- **Keys:** `e2_monitor/field_rho`, `field_persistent_frac`, `field_top5_abs_lambda`.
- **Code:** `src/tcelm/e2/monitor.py` (`field_dynamics`).

**Method of this report:**
- No new fits.
- Values were read from the keys above, and ranges were taken over checkpoints.
- D is the only derived quantity.
- Rounding: ρ to 3 decimals; D, |λ| and Markov ratios to 2.

## Addendum 2026-12-06 13:10: secondary measures (priority 6, D-063 / D-066)

Computed on the Spark (`tcelm.analysis.two_timescale`). The DeltaNet layers use `N7_LAYERS=14,18,22,26`, and their
output goes to `two_timescale_L14-18-22-26.json`. N7's own X3 fit (R4 coordinates) supplies ρ(J); it is a separate fit
from this report's primary ρ. **Nothing here changes the call.**

**N7 at the DeltaNet layers between the attention layers** (seed 0; 2.5B / 10B):

| Layer | μ_doc share | Residual lag-1 autocorrelation | Lookahead increment at k = 1 / 4 | ρ(J), N7's fit |
|---|---|---|---|---|
| 14 | 0.052 / 0.052 | 0.296 / 0.321 | 0.0195 / 0.0011; 0.0179 / 0.0009 | 0.265 / 0.253 |
| 18 | 0.061 / 0.060 | 0.344 / 0.348 | 0.0232 / 0.0015; 0.0221 / 0.0013 | 0.287 / 0.283 |
| 22 | 0.121 / 0.132 | 0.419 / 0.433 | 0.0267 / 0.0018; 0.0266 / 0.0017 | 0.286 / 0.287 |
| 26 | 0.180 / 0.194 | 0.413 / 0.419 | 0.0236 / 0.0015; 0.0236 / 0.0014 | 0.255 / 0.257 |

- The DeltaNet layers fall smoothly between their attention neighbours on every measure:
  - the share rises with depth;
  - the k = 1 increment peaks at layers 20–22;
  - beyond k = 4 the increment is ≈ 0.001 (one-token lookahead).
- ρ(J) is 0.25–0.29 at every layer, inside the gradient-like band (≤ 0.35). At layer 24 it matches this report's
  primary value (0.27).

**N7 for the 5B seeds 1–2, against seed 0:**
- At layers 24 and 28 the three seeds agree within 0.008 in share, 0.001 in the k = 1 increment and 0.002 in ρ(J). For
  example, layer 24: share 0.166 / 0.161 / 0.158; ρ(J) 0.269 / 0.268 / 0.270.
- Layer 20 varies more in share: 0.109 / 0.122 / 0.100.

**Not computed:** the eigenvalue-split ranges and the CIs of the secondary operator statistics. They need EJ code that
does not exist yet.
