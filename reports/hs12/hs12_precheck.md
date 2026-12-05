# HS-12 pre-check: DeltaNet decay and write strength, init vs trained (5 seeds, d2.5B)

Per Gated DeltaNet layer: bias-only decay half-life h0 = ln 2 / (exp(A_log) softplus(dt_bias)) (tokens), median over the 8 heads, init vs trained (mean over 5 seeds, [min-max]); the across-seed coefficient of variation of the sorted trained per-head values (median over heads); realized median decay timescale and write strength beta from X4 (trained only).

| Layer | h0 init | h0 trained | CV trained (sorted heads) | realized tau (median head) | CV | realized beta (median head) | CV |
|---|---|---|---|---|---|---|---|
| 1 | 19.62 [4.51-51.30] | 7.12 [1.25-18.98] | 0.91 | 0.47 | 0.55 | 0.493 | 0.17 |
| 2 | 10.55 [5.74-15.57] | 1.48 [0.47-2.08] | 0.53 | 0.27 | 0.56 | 0.368 | 0.15 |
| 3 | 12.66 [1.38-21.30] | 5.13 [0.49-11.01] | 0.93 | 1.17 | 0.73 | 0.582 | 0.06 |
| 5 | 20.19 [8.25-41.21] | 22.17 [6.18-61.30] | 1.06 | 67.54 | 1.11 | 0.560 | 0.27 |
| 6 | 22.20 [11.16-42.66] | 23.11 [9.18-56.29] | 0.79 | 62.78 | 0.59 | 0.488 | 0.25 |
| 7 | 8.02 [3.20-12.98] | 7.03 [2.66-11.55] | 0.37 | 6.80 | 0.56 | 0.574 | 0.08 |
| 9 | 5.98 [2.76-12.63] | 5.52 [2.56-11.69] | 0.50 | 6.95 | 0.49 | 0.553 | 0.12 |
| 10 | 16.82 [7.56-26.20] | 19.86 [8.19-30.50] | 0.36 | 87.74 | 0.53 | 0.431 | 0.13 |
| 11 | 10.23 [3.76-18.54] | 12.83 [4.61-23.68] | 0.37 | 39.11 | 0.38 | 0.509 | 0.21 |
| 13 | 21.38 [3.50-33.50] | 31.76 [4.08-51.46] | 0.58 | 340.96 | 0.80 | 0.362 | 0.29 |
| 14 | 13.40 [2.83-41.01] | 17.79 [3.04-54.92] | 0.76 | 183.35 | 0.97 | 0.500 | 0.23 |
| 15 | 22.66 [6.33-33.29] | 28.11 [6.76-42.23] | 0.55 | 263.38 | 0.66 | 0.306 | 0.32 |
| 17 | 18.35 [7.70-37.78] | 23.73 [7.99-52.54] | 0.59 | 266.99 | 0.65 | 0.433 | 0.16 |
| 18 | 23.82 [7.23-42.18] | 30.27 [7.52-49.94] | 0.64 | 110.28 | 0.74 | 0.457 | 0.30 |
| 19 | 8.40 [3.05-15.76] | 9.81 [4.05-19.11] | 0.49 | 34.51 | 0.40 | 0.547 | 0.13 |
| 21 | 8.51 [6.71-11.97] | 10.25 [7.64-14.07] | 0.44 | 86.73 | 0.76 | 0.525 | 0.14 |
| 22 | 27.19 [11.38-80.67] | 33.82 [14.23-100.59] | 0.77 | 469.65 | 0.87 | 0.367 | 0.20 |
| 23 | 17.33 [3.65-30.30] | 20.55 [4.75-35.12] | 0.55 | 171.93 | 0.59 | 0.455 | 0.17 |
| 25 | 7.05 [3.14-14.11] | 8.90 [3.59-19.82] | 0.58 | 198.30 | 0.72 | 0.659 | 0.11 |
| 26 | 15.69 [2.85-31.80] | 19.01 [3.01-38.20] | 0.63 | 378.11 | 0.68 | 0.549 | 0.23 |
| 27 | 23.24 [5.44-52.81] | 28.25 [5.58-65.77] | 0.64 | 453.08 | 0.90 | 0.515 | 0.28 |

**Same-head shift, init → trained** (median log₂(trained / init) of h0 over heads and seeds):
- layers 1–3: −1.4, −2.9, −1.3, i.e. 2.4–7× shorter;
- layers 5–7: −0.2 … −0.1;
- layers 9–27: +0.1 … +0.4, i.e. 1.1–1.3× longer.

**Qwen3.5-0.8B-Base** (trained far longer; bias-only h0 per DeltaNet layer, median over heads [min, max]):
- the medians range from 1.1 to 405 tokens, with no monotone depth pattern;
- within a layer, heads span from < 1 token to > 10³ tokens; one layer-0 head is effectively persistent (> 10⁸).

## Reading for HS-12 (D-066 question: do the seeds converge to a consistent per-layer distribution that differs from the init?)
- **Decay (A_log, dt_bias): no for layers 5–27.**
  - The trained bias-only half-lives stay close to each seed's random init (same-head shift ×0.9–1.3).
  - The across-seed spread of the sorted per-head values is large (CV 0.36–1.06), as is that of the realized timescales
    (CV 0.38–1.11).
  - At 2.5B tokens the seeds keep their init draw rather than converging. **HS-12 is not well-defined for these
    layers.**
- **Layers 1–3: yes, consistently.** Every seed shortens these decays 2.4–7× (to median h0 ≈ 1.5–7 tokens), matching
  S-b/X4 (layers 1–3 are near-memoryless). A narrow HS-12 (fast decay in layers 1–3 at init) is well-defined. Its
  expected benefit is small: S-b found these layers cost < 0.005 bpb when made memoryless.
- **Write strength (β = σ(in_proj_b x)):** the realized median β per head is consistent across seeds (CV 0.06–0.32;
  0.31–0.66 by layer). But it has no bias parameter, so matching it at init would mean changing `in_proj_b`'s init or
  adding a bias. That is a design change, not an initialization.
- **Long-trained reference (Qwen3.5):** far wider decay spreads than our init or our trained seeds. A long-tailed
  decay init (some near-persistent heads) is a separate idea, close to H6's protected slow heads.
