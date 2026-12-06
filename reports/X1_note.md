# X1 (reduced): SmolLM2 across training. Lookahead and influence distance grow with size, not with tokens

**Question** (D-062 Q4; the 135M series per D-066 Q5): do the one-token lookahead gain and the mean influence distance
grow with training tokens, or only with model size?

**Data:**
- SmolLM2-135M intermediate checkpoints at 252B, 503B, 1.01T, 1.51T and 2.01T tokens;
- SmolLM2-360M intermediate checkpoints at 252B, 503B, 1.01T, 2.01T, 3.02T and 4.03T tokens;
- the released finals of 135M, 360M and 1.7B (from N10).

**Measures** (probe_ood, last layer; 95% document bootstraps, paired between models):
- the μ_doc share of the state;
- the k = 1 lookahead gain on the residual target;
- the mean influence distance (X5 / N9).

Tables: `reports/X1_smollm2_table.md`. Values: `reports/X1_smollm2_metrics.json`. Figure:
`reports/figures/X1_smollm2_tokens.png`. Run on the Spark, 2026-12-06 10:31–12:50.

**Regime caveat (D-064):**
- Every intermediate checkpoint has RoPE θ 1e4 and 2,048 positions.
- The finals went through a long-context stage (θ 1e5, 8,192 positions), so finals and intermediates are not on the
  same footing.
- The LR phase (20% WSD decay) is inferred from the schedule, not published.

## Answer: with model size, not with training tokens

**With training tokens** (within each series, stable-phase checkpoints): none of the three measures grows.

| Measure | 135M (252B → 1.51T) | 360M (252B → 3.02T) |
|---|---|---|
| Share | 0.189 → 0.187 (paired change ≤ 0.003) | 0.199 → 0.186 (−0.012) |
| Lookahead gain | 0.0189 → 0.0186 | 0.0215 → 0.0205 (paired −0.0006 to −0.0010) |
| Influence distance (ood) | 5.4 → 6.7, CI includes 0 | 17.9 → 13.8, CI includes 0 |

**With size at equal tokens** (360M − 135M, same regime):

| Tokens | Lookahead gain | Influence distance (ood) |
|---|---|---|
| 252B | +0.0027 (+0.0025 … +0.0029) | +12.5 (+2.8 … +23.5) |
| 503B | +0.0020 | +11.5 |
| 1.01T | +0.0019 | +9.0 |
| 2.01T | +0.0029 | +7.3 (+3.7 … +12.1) |

- The lookahead gain is larger in the bigger model at every token count, and so is the influence distance on ood.
- Share differences are small and change sign (+0.010 … −0.008).
- The finals agree. 360M − 135M: lookahead +0.0012, influence distance +5.6. 1.7B has the highest share and the
  longest ood influence distance (14.4) of the finals; 1.7B − 360M is +3.7, with a CI that includes 0.

**The LR decay shifts both series the same way.** At the decay checkpoint (inferred), compared with the series' first
checkpoint:
- the share is higher: 135M +0.013, 360M +0.019;
- the lookahead gain is lower: −0.0011 and −0.0024.

The long-context stage adds a little more share (+0.007 / +0.009) and changes lookahead by less than 0.0005.

## Reading

- Lookahead depth and influence range in this family are set by model size. Training longer at a fixed size does not
  deepen them, from 252B tokens up to 3T.
- For TCELM, the one-token-lookahead finding at 0.48B parameters and 2.5–10B tokens is not something more tokens would
  remove. A larger model would show more lookahead and longer influence, not a different kind.
- Within each model, the decay phase raises the document-level share and lowers the lookahead gain. Use the same phase
  when comparing checkpoints.
