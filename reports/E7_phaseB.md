# E7 phase B: energy reranking (gate G6)

**Prereg:** `docs/prereg/E7.md` (with the N11 amendment). **Data:** phase A (`reports/E7_phaseA_data.md`).
**Run:** Spark, 2026-12-05 09:12 → 2026-12-06 10:29, interleaved with higher-priority jobs. GPU time ≈ 8 h:
- features ≈ 1.6 h;
- training V1 2.65 h and V2 2.6 h (the same budget);
- scoring ≈ 1 h;
- reranking 11 min. **Metrics:** `reports/E7_metrics.json` (commit 72fa7d2, clean); reranking in `data/e7/rerank_*.json`.
95% CIs are percentile bootstraps over contexts (1,000 resamples), paired for differences.

## Result

**G6: FAIL.** V2 beats neither V0 nor V1 on the held-out negative type T6, and it does not beat V1 on the held-out
generator.

- **The energy head works on what it was trained to see.** V1 and V2 rank the gold block first ≈ 2.7× as often as the
  proposal's log-probability (V0): 0.230 and 0.215 against 0.084 on test, the same on OOD.
- **It does not transfer to the held-out factual swap (T6).** The gold block against the same block with one number or
  name swapped is ranked correctly by V0 in 94% of contexts, by V1/V2 in only 78%. The energy heads learned
  topic, style and fluency (T1–T5), not factual consistency within the document.
- **The held-out generator** (`s1_5B_d` samples): V1 0.706 > V2 0.681 > V0 0.584 (two-way). The energy heads transfer
  to another model's samples, and V2's trajectory features make it slightly worse.
- **The trajectory and context features (V2) add nothing.**
  - V2 ≈ V1 on overall ranking accuracy (CIs overlap; V2 a little lower).
  - V2 is lower on the held-out generator (−0.025, CI −0.032 … −0.020), and ≈ V1 on T6 (+0.005, CI −0.010 … +0.018).
  - The N11 context features were expected to separate T3 and T5. They did not in the two-way comparisons (T3 0.982
    against 0.984, T5 0.957 against 0.956); pooled AUROC is up by ≈ 0.01.
- **Reranking proxy:** no score picks a better continuation than a random proposal sample. V1 is slightly worse
  (+0.012 nats on the next 32 gold tokens, CI +0.005 … +0.020).
- **V3:** α tuned on val is 0 for both V1 and V2 (adding log p never helped on val), so V3 = V1/V2.

**Interpretation rule (prereg):** "if V1 ≈ V2 and both beat V0, the energy head is useful but the trajectory features
add nothing". That holds for overall ranking and the held-out generator. **But both heads lose to V0 on T6,** so the
head is useful as a detector of model-generated text, not as a consistency checker. For E8 this means:
- trajectory features of the kind tested here are not worth carrying forward;
- a consistency-aware objective would need negatives like T6 in training.

## G6 (gating): paired differences in two-way ranking accuracy

| Comparison | T6, test | T6, OOD | Held-out generator, test |
|---|---|---|---|
| V2 − V0 | **−0.162** (−0.179 … −0.145) | **−0.184** (−0.210 … −0.155) | **+0.097** (+0.084 … +0.109) |
| V2 − V1 | +0.005 (−0.010 … +0.018) | −0.012 (−0.035 … +0.010) | **−0.025** (−0.032 … −0.020) |

- (i) T6: fail (V2 < V0).
- (ii) held-out generator: fail (V2 < V1).
- OOD: the held-out generator exists only for test contexts, so the OOD part rests on T6, which fails.

## Ranking accuracy and MRR (gold among all candidates)

| Split | Variant | Ranking accuracy (95% CI) | MRR (95% CI) |
|---|---|---|---|
| test (5,000) | V0 (sum log p) | 0.084 (0.076 … 0.091) | 0.272 (0.265 … 0.279) |
| | V1 | **0.230** (0.218 … 0.242) | **0.438** (0.429 … 0.448) |
| | V2 | 0.215 (0.203 … 0.226) | 0.421 (0.412 … 0.431) |
| OOD (2,000) | V0 | 0.077 (0.065 … 0.089) | 0.268 (0.257 … 0.279) |
| | V1 | **0.228** (0.211 … 0.247) | **0.438** (0.423 … 0.453) |
| | V2 | 0.225 (0.207 … 0.243) | 0.430 (0.416 … 0.444) |

- V0's sum and mean give identical rankings, because every candidate has 16 tokens.
- Each context has 8 proposal samples (T4) among its candidates, and the proposal prefers its own samples. So V0 rarely
  puts the gold block first.

## Two-way ranking accuracy per negative type (gold vs each negative of the type)

| Type | V0 test | V1 test | V2 test | V0 OOD | V1 OOD | V2 OOD |
|---|---|---|---|---|---|---|
| T1 random | 0.992 | 0.997 | 0.997 | 0.977 | 0.994 | 0.991 |
| T2 in-batch, similar tokens | 0.973 | 0.994 | 0.992 | 0.936 | 0.981 | 0.980 |
| T3 nearest-neighbour document | 0.974 | 0.984 | 0.982 | 0.962 | 0.974 | 0.969 |
| T4 proposal samples | 0.425 | **0.651** | 0.631 | 0.427 | **0.649** | 0.639 |
| T5 same document, ≈ 200 tokens later | 0.943 | 0.956 | 0.957 | 0.919 | 0.939 | 0.927 |
| **T6 one name/number swapped (held out)** | **0.944** | 0.778 | 0.783 | **0.932** | 0.761 | 0.748 |
| **Held-out generator (`s1_5B_d`)** | 0.584 | **0.706** | 0.681 | — | — | — |

**AUROC (pooled over contexts)** shows the same pattern:
- T6: V0 0.725, V1 0.607, V2 0.630;
- held-out generator: 0.564, 0.614, 0.627.

Pooling hurts V0 on T6 relative to its two-way score, because log-probability levels differ between contexts.

**Calibration** (two-way ECE):
- V1 and V2 are well calibrated on T1–T3 and T5 (≤ 0.025).
- Both are poorly calibrated on T4 (≈ 0.16–0.17) and T6 (≈ 0.05–0.07).

## Reranking proxy

Each method picks the best of the context's 8 proposal samples. The measure is the mean NLL (nats per token) of the
next 32 gold tokens under `s0_10B_d`, given the context plus the chosen block. Lower is better.

| Choice | Test (5,000) | OOD (1,999) |
|---|---|---|
| gold block (reference) | 2.487 | 2.708 |
| random sample (reference) | 3.264 | 3.417 |
| V0 | 3.268 | 3.418 |
| V1 | 3.280 | 3.419 |
| V2 | 3.275 | 3.418 |

| Paired difference | Test | OOD |
|---|---|---|
| V1 − V0 | +0.012 (+0.005 … +0.020) | +0.001 (−0.010 … +0.010) |
| V2 − V0 | +0.007 (−0.001 … +0.014) | −0.000 (−0.010 … +0.010) |
| V2 − V1 | −0.006 (−0.011 … −0.001) | −0.001 (−0.008 … +0.006) |
| V0 − random | +0.004 (−0.004 … +0.011) | +0.001 (−0.010 … +0.011) |

- **None of the scores picks a block that helps the continuation** more than a random sample does. The gap to the gold
  block (≈ 0.78 nats) is untouched.
- V1's choice is slightly worse on test. The energy head prefers blocks that look like real text, but those are not the
  blocks that make the next tokens predictable.

## Compute

- V1 and V2 score each candidate with a fine-tuned copy of the proposal model (layers 21–28 trainable). The frozen
  layers 1–20 and the context prefix can be shared.
- So scoring 8 candidates costs ≈ 8 × the proposal's per-block forward over layers 21–28, plus one shared pass over the
  context. V2 adds the feature extraction at layer 24 of the baseline (one more frozen pass).
- With no reranking gain, compute-normalized gains are moot.

## What this means

1. **G6 fails, so no E7 follow-up is gated in.** E7 is closed (D-074); E8 stays parked, because its trigger was not
   met. The energy head is a good detector of model-generated text, and it transfers to another model's samples (two-way
   against the proposal's own samples 0.65, log p 0.43; against the held-out generator 0.71, log p 0.58). It is 2.7×
   better than log p at putting gold first.
2. **It is worse than log p at catching factual swaps (T6).** The tested trajectory and context features (V2) add
   nothing over the plain head.
3. **For E8:** don't carry the trajectory features forward. If a consistency scorer is wanted, train with T6-style
   negatives (entity and number swaps); also report two-way and pooled metrics, because they rank V0 differently.
