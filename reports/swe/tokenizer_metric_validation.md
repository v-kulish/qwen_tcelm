# Which intrinsic tokenizer metric tracks Δbpb? (the planner's addendum 2026-12-09 evening §3; descriptive)

**Script:** `scripts/swe_metric_validation.py` (`metrics`, then `analyse` after Bm s0); numbers in
`reports/swe/metric_validation.json`.

**Units:** three arms against A (B128, B64, Bm128) × the 15 language and genre subsets of docval, 45 points.
- **Δbpb** = the arm's docval bpb on the subset − the mean of A's three seeds there.
- **Metric differences** = the tokenizer's value on the subset's text − A_128k's, with swellm's D-058 definitions (the
  reference analyzer is B_128k's lexicon; `~/swe_llm` read only).
- **Robustness metrics** (§2: non-local damage and token cost under OCR 3% and old spelling) have one value per
  tokenizer, so they vary only between arms.

**Caveats:**
- Only three arms. Any metric that orders B128, B64 and Bm the same way gets the same between-arm correlation.
- The subsets are shared across arms, and many subset Δs are within two of A's SDs there (SD 0.0005–0.005). The
  points are not independent, so no p-values are given.

## 1. Between arms (means over the 15 subsets)

| Arm | Δbpb | token overhead | rare-form stem visible | boundary precision | boundary recall | single-char share |
|---|---|---|---|---|---|---|
| B128 | **−0.0042** | +7.4% | +0.54 | +0.58 | +0.83 | +0.030 |
| B64 | −0.0024 | +12.6% | +0.43 | +0.45 | +0.80 | +0.025 |
| Bm128 | **+0.0002** | +1.2% | +0.31 | +0.37 | +0.27 | +0.012 |

(All metric columns are differences from A_128k. "Rare-form stem visible" is the share of rare inflected forms whose
lexicon stem appears as a token.)

- **Morphological alignment orders the arms the way Δbpb does.** The three alignment metrics are rare-stem visibility,
  boundary precision and the single-character share. Each runs B128 > B64 > Bm, the same order as the gains.
- **Token overhead does not.** B64 makes the most extra tokens and sits in the middle. Bm makes almost none and
  gains nothing.
- **Bm's alignment is partial.** It makes rare stems visible in 0.58 of rare forms on Bokmål, against B128's 0.91
  and A's 0.28. That is about half of B's alignment, and about half of B's Bokmål gain (−0.0063 against −0.0110).

## 2. Spearman correlations with Δbpb

Negative means that a larger difference from A goes with a lower bpb. The table lists the metrics with the largest
pooled |ρ|, plus overhead.

| Metric difference | pooled (45) | partial, overhead held | within subset | B128 (15) | B64 (15) | Bm128 (15) |
|---|---|---|---|---|---|---|
| single-char share | **−0.61** | −0.67 | −0.59 | −0.64 | −0.40 | −0.53 |
| rare-form stem visible | **−0.55** | −0.57 | −0.41 | −0.66 | +0.06 | −0.48 |
| byte-fallback share | +0.41 | +0.43 | +0.35 | +0.36 | +0.48 | −0.11 |
| seed-block share | −0.41 | −0.44 | −0.41 | −0.44 | −0.10 | −0.37 |
| token cost, old spelling (per arm) | +0.41 | +0.43 | +0.60 | – | – | – |
| non-local damage, old spelling (per arm) | −0.38 | −0.41 | −0.55 | – | – | – |
| boundary precision | −0.33 | −0.36 | −0.51 | +0.01 | +0.17 | −0.13 |
| boundary recall | −0.25 | −0.37 | −0.36 | +0.14 | +0.40 | −0.28 |
| **token overhead** | **−0.03** | – | −0.16 | +0.19 | +0.36 | +0.37 |

"Within subset" subtracts each subset's mean over the three arms from both sides. Only the arms' differences on the
same text remain.

**What holds up:**
- **Rare-stem visibility** tracks Δbpb across subsets inside B128 (−0.66) and inside Bm (−0.48), not inside B64
  (+0.06). It also orders the arms.
- **The single-character share** tracks Δbpb inside all three arms (−0.40 to −0.64). Read it with care: B-family
  tokenizers use more single characters on the other Nordic languages, where they also gain. So it may stand in for
  the language.
- **Token overhead predicts nothing** (pooled −0.03). Inside each arm its sign is the wrong way (+0.19 to +0.37):
  subsets where a tokenizer spends more tokens than A tend to come out worse.

**What can't be separated:** the robustness metrics. Non-local damage is a property of the arm (B128 0.25, B64 0.24,
Bm 0.05 under old spelling). With three arms its correlation only restates that the damaged arms are the ones that
gained. Old Swedish does not support damage as a cost: B128 is +0.0020 there, B64 −0.0017, and Bm, with A-like
robustness, is the worst at +0.0065 (3.3 of A's SDs; `tok_robustness.md` §4).

## 3. Reading

On this evidence, the B family's gain goes with how often a word's stem shows up as its own token. It does not go
with the number of tokens. That fits the Bm readings registered in `docs/prereg/swe_Bm.md` §6:
- Bm keeps A's token count;
- it makes rare stems visible about half as often as B;
- it lands at A's bpb overall, keeping part of B's gain where alignment helps most (Bokmål, German, Nynorsk).

A test that could separate these metrics needs more tokenizers, varying alignment at a fixed token count. Three arms
can't do it.
