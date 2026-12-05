# E5 pre-checks S-e: frequency-decile loss, the mean-state prior, rare-token geometry (2026-12-05)

> **Status: complete (CPU, no verdict rule).** D-066 asked for S-e before deciding on E5 (roadmap X-5: logits +=
> β · log p0(w), p0 from unigram counts).
> - **Loss sits in the rare tokens.** Mass deciles 0–2 (the rarest 30% of val_fwe targets) carry 45.1% of the NLL
>   at 2.5B in every seed, and 44.7% at 10B. Decile 0 spans 78% of the vocabulary. ECE is small (0.86 points at 2.5B,
>   slightly overconfident in almost every bin).
> - **The trained models already carry a unigram prior in their mean final state.** The mean logit z̄ = E h̄
>   follows log p0 with Pearson 0.84, Spearman 0.79 and slope 1.11 (5 seeds at 2.5B, slope 1.08–1.15). Seed 0 reaches
>   1.18 at 10B; the untrained model has 0. h̄ is 0.77 of the mean state norm, and z̄ is 44% of a position's logit
>   variance across the vocabulary.
> - **Rare-type embeddings are not degenerate,** but frequency is in their geometry. Their norm matches frequent
>   types (4.6 vs 4.5 at 2.5B); they lean further toward the vocabulary mean (cos 0.48 vs 0.26) and neighbour each other
>   (54% rare nearest neighbours, base rate 20%). The 85 never-seen types are not at init: 0.84 × init plus one shared
>   shift against h̄, which grows with training.
> - **For E5:** at 2.5B there is no missing unigram prior for E5 to add. What E5 could still change is the early
>   trajectory and the part of the final state the model spends on the prior; these numbers do not measure either.
> - Numbers: `reports/E5_precheck_Se.json` (`scripts/e5_precheck_se.py`, CPU, 24 min).

## 1. Definitions

- **p0** is E5's own prior: log p0(w) = log((c_w + 1) / Σ(c + 1)), c = `data/unigram_counts.npz` `all`, the counts of
  all 10.5B prepared training tokens (add-1 smoothing, as `LogitPriorConfig` and `TCELM.load_unigram_prior`). The
  2.5B models saw about a quarter of these tokens.
- **Mass deciles** (check 1, from the E0 eval): val_fwe target tokens in 10 equal-mass groups by the training count
  of the target, decile 0 = rarest. Each holds 2.5M of the 25.0M targets, so each contributes one tenth of the
  mean loss.
- **Type deciles** (checks 2–3): the 49,067 vocabulary types with count ≥ 1, in 10 equal-size groups (4,906–4,907
  types) by training count, d0 = rarest. The 85 types with count 0 ("never seen") are a separate group.
- The baseline has no logit bias (`logit_prior.enabled: false`, no LM-head bias); the LM head is the tied embedding.

## 2. Check 1: loss by frequency decile and ECE (E0 eval outputs, not recomputed)

Source: `reports/eval/s<k>/h100/packed_{2p5B,5B,10B}.json`, keys `freq_deciles_val_fwe.buckets[].loss` (val_fwe,
packed protocol) and `ece_val_fwe_small` (15 equal-width bins of the top-1 probability). Available: 5 seeds at 2.5B,
seeds 0–2 at 5B, seed 0 at 10B.

**Loss by mass decile, val_fwe** (nats per token):

| Decile | Training count | Types in range | 2.5B, 5 seeds: mean [min–max] | Share of total NLL | `s0` 2.5B | `s0` 5B | `s0` 10B | `s0` Δ 2.5B→10B (rel.) | Share of the reduction |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 43–86k | 38,235 | 4.590 [4.584–4.594] | 16.5% | 4.590 | 4.343 | 4.169 | 0.422 (9.2%) | 19.6% |
| 1 | 86k–298k | 6,932 | 4.109 [4.105–4.114] | 14.8% | 4.109 | 3.901 | 3.751 | 0.358 (8.7%) | 16.6% |
| 2 | 298k–774k | 2,335 | 3.852 [3.847–3.856] | 13.9% | 3.852 | 3.672 | 3.540 | 0.311 (8.1%) | 14.5% |
| 3 | 774k–1.8M | 914 | 3.520 [3.515–3.522] | 12.7% | 3.520 | 3.364 | 3.246 | 0.274 (7.8%) | 12.7% |
| 4 | 1.8M–4.7M | 384 | 3.115 [3.112–3.118] | 11.2% | 3.115 | 2.983 | 2.882 | 0.233 (7.5%) | 10.9% |
| 5 | 4.7M–21M | 118 | 2.810 [2.808–2.813] | 10.1% | 2.810 | 2.708 | 2.632 | 0.178 (6.3%) | 8.3% |
| 6 | 21M–49M | 31 | 1.981 [1.979–1.982] | 7.1% | 1.981 | 1.911 | 1.854 | 0.127 (6.4%) | 5.9% |
| 7 | 49M–145M | 11 | 1.501 [1.500–1.502] | 5.4% | 1.500 | 1.446 | 1.399 | 0.102 (6.8%) | 4.7% |
| 8 | 145M–366M | 5 | 1.198 [1.197–1.200] | 4.3% | 1.198 | 1.156 | 1.119 | 0.079 (6.6%) | 3.7% |
| 9 | 366M–411M | 3 | 1.138 [1.138–1.140] | 4.1% | 1.138 | 1.104 | 1.071 | 0.067 (5.9%) | 3.1% |
| all | | 49,152 | 2.782 [2.779–2.784] | | 2.781 | 2.659 | 2.566 | 0.215 | |

"Types in range" counts the vocabulary types whose training count falls in the decile's range (from the unigram
counts). 184 types have a count below 43 (85 of them 0) and are never a val_fwe target.

- **The loss is concentrated in the rare deciles.** Deciles 0–2, the rarest 30% of target tokens, carry **45.1%** of
  the total NLL at 2.5B (all 5 seeds 45.12–45.14%). Deciles 7–9 carry 13.8%. Decile 0 alone, 4.59 nats, is 4.0×
  decile 9.
- Decile 0 is most of the vocabulary: **38,235 of the 49,152 types** (78%) have training counts in its range. A
  frequency prior acts mainly on these types.
- **More training does not change the shape.** The share of deciles 0–2 is 45.1% (2.5B), 44.8% (5B, seeds 0–2:
  44.80–44.82%), 44.7% (10B, `s0`). From 2.5B to 10B, decile 0 falls by 0.42 nats (9.2%) and decile 9 by 0.07 (5.9%);
  deciles 0–2 give 50.7% of the total reduction. Rare tokens improve most in absolute and relative terms, but stay
  the largest part of the loss.
- **Seed spread is small:** the 5-seed SD per decile at 2.5B is 0.0007–0.0039 nats (decile 0: 0.0039, range 0.010).
  An E5 variant that moves decile 0 by more than ~0.01 nats leaves the 5-seed range.

**ECE, val_fwe_small** (top-1 confidence):

| Model | ECE | Accuracy | Mean confidence | Bins with conf > acc | Largest bin gap |
|---|---|---|---|---|---|
| 2.5B, 5 seeds: mean [min–max] | 0.0086 [0.0084–0.0088] | 0.4461 [0.4457–0.4464] | 0.4546 [0.4544–0.4548] | 14–15 of 15 | 0.018–0.020 |
| 5B, seeds 0–2 | 0.0074 [0.0072–0.0076] | 0.4611 [0.4610–0.4614] | 0.4686 [0.4683–0.4688] | 15 of 15 | 0.015–0.016 |
| `s0` 10B | 0.0066 | 0.4730 | 0.4796 | 14 of 15 | 0.015 |

- The models are slightly **overconfident at almost every confidence level**, so ECE ≈ mean confidence − accuracy.
  The gap is under 1 point and shrinks with training (0.86 → 0.66 points from 2.5B to 10B).
- ECE uses the top-1 token only, which is mostly a frequent token. It does not measure the probabilities given to
  rare tokens.

## 3. Check 2: does the mean final state, through the unembedding, carry log p0?

**Method:**
- Sample: 64 val_fwe documents from E1's `probe_id` (first 512 tokens, each document its own sequence from position
  0; drawn with `rng_for(e1_seed, "e5_se")`, ids in the JSON), 32,768 positions. Also 64 val_cosmo documents for
  `s0_2.5B_d` and `s0_10B_d`.
- h̄ = mean over all positions of the final hidden state after the final norm (the LM head's input). z̄ = E h̄, E the
  tied embedding; no logit bias exists.
- The head is linear, so z̄ is also the mean of the per-position logits. The mean log-probability of each type
  differs from z̄ by one constant (the mean log-partition; checked, SD of the difference < 1e-6), so its correlation
  and slope against log p0 are the same as z̄'s.
- Also reported: the log of the model's marginal, log mean_t p_t(w) (not linear in h).
- Fit: Pearson, Spearman and the least-squares slope of z̄ on log p0 over the 49,067 seen types ("all 49,152" in the
  JSON gives the same picture).
- Forward on CPU in FP32 with the BF16 export weights and the reference kernels. The gated delta rule ran batched
  over documents in transformers' pure-torch chunked form; it matches `kernels.gdr_naive` to 3.6e-7 on random inputs
  and to 5e-7 relative on a 2-document forward of `s0_2.5B_d`.
- Sanity: the sample NLL of `s0_2.5B_d` is 2.768 on val_fwe documents (packed val_fwe 2.781) and 1.924 on val_cosmo
  documents (packed val_cosmo 1.874).

**Results** (seen types; slope SE over types 0.003–0.004):

| Model | Set | Pearson | Spearman | Slope | Slope, log marginal | ‖h̄‖ / mean ‖h_t‖ | Var_w(z̄) / mean_t Var_w(z_t) | Sample NLL |
|---|---|---|---|---|---|---|---|---|
| `s0_init` | fwe | 0.007 | 0.008 | 0.000 | 0.000 | 0.064 | 0.004 | 10.997 |
| 2.5B, 5 seeds: mean [min–max] | fwe | 0.841 [0.833–0.849] | 0.788 [0.774–0.802] | **1.107 [1.078–1.153]** | 1.283 [1.271–1.295] | 0.769 [0.759–0.781] | 0.444 [0.431–0.462] | 2.769 [2.765–2.772] |
| `s0_2.5B_d` | fwe | 0.849 | 0.802 | 1.078 | 1.271 | 0.759 | 0.431 | 2.768 |
| `s0_5B_d` | fwe | 0.832 | 0.781 | 1.118 | 1.293 | 0.739 | 0.425 | 2.649 |
| `s0_10B_d` | fwe | 0.825 | 0.766 | 1.178 | 1.311 | 0.693 | 0.424 | 2.563 |
| `s0_2.5B_d` | cosmo | 0.841 | 0.821 | 1.117 | 1.443 | 0.731 | 0.413 | 1.924 |
| `s0_10B_d` | cosmo | 0.818 | 0.779 | 1.346 | 1.516 | 0.680 | 0.419 | 1.641 |

**z̄ by type decile** (val_fwe; z̄ and log p0 each centered on their mean over seen types; nats):

| | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | d9 | never seen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| log p0 | −2.78 | −1.08 | −0.75 | −0.53 | −0.29 | −0.01 | 0.34 | 0.78 | 1.43 | 2.90 | −10.42 |
| z̄, 2.5B 5-seed mean | −2.99 | −1.36 | −0.89 | −0.65 | −0.37 | −0.03 | 0.33 | 0.89 | 1.64 | 3.43 | −4.99 |
| z̄, `s0_10B_d` | −3.13 | −1.48 | −0.95 | −0.70 | −0.40 | −0.04 | 0.35 | 0.95 | 1.75 | 3.65 | −6.24 |

- **Yes, the mean direction carries a log-frequency prior, at slope ≈ 1.1.** z̄ tracks log p0 over the whole range of
  seen types: the decile means lie close to the identity line, with a slope a little above 1 throughout. log p0
  explains 71% of z̄'s variance over types (Pearson² at 2.5B). The untrained model has none (Pearson 0.007).
- **It is the same prior in every seed:** z̄ of the 5 seeds at 2.5B correlate at Pearson 0.989 (mean over pairs).
- **It is a large part of the output.** h̄ is 0.77 of the mean final-state norm (2.5B, 5 seeds), and the shared mean
  logit vector is 44% of a position's logit variance across the vocabulary. With training, seed 0's h̄ share falls
  (0.76 → 0.74 → 0.69 at 2.5B / 5B / 10B), the variance share stays (0.43 → 0.42), and the slope rises a little
  (1.08 → 1.12 → 1.18).
- Excluding position 0 changes nothing (`s0_2.5B_d` slope 1.079 vs 1.078).
- **cosmo:** same picture against the pooled p0, with a steeper slope (1.12 at 2.5B, 1.35 at 10B). The per-domain counts
  (`fineweb_edu`, `cosmopedia_v2` keys) were not used.
- **The marginal is steeper** (slope 1.27–1.30 on fwe, 1.44–1.52 on cosmo). That is expected on 64 documents: a
  rare type is off-topic in most documents, so its average probability in a small sample is below its corpus rate.
  It is not a calibration measure.
- **Never-seen types** get a mean logit 5.0 nats below the seen-type mean (5 seeds 4.5–5.8; 6.2 at 10B), in the
  bottom 1% of the vocabulary. Add-1 log p0 would put them 10.4 below.

## 4. Check 3: rare-token embedding geometry (tied embedding, BF16 export values)

**Method:**
- Groups: type deciles d0–d9 by training count (d0 = counts 1–7,847, d9 = counts ≥ 220,546) and the 85 never-seen
  types. Type deciles d0–d7 (counts ≤ 96k) all fall inside check 1's mass decile 0.
- Anisotropy: cosine of each row to the unweighted mean of all 49,152 rows.
- Nearest neighbour: highest cosine over the other 49,151 rows. "Rare neighbour" = a neighbour in d0, d1 or the
  never-seen group (20.1% of the vocabulary; the same-group base rate is 10%).
- Initialization: `TCELM.init_weights` draws the embedding first, N(0, 0.02²) from `manual_seed(init_seed)`. It was
  rebuilt here (aarch64) and rounded to BF16. Against the x86_64 `s0_init` export, 0.011% of entries differ, by one
  BF16 step at most (2.4e-4; D-035).
- The embedding has no weight decay (`param_groups`), so a type that never occurs moves only through the softmax
  gradient of the LM head.

**By type decile, `s0_2.5B_d`** (in brackets: `s0_10B_d`; init: every group has norm 0.64, cosine to the mean 0.005,
nearest-neighbour cosine 0.13, same-group neighbour ≈ 10%):

| Group | Training count | Norm | Cos to vocab mean | Cos to h̄ | NN cosine | NN in same group | NN rare | Top-10 NN rare |
|---|---|---|---|---|---|---|---|---|
| never seen | 0 | 1.98 [4.88] | 0.86 [0.78] | −0.74 | 0.93 [0.99] | 86% | 100% | 100% |
| d0 | 1–7.8k | 4.58 [10.36] | 0.48 [0.56] | −0.30 | 0.55 [0.62] | 34% | 54% | 80% |
| d1 | 7.8k–14k | 4.86 [10.91] | 0.43 [0.52] | −0.26 | 0.55 [0.62] | 12% | 25% | 52% |
| d2 | 14k–18k | 4.83 [10.79] | 0.43 [0.52] | −0.25 | 0.56 [0.63] | 10% | 18% | 40% |
| d3 | 18k–22k | 4.82 [10.75] | 0.42 [0.51] | −0.25 | 0.57 [0.64] | 10% | 16% | 35% |
| d4 | 22k–29k | 4.81 [10.70] | 0.41 [0.50] | −0.24 | 0.57 [0.65] | 10% | 14% | 29% |
| d5 | 29k–39k | 4.79 [10.64] | 0.39 [0.49] | −0.24 | 0.58 [0.65] | 11% | 11% | 24% |
| d6 | 39k–58k | 4.77 [10.57] | 0.38 [0.47] | −0.24 | 0.59 [0.67] | 11% | 10% | 20% |
| d7 | 58k–96k | 4.72 [10.45] | 0.36 [0.46] | −0.23 | 0.61 [0.69] | 13% | 7% | 14% |
| d8 | 96k–221k | 4.67 [10.29] | 0.33 [0.43] | −0.22 | 0.62 [0.70] | 18% | 4% | 10% |
| d9 | ≥ 221k | 4.49 [9.88] | 0.26 [0.38] | −0.20 | 0.66 [0.74] | 38% | 2% | 7% |

- **Norm does not track frequency** among seen types: 4.5–4.9 at 2.5B, 9.9–10.9 at 10B. The rarest decile is not
  shrunk or inflated. Never-seen types are the exception (1.98, three times their init).
- **Rare types lean toward the shared direction (anisotropy).** The cosine to the vocabulary mean falls steadily from
  0.48 (d0) to 0.26 (d9) at 2.5B. Every group points away from h̄ (cos −0.20 to −0.30, never seen −0.74), rare
  types more so: this is the geometry behind check 2's low mean logit for rare types. Anisotropy grows with
  training: ‖vocab mean‖ / mean norm is 0.39 (2.5B), 0.43 (5B), 0.48 (10B), and d0's cosine 0.48 → 0.56.
- **Rare types neighbour rare types.** 34% of d0's nearest neighbours are in d0 (base rate 10%), 54% are rare (base
  20%), and 80% of its top-10. The middle deciles are near the base rate; the frequent end clusters too (d9: 38% in
  d9). NN cosines are moderate (0.55 for d0, 0.66 for d9), so rare types are not collapsed onto each other.
- **Seeds agree** (2.5B, 5 seeds): d0 norm 4.58–4.63, cosine to the mean 0.480–0.493, NN cosine 0.546–0.552, same-group
  NN 33–36%.

**Never-seen types against their initialization:**

| Model | cos(e, e_init) | ‖e‖ / ‖e_init‖ | Coefficient on e_init | cos to e_init after removing the group's shift | ‖Group shift‖ | Shift directions: cos to the group mean | cos(shift, −h̄) |
|---|---|---|---|---|---|---|---|
| 2.5B, 5 seeds | 0.27 [0.25–0.29] | 3.12 [2.96–3.32] | 0.84 [0.81–0.86] | 0.97 [0.967–0.972] | 1.91 [1.81–2.05] | 0.996 | 0.76 [0.71–0.79] |
| `s0_5B_d` | 0.19 | 4.52 | 0.85 | 0.97 | 2.83 | 0.998 | 0.82 |
| `s0_10B_d` | 0.11 | 7.63 | 0.84 | 0.97 | 4.85 | 0.999 | 0.78 |
| d0 (seen, for contrast), 2.5B | 0.09 | 7.20 | 0.64 | 0.11 | 2.24 | 0.50 | 0.30 |

- **The 85 never-seen types are not at init.** Each is 0.84 × its init vector plus one shift shared by all 85 (the
  per-type shifts have cosine 0.996–0.999 to their mean). Remove that shift and the cosine to init is 0.97.
- The shift points against h̄ (cos 0.71–0.82) and grows with training (norm 1.9 → 2.8 → 4.9 at 2.5B / 5B / 10B). It
  is the softmax gradient of the tied head, the only gradient these rows get. It lowers their logit everywhere,
  which is what a frequency prior would do for them.
- They are 13 special tokens (`<|im_start|>`, `<jupyter_*>`, …), 24 byte-level characters, 26 whitespace runs (mostly
  with `\r\n`) and 22 code fragments. None is a val_fwe target (the rarest val_fwe target has training count 43).
- Seen rare types (d0) have left their init as far as every other decile (cos 0.09, norm × 7.2; all deciles × 7.0–7.6).

## 5. What this implies for an E5 frequency prior

- **Where the loss is:** deciles 0–2 carry 45% of val_fwe NLL, and decile 0 alone spans 78% of the vocabulary.
  These deciles also gain most from more data (51% of the 2.5B → 10B reduction).
- **No missing prior at 2.5B:** the baseline already applies a log-unigram prior through its mean state (z̄ slope 1.11
  against log p0, Pearson 0.84). It does so identically in every seed (z̄ r = 0.99) and keeps it to 10B (slope
  1.18). A fixed β · log p0 with β near 1 would supply something the trained model already computes.
- **What E5 could still change** (not measured here):
  - the early trajectory: the prior is absent at init and at full slope by 2.5B; this check has no checkpoint in
    between;
  - the budget the model spends on it: h̄ is 0.77 of the final-state norm, and the embeddings carry the matching
    geometry (rare types lean toward the shared direction, cos 0.48 vs 0.26 for d9).

  An E5 arm can be read on both: whether ‖h̄‖ / ‖h‖ and the z̄ slope drop, beside the loss.
- **Read-out:** per-decile loss is the sensitive measure. Decile 0's 5-seed range is 0.010 nats (SD 0.004), against
  0.005 for the total. ECE leaves little room: 0.86 points, slight overconfidence in almost every bin.
- **Never-seen types:** the model already pushes them down along one shared direction. Their mean logit is 5 nats
  below the seen-type mean, against 10.4 for add-1 log p0. None is a val_fwe target, so on val_fwe a prior affects
  the loss through them only via the normalization.
- **Per-domain prior:** against the pooled p0, the z̄ slope is steeper on cosmo than on fwe (1.12 vs 1.08 at 2.5B; 1.35
  vs 1.18 at 10B). Per-domain p0 was not tested here.

## 6. Caveats

- **Check 2 sample:** one sample of 64 documents × the first 512 tokens per set, from E1's probe_id (≤ 50% 13-gram
  overlap with training). The type-level slope SE (0.003–0.004) treats types as independent and understates the
  uncertainty; the 5-seed range (1.08–1.15) is the better error bar. Sample-to-sample variation was not measured.
- **Counts:** p0 uses all 10.5B training tokens. The 2.5B models saw about a quarter of them, so some low-count types
  may be unseen by them. "Never seen" is exact only for count 0.
- **Numerics:** CPU, FP32, BF16 weights; the E0 eval ran under BF16 autocast on the H100. The chunked gated delta rule
  matches `gdr_naive` (5e-7 relative on the final states). The sample NLLs are close to the packed evals (2.768 vs
  2.781 on fwe); the protocols differ (first 512 tokens per document vs packed 4096-token windows).
- **Check 1** is not recomputed. 5B has seeds 0–2 only and 10B seed 0 only. ECE is top-1 only.
