# Note: H4 (A-1 context register) verdict (2026-12-05, 20:05)

**Verdict: NEUTRAL** (D-057 single-seed rule; gate record of 17:51 UTC). It is the first arm below the baseline mean,
though well inside T.
- **Late-bloomer extension (A-track amendment of 12:59): not triggered.** Criterion (a) is not met, and neither is (b).
- **Benchmarks:** a per-task regression on **LAMBADA** (z −3.45).
- **Queue:** H6 started on the H100 right after H4's eval (≈ 19:00).

| Per-document bpb (decayed, d2.5B) | H4 | Baseline mean (5 seeds) | Δ | T | Baseline range |
|---|---|---|---|---|---|
| `val_fwe_clean` | 0.87737 | 0.87757 | **−0.00020** (−0.19 T) | 0.00110 | 0.87672–0.87822 |
| `val_web_raw` | 0.91850 | 0.91875 | **−0.00024** (−0.19 T) | 0.00130 | 0.91765–0.91936 |

- **Against seed 0** (same init and data order): −0.00017 and −0.00028.
- **Pairing check: yes.** The decay branch's largest gradient norm is at step 2,045 (0.295), like every arm and seed.
- **Loader check:** the export, loaded through our code with the register, reproduces the trainer's final validation
  losses within 1.5e-5.

## Paired documents and per-position bpb (S-c)

**Paired documents vs seed 0** (1,000-sample document bootstrap; it covers documents, not seeds):

| Set | Δ vs seed 0 (95% CI) | Δ vs seeds 1–4 |
|---|---|---|
| `val_fwe_clean` | **−0.00017** (−0.00026 … −0.00008) | +0.00065, −0.00022, −0.00085, −0.00043 |
| `val_web_raw` | **−0.00027** (−0.00037 … −0.00019) | +0.00085, −0.00036, −0.00086, −0.00057 |

On paired documents H4 is better than seeds 0, 2, 3 and 4 and worse than seed 1, so the difference is within seed
noise.

**Per-position Δ vs the 5-seed mean** (with 2 × the seeds' per-bin SD):

| Position bin | `fwe_clean` Δ (2 SD; share of the total Δ) | `web_raw` Δ (2 SD; share) |
|---|---|---|
| [0, 32) | **−0.00059** (0.00083; 9%), below all 5 seeds | −0.00099 (0.00156; 16%) |
| [32, 128) | −0.00029 (0.00099; 14%) | −0.00071 (0.00140; 35%) |
| [128, 512) | −0.00025 (0.00108; 36%) | −0.00033 (0.00123; 44%) |
| [512, end) | −0.00015 (0.00115; 41%) | −0.00002 (0.00132; 4%) |
| all | −0.00020 | −0.00024 |

- **Per token,** the gain is largest at the document start and shrinks with position on both sets.
- **The preregistered signature** (secondary) was "the gain lies mainly at positions ≥ 128, i.e. those bins carry most
  of the Δ".
  - It holds by share on `val_fwe_clean` (77%), because the late bins hold most of the bytes.
  - It does not hold on `val_web_raw` (49%), nor per token on either set.
  - The second half of the signature (the X2 gap at layers 20–28) follows with the arm measures.
- **Late-bloomer criterion (b): not met.** No late bin is below the mean by 2 × the seeds' SD on either set.

## Token-equivalent readout (descriptive)

**Trunk shape: inside the band, rising (TE 0.955 at step 500 → 0.999 at 1,907): no clear effect at trunk resolution.**

| Point | `val_fwe_small` / `val_fwe_clean` | `val_web_raw_small` / `val_web_raw` | Seed range |
|---|---|---|---|
| Trunk, step 500 | 0.955 | 0.955 | 0.962–1.026 / 0.961–1.032 |
| Trunk, step 1,000 | 0.999 | 0.997 | 0.990–1.019 / 0.989–1.021 |
| Trunk, step 1,500 | 1.003 | 0.998 | 0.996–1.014 / 0.992–1.018 |
| Trunk, step 1,907 (n = 4 seeds) | 0.999 | 1.002 | 0.986–1.010 / 0.990–1.012 |
| Decayed, 2.5B tokens | **1.004** (+0.4% tokens) | **1.005** (+0.5%) | 0.985–1.020 / 0.986–1.026 |

- **Not extrapolated:** H4 is the first arm whose decayed point lies between the 2.5B and 5B baselines.
- **Step 1,250 is missing:** H4 was stopped there for the queue switch that added H6, and resumed exactly.
- **Late-bloomer criterion (a): not met.** The trunk Δ on `val_fwe_small` is +0.00017 at step 1,000 and +0.00020 at
  1,907, an improvement of −0.00002 against a threshold of +0.00121.

## Benchmarks (no-regression; internal path, against the 5 seeds' internal-path benchmarks, D-058)

| Task | H4 | Baseline (internal) | z |
|---|---|---|---|
| LAMBADA | 0.2917 | 0.3081 ± 0.0048 | **−3.45** |
| HellaSwag | 0.3745 | 0.3716 ± 0.0017 | +1.70 |
| ARC-Easy | 0.5143 | 0.5089 ± 0.0062 | +0.86 |
| WinoGrande | 0.5075 | 0.5107 ± 0.0046 | −0.69 |
| SciQ | 0.7290 | 0.7368 ± 0.0137 | −0.57 |
| OpenBookQA | 0.3220 | 0.3264 ± 0.0119 | −0.37 |
| PIQA | 0.6654 | 0.6643 ± 0.0078 | +0.14 |
| ARC-Challenge | 0.2722 | 0.2725 ± 0.0123 | −0.03 |
| **8-task mean** | 0.4596 | 0.4624 ± 0.0040 | −0.71 (5 of 8 tasks below the mean; no mean flag) |

- **LAMBADA fails the per-task rule:** about 85 fewer of 5,153 final words predicted. Its perplexity is 52.4, above
  all five seeds (46.9–51.6 on the internal path).
  LAMBADA asks for the last word of a passage that only its broad context determines. That is the kind of prediction a
  context register might help or hurt, and here it hurts.
- The internal path agrees with the HF path on LAMBADA for the baseline seeds (mean difference −0.0001), so the drop
  is not a path artifact.
- The verdict stays neutral (benchmarks are no-regression only), but this regression goes on the record for any H4
  follow-up.

## Register measures so far (weights; the other arm measures are queued)

| Half-life (tokens) | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| ‖W_out group‖_F | 23.8 | 23.6 | 22.0 | 20.2 | 16.6 | 15.1 |
| Share of ‖W_out‖² | 0.225 | 0.221 | 0.192 | 0.163 | 0.110 | 0.090 |

- W_out starts at zero, so all of this is learned. Every half-life group is used, and use falls with half-life.
- **Gate:** weight norm 0.78, bias 0.15 (σ(bias) = 0.54).

**Queued on the Spark (priority 1, ≈ 22:30):** N7 with the X2-type gap at layers 20–28 against the 5 seeds, the
literal E1 X2, X5 influence by distance, attention mass at distance ≥ 128 against the 5 seeds, and gate statistics by
position. They will be added as an addendum (`scripts/a_track_report.py h4`).

**Files:** `reports/h4_a1/h4_sc_per_position.json`, `reports/h4_a1/te_readout.json`, `reports/h4_a1/te_h4_a1.png`,
`reports/eval/a_track/*_ah4.json`.

## Reading for the record (planning agent's answers of 2026-12-05 evening; D-066)
- **The register is used but redundant.**
  - The gate opens with position, and every half-life group is used, with the short ones (16–32 tokens) dominating
    the write.
  - The layer-24 document share rises but is back to baseline by layer 28.
  - The X2 gap and the far-distance attention are unchanged.
  - That is consistent with A1: the model already carries the slow context, so an explicit lane mostly duplicates it.
- **The early-position gain is within noise.** No per-position bin exceeds its 2 SD threshold; [0, 32) is −0.00059
  against 0.00083. The gate-vs-gain pattern is unexplained and inside noise; no interpretation is built on it.
- **The LAMBADA regression is weak evidence.**
  - z −3.45 is t −3.15 on 4 df (one-sided p ≈ 0.017).
  - Across the ≈ 32 task × arm comparisons so far (H1–H4 × 8 tasks), a value this extreme appears by chance about 43%
    of the time. It stays on record as a flag and is not acted on.
- **No direct follow-up.** The open question H4 leaves is whether the register freed capacity that training did not
  reuse, or was purely redundant. Capacity checks C-1 and C-2 answer it (A-track amendment of 2026-12-05 evening).
