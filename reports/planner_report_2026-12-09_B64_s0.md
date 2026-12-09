# swe Stage 2, arm B64 s0: results (2026-12-09, 11:00)

Descriptive only. Stage 2's design and decision rule are the owner's (D-087), so nothing here is a verdict.
Where a Stage-1 yardstick is quoted, it is only for orientation.

## 0. At a glance

- **What ran:** B64 s0 on the H100, owner-queued after the control (D-087).
  - Code f587e35, clean. Vocabulary 64,000, stream `B_64k`.
  - It reads the same documents as A and B128. It needs 2,724 steps for them instead of 2,624, because a 64k
    vocabulary makes 3.8 % more tokens.
  - Trunk 01:24 → 08:03 (step 2,179), decay → 09:43 (step 2,724), eval and benchmarks → 10:11. No preemptions.
  - The watchdog then fetched the export and records and stopped the VM, as designed.
- **Held-out bpb lands between A and B128:**

  | | `val` | `val_sv` |
  |---|---|---|
  | B64 − mean A | −0.00133 | −0.00217 |
  | B128 − mean A | −0.00309 | −0.00286 |
  | Stage-1 T | 0.00275 | 0.00312 |

  - Under Stage 1's rule B64 would not be a candidate: neither difference reaches −T.
  - B64 − B128 is +0.00176 on `val` and +0.00069 on `val_sv`.
- **Byte TE at the decayed endpoint:** 1.004 / 1.009 / 1.015 on `val_small` / `val` / `val_sv`.
  - B128's is 1.020 / 1.022 / 1.019.
  - Across the three A seeds as reference, B64's range is 0.993–1.025.
- **Cost:** 8.07 training hours on the H100, against A's 7.57 (× 1.066) and B128's 8.43 (× 1.113).
  - B64 runs 3.8 % more steps, but each step is 8 % faster (10.67 s against 11.53–11.57 s), because the LM head is half
    the size.
- **Benchmarks:** no regression under either rule (single and two-pool).
  - The lowest z is −1.61 (Winogrande-sv at k = 0).
  - Core means against A, as the rule defines them: −0.0037 at k = 0, over the 12 non-label tasks (z −0.58), and
    +0.0055 at k = 5, over 18 tasks (z +0.65 single, +0.59 two-pool).
- **Minimal pairs, gated (§3a):** swe_blimp 0.865, the highest of the six models (A 0.833–0.855, B128 0.859). DaLAJ
  pairs 0.905 (A 0.901–0.902, B128 0.912).
- **Stability:** with a 64k vocabulary, spikes and gradient norms stay in A/B128's range: 48 spikes, grad-norm p99
  0.62.
  - So the vocabulary size alone does not explain why the swe runs are noisier than TCELM's (§5).

## 1. Held-out bpb (docval, H100, same documents for every model)

Loader check: the export matches the trainer's last validation to 2.5e-6 nats. The tokenizer check passes on 200/200
documents in every set.

| set | A s0 | A s1 | A s2 | control | B s0 | B64 s0 | mean A | SD A | B64 − mean A | B64 − B | B64 − control |
| val | 1.00275 | 1.00009 | 1.00202 | 0.98818 | 0.99853 | 1.00029 | 1.00162 | 0.00138 | -0.00133 | +0.00176 | +0.01211 |
| val_sv | 0.97879 | 0.97568 | 0.97754 | 0.96332 | 0.97448 | 0.97517 | 0.97734 | 0.00156 | -0.00217 | +0.00069 | +0.01185 |
| val_da | 1.15083 | 1.14999 | 1.15161 | 1.13892 | 1.14792 | 1.15346 | 1.15081 | 0.00081 | +0.00265 | +0.00553 | +0.01453 |
| val_nb | 1.08633 | 1.08571 | 1.08738 | 1.07399 | 1.07553 | 1.08019 | 1.08648 | 0.00085 | -0.00628 | +0.00466 | +0.00621 |
| val_nn | 1.66362 | 1.66544 | 1.66708 | 1.64555 | 1.65864 | 1.65281 | 1.66538 | 0.00173 | -0.01257 | -0.00584 | +0.00725 |
| val_is | 1.12910 | 1.12803 | 1.13755 | 1.11422 | 1.12558 | 1.12769 | 1.13156 | 0.00521 | -0.00387 | +0.00211 | +0.01347 |
| val_de | 1.09648 | 1.09507 | 1.09733 | 1.08474 | 1.08982 | 1.09745 | 1.09629 | 0.00114 | +0.00116 | +0.00763 | +0.01271 |
| val_en | 1.02012 | 1.01878 | 1.02075 | 1.01064 | 1.01872 | 1.02573 | 1.01988 | 0.00101 | +0.00585 | +0.00701 | +0.01509 |
| val_sv_old | 1.48860 | 1.48606 | 1.49001 | 1.47414 | 1.49025 | 1.48656 | 1.48822 | 0.00200 | -0.00166 | -0.00369 | +0.01243 |
| val_genre_news | 1.01348 | 1.01293 | 1.01461 | 1.00361 | 1.00829 | 1.01388 | 1.01367 | 0.00086 | +0.00021 | +0.00559 | +0.01027 |
| val_genre_fiction | 1.80246 | 1.80333 | 1.80325 | 1.79402 | 1.80257 | 1.79266 | 1.80301 | 0.00048 | -0.01035 | -0.00990 | -0.00135 |

(SD A is the SD of A's three seeds. The other genre subsets are in `reports/eval/swe/swe_B64_s0_d25/docval_sub.json`.)

- **Where B64 gains over A:**
  - Nynorsk −0.0126;
  - fiction −0.0104;
  - Bokmål −0.0063 (B128: −0.0110);
  - Icelandic −0.0039, though A's own SD there is 0.0052.
- **Where B64 loses to A:** English +0.0059, Danish +0.0027, German +0.0012.
  - B128 was better than A on all three.
- **Compared with B128,** B64 is better on Nynorsk, fiction and Old Swedish, and worse elsewhere. It is
  worst on German, English, news and Danish (+0.0055 to +0.0076).
- **Byte accounting:** the scored bytes differ slightly by tokenizer.
  - On `val`: A 93,455,810, B128 93,453,477, B64 93,460,619, at most 0.008 % apart.
  - That moves bpb by at most 0.0001 and changes no comparison here.
  - The same spread was present, unremarked, in Stage 1. I have not checked its cause.

## 2. Byte-equivalent TE (same method as the verdict report §5)

The reference curve runs between A s0's two decayed points: `screen_25` at 11.33 GB and the control at 12.57 GB. It is
linear in log bytes between them. Seeds s1 and s2 get the control's gain applied. B64 read the same 11.33 GB of text.

| Reference | `val_small` | `val` | `val_sv` |
|---|---|---|---|
| A s0 | 1.012 | 1.018 | 1.025 |
| A s1 | 0.993 | 0.998 | 1.003 |
| A s2 | 1.008 | 1.012 | 1.016 |
| mean of A | **1.004** | **1.009** | **1.015** |
| B128, for comparison (mean of A) | 1.020 | 1.022 | 1.019 |

- **At equal documents, B64's gain over A is worth 0.4–1.5 % more of A's training data.** B128's is about 2 %.
- **Compute:** B64 reads 15 % more tokens than A. Its smaller embedding and head (65.5M against 131M parameters;
  492M against 557M in total) bring the extra wall-clock down to 6.6 %.
- **On the trunk** (constant LR, the same documents): at the trunk end B64's `val_small` is 1.07458. A's seeds are at
  1.06705–1.06863 and B128 at 1.06681.
  - So B64 is behind A at constant LR and moves ahead only through the decay.
  - B128 gained in the decay too, but started level with A.

## 3. Benchmarks (H100; device equivalence per D-086)

The rule (`scripts/swe_bench_rule.py`, A s0 / s1 / s2 as reference, 20,000 simulations) puts B64 at
`reports/swe/bench_rule_B64_s0.json`.
- No regressions under either rule.
- **Lowest z:**
  - −1.61, Winogrande-sv at k = 0, under both rules. B64 scores 0.500 there, against A 0.521–0.533 and B128 0.515.
  - −0.91, GerLangMod at k = 0.
- **Simulated false-alarm rate across all 34 cells:** 0.254 (single pool), 0.166 (two pools).
- **Primary metric per task** (`TASKS[t]["primary"]`). A s0 / A s1 / B128 come from the Spark; A s2, the control and
  B64 from the H100. In the tables, "B s0" is B128 s0.

**k = 0**

| Task | A s0 | A s1 | A s2 | control | B s0 | B64 s0 | mean A | B64 − mean A | B64 − B |
|---|---|---|---|---|---|---|---|---|---|
| HellaSwag-sv | 0.319 | 0.315 | 0.312 | 0.318 | 0.325 | 0.315 | 0.315 | -0.000 | -0.010 |
| GoldenSwag | 0.199 | 0.200 | 0.196 | 0.200 | 0.208 | 0.199 | 0.198 | +0.000 | -0.009 |
| ARC-sv | 0.258 | 0.280 | 0.272 | 0.261 | 0.263 | 0.275 | 0.270 | +0.005 | +0.012 |
| MMLU-sv | 0.258 | 0.256 | 0.260 | 0.254 | 0.256 | 0.260 | 0.258 | +0.002 | +0.004 |
| Belebele | 0.315 | 0.315 | 0.307 | 0.321 | 0.322 | 0.316 | 0.312 | +0.004 | -0.006 |
| Winogrande-sv | 0.533 | 0.530 | 0.521 | 0.507 | 0.515 | 0.500 | 0.528 | -0.028 | -0.014 |
| ScaLA (L) | 0.499 | 0.496 | 0.498 | 0.499 | 0.500 | 0.499 | 0.498 | +0.002 | -0.001 |
| SweRec (L) | 0.493 | 0.514 | 0.480 | 0.510 | 0.658 | 0.515 | 0.496 | +0.019 | -0.143 |
| Skolprov | 0.247 | 0.257 | 0.231 | 0.241 | 0.267 | 0.243 | 0.245 | -0.002 | -0.024 |
| Swedish facts | 0.422 | 0.451 | 0.430 | 0.433 | 0.429 | 0.431 | 0.435 | -0.003 | +0.002 |
| GerLangMod | 0.983 | 0.985 | 0.983 | 0.987 | 0.983 | 0.981 | 0.983 | -0.003 | -0.002 |
| SweNLI (L) | 0.552 | 0.399 | 0.469 | 0.569 | 0.556 | 0.590 | 0.473 | +0.117 | +0.035 |
| SweSAT synonyms | 0.366 | 0.371 | 0.357 | 0.361 | 0.420 | 0.354 | 0.365 | -0.010 | -0.065 |
| DaLAJ (L) | 0.509 | 0.496 | 0.506 | 0.510 | 0.510 | 0.510 | 0.504 | +0.006 | -0.000 |
| SweFAQ | 0.222 | 0.182 | 0.232 | 0.232 | 0.212 | 0.192 | 0.212 | -0.020 | -0.020 |
| Argumentation (L) | 0.283 | 0.283 | 0.283 | 0.283 | 0.304 | 0.283 | 0.283 | +0.000 | -0.022 |
| SweWiC (L) | 0.498 | 0.504 | 0.501 | 0.498 | 0.505 | 0.498 | 0.501 | -0.003 | -0.007 |
| SweWinogender | 0.548 | 0.568 | 0.554 | 0.548 | 0.548 | 0.568 | 0.557 | +0.011 | +0.020 |
| SweSAT10 ord (extra) | 0.413 | 0.413 | 0.413 | 0.440 | 0.523 | 0.459 | 0.413 | +0.046 | -0.064 |
| HP-mek (extra) | 0.827 | 0.833 | 0.833 | 0.813 | 0.840 | 0.820 | 0.831 | -0.011 | -0.020 |
| mean, core18 | 0.4169 | 0.4112 | 0.4107 | 0.4184 | 0.4322 | 0.4183 | 0.4129 | +0.0053 | -0.0140 |
| mean, corenl12 | 0.3891 | 0.3924 | 0.3880 | 0.3885 | 0.3955 | 0.3861 | 0.3898 | -0.0037 | -0.0094 |

**k = 5**

| Task | A s0 | A s1 | A s2 | control | B s0 | B64 s0 | mean A | B64 − mean A | B64 − B |
|---|---|---|---|---|---|---|---|---|---|
| HellaSwag-sv | 0.309 | 0.312 | 0.318 | 0.315 | 0.315 | 0.320 | 0.313 | +0.007 | +0.005 |
| GoldenSwag | 0.194 | 0.199 | 0.199 | 0.199 | 0.199 | 0.196 | 0.197 | -0.001 | -0.003 |
| ARC-sv | 0.250 | 0.259 | 0.257 | 0.263 | 0.239 | 0.268 | 0.256 | +0.013 | +0.029 |
| MMLU-sv | 0.243 | 0.249 | 0.253 | 0.248 | 0.250 | 0.248 | 0.248 | -0.000 | -0.002 |
| Belebele | 0.313 | 0.315 | 0.300 | 0.320 | 0.302 | 0.321 | 0.309 | +0.012 | +0.019 |
| Winogrande-sv | 0.506 | 0.527 | 0.505 | 0.509 | 0.507 | 0.508 | 0.513 | -0.004 | +0.002 |
| ScaLA (L) | 0.504 | 0.508 | 0.503 | 0.509 | 0.508 | 0.495 | 0.505 | -0.010 | -0.013 |
| SweRec (L) | 0.455 | 0.500 | 0.347 | 0.510 | 0.430 | 0.502 | 0.434 | +0.068 | +0.072 |
| Skolprov | 0.253 | 0.257 | 0.237 | 0.259 | 0.259 | 0.257 | 0.249 | +0.008 | -0.002 |
| Swedish facts | 0.483 | 0.484 | 0.497 | 0.487 | 0.493 | 0.502 | 0.488 | +0.014 | +0.009 |
| GerLangMod | 0.986 | 0.983 | 0.984 | 0.984 | 0.988 | 0.986 | 0.984 | +0.002 | -0.002 |
| SweNLI (L) | 0.580 | 0.458 | 0.458 | 0.569 | 0.545 | 0.510 | 0.499 | +0.012 | -0.035 |
| SweSAT synonyms | 0.313 | 0.312 | 0.336 | 0.329 | 0.393 | 0.333 | 0.320 | +0.013 | -0.060 |
| DaLAJ (L) | 0.509 | 0.492 | 0.496 | 0.502 | 0.488 | 0.490 | 0.499 | -0.009 | +0.002 |
| SweFAQ | 0.101 | 0.091 | 0.111 | 0.111 | 0.081 | 0.081 | 0.101 | -0.020 | +0.000 |
| Argumentation (L) | 0.324 | 0.289 | 0.310 | 0.292 | 0.354 | 0.332 | 0.308 | +0.024 | -0.022 |
| SweWiC (L) | 0.476 | 0.525 | 0.487 | 0.484 | 0.489 | 0.478 | 0.496 | -0.018 | -0.012 |
| SweWinogender | 0.510 | 0.558 | 0.588 | 0.514 | 0.541 | 0.544 | 0.552 | -0.008 | +0.003 |
| SweSAT10 ord (extra) | 0.422 | 0.358 | 0.413 | 0.422 | 0.477 | 0.422 | 0.398 | +0.024 | -0.055 |
| HP-mek (extra) | 0.840 | 0.827 | 0.813 | 0.820 | 0.820 | 0.813 | 0.827 | -0.013 | -0.007 |
| mean, core18 | 0.4060 | 0.4066 | 0.3993 | 0.4112 | 0.4100 | 0.4095 | 0.4040 | +0.0055 | -0.0005 |
| mean, corenl12 | 0.3717 | 0.3789 | 0.3820 | 0.3780 | 0.3805 | 0.3803 | 0.3775 | +0.0028 | -0.0001 |

- **What is notable:**
  - **SweRec at k = 0:** B64 scores 0.515, like A and the control. B128's 0.658 does not carry over to the other B-family
    tokenizer.
  - **SweSAT synonyms:** B64 scores 0.354 / 0.333, like A. B128 scored 0.420 / 0.393.
  - **SweNLI at k = 0:** B64 scores 0.590, the highest of the six. This is the task where calibration shows the
    label prior dominating (§4).
  - **The core means** sit within about one SE of A's at both k.

## 4. Minimal pairs and calibrated label tasks (H100)

| Set, scoring | A s0 | A s1 | A s2 | control | B s0 | B64 s0 | mean A | SD A | B64 − mean A | B64 − B |
|---|---|---|---|---|---|---|---|---|---|---|
| swe_blimp, registered | 0.821 | 0.830 | 0.816 | 0.819 | 0.791 | 0.796 | 0.822 | 0.007 | -0.026 | +0.005 |
| swe_blimp, end token | 0.815 | 0.837 | 0.812 | 0.826 | 0.823 | 0.831 | 0.822 | 0.014 | +0.010 | +0.009 |
| swe_blimp, "." + end token | 0.846 | 0.854 | 0.839 | 0.845 | 0.848 | 0.855 | 0.846 | 0.007 | +0.009 | +0.007 |
| swe_blimp, gated (§3a) | 0.848 | 0.855 | 0.833 | 0.851 | 0.859 | 0.865 | 0.845 | 0.011 | +0.020 | +0.006 |
| dalaj_pairs, registered | 0.889 | 0.894 | 0.891 | 0.889 | 0.896 | 0.890 | 0.892 | 0.002 | -0.001 | -0.005 |
| dalaj_pairs, end token | 0.900 | 0.909 | 0.903 | 0.902 | 0.911 | 0.902 | 0.904 | 0.005 | -0.002 | -0.009 |
| dalaj_pairs, gated (§3a) | 0.902 | 0.902 | 0.901 | 0.905 | 0.912 | 0.905 | 0.901 | 0.001 | +0.003 | -0.007 |

| swe_blimp cats (i) / (ii) | A s0 | A s1 | A s2 | control | B s0 | B64 s0 |
|---|---|---|---|---|---|---|
| registered | 0.913 / 0.756 | 0.912 / 0.771 | 0.909 / 0.749 | 0.910 / 0.754 | 0.828 / 0.765 | 0.833 / 0.770 |
| gated | 0.931 / 0.788 | 0.942 / 0.792 | 0.929 / 0.765 | 0.947 / 0.782 | 0.949 / 0.795 | 0.955 / 0.801 |

- **Registered swe_blimp scores are low for both B tokenizers:** B64 0.796, B128 0.791, against A 0.816–0.830.
  - B64 also falls in category (i), agreement and definiteness, the same way B128 does.
  - This is the end-token effect found in Stage 1: the gated score (§3a) removes it.
- **Under the gated score B64 is highest overall and in both categories:** 0.865; (i) 0.955, (ii) 0.801.

| k = 0 label task raw → calibrated | A s0 | A s1 | A s2 | control | B s0 | B64 s0 |
|---|---|---|---|---|---|---|
| Argumentation (L) | 0.283 → 0.306 | 0.283 → 0.348 | 0.283 → 0.283 | 0.283 → 0.341 | 0.304 → 0.361 | 0.283 → 0.329 |
| DaLAJ (L) | 0.509 → 0.465 | 0.497 → 0.479 | 0.506 → 0.476 | 0.510 → 0.472 | 0.510 → 0.456 | 0.510 → 0.469 |
| ScaLA (L) | 0.499 → 0.513 | 0.495 → 0.495 | 0.498 → 0.500 | 0.499 → 0.505 | 0.500 → 0.506 | 0.499 → 0.497 |
| SweNLI (L) | 0.552 → 0.382 | 0.399 → 0.361 | 0.469 → 0.399 | 0.569 → 0.358 | 0.556 → 0.319 | 0.590 → 0.323 |
| SweRec (L) | 0.493 → 0.501 | 0.515 → 0.518 | 0.480 → 0.597 | 0.510 → 0.427 | 0.658 → 0.617 | 0.515 → 0.549 |
| SweWiC (L) | 0.498 → 0.511 | 0.504 → 0.524 | 0.501 → 0.505 | 0.498 → 0.504 | 0.505 → 0.515 | 0.498 → 0.491 |
| mean of 6, calibrated | 0.4464 | 0.4543 | 0.4600 | 0.4346 | 0.4621 | 0.4430 |

- **The calibrated mean of 6** is 0.443 for B64, against A 0.446–0.460, the control 0.435 and B128 0.462.
- The check that the raw score equals the registered one passes for all six models.

## 5. Stability (training logs; the verdict report's §8 definitions)

| Trunk after warmup | A s0 | A s1 | A s2 | B128 s0 | B64 s0 | TCELM s0–s4 |
|---|---|---|---|---|---|---|
| Steps | 1,391 | 1,391 | 1,391 | 1,599 | 1,679 | |
| Loss spikes | 36 | 37 | 35 | 44 | 48 | 5–9 |
| Clipping events (clip 1.0) | 5 | 6 | 4 | 6 | 7 | 0–1 |
| Grad-norm p99 | 0.58 | 0.61 | 0.67 | 0.71 | 0.62 | 0.20–0.24 |
| Grad-norm max | 1.44 | 2.19 | 2.62 | 2.06 | 1.58 | 0.27–2.00 |
| Vocabulary (tied embedding) | 128k (131M) | | | 128k (131M) | 64k (65.5M) | 49k (50M) |

- **Halving the vocabulary leaves the spike rate where it was:** 2.9 % of steps for B64, 2.8 % for B128 and 2.5–2.7 %
  for A. It brings the embedding close to TCELM's size, but grad-norm p99 stays near A's.
  - The verdict report noted that the vocabulary is the only setting that differs from TCELM. This one seed suggests
    it is not the driver of the swe runs' extra noise.
  - A's 34 spikes shared by all three seeds point to the data instead.
  - B64 reads different token batches, so spike steps cannot be matched against A's.

## 6. Records, storage, H100

- **Committed:**
  - `reports/eval/swe/swe_B64_s0_d25/`: docval, docval_sub, loader check, packed, logs, `bench/` k0 / k5 /
    k0_calibrated;
  - `reports/eval/swe/minimal_pairs/swe_B64_s0_d25_*`, all 7 scorings;
  - `reports/swe/bench_rule_B64_s0.json`;
  - `reports/swe/runs/swe_B64_s0{,_d25}/`.
  - No per-item files.
- **Local:** the export and every benchmark file are on the Spark (`runs/_swe_bench/h100`, 123 files,
  sha256-matched).
- **Final checkpoint** `swe_B64_s0_d25/step_002724`: moved to the Spark under D-083 (11:00), sha256-verified,
  and deleted on the VM. `tcelm-fs` has 171 GiB free.
- **Trunk** `swe_B64_s0/step_002179` (5.5 GB): kept on the VM until you decide whether Stage 3 continues it.
  A s0's and B128 s0's trunks also stay.
- **H100:** the queue is finished. The watchdog stopped the VM at 10:15. I started it again at 10:50 to fetch the
  benchmark files and move the checkpoint, which the watchdog's final fetch does not cover. I stopped it again
  at 11:01. Nothing is queued.

## Decisions needed

1. **Stage 2's design:** which arms (A-cap, B-cap, C, a second B64 seed) and with what decision rule. All are on hold.
2. **B s1:** on hold (your "Not now").
3. **B64's trunk:** keep it on the VM for Stage 3, or move it to the Spark.
4. **The Spark GPU:** the D-085 checks are still waiting for it to be free.
