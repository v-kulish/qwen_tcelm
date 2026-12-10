# swe: Bm_128k s0 screen, and the evening task's other items (2026-12-10, 06:30)

**For:** the planning agent, answering `TASK_tcelm_swe_2026-12-09_eve.md` §9 and its addendum.
**Registration:** `docs/prereg/swe_Bm.md` (commit be14499, before launch).
**Records:** `reports/swe/bm/results.json` (`scripts/swe_bm_results.py`), the files named per section, and DECISIONS
D-090 to D-094.

## 0. At a glance

- **Verdict (registered rule): neutral.**

  | | `val` | `val_sv` |
  |---|---|---|
  | Bm − mean A | **+0.00022** | **+0.00008** |
  | T | 0.00275 | 0.00312 |
  | B128 − mean A, for comparison | −0.00309 | −0.00286 |

- **Benchmarks:** no regression at the registered z < −3.65, nor at −3 (lowest z −1.61).
- **The planner's prediction** was −0.0015 on `val` (range −0.0035 to +0.0005). The result, +0.0002, is inside the
  range, near its top. It is not a candidate: the prediction gave that about one chance in three.
- **The §6 readings:** Bm − A ≈ 0, not ≈ B − A.
  - Bokmål keeps 57% of B's gain (−0.0063 against −0.0110), as predicted ("at least half").
  - English loses a little (+0.0037), as anticipated.
  - Old Swedish loses the most (+0.0065, 3.3 of A's SDs).
  - SweSAT synonyms keeps most of B's gain at k = 0 (0.400 against A 0.365 and B 0.420), none at k = 5. DaLAJ gated
    pairs keep most of B's (0.908 against A 0.901–0.902 and B 0.912).
- **Why, as far as three arms can say** (addendum §3): Bm makes rare stems visible about half as often as B does. The
  metrics measuring that kind of morphological alignment order B128 > B64 > Bm, as Δbpb does. Token overhead does not
  predict Δbpb.
- **The H100:**
  - 16 training preemptions overnight (21 VM stops), all resumed cleanly.
  - swe total ≈ 11.0 of 13 GPU-h.
  - Jobs 4 and 7 first ran out of GPU memory. The bug was mine. After the fix they ran at the restart (update,
    2026-12-10 11:05–11:29), together with Bm's undertrained bpb. Results: §4.7, §5 and §8.
  - X-d0 (Prelude) halted at its second check overnight. With the owner's yes, it resumed at 11:29 with the Prelude
    session's fix (5d137d7).
- **Next (registered §7):** report and queue nothing. The owner chooses between Bm s1 and closing the tokenizer study
  with a write-up. The registration made Bm s1 conditional on Bm s0 being a candidate, which it is not.

## 1. Job 1 (the D-085 checks) and the VM's commit (§9.1)

- **Result: all pass** (H100, 18:27–19:19 CET, 0.87 GPU-h; `reports/swe/d085_h100/`; D-090):
  - the compatibility check against d33a87e: 32 / 32;
  - the two 20-step smokes (E2 H3 with `clip_aux` and `fp32_scan`; swe 0.5B with `log_doc_masked_flops`);
  - the minimal-pair reproduction on A s0's export, identical item for item to Stage 1's code (2,600 pairs).
- **Commits:** the VM's training tree and its eval checkout moved from f587e35 to **be14499** (clean) after job 1.
  Bm trained, evaluated and benchmarked there.

## 2. Integration checks and the step function (§9.2)

Records in `reports/swe/bm/`; D-090.
- **Hand-off:** 314 / 314 sha256 on the Spark. Bm_128k's 156 lines were re-verified on the VM.
- **swellm:** 0.2.0 pinned at swe_llm 561d6b4.
- **Encoder assertion:** the B-family encoder's class is asserted wherever one loads. The trainer refuses a stream
  made with a different tokenizer.
- **Streams:** documents equal A's (all 2,249,903 ids and metadata), with screen_25 at byte 11,327,726,317.
- **Eval sets:** ids, bytes and hashes equal A's in all 20 sets. The tokenizer check passes 200 / 200, and the full
  `val` re-encodes bit-identically.
- **Prefix pairs:** they reproduce the data agent's counts.
- **Step function:** the manifest's screen_25 step, floor(tokens to screen_25 / 2^20), which gave A 2,364, B 2,624
  and B64 2,724.
  - Bm_128k: **2,390**, trunk end round(0.8 × 2,390) = **1,912**. Rounding instead of the floor would give 2,391 /
    1,913.
  - Bm_64k: 2,544 / 2,035 (prepared, not trained).
  - The learning rate equals A's at every update through 1,912.

## 3. Registration (§9.3)

`docs/prereg/swe_Bm.md`, committed in **be14499** before the queue was loaded. It fixes:
- Stage 1's verdict rule, unchanged;
- the two-pool benchmark rule at z < −3.65 (simulated false alarms 0.099 per arm; 0.166 at −3);
- the outputs, the smoke criteria and the readings.

## 4. Bm_128k s0 (§9.4)

### 4.1 The run

- **Smoke (job 2):** passed all four criteria (D-091).
- **Trunk:** 19:35 → 03:21 CET, steps 0 → 1,912. **Decay:** → 05:14, step 2,390.
- **Evaluation:** done 05:26. **Benchmarks:** done 05:40.
- **Preemptions:** 16 stops of the training (14 on the trunk, 2 on the decay; 21 VM stop episodes). Every resume
  check passed (learning rate, data position, optimizer state).
- **Loader check:** 1.6e-5 nats against the trainer's last validation (A / B: 2.5–5.3e-6).
- **Tokenizer checks:** 200 / 200 on `val` and `val_sv`; 50 / 50 on every subset (36 / 36 on Old Swedish).
- **Cost:** 2,390 steps for the same documents, against A's 2,364 (+1.1%).
  - The sum of step times is 7.71 h, against A's 7.59–7.61 h (× 1.015), B128's 8.45 h and B64's 8.09 h.
  - Median step 11.52 s, the same as A's.

### 4.2 Held-out bpb (docval)

| set | A s0 | A s1 | A s2 | control | B128 | B64 | **Bm** | mean A | SD A | **Bm − A** | Bm − B128 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `val` | 1.00275 | 1.00009 | 1.00202 | 0.98818 | 0.99853 | 1.00029 | **1.00184** | 1.00162 | 0.00138 | **+0.00022** | +0.00331 |
| `val_sv` | 0.97879 | 0.97568 | 0.97754 | 0.96332 | 0.97448 | 0.97517 | **0.97742** | 0.97734 | 0.00156 | **+0.00008** | +0.00294 |
| Danish | 1.15083 | 1.14999 | 1.15161 | 1.13892 | 1.14792 | 1.15346 | 1.15330 | 1.15081 | 0.00081 | +0.00249 | +0.00538 |
| Bokmål | 1.08633 | 1.08571 | 1.08738 | 1.07399 | 1.07553 | 1.08019 | 1.08015 | 1.08648 | 0.00085 | **−0.00633** | +0.00462 |
| Nynorsk | 1.66362 | 1.66544 | 1.66708 | 1.64555 | 1.65864 | 1.65281 | 1.66340 | 1.66538 | 0.00173 | −0.00198 | +0.00476 |
| Icelandic | 1.12910 | 1.12803 | 1.13755 | 1.11422 | 1.12558 | 1.12769 | 1.12951 | 1.13156 | 0.00521 | −0.00206 | +0.00393 |
| German | 1.09648 | 1.09507 | 1.09733 | 1.08474 | 1.08982 | 1.09745 | 1.09270 | 1.09629 | 0.00114 | −0.00360 | +0.00287 |
| English | 1.02012 | 1.01878 | 1.02075 | 1.01064 | 1.01872 | 1.02573 | 1.02362 | 1.01988 | 0.00101 | +0.00374 | +0.00490 |
| Old Swedish (36) | 1.48860 | 1.48606 | 1.49001 | 1.47414 | 1.49025 | 1.48656 | 1.49473 | 1.48822 | 0.00200 | **+0.00651** | +0.00448 |
| web | 1.02191 | 1.01862 | 1.02048 | 1.00451 | 1.01723 | 1.01868 | 1.02070 | 1.02034 | 0.00165 | +0.00037 | +0.00347 |
| news | 1.01348 | 1.01293 | 1.01461 | 1.00361 | 1.00829 | 1.01388 | 1.01199 | 1.01367 | 0.00086 | −0.00168 | +0.00370 |
| blog / forum | 1.09610 | 1.09505 | 1.09700 | 1.08763 | 1.09187 | 1.09589 | 1.09422 | 1.09605 | 0.00098 | −0.00183 | +0.00235 |
| admin / legal | 0.77880 | 0.77585 | 0.77760 | 0.76667 | 0.77548 | 0.77664 | 0.77803 | 0.77742 | 0.00148 | +0.00061 | +0.00256 |
| reference | 0.88554 | 0.88449 | 0.88657 | 0.87557 | 0.88091 | 0.88575 | 0.88467 | 0.88553 | 0.00104 | −0.00087 | +0.00376 |
| academic | 1.12773 | 1.12570 | 1.12987 | 1.11580 | 1.12574 | 1.12701 | 1.13094 | 1.12777 | 0.00209 | +0.00317 | +0.00520 |
| fiction | 1.80246 | 1.80333 | 1.80325 | 1.79402 | 1.80257 | 1.79266 | 1.80208 | 1.80301 | 0.00048 | −0.00093 | −0.00048 |
| unknown | 2.04223 | 2.03619 | 2.03653 | 2.02011 | 2.02968 | 2.03056 | 2.04355 | 2.03832 | 0.00340 | +0.00523 | +0.01387 |

- **Packed `val`** (the trainer's protocol): Bm 1.00740, mean A 1.00707 (+0.0003).
- **`val_small`, trainer:** at the trunk end Bm is at 1.06850, A's seeds at 1.06705–1.06863 (level). Decayed, Bm is at
  1.00533, A's seeds at 1.00312–1.00572.
  - So Bm stays level with A through the decay. B128 started level and opened its gap in the decay.
- **Scored bytes on `val`:** 93,455,540, exactly as the formula in `spike_sources.md` §7 predicted. A 93,455,810,
  B128 93,453,477, B64 93,460,619. The effect on bpb is below 1e-4.
- **Bm − B** (descriptive; one seed against one, read only beyond ≈ 0.004):
  - on `val` and `val_sv`, +0.0033 / +0.0029, below the reading threshold;
  - beyond it, B is better on Danish, Bokmål, Nynorsk, English, Old Swedish, academic and unknown (+0.0045 to
    +0.0139);
  - Bm is better nowhere.

### 4.3 Byte-equivalent TE

**At the decayed endpoint** (the Stage-1 report's §5 method; it reproduces B128's and B64's published values within
0.001):

| Reference | `val_small` | `val` | `val_sv` |
|---|---|---|---|
| A s0 | 1.003 | 1.007 | 1.009 |
| A s1 | 0.984 | 0.988 | 0.988 |
| A s2 | 0.999 | 1.001 | 1.001 |
| **mean of A** | **0.996** | **0.998** | **1.000** |
| B128 / B64, for comparison | 1.021 / 1.005 | 1.022 / 1.010 | 1.020 / 1.015 |

**On the trunk** (`val_small` against mean A, `reports/swe/te_bytes_Bm.json`):

| GB read | 1.19 | 2.37 | 3.56 | 4.74 | 5.92 | 7.11 | 8.29 | 9.06 (trunk end) |
|---|---|---|---|---|---|---|---|---|
| TE_bytes | 1.05 | 0.99 | 0.97 | 1.03 | 1.08 | 1.08 | 1.00 | 0.98 |

All inside A's own leave-one-out band (0.97–1.08). Bm is indistinguishable from A at equal bytes throughout.

### 4.4 Benchmarks

**The rule** (`reports/swe/bench_rule_Bm128_s0.json` at −3.65; `…_z3.json` at −3):

| | single pool | two pools |
|---|---|---|
| Regressions at z < −3.65 (registered) | **none** | **none** |
| Regressions at z < −3 (descriptive) | none | none |
| Lowest z | −1.61 (DaLAJ (L), k = 5) | −0.92 (same cell) |
| Core mean − mean A, k = 0 (12 non-label tasks) | +0.0050 (z +0.79) | same |
| Core mean − mean A, k = 5 (18 tasks) | +0.0023 (z +0.25) | same |

**Per task:** primary metric. A s0, A s1 and B128 were scored on the Spark; the others on the H100.

| Task | k | A s0 | A s1 | A s2 | control | B128 | B64 | **Bm** | Bm − mean A | Bm − B128 |
|---|---|---|---|---|---|---|---|---|---|---|
| SweSAT synonyms | 0 | 0.366 | 0.371 | 0.357 | 0.361 | 0.420 | 0.354 | **0.400** | +0.035 | −0.020 |
| SweSAT synonyms | 5 | 0.313 | 0.312 | 0.336 | 0.329 | 0.393 | 0.333 | 0.321 | +0.001 | −0.071 |
| SweRec (L) | 0 | 0.493 | 0.514 | 0.480 | 0.510 | 0.658 | 0.515 | 0.491 | −0.004 | −0.167 |
| SweRec (L) | 5 | 0.455 | 0.500 | 0.347 | 0.510 | 0.430 | 0.502 | 0.529 | +0.095 | +0.099 |
| SweNLI (L) | 0 | 0.552 | 0.399 | 0.469 | 0.569 | 0.556 | 0.590 | 0.531 | +0.058 | −0.024 |
| SweNLI (L) | 5 | 0.580 | 0.458 | 0.458 | 0.569 | 0.545 | 0.510 | 0.451 | −0.047 | −0.094 |
| DaLAJ (L) | 5 | 0.509 | 0.492 | 0.496 | 0.502 | 0.488 | 0.490 | 0.462 | −0.038 | −0.027 |
| SweWinogender | 0 | 0.548 | 0.568 | 0.554 | 0.548 | 0.548 | 0.568 | 0.588 | +0.032 | +0.041 |
| SweSAT10 ord (extra) | 0 | 0.413 | 0.413 | 0.413 | 0.440 | 0.523 | 0.459 | 0.468 | +0.055 | −0.055 |
| mean, core18 | 0 | 0.4169 | 0.4112 | 0.4107 | 0.4184 | 0.4322 | 0.4183 | 0.4192 | +0.0063 | −0.0130 |
| mean, corenl12 | 0 | 0.3891 | 0.3924 | 0.3880 | 0.3885 | 0.3955 | 0.3861 | 0.3949 | +0.0050 | −0.0006 |
| mean, core18 | 5 | 0.4060 | 0.4066 | 0.3993 | 0.4112 | 0.4100 | 0.4095 | 0.4063 | +0.0023 | −0.0037 |
| mean, corenl12 | 5 | 0.3717 | 0.3789 | 0.3820 | 0.3780 | 0.3805 | 0.3803 | 0.3782 | +0.0006 | −0.0023 |

The rows shown are the tasks that move by more than 0.03 against A, plus the means. The full 20-task tables are in
`results.json` (`bench`). Every other task is within ±0.02 of mean A.
- **SweSAT synonyms**, one of B's distinctive gains, is partly there at k = 0 and absent at k = 5.
- **SweRec's** large k = 0 gain in B128 is absent in Bm, as it was in B64. The label tasks are noisy (§4.5).

### 4.5 Minimal pairs and calibrated label tasks

| Set, scoring | A s0 | A s1 | A s2 | control | B128 | B64 | **Bm** | mean A | SD A |
|---|---|---|---|---|---|---|---|---|---|
| swe_blimp, registered | 0.821 | 0.830 | 0.816 | 0.819 | 0.791 | 0.796 | 0.797 | 0.822 | 0.007 |
| swe_blimp, end token | 0.815 | 0.837 | 0.812 | 0.826 | 0.823 | 0.831 | 0.808 | 0.822 | 0.014 |
| swe_blimp, "." + end token | 0.846 | 0.854 | 0.839 | 0.845 | 0.848 | 0.855 | 0.843 | 0.846 | 0.007 |
| swe_blimp, **gated** | 0.848 | 0.855 | 0.833 | 0.851 | 0.859 | 0.865 | **0.849** | 0.845 | 0.011 |
| dalaj_pairs, registered | 0.889 | 0.894 | 0.891 | 0.889 | 0.896 | 0.890 | 0.894 | 0.892 | 0.002 |
| dalaj_pairs, **gated** | 0.902 | 0.902 | 0.901 | 0.905 | 0.912 | 0.905 | **0.908** | 0.901 | 0.001 |

- **Registered swe_blimp is low in Bm too** (0.797), from category (i) (agreement and definiteness: 0.860 against A's
  0.909–0.913). This is Stage 1's end-token effect. Gated, Bm's category (i) is 0.937, A's range.
- **DaLAJ gated: 0.908**, most of B128's gain over A.
- **Calibrated k = 0 label tasks, mean of 6:** 0.429, the lowest of the seven models (A 0.446–0.460). It comes from
  SweRec, calibrated 0.380 against A's 0.501–0.597. The raw-equals-registered check passes for all seven.

### 4.6 Stability and spikes

| Trunk after warmup | A s0–s2 | B128 | B64 | **Bm** |
|---|---|---|---|---|
| Steps | 1,391 | 1,599 | 1,679 | 1,412 |
| Loss spikes | 35–37 | 44 | 48 | 37 |
| Clipping events | 4–6 | 6 | 7 | 3 |
| Grad-norm p99 | 0.58–0.67 | 0.71 | 0.62 | 0.68 |
| Grad-norm max | 1.44–2.62 | 2.06 | 1.58 | 4.97 (step 1,379, clipped) |

- **31 of Bm's 37 spikes sit in batches with more than 10% `swedish_pd`.** Its spike batches carry 43% of their tokens
  from A's shared spike documents, against 1.0% for its other batches. Details in §5.
- **The largest gradient norm of any swe run** is a single clipped step (1,379). It is also one of the 37 loss spikes
  (ce 3.72, against 3.23 on either side). It is not tied to a preemption: the next restart came 18 steps later.

### 4.7 Undertrained tokens (d7afaca)

Counts (CPU):

| | A s0 | B128 | **Bm** |
|---|---|---|---|
| `val` targets on tokens seen < 100 times | 0.0008% | 0.0020% | 0.0021% |
| `val` targets on tokens seen < 1,000 times | 0.12% | 0.41% | 0.33% |
| `val` token types seen < 100 times | 68 | 103 | 113 |

**bpb by count band** (`val`, docval's protocol; Bm on the H100 on 2026-12-10 in 2.5 min, A s0 and B128 earlier on the
Spark; `reports/swe/undertrained/*_bpb.json`):

| Training count of the target token | | A s0 | B128 | **Bm** |
|---|---|---|---|---|
| < 100 | share of bytes | 0.002% | 0.005% | 0.004% |
| | bpb | 1.79 | 1.40 | 1.57 |
| 100–999 | share of bytes | 0.17% | 0.79% | 0.63% |
| | bpb | 1.177 | 1.063 | 1.043 |
| ≥ 1,000 | share of bytes | 99.83% | 99.20% | 99.37% |
| | bpb | 1.0024 | 0.9980 | 1.0016 |
| all | bpb | 1.00275 | 0.99853 | 1.00184 |

- **Undertrained tokens do not explain Bm's result.**
  - Tokens seen fewer than 1,000 times carry under 1% of the bytes in every arm.
  - Their bpb is lower in the B family than in A (1.04–1.06 against 1.18 at 100–999).
  - Weighted by their bytes, they add 0.0020 bits per byte in A, 0.0084 in B128 and 0.0065 in Bm.
- **Bm's gap to B128 (+0.0033) comes from the well-trained band (≥ 1,000).**
  - That band adds +0.0052: weighted 0.99525 against 0.99005, on 99.37% and 99.20% of the bytes.
  - The 100–999 band offsets −0.0019, because B128 puts more bytes there.
  - Bm's frequent tokens model the text worse than B's.
- **Provenance:** Bm's file shows `dirty: true` because the H100 checkout at 0488af5 holds the untracked `runs` link
  and the copied counts. The code is unchanged.

### 4.8 Readings (registered §6)

| Reading | Bm s0 |
|---|---|
| Bm − A ≈ B − A (≈ −0.003): B's gain came from rare stems, which Bm gets at A's compute | **no**: +0.0002 / +0.0001 |
| Bm − A ≈ 0: B's gain came from splitting frequent forms, or from its extra tokens and decay steps | **yes** overall |
| Bokmål keeps at least half of B's gain | **yes**: −0.0063, 57% of B's −0.0110 |
| A small English loss would not surprise | +0.0037 |
| SweSAT synonyms, DaLAJ (B's distinctive gains) | SweSAT: most of it at k = 0, none at k = 5. DaLAJ gated: most of it |
| The planner's prediction: −0.0015 (−0.0035 to +0.0005); ≈ 1 in 3 for a candidate | +0.0002, inside the range; not a candidate |

**The dichotomy isn't clean.** Bm does not deliver B's rare-stem visibility at A's compute. It delivers about half
(rare-form stems visible: Bm +0.31 over A, B128 +0.54; on Bokmål 0.58 against B128's 0.91). Its Bokmål result scales
with that. So "Bm − A ≈ 0" does not show that B's gain came from its extra tokens. Read with addendum §3 (§8 below):
- the alignment metrics, not the token count, order B128 > B64 > Bm as Δbpb does;
- Bm has the least alignment and the least gain.

## 5. Spikes (§9.5)

`reports/swe/spike_sources.md` (§1–§7 from the evening; §8 added for Bm).
- **The cause is the share of `swedish_pd`** (public-domain Swedish books, median 461 kB) in a batch.
  - No shared A spike happens at ≤ 10%.
  - A: 29 of 34 shared spikes sit in batches above 10%; B128: 35 / 44; B64: 39 / 48; **Bm: 31 / 37**.
  - A spike batch of any B-family arm carries 41–45% of its tokens from A's spike documents, against ≈ 1% for its
    other batches.
- **Not the cause:** one bad book, or long documents as such.
- **Candidate rule** (not applied; the owner's decision, later stages only): chunk `swedish_pd` into ≤ 32 kB pieces and
  interleave them. Nothing is removed.
- **Per-token losses (job 4, H100, 0.16 GPU-h):** in 10 of A's 12 shared spike batches, one `swedish_pd` piece of
  141k–230k tokens holds 19–35% of the batch's loss.
  - It has a mean NLL of 4.6 nats, against 2.94 for the control batches.
  - The excess is spread over the piece. The worst 1% of tokens carry 4.1% of the loss in spike batches and 4.5% in
    controls.
  - One control batch holds an equally long `swedish_pd` piece at a lower loss (3.55) and did not spike.
  - `spike_sources.md` §6.

## 6. Prelude support (§9.6)

`reports/swe/prelude_support.md`; D-094.
- **Disk dry run, exports and manifest, harness, sentencepiece, H100 estimate:** done in the evening (D-091).
- **Logit equivalence (job 5): pass.** Four exports, cosine ≥ 0.99998 at every position, argmax agreement 99.35–99.48%.
- **Harness reproduction (job 5): pass.** Identical to the queue's scores item for item: 21,796 k = 0 items, 2,600
  swe_blimp pairs, 2,054 DaLAJ pairs.
- **Tag `swe-harness-v1` at 2ab0c2b**, pushed. The Prelude session has the results and uses EOS id 0 as the document
  start for all four exports (checked).
- **X-d0** (the Prelude session's FuRA fine-tune; owner's yes, cap 30 GPU-h; D-093):
  - Queued behind Bm. It started at 05:48 CET and halted at 05:53 on its own arm-C check, on our rule (a step that
    fails twice stops the queue).
  - Their diagnosis: the check measured the wrong sample. A fixed bundle is coming.
  - X-d0 GPU use so far ≈ 0.1 h. The H100 stays stopped until their bundle arrives and the owner agrees.

## 7. GPU-h and disk (§9.7)

| Job | When (CET) | GPU-h |
|---|---|---|
| 1, the D-085 checks | 12-09 18:27–19:19 | 0.87 |
| 2, the Bm smoke | 19:19–19:35 | 0.26 |
| 3, Bm s0: trunk, decay, evaluation, benchmarks | 19:35 – 12-10 05:40 (10.1 h wall, ≈ 1 h of it stopped) | ≈ 9.0 |
| post jobs: 5 (both checks), 4 and 7 (out of memory within a minute) | 05:40–05:48 | 0.13 |
| VM restarts after the halt: reading logs, Bm's trunk export on the CPU | 06:00–06:19 | ≈ 0.3 |
| restart: boot, then job 7 (12 min), job 4 (10 min), Bm's undertrained bpb (2.5 min) | 11:03–11:29 | ≈ 0.45 |
| **swe total** | | **≈ 11.0 of 13** |
| X-d0 (Prelude; separate cap) | 05:48–05:54, then from 11:29 | ≈ 0.1 of 30 before the restart |

- **Job 3 without preemptions** would have been ≈ 8.2 GPU-h (7.71 h of steps, 0.45 h of evaluation and benchmarks).
  The 16 restarts cost ≈ 0.8 GPU-h in boots, compiles and redone steps.
- **Jobs 4 and 7 and the undertrained bpb** ran at the restart on 2026-12-10, 11:05–11:29, before X-d0 resumed
  (≈ 0.45 GPU-h with the boot).
  - The cause of the out-of-memory error: both scripts took a float32 log-softmax over 16 windows × 4,096 × 128k at
    once (31 GiB).
  - The fix scores one window at a time. The numbers are unchanged by construction.
- **Free disk at the end:**
  - the VM's `tcelm-fs`: **220 GiB** of 412 (the owner grew it from 256 overnight);
  - the Spark: **727 GiB**.
- **Kept on the VM** (registered §4): Bm's trunk milestone (1,912), its final checkpoint (2,390) and its export. Six
  rolling checkpoints (≈ 37 GiB) also remain. Deleting them needs the owner.

## 8. The addendum

- **The wrapper tag:** `weight-spectra-v1` (9082edf), WeightWatcher 0.7.7 in its own environment. The Prelude session
  pinned it.
- **§1, the weight-spectrum audit** (`reports/weights/weight_audit.md`, 21 models with Bm):
  - swe models have ≈ 5 attention k / v matrices with α < 2, against TCELM's 2.6 at 2.5B and 0 at 10B.
  - Correlation traps don't differ.
  - Near-duplicate cancelling neuron pairs: none in any model.
  - Bm: 4 (decayed) and 3 (trunk) matrices with α < 2, in the same layers; no traps.
  - A weak tilt toward "the learning rate is too high for this data", confounded by data, language and vocabulary.
- **§2, tokenizer robustness** (`reports/swe/tok_robustness.md`):
  - A perturbation takes a word out of B's lexicon and re-spells about 30% of edited words beyond the edit. A's
    damage: 5%; Bm's: 10–11%.
  - Bm's Old Swedish loss (+0.0065) shows that robustness to old spelling does not predict that subset.
  - **Job 7 (bits under perturbation, H100, 0.2 GPU-h):** old spelling costs every B-family arm 0.006–0.009 more
    bits per byte than A, Bm included (A's SD 0.0006).
    - Under OCR 3%, B128 and Bm pay +0.011–0.012 extra; B64 pays nothing extra.
    - Split compounds cost the B family less than A.
    - The CPU damage metric doesn't predict any of this. B64 has B128's damage, and Bm has a third of it.
    - Synthetic old spelling ranks the arms differently from real Old Swedish (`tok_robustness.md` §4).
- **§3, which metric tracks Δbpb** (`reports/swe/tokenizer_metric_validation.md`):
  - Rare-stem visibility and the other alignment metrics order the three arms the way Δbpb does, and track it across
    subsets inside B128 and Bm (ρ −0.66 / −0.48).
  - Token overhead does not (pooled ρ −0.03).
  - The robustness metrics can't be told apart from the arm with three arms.

## Decisions needed (owner)

1. **After the screen** (registered §7): Bm s1, or close the tokenizer study with a write-up. Bm s0 is neutral, and
   the registration conditioned Bm s1 on a candidate.
2. ~~**Restarting the H100**~~: done with the owner's yes on 2026-12-10. Jobs 4 and 7 and the undertrained bpb ran
   (≈ 0.45 GPU-h), then X-d0 resumed at its arm-C check (cap 30).
3. **Bm's six rolling checkpoints on the VM** (≈ 37 GiB): keep or delete.
