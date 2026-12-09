# swe tokenizer study: Stage 1 and Stage 2's first arm (B64 s0), complete results

**Date:** 2026-12-09, 15:00. **Branch:** `swe`. **Covers:** Stage 1 from its preregistration (b388e12, 12-07 12:33) to
its end (12-09 01:31), and Stage 2's first arm, B64 s0 (12-09 01:24–10:11).

**This report stands on its own and supersedes** `planner_report_2026-12-09_stage1_verdict.md` and
`planner_report_2026-12-09_B64_s0.md`.
- Both stay in the repo.
- §14 lists the two places where this report corrects them.

**Status of the numbers:**
- **The Stage-1 verdict follows the registered rule:** amendment 1's floored rule on docval `val` and `val_sv`.
- **Everything else is descriptive.** That covers the control, byte TE, the benchmarks (no-regression rule, amendments
  2–3), minimal pairs, calibration, seed noise and every B64 number.
- **Stage 2's decision rule is the owner's to set**, so B64 gets no verdict.

## 0. Summary

1. **The question:** at equal documents, does the morphology-aware tokenizer B (`B_128k`) give a better 0.5B model than
   the byte-level BPE tokenizer A (`A_128k`)? Every model reads the same 11.33 GB of text in the same order.
2. **Verdict: B is a candidate.**
   - `val`: Δ = B − mean(A) = **−0.00309** against T = 0.00275.
   - `val_sv`: Δ = **−0.00286** against T = 0.00312, so Δ < +T.
   - B is below all three A seeds on every held-out measure.
   - It is below A's mean on 14 of 15 language and genre subsets, and below all three seeds on 12.
3. **The evidence is thin.** One B seed against three A seeds gives t = −1.94 (`val`) and −1.59 (`val_sv`) on 2 df,
   two-sided p ≈ 0.19 and 0.25 (descriptive). B s1, which would test it, is on hold (owner).
4. **At equal compute, A is clearly ahead.**
   - B needs 11% more tokens, and so 11% more compute, for the same documents.
   - The control is A s0 trained for B's 2,624 steps. It beats B by **0.0104–0.0112**, about 4 × T.
   - Stage 3 selects at equal documents, so the verdict stands. But B's gain costs more than it is worth in compute
     at this scale.
5. **Byte-equivalent TE:**
   - At the decayed endpoints: **1.02** (1.01–1.03 by A seed). B's gain is worth ≈ 2% more of A's training data.
   - On the constant-LR trunk: 1.06–1.20 early, shrinking to ≈ 1.03 at the trunk end.
6. **B64 (the 64k vocabulary of B's family) lands between A and B128:**
   - `val` −0.00133 and `val_sv` −0.00217 against A. Under Stage 1's rule it would not be a candidate.
   - Its TE is 1.004–1.015, against B128's 1.02.
   - It costs 6.6% more training time than A, against B128's 11.3%.
   - It trails A on the trunk and moves ahead only in the decay.
   - Where it gains differs from B128's pattern:
     - better than A on Nynorsk, fiction (≈ 21 A SD) and Bokmål;
     - worse than A on English, Danish and German, which B128 improved.
7. **Benchmarks:** no regression for B128, the control or B64 under either rule.
   - At this scale the benchmarks do not resolve bpb differences of this size. The control's 11% of extra training
     (−0.015 bpb) moves the core means by −0.001 and +0.007.
   - B128's clearest gain is SweSAT synonyms (+0.055 at k = 0, +0.073 at k = 5). Neither the control nor B64 shows it.
8. **Minimal pairs, gated scoring (§3a):** both B models are above every A seed.
   - swe_blimp: B128 0.859, B64 0.865, A 0.833–0.855.
   - DaLAJ pairs: B128 0.912, B64 0.905, A 0.901–0.902.
   - Under the registered scoring, the B models' lower swe_blimp score is a token-prefix artifact.
9. **The label-word tasks at k = 0 mostly measure a label prior, and each model's prior is different.**
   - On SweRec, A s0 answers "positiv" for 1,997 of 2,000 items.
   - B128 splits 1,300 / 700 between "positiv" and "negativ". B64 splits 329 / 1,671.
   - B128's SweRec gain at k = 0 (+0.16) is this effect.
10. **Seed noise:** A's seed spread is 2–4 × TCELM's.
    - The swe runs spike 4–7 × as often, and 34 of A's ≈ 36 spikes per seed fall at the same steps in all seeds. That
      points to the data.
    - B64, with half the embedding (65.5M parameters, near TCELM's 50M), spikes as often as A and B128. So vocabulary
      size alone does not explain the extra noise.
11. **Compute used:** 41.6 H100 training hours across the six runs, all on `tcelm-a`, with no interruption.

## 1. Design

### 1.1 Runs

| Run | Tokenizer (vocab) | Params (tied embedding) | Trunk (constant LR) | Decay (1 − sqrt) to | Tokens read | Training hours (H100) | Role |
|---|---|---|---|---|---|---|---|
| A s0, A s1, A s2 | A_128k, byte-level BPE (128,000) | 557M (131M) | 0 → 1,891 | 2,364 | 2.479B | 7.57 / 7.59 / 7.59 | reference, seeds 0–2 (init only) |
| B128 s0 | B_128k, morphology-aware (128,000) | 557M (131M) | 0 → 2,099 | 2,624 | 2.751B | 8.43 | Stage 1's arm |
| control | A_128k | 557M (131M) | A s0's 1,891 → 2,099 | 2,624 | 2.751B | 2.35 (on top of A s0's trunk) | equal compute: A for B's step count |
| B64 s0 | B_64k (64,000) | 492M (65.5M) | 0 → 2,179 | 2,724 | 2.856B | 8.07 | Stage 2, first arm (owner, D-087) |

- **Recipe:** TCELM's baseline recipe for every run.
  - Warmup 500, peak LR 4e-3, global batch 2^20 tokens.
  - The same betas, weight decay, clipping (1.0), z-loss, sequence length, width and depth.
  - The trunk's 0.8 × `screen_25` checkpoint is kept as a milestone for Stage 3.
- **Data parity:**
  - Every stream orders the same documents.
  - Each decayed run ends at the stream's `screen_25` marker: 11,327,726,317 bytes of text, to within about 1 MB at
    whole-step ends.
  - B_128k makes 11% more tokens than A for the same text, and B_64k 15% more, so they need more steps.
- **The control is the "queued proxy" (amendment 1):**
  - A s0's trunk continued at constant LR to B's trunk end, then decayed on B's schedule.
  - Past `screen_25` it reads ≈ 11% new documents. So it reads more text than A and B, but spends exactly B's compute.
- **Code:** every run used the registered training code at f587e35 with a clean tree. A s0's first 309 steps ran at
  7384391, which is identical on the training path (§11).
  B64 used B128's committed configs with B64's model, stream and schedule as overrides. These resolve to the prepared
  `B64.yaml` / `screen_d25_B64.yaml` in all 114 fields, apart from the three D-085 fields, which are off or logging
  only.
- **Exports:** each decayed run is exported (BF16 safetensors with the stream's tokenizer). Every evaluation uses the
  export.

### 1.2 Primary metric and verdict rule (prereg §3, amendment 1)

- **Metric:** docval bpb, per document, on the frozen `val` (all languages) and `val_sv` (Swedish).
  - The same documents for every tokenizer, scored by each model's own tokenizer, per byte of text.
- **T = max(2 × SD of A's three seeds, 0.0011).**
  - **Candidate:** Δ ≤ −T on one set and Δ < +T on the other.
  - **Negative:** Δ ≥ +T on a set, and not a candidate.
  - **Otherwise neutral.**
- **Descriptive, no verdict:** the control, TE, subsets, benchmarks, minimal pairs, calibration and seed noise.

### 1.3 Benchmarks and the no-regression rule (amendments 2–3)

- **The task set:** 18 core Swedish tasks plus 2 extras, at k = 0 and k = 5. Each task is scored on its registered
  primary metric. Six are label-word tasks (L), gated at k = 5 only.
- **The rule:** an arm regresses on a cell if z < −3. The arm is compared with A's three seeds, with each cell's noise
  scaled by φ (seed variance over binomial, floor 1).
  - **Single pool:** registered in amendment 2.
  - **Two pools:** amendment 3. φ is estimated separately for label-word and other tasks.
  - The false-alarm rate is simulated (20,000 draws of an arm identical to A).
- **Minimal pairs:** swe_blimp (a 2,400-pair read set) and DaLAJ pairs (2,054), scored by summed log-probability.
  Descriptive in Stage 1. The gated scoring (§3a) is the comparator from Stage 2.

### 1.4 Devices (D-086)

- A s0, A s1 and B128 were benchmarked on the Spark (GB10).
- A s2, the control and B64 were benchmarked on the H100, because another project had the Spark's GPU.
- **The device check:**
  - A s1's export was re-scored on the H100;
  - 40 of 21,796 items flip at k = 0, and 89 at k = 5;
  - task metrics move by at most 0.45 binomial SE;
  - no gated cell changes when A s1's Spark numbers are swapped for its H100 numbers.
  So the H100 numbers enter the rule alongside the Spark's.
- Every docval, the gated minimal-pair scoring and the calibration ran on the H100.

## 2. Held-out bpb: the verdict

| bpb | A s0 | A s1 | A s2 | control | B128 | B64 | mean A | SD A | B128 − mean A | B64 − mean A | B64 − B128 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| docval `val` | 1.00275 | 1.00009 | 1.00202 | 0.98818 | 0.99853 | 1.00029 | 1.00162 | 0.00138 | -0.00309 | -0.00133 | +0.00176 |
| docval `val_sv` | 0.97879 | 0.97568 | 0.97754 | 0.96332 | 0.97448 | 0.97517 | 0.97734 | 0.00156 | -0.00286 | -0.00217 | +0.00069 |
| packed `val` | 1.00822 | 1.00554 | 1.00745 | 0.99368 | 1.00406 | 1.00646 | 1.00707 | 0.00138 | -0.00301 | -0.00061 | +0.00240 |
| `val_small` (trainer, decayed) | 1.00572 | 1.00312 | 1.00526 | 0.99114 | 1.00187 | 1.00408 | 1.00470 | 0.00139 | -0.00283 | -0.00062 | +0.00221 |

- **The rule:**
  - `val`: Δ = −0.00309 ≤ −T (T = 0.00275).
  - `val_sv`: Δ = −0.00286 < +T (T = 0.00312).
  - **So B is a candidate.**
- **Floored and unfloored are the same:** 2 × SD is 0.0028 and 0.0031, well above the floor of 0.0011.
- **B128 is below every A seed on all four measures.** The closest seed is A s1, the best, at 0.0012–0.0016.
- **A s2 landed inside the window written before its eval:** `val` 1.00202, inside [1.00092, 1.00349]. The
  pre-written arithmetic said the verdict would be candidate anywhere inside that window.
- **How strong this is against seed noise** (descriptive): treat B as a fourth draw from A's distribution, so
  t = Δ / (SD √(1 + 1/3)) on 2 df.
  - `val`: t = −1.94, p = 0.19.
  - `val_sv`: t = −1.59, p = 0.25.
  - So one B seed meets the screening rule, but does not separate B from A's seed noise with any confidence.
- **B64 against the same yardstick** (orientation only): −0.00133 and −0.00217 do not reach −T.
  - It is below A's mean on every measure.
  - It is below the best A seed (A s1) only on `val_sv`; it is above A s1 on `val`, packed `val` and `val_small`.
- **Checks, every model:**
  - the export reloads to within 1.8e-5 nats of the trainer's last validation (B64 2.5e-6, the control 5.8e-6);
  - the tokenizer check passes 200 / 200 on both sets.
- **Byte accounting:** the scored bytes differ slightly by tokenizer. On `val`: A 93,455,810, B128 93,453,477 and B64
  93,460,619, at most 0.008% apart.
  - That moves bpb by at most 0.0001 and changes no comparison here.
  - The cause has not been checked. It is plausibly the unscored first token of each window.

## 3. Language and genre subsets (docval; descriptive)

| Set | mean A | SD A | control | B128 | B64 | B128 − A | (B128 − A) / SD | B64 − A | (B64 − A) / SD | B64 − B128 | B128 − control | B64 − control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Swedish (`val_sv`) | 0.97734 | 0.00156 | 0.96332 | 0.97448 | 0.97517 | -0.0029 | -1.8 | -0.0022 | -1.4 | +0.0007 | +0.0112 | +0.0119 |
| Danish | 1.15081 | 0.00081 | 1.13892 | 1.14792 | 1.15346 | -0.0029 | -3.6 | +0.0026 | +3.3 | +0.0055 | +0.0090 | +0.0145 |
| Bokmål | 1.08648 | 0.00085 | 1.07399 | 1.07553 | 1.08019 | -0.0109 | -12.9 | -0.0063 | -7.4 | +0.0047 | +0.0015 | +0.0062 |
| Nynorsk | 1.66538 | 0.00173 | 1.64555 | 1.65864 | 1.65281 | -0.0067 | -3.9 | -0.0126 | -7.3 | -0.0058 | +0.0131 | +0.0073 |
| Icelandic | 1.13156 | 0.00521 | 1.11422 | 1.12558 | 1.12769 | -0.0060 | -1.1 | -0.0039 | -0.7 | +0.0021 | +0.0114 | +0.0135 |
| German | 1.09629 | 0.00114 | 1.08474 | 1.08982 | 1.09745 | -0.0065 | -5.7 | +0.0012 | +1.0 | +0.0076 | +0.0051 | +0.0127 |
| English | 1.01988 | 0.00101 | 1.01064 | 1.01872 | 1.02573 | -0.0012 | -1.2 | +0.0058 | +5.8 | +0.0070 | +0.0081 | +0.0151 |
| Old Swedish | 1.48822 | 0.00200 | 1.47414 | 1.49025 | 1.48656 | +0.0020 | +1.0 | -0.0017 | -0.8 | -0.0037 | +0.0161 | +0.0124 |
| web | 1.02034 | 0.00165 | 1.00451 | 1.01723 | 1.01868 | -0.0031 | -1.9 | -0.0017 | -1.0 | +0.0014 | +0.0127 | +0.0142 |
| news | 1.01367 | 0.00086 | 1.00361 | 1.00829 | 1.01388 | -0.0054 | -6.3 | +0.0002 | +0.2 | +0.0056 | +0.0047 | +0.0103 |
| blog / forum | 1.09605 | 0.00098 | 1.08763 | 1.09187 | 1.09589 | -0.0042 | -4.3 | -0.0002 | -0.2 | +0.0040 | +0.0042 | +0.0083 |
| admin / legal | 0.77742 | 0.00148 | 0.76667 | 0.77548 | 0.77664 | -0.0019 | -1.3 | -0.0008 | -0.5 | +0.0012 | +0.0088 | +0.0100 |
| reference | 0.88553 | 0.00104 | 0.87557 | 0.88091 | 0.88575 | -0.0046 | -4.4 | +0.0002 | +0.2 | +0.0048 | +0.0053 | +0.0102 |
| academic | 1.12777 | 0.00209 | 1.11580 | 1.12574 | 1.12701 | -0.0020 | -1.0 | -0.0008 | -0.4 | +0.0013 | +0.0099 | +0.0112 |
| fiction | 1.80301 | 0.00048 | 1.79402 | 1.80257 | 1.79266 | -0.0004 | -0.9 | -0.0103 | -21.5 | -0.0099 | +0.0086 | -0.0014 |
| unknown genre | 2.03832 | 0.00340 | 2.02011 | 2.02968 | 2.03056 | -0.0086 | -2.5 | -0.0078 | -2.3 | +0.0009 | +0.0096 | +0.0105 |

(The A seeds' individual values are in `reports/eval/swe/<run>/docval_sub.json`. The tokenizer check passes on every
subset for every run.)

- **B128 is below A's mean on every subset except Old Swedish (+0.0020).**
  - A's seed spread is small on Danish, Bokmål, German, English, news and fiction (0.0005–0.0011). So B128's gains
    there are large against A's own variation: Bokmål −0.0109 (≈ 13 SD), news −0.0054 (≈ 6 SD), German −0.0065
    (≈ 6 SD).
  - These are descriptive: three A seeds, no CIs, 15 subsets.
- **B64's profile is different:**
  - It gains most on fiction (−0.0103, ≈ 21 A SD; it even beats the control there), Nynorsk (−0.0126) and Bokmål
    (−0.0063).
  - It is worse than A on English (+0.0058), Danish (+0.0026) and German (+0.0012), where B128 was better.
  - On news, reference and blog / forum it is level with A.
- **The control is ahead of B128 on every subset, by very different amounts:**
  - by 0.0015 in Bokmål, and by 0.004–0.005 in German, news and blog / forum;
  - by 0.011–0.016 in Swedish, Nynorsk, Icelandic, web and Old Swedish.
  - So B128's per-byte advantage is largest where its gain over A was largest.
- **Icelandic's large A spread comes from A s2** (1.1376 against 1.1291 / 1.1280).

## 4. The control: equal compute

| bpb | A s0 (2,364 steps) | control (2,624 steps) | B128 (2,624 steps) | control − A s0 | B128 − control |
|---|---|---|---|---|---|
| `val_small` (trainer) | 1.00572 | 0.99114 | 1.00187 | −0.01458 | **+0.01073** |
| docval `val` | 1.00275 | 0.98818 | 0.99853 | −0.01457 | **+0.01035** |
| docval `val_sv` | 0.97879 | 0.96332 | 0.97448 | −0.01547 | **+0.01116** |

**B128 − control at matched steps on the same schedule** (`val_small`):

| Step | 2,000 (trunk) | 2,099 (trunk end) | 2,250 | 2,500 | 2,624 (end) |
|---|---|---|---|---|---|
| B128 − control | +0.0023 | +0.0050 | +0.0065 | +0.0121 | +0.0107 |

- **The planner predicted B − control ≈ +0.003 to +0.010** on `val_small`. It came out at +0.0107, just above the upper
  edge.
- **The gap is +0.005 at the trunk end and doubles in the decay.**
- **At equal compute A wins** by ≈ 0.010–0.011, about 4 × T and 7 × A's seed SD. One control seed from the weakest A
  seed cannot close a gap that size.
- **At equal documents B wins by ≈ 0.003.** The 11% of extra compute B spends on the same documents is worth ≈ 0.0146
  to A.
- **Stage 3 selects at equal documents** ("compute never decides", owner), so the verdict stands. The control measures
  B's compute price.
- **B64 against the control:** +0.0121 (`val`) and +0.0119 (`val_sv`).
  - B64 runs 3.8% more steps than the control (2,724 against 2,624), but at 8% less time per step.
  - So B64's full schedule takes ≈ 4% less training time than B128's (8.07 h against 8.43 h).

## 5. Byte-equivalent TE

**Definition:** the training bytes the reference (A) needs to reach the arm's bpb, divided by the bytes the arm read.
Above 1 means the arm is ahead. All arms read the same documents in the same order.

**At the decayed endpoints:**
- A's curve runs between A s0's two decayed points: `screen_25` (11.33 GB, step 2,364) and the control (12.57 GB,
  1.110 ×). It is linear in log bytes between them.
- A s1 and A s2 get the control's gain applied to their own endpoint.
- The arms' endpoints are at 11.33 GB.

| Reference | B128 `val_small` | B128 `val` | B128 `val_sv` | B64 `val_small` | B64 `val` | B64 `val_sv` |
|---|---|---|---|---|---|---|
| A s0 (the control's own seed) | 1.028 | 1.031 | 1.029 | 1.012 | 1.018 | 1.025 |
| A s1 | 1.009 | 1.011 | 1.008 | 0.993 | 0.998 | 1.003 |
| A s2 | 1.024 | 1.025 | 1.021 | 1.008 | 1.012 | 1.016 |
| **mean of A** | **1.020** | **1.022** | **1.019** | **1.004** | **1.009** | **1.015** |

- **B128's gain at equal documents is worth ≈ 2% more of A's data,** for 11% more compute.
- **B64's gain is worth 0.4–1.5%,** for 6.6% more training time (15% more tokens, on a smaller head).

**On the trunk** (constant LR, `val_small`). The reference is the mean of A's three seeds, with bytes from each stream's
own per-document sizes (`tcelm.analysis.te_bytes`):

| Arm's evaluation point | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | trunk end |
|---|---|---|---|---|---|---|---|---|---|
| B128: GB read | 1.08 | 2.16 | 3.24 | 4.32 | 5.39 | 6.48 | 7.56 | 8.63 | 9.06 |
| B128: TE_bytes | 1.20 | 1.08 | 1.16 | 1.10 | 1.17 | 1.14 | 1.06 | above A's last point | above A's last point |
| B64: GB read | 1.04 | 2.08 | 3.12 | 4.16 | 5.20 | 6.24 | 7.28 | 8.32 | 9.06 |
| B64: TE_bytes | 1.20 | 1.08 | 1.10 | 1.07 | 1.01 | 1.17 | 1.04 | 0.99 | 0.91 |

- **A's own leave-one-out band** (each seed against the other two) is 0.97–1.08.
- **At the trunk end:**
  - B128 is at 1.06681 and A's seeds at 1.06705 / 1.06803 / 1.06863, so B128 is about level. Along the control's
    trunk the gap is worth TE ≈ 1.005–1.04.
  - B64 is at 1.07458, behind A (TE 0.91).
- **So both B models' per-byte advantage shrinks over training:**
  - B128: 1.06–1.20 in the first two thirds of the trunk, ≈ 1.03 at the trunk end, ≈ 1.02 decayed.
  - B64: level with A by the trunk end and behind it there. It recovers in the decay to ≈ 1.01.

## 6. Benchmarks

### 6.1 The rule

| | B128 s0 | control | B64 s0 |
|---|---|---|---|
| Regressions (z < −3), single pool | **none** | **none** | **none** |
| Regressions (z < −3), two pools | **none** | **none** | **none** |
| Lowest z, single pool | −0.78 (k0 Winogrande-sv) | −1.24 (k0 Winogrande-sv) | −1.61 (k0 Winogrande-sv) |
| Lowest z, two pools | −1.08 (k5 ARC-sv) | −1.24 (k0 Winogrande-sv) | −1.61 (k0 Winogrande-sv) |
| Core mean − mean A, k = 0 (12 non-label tasks) | +0.0057 (z 0.89) | −0.0014 (z −0.21) | −0.0037 (z −0.58) |
| Core mean − mean A, k = 5 (18 tasks; z single / two) | +0.0061 (0.71 / 0.65) | +0.0073 (0.85 / 0.78) | +0.0055 (0.65 / 0.59) |
| Rule file | `reports/swe/bench_rule_stage1.json` | `…_stage1_control.json` | `…_B64_s0.json` |

- **φ with three A seeds:**
  - k = 0: 1.00 (the floor).
  - k = 5, single pool: 3.33.
  - k = 5, two pools: 10.12 for the label-word tasks and 1.00 for the rest.
- **Simulated false-alarm rate** (an arm identical to A):
  - single pool 0.254 (k = 0: 0.014; k = 5: 0.243);
  - two pools 0.166 (k = 0: 0.014; k = 5: 0.154).
  - Most of what remains comes from the label cells at k = 5, whose seed variance is itself estimated from three
    seeds.
- **All three arms pass both rules.**
- **The control shows what 11% more training buys:** −0.015 bpb, and core means −0.001 (k = 0) and +0.007 (k = 5). So
  the benchmarks do not resolve bpb differences of this size at 0.5B / 2.5B tokens.

### 6.2 Per task

Primary metric (`TASKS[t]["primary"]`); L = label-word task. A s0, A s1 and B128 are from the Spark; A s2, the control
and B64 from the H100.

**k = 0**

| Task | n | A s0 | A s1 | A s2 | control | B128 | B64 | mean A | B128 − A | B64 − A | B128 − control |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HellaSwag-sv | 2,000 | 0.319 | 0.315 | 0.312 | 0.318 | 0.325 | 0.315 | 0.315 | +0.009 | -0.000 | +0.007 |
| GoldenSwag | 1,449 | 0.199 | 0.200 | 0.196 | 0.200 | 0.208 | 0.199 | 0.198 | +0.009 | +0.000 | +0.008 |
| ARC-sv | 1,103 | 0.258 | 0.280 | 0.272 | 0.261 | 0.263 | 0.275 | 0.270 | -0.007 | +0.005 | +0.002 |
| MMLU-sv | 2,000 | 0.258 | 0.256 | 0.260 | 0.254 | 0.256 | 0.260 | 0.258 | -0.002 | +0.002 | +0.003 |
| Belebele | 854 | 0.315 | 0.315 | 0.307 | 0.321 | 0.322 | 0.316 | 0.312 | +0.010 | +0.004 | +0.001 |
| Winogrande-sv | 1,121 | 0.533 | 0.530 | 0.521 | 0.507 | 0.515 | 0.500 | 0.528 | -0.013 | -0.028 | +0.008 |
| ScaLA (L) | 1,948 | 0.499 | 0.496 | 0.498 | 0.499 | 0.500 | 0.499 | 0.498 | +0.002 | +0.002 | +0.001 |
| SweRec (L) | 2,000 | 0.493 | 0.514 | 0.480 | 0.510 | 0.658 | 0.515 | 0.496 | +0.163 | +0.019 | +0.148 |
| Skolprov | 494 | 0.247 | 0.257 | 0.231 | 0.241 | 0.267 | 0.243 | 0.245 | +0.022 | -0.002 | +0.026 |
| Swedish facts | 1,222 | 0.422 | 0.451 | 0.430 | 0.433 | 0.429 | 0.431 | 0.435 | -0.006 | -0.003 | -0.004 |
| GerLangMod | 2,000 | 0.983 | 0.985 | 0.983 | 0.987 | 0.983 | 0.981 | 0.983 | -0.000 | -0.003 | -0.004 |
| SweNLI (L) | 288 | 0.552 | 0.399 | 0.469 | 0.569 | 0.556 | 0.590 | 0.473 | +0.082 | +0.117 | -0.014 |
| SweSAT synonyms | 703 | 0.366 | 0.371 | 0.357 | 0.361 | 0.420 | 0.354 | 0.365 | +0.055 | -0.010 | +0.058 |
| DaLAJ (L) | 2,000 | 0.509 | 0.496 | 0.506 | 0.510 | 0.510 | 0.510 | 0.504 | +0.007 | +0.006 | +0.000 |
| SweFAQ | 99 | 0.222 | 0.182 | 0.232 | 0.232 | 0.212 | 0.192 | 0.212 | +0.000 | -0.020 | -0.020 |
| Argumentation (L) | 1,012 | 0.283 | 0.283 | 0.283 | 0.283 | 0.304 | 0.283 | 0.283 | +0.022 | +0.000 | +0.022 |
| SweWiC (L) | 950 | 0.498 | 0.504 | 0.501 | 0.498 | 0.505 | 0.498 | 0.501 | +0.004 | -0.003 | +0.007 |
| SweWinogender | 294 | 0.548 | 0.568 | 0.554 | 0.548 | 0.548 | 0.568 | 0.557 | -0.009 | +0.011 | +0.000 |
| SweSAT10 ord (extra) | 109 | 0.413 | 0.413 | 0.413 | 0.440 | 0.523 | 0.459 | 0.413 | +0.110 | +0.046 | +0.083 |
| HP-mek (extra) | 150 | 0.827 | 0.833 | 0.833 | 0.813 | 0.840 | 0.820 | 0.831 | +0.009 | -0.011 | +0.027 |
| mean, core 18 | | 0.4169 | 0.4112 | 0.4107 | 0.4184 | 0.4322 | 0.4183 | 0.4129 | +0.0193 | +0.0053 | +0.0138 |
| mean, core non-label 12 | | 0.3891 | 0.3924 | 0.3880 | 0.3885 | 0.3955 | 0.3861 | 0.3898 | +0.0057 | -0.0037 | +0.0070 |

**k = 5**

| Task | n | A s0 | A s1 | A s2 | control | B128 | B64 | mean A | B128 − A | B64 − A | B128 − control |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HellaSwag-sv | 2,000 | 0.309 | 0.312 | 0.318 | 0.315 | 0.315 | 0.320 | 0.313 | +0.002 | +0.007 | -0.001 |
| GoldenSwag | 1,449 | 0.194 | 0.199 | 0.199 | 0.199 | 0.199 | 0.196 | 0.197 | +0.002 | -0.001 | +0.001 |
| ARC-sv | 1,103 | 0.250 | 0.259 | 0.257 | 0.263 | 0.239 | 0.268 | 0.256 | -0.016 | +0.013 | -0.024 |
| MMLU-sv | 2,000 | 0.243 | 0.249 | 0.253 | 0.248 | 0.250 | 0.248 | 0.248 | +0.002 | -0.000 | +0.002 |
| Belebele | 854 | 0.313 | 0.315 | 0.300 | 0.320 | 0.302 | 0.321 | 0.309 | -0.007 | +0.012 | -0.018 |
| Winogrande-sv | 1,121 | 0.506 | 0.527 | 0.505 | 0.509 | 0.507 | 0.508 | 0.513 | -0.006 | -0.004 | -0.003 |
| ScaLA (L) | 1,948 | 0.504 | 0.508 | 0.503 | 0.509 | 0.508 | 0.495 | 0.505 | +0.003 | -0.010 | -0.001 |
| SweRec (L) | 2,000 | 0.455 | 0.500 | 0.347 | 0.510 | 0.430 | 0.502 | 0.434 | -0.004 | +0.068 | -0.080 |
| Skolprov | 494 | 0.253 | 0.257 | 0.237 | 0.259 | 0.259 | 0.257 | 0.249 | +0.010 | +0.008 | +0.000 |
| Swedish facts | 1,222 | 0.483 | 0.484 | 0.497 | 0.487 | 0.493 | 0.502 | 0.488 | +0.005 | +0.014 | +0.006 |
| GerLangMod | 2,000 | 0.986 | 0.983 | 0.984 | 0.984 | 0.988 | 0.986 | 0.984 | +0.003 | +0.002 | +0.004 |
| SweNLI (L) | 288 | 0.580 | 0.458 | 0.458 | 0.569 | 0.545 | 0.510 | 0.499 | +0.046 | +0.012 | -0.024 |
| SweSAT synonyms | 703 | 0.313 | 0.312 | 0.336 | 0.329 | 0.393 | 0.333 | 0.320 | +0.073 | +0.013 | +0.064 |
| DaLAJ (L) | 2,000 | 0.509 | 0.492 | 0.496 | 0.502 | 0.488 | 0.490 | 0.499 | -0.011 | -0.009 | -0.014 |
| SweFAQ | 99 | 0.101 | 0.091 | 0.111 | 0.111 | 0.081 | 0.081 | 0.101 | -0.020 | -0.020 | -0.030 |
| Argumentation (L) | 1,012 | 0.324 | 0.289 | 0.310 | 0.292 | 0.354 | 0.332 | 0.308 | +0.046 | +0.024 | +0.062 |
| SweWiC (L) | 950 | 0.476 | 0.525 | 0.487 | 0.484 | 0.489 | 0.478 | 0.496 | -0.007 | -0.018 | +0.005 |
| SweWinogender | 294 | 0.510 | 0.558 | 0.588 | 0.514 | 0.541 | 0.544 | 0.552 | -0.011 | -0.008 | +0.027 |
| SweSAT10 ord (extra) | 109 | 0.422 | 0.358 | 0.413 | 0.422 | 0.477 | 0.422 | 0.398 | +0.080 | +0.024 | +0.055 |
| HP-mek (extra) | 150 | 0.840 | 0.827 | 0.813 | 0.820 | 0.820 | 0.813 | 0.827 | -0.007 | -0.013 | +0.000 |
| mean, core 18 | | 0.4060 | 0.4066 | 0.3993 | 0.4112 | 0.4100 | 0.4095 | 0.4040 | +0.0061 | +0.0055 | -0.0012 |
| mean, core non-label 12 | | 0.3717 | 0.3789 | 0.3820 | 0.3780 | 0.3805 | 0.3803 | 0.3775 | +0.0029 | +0.0028 | +0.0024 |

- **The core-18 mean at k = 0 includes the label-word tasks,** which are not gated at k = 0. The rule's k = 0 mean is
  the 12 non-label tasks.
- **SweSAT synonyms is B128's clearest gain:** +0.055 at k = 0 and +0.073 at k = 5, with SweSAT10 ord pointing the
  same way.
  - All three A seeds agree (0.357–0.371 / 0.312–0.336).
  - The control (0.361 / 0.329) and B64 (0.354 / 0.333) stay inside A's range.
  - So it is neither what more training on A buys, nor shared by B's 64k sibling.
- **The label-word tasks move between A seeds far more than binomial noise:** SweRec at k = 5 0.455 / 0.500 / 0.347;
  SweNLI at k = 0 0.552 / 0.399 / 0.469. §6.3 shows why.

### 6.3 Label-word tasks at k = 0: a label prior

**Predicted labels** (argmax of the per-choice log-likelihood, from the per-item files; the gold distribution is in the
last row):

| k = 0 | SweRec: "positiv" / "neutral" / "negativ" (2,000) | SweNLI: "ja" / "kanske" / "nej" (288) | Argumentation: "för" / "emot" / "ingetdera" (1,012) |
|---|---|---|---|
| A s0 | 1,997 / 0 / 3 | 270 / 0 / 18 | 1,012 / 0 / 0 |
| A s1 | 1,938 / 0 / 62 | 169 / 0 / 119 | 1,012 / 0 / 0 |
| A s2 | 1,853 / 129 / 18 | 207 / 0 / 81 | 1,012 / 0 / 0 |
| control | 1,945 / 0 / 55 | 278 / 0 / 10 | 1,012 / 0 / 0 |
| B128 | 1,300 / 0 / 700 | 269 / 0 / 19 | 956 / 0 / 56 |
| B64 | 329 / 0 / 1,671 | 274 / 0 / 14 | 931 / 0 / 81 |
| gold | 983 / 249 / 768 | 168 / 91 / 29 | 286 / 289 / 437 |

- **At k = 0 the models answer mostly with one label, and which one differs by model.** A and the control say "positiv"
  on SweRec; B64 says "negativ" for 84% of items.
  - The raw scores follow from this: SweRec 0.48–0.66, argumentation 0.283 = the gold share of "för".
  - B128's SweRec +0.16 at k = 0 comes from its split prior, not from reading the reviews.
- **SweNLI is where A's seeds differ most.** A s1 and A s2 answer "nej" for 119 and 81 of 288 items, which lowers
  their scores to 0.399 and 0.469.
- **(Correction:** the Stage-1 verdict report said every A model and the control predicted "positiv" for 1,945–1,997
  SweRec items and "ja" for 270–278 SweNLI items. That holds for A s0 and the control only. The table above is right.)

**Calibrated scores** (contextual calibration, Zhao et al. 2021; descriptive, §3c):
- **Method:** three content-free inputs ("N/A", "", "[MASK]") go into each task's own template, through the benchmark's
  HFLM path. Each item's choice log-likelihoods are then divided by that label prior.
- **Check:** the uncalibrated accuracy, recomputed from the per-item file, equals the registered one for every task and
  model.
- **Device:** all calibrations ran on the H100. A s0's and B128's item log-likelihoods are their Spark runs; A s1's,
  A s2's, the control's and B64's are H100 runs. That is why A s1's raw SweRec reads 0.515 here and 0.514 in §6.2.

| k = 0 label-word task: raw → calibrated | A s0 | A s1 | A s2 | control | B128 | B64 |
|---|---|---|---|---|---|---|
| Argumentation (L) | 0.283 → 0.306 | 0.283 → 0.348 | 0.283 → 0.283 | 0.283 → 0.341 | 0.304 → 0.361 | 0.283 → 0.329 |
| DaLAJ (L) | 0.509 → 0.465 | 0.497 → 0.479 | 0.506 → 0.476 | 0.510 → 0.472 | 0.510 → 0.456 | 0.510 → 0.469 |
| ScaLA (L) | 0.499 → 0.513 | 0.495 → 0.495 | 0.498 → 0.500 | 0.499 → 0.505 | 0.500 → 0.506 | 0.499 → 0.497 |
| SweNLI (L) | 0.552 → 0.382 | 0.399 → 0.361 | 0.469 → 0.399 | 0.569 → 0.358 | 0.556 → 0.319 | 0.590 → 0.323 |
| SweRec (L) | 0.493 → 0.501 | 0.515 → 0.518 | 0.480 → 0.597 | 0.510 → 0.427 | 0.658 → 0.617 | 0.515 → 0.549 |
| SweWiC (L) | 0.498 → 0.511 | 0.504 → 0.524 | 0.501 → 0.505 | 0.498 → 0.504 | 0.505 → 0.515 | 0.498 → 0.491 |
| mean of 6, calibrated | 0.4464 | 0.4543 | 0.4600 | 0.4346 | 0.4621 | 0.4430 |

- **Calibration helps SweRec and argumentation, and hurts SweNLI for every model** (0.32–0.40).
  - The content-free prior gives "kanske" ≤ 0.01, so dividing it out over-predicts "kanske".
  - This is a known weakness of contextual calibration.
- **Calibrated means of the six:** B128 0.462, A 0.446–0.460, B64 0.443, control 0.435. Descriptive; no reading
  changes.

## 7. Minimal pairs (accuracy)

**Scorings:**
- **registered:** the summed log-probability of the sentence's tokens after a lone EOS.
- **end token:** the same, with the end-of-document token appended and scored.
- **"." + end token:** a "." added to every sentence, then the end token.
- **gated (§3a, amendment 3; Stage 2's comparator):**
  - "Här är en mening." as context;
  - "." added only where neither sentence of a pair ends in . ! ?;
  - then the end token.

The registered, end-token and "." scorings for A s0, A s1 and B128 are from the Spark. Everything else ran on the H100.
SE ≈ 0.008 (swe_blimp) and ≈ 0.007 (DaLAJ).

| Set, scoring | A s0 | A s1 | A s2 | control | B128 | B64 | mean A | SD A | B128 − A | B64 − A |
|---|---|---|---|---|---|---|---|---|---|---|
| swe_blimp read set (2,400), registered | 0.821 | 0.830 | 0.816 | 0.819 | 0.791 | 0.796 | 0.822 | 0.007 | -0.031 | -0.026 |
| swe_blimp read set (2,400), end token | 0.815 | 0.837 | 0.812 | 0.826 | 0.823 | 0.831 | 0.822 | 0.014 | +0.001 | +0.010 |
| swe_blimp read set (2,400), "." + end token | 0.846 | 0.854 | 0.839 | 0.845 | 0.848 | 0.855 | 0.846 | 0.007 | +0.001 | +0.009 |
| swe_blimp read set (2,400), gated (§3a) | 0.848 | 0.855 | 0.833 | 0.851 | 0.859 | 0.865 | 0.845 | 0.011 | +0.014 | +0.020 |
| DaLAJ pairs (2,054), registered | 0.889 | 0.894 | 0.891 | 0.889 | 0.896 | 0.890 | 0.892 | 0.002 | +0.004 | -0.001 |
| DaLAJ pairs (2,054), end token | 0.900 | 0.909 | 0.903 | 0.902 | 0.911 | 0.902 | 0.904 | 0.005 | +0.007 | -0.002 |
| DaLAJ pairs (2,054), gated (§3a) | 0.902 | 0.902 | 0.901 | 0.905 | 0.912 | 0.905 | 0.901 | 0.001 | +0.010 | +0.003 |

| swe_blimp category (i) agreement & definiteness / (ii) order & dependencies | A s0 | A s1 | A s2 | control | B128 | B64 |
|---|---|---|---|---|---|---|
| registered | 0.913 / 0.756 | 0.912 / 0.771 | 0.909 / 0.749 | 0.910 / 0.754 | 0.828 / 0.765 | 0.833 / 0.770 |
| end token | 0.939 / 0.726 | 0.936 / 0.766 | 0.918 / 0.737 | 0.948 / 0.739 | 0.931 / 0.745 | 0.939 / 0.754 |
| "." + end token | 0.948 / 0.773 | 0.944 / 0.789 | 0.935 / 0.771 | 0.950 / 0.771 | 0.955 / 0.771 | 0.950 / 0.787 |
| gated | 0.931 / 0.788 | 0.942 / 0.792 | 0.929 / 0.765 | 0.947 / 0.782 | 0.949 / 0.795 | 0.955 / 0.801 |

- **Registered: the B models' low swe_blimp score is a token-prefix artifact.**
  - In 123 pairs, B128's ill-formed sentence is a token prefix of the well-formed one, so it cannot win them.
  - It shows in category (i): B128 0.828 and B64 0.833, against A's 0.909–0.913.
- **End token and "." + end token: both B models are inside or just above A's range.**
- **Gated: B128 (0.859) and B64 (0.865) are above all three A seeds** (0.833–0.855) and the control (0.851). This holds
  in both categories.
  - B64's +0.020 over A's mean is ≈ 1.8 × A's seed SD and ≈ 2.5 × one model's SE.
- **DaLAJ pairs:**
  - B128 is at or above A's best seed under every scoring (gated 0.912).
  - B64 sits at A's level under the first two scorings, and gated at 0.905, equal to the control.
  - A's gated spread is 0.001, so DaLAJ is the tighter grammar comparator.
- **Resolution:** A's gated swe_blimp SD (0.011) means a single-seed Stage-2 arm is resolved only to ≈ ±0.03 there.
- **The control against A s0** (11% more training): swe_blimp moves by −0.002 to +0.011, and DaLAJ by 0 to +0.003.
  Both are inside A's seed range.
- **The two phenomena excluded from the read set** (RESUMPTION 2 / EMBEDDED V3 OBJ., gated scoring):

  | | A s0 | A s1 | A s2 | control | B128 | B64 |
  |---|---|---|---|---|---|---|
  | RESUMPTION 2 / EMBEDDED V3 OBJ. | 0.34 / 0.42 | 0.60 / 0.58 | 0.33 / 0.44 | 0.54 / 0.35 | 0.23 / 0.27 | 0.26 / 0.24 |

  They stay out of the read set.

## 8. Seed noise and training stability (from the training logs; `reports/swe/seed_noise.json`)

**Constant-LR noise:** the SD of validation bpb across seeds along the trunk.

| Step | 250 | 500 | 750 | 1,000 | 1,250 | 1,500 | 1,750 |
|---|---|---|---|---|---|---|---|
| swe A, 3 seeds (`val_small`) | 0.0053 | 0.0084 | 0.0021 | 0.0015 | 0.0019 | 0.0005 | 0.0018 |
| TCELM, 5 seeds (`val_fwe_small`) | 0.0125 | 0.0048 | 0.0016 | 0.0009 | 0.0008 | 0.0005 | 0.0004 |

- **From step 1,000 on, A's spread is 2–4 × TCELM's,** except at step 1,500, where they are equal.
- **Decayed:** A 0.0014 (`val_small`) and 0.0014 / 0.0016 (docval `val` / `val_sv`), against TCELM's 0.00055 (`val`).
- **Training-loss SD across seeds** (the same batches in every seed):
  - A: 0.0109 / 0.0035 / 0.0052 in steps 500–1,000 / 1,000–1,500 / 1,500–1,891;
  - TCELM: 0.0068 / 0.0028 / 0.0022.

**Spikes and clipping** (trunk after warmup). A spike is a loss more than 3 robust SDs above the local trend.

| | A s0 | A s1 | A s2 | B128 s0 | B64 s0 | TCELM s0–s4 |
|---|---|---|---|---|---|---|
| Trunk steps after warmup | 1,391 | 1,391 | 1,391 | 1,599 | 1,679 | |
| Loss spikes | 36 | 37 | 35 | 44 | 48 | 5–9 |
| Spikes shared with every other seed | 34 | 34 | 34 | | | 4 |
| Clipping events (clip 1.0) | 5 | 6 | 4 | 6 | 7 | 0–1 |
| Grad-norm p99 | 0.58 | 0.61 | 0.67 | 0.71 | 0.62 | 0.20–0.24 |
| Grad-norm max | 1.44 | 2.19 | 2.62 | 2.06 | 1.58 | 0.27–2.00 |
| Vocabulary (tied embedding) | 128k (131M) | 128k | 128k | 128k (131M) | 64k (65.5M) | 49k (50M) |

- **34 of A's spikes fall at the same steps in all three seeds.** The seeds read identical batches, so the data
  triggers the spikes. Their effects then diverge by seed.
- **The vocabulary is the only setting where swe and TCELM differ.** The data differ too.
- **B64 separates the two:**
  - its embedding is half A's and close to TCELM's;
  - yet its spike rate (2.9% of steps, against 2.5–2.8% for A and B128) and its grad-norm p99 stay in the swe range.
  - So vocabulary size alone does not explain the extra noise. The swe data is the likelier source.
  - This rests on one seed. B64's batches differ from A's, so its spike steps cannot be matched against A's.
- **A cheap test, if wanted:** one A seed at peak LR 2e-3, read on spikes, grad-norm p99 and `val`. Nothing ran on
  this.

## 9. Compute and timeline

| Run | H100 training (h) | Steps | Median s / step | Trained (CET) | Eval and benchmarks |
|---|---|---|---|---|---|
| A s0 | 7.57 | 2,364 | 11.53 | 12-07 12:35 → 20:24 | docval H100; benchmarks Spark |
| B128 s0 | 8.43 | 2,624 | 11.57 | 12-07 20:57 → 12-08 05:39 | docval H100; benchmarks Spark |
| A s1 | 7.59 | 2,364 | 11.56 | 12-08 05:53 → 13:44 | docval H100; benchmarks Spark (and H100, device check) |
| A s2 | 7.59 | 2,364 | 11.57 | 12-08 13:56 → 21:46 | H100 |
| control | 2.35 | 733 (1,891 → 2,624) | 11.55 | 12-08 22:27 → 12-09 00:53 | H100, done 12-09 01:31 |
| B64 s0 | 8.07 | 2,724 | 10.67 | 12-09 01:24 → 09:43 | H100, done 12-09 10:11 |
| **Total** | **41.6** | | | | |

- **Throughput:** B64 runs 8% faster per step than the 128k models (10.67 s against 11.53–11.57 s), because its LM
  head is half the size.
- **No interruptions:** no training log has a gap of more than 5 minutes between steps. A s0's restart at step 309,
  when the code moved to f587e35, left no gap (§11).
- **Eval per export on the H100:** ≈ 15 min for docval with subsets, and ≈ 15 min for the benchmark and minimal-pair
  job set.

## 10. Storage (D-083 standing approval; D-084 option 2)

Each move below went to the Spark, was sha256-verified, and was then deleted on the VM.

| When | Moved |
|---|---|
| 12-08, 12:45–14:23 | A s0's, B128's and A s1's final decayed checkpoints; A s1's trunk |
| 12-08, 18:14–21:00 | All 18 TCELM baseline checkpoint directories, 96 GiB (`tcelm-fs` 71 → 155 GiB free) |
| 12-08, 22:21–22:32 | A s2's final and trunk |
| 12-09, 01:45–01:56 | The control's final (`swe_A128_s0_ec_d/step_002624`) and trunk (`swe_A128_s0_ec/step_002099`) |
| 12-09, 10:51–11:00 | B64's final (`swe_B64_s0_d25/step_002724`) |

- **Kept on the VM:**
  - A s0's trunk (step 1,891) and B128's trunk (step 2,099), which Stage 3 continues;
  - B64's trunk (step 2,179), pending the owner's decision;
  - every export, for re-scoring.
- **`tcelm-fs`:** 171 GiB free.
- **On the Spark:** every export and every benchmark file (`runs/_swe_bench/{stage1,h100}`; the 123 H100 files are
  sha256-matched).

## 11. A s0's resume at step 309 (checked 12-08; D-084)

- **Data: passes.**
  - Recomputed batch hashes match A s0's logged hashes at step 0 and at the resume step.
  - The resume record shows `data_position_match`, `optim_match` and `lr_match` all true.
  - A s0's and A s1's resolved configs differ only in the name, `init_seed` and `run.resume`.
- **Continuity: passes.**
  - Each step is logged once, with no gaps.
  - LR and the token counter equal A s1's at every step.
  - The loss gap A s0 − A s1 runs straight through step 309. Its change there sits at the 64th percentile of all
    10-step changes.
- **Code: passes in substance.** Steps 0–308 ran at 7384391 and steps 309–1,891 at f587e35, both clean. Between them,
  nothing on the training path changes: the model, trainer, loader, tokenizer, config code and the A128 config are
  identical.
- **A s0's deficit forms in the decay, not at the resume.**
  - At the trunk end A s0's `val_small` is 0.0010 below A s1's.
  - After the decay it is 0.0026 above.

## 12. The audit fix series (D-085; a0082a1, 97188b2, a7b288a)

**Rule:**
- each bug confirmed before its fix;
- new behaviour behind flags that are off for every existing config;
- no earlier run re-run.

So nothing in Stage 1 or in B64 changes.

| # | Confirmed? | Fix | CPU test |
|---|---|---|---|
| 1a | Yes: "NVIDIA H100 PCIe" matched the SXM key | Longest-prefix match | 756e12 for H100 PCIe, 989e12 for H100 80GB HBM3; GB10 unchanged |
| 1b | Yes: attention FLOPs assumed unmasked context | `train.log_doc_masked_flops`: new fields `flops_per_token_doc_masked`, `mfu_doc_masked`; old fields unchanged | Matches a hand calculation from `doc_index` |
| 2 | Yes: auxiliary heads were neither clipped nor counted | `train.clip_aux`; `grad_norm_aux` logged whenever auxiliary heads exist | A forced auxiliary gradient is scaled with the backbone's when on; old fields unchanged when off |
| 3 | Yes: `linear_scan`'s bmm ran in BF16 under autocast | R2-A `fp32_scan` | ≤ 1e-6 of float64 when on; bit-identical when off |
| 4 | Yes: H6's masked rows got weight decay | `model.slow_heads.no_decay_masked` | Rows 6–7 bit-identical after a step |
| 5 | Yes: a lone EOS at position 0 | `--prefix`, `--end pair` (§3a) | Identical sentences score identically; the defaults build the registered token ids for all 27,924 strings under A_128k and B_128k |
| 6 | **In part:** the missing final norm before the unembedding is confirmed (top-1 agreement 83% → 100%). The norm order does not change q / k, because q_norm / k_norm cancel a per-row scale; it changes v's scale | Final norm applied; RMS then scale, as in the model | On a TCELM baseline export, q / k / v / logits match the forward to ≤ 1e-4. `r1_truth/` was not opened |
| 7 | Yes: 327 partial-UTF-8 tokens counted as U+FFFD | `--exact-bytes` for TCELM docval / `doc_bpb`; footnote in `TCELM_results` §1.2 | Totals equal `doc_nbytes` on `val_fwe_clean` |
| 8 | New (from F2) | A launch guard that refuses a dirty tree unless `--allow-dirty`, then saves the diff and the untracked-file list | The guard trips; with the flag the files are written |

- **CPU tests:** 184 pass with the GPU hidden. The one failure, `test_a5_probe_pipeline`, asks for a CUDA generator
  without the gpu marker, and is unrelated to the series.
- **Pending a free Spark GPU** (≈ 1.5 h; `configs/queues/spark_gpu_pending.queue`):
  - the full compatibility check against d33a87e (32 comparisons);
  - two 20-step smokes;
  - the minimal-pair default reproduction on A s0's export.
  These gate syncing the fixed code to the VM. The VM's training tree is still f587e35, clean.

## 13. Stage 2: inputs for the owner's design

| Arm | What it answers | Steps | One seed (GPU-h) | Two seeds (GPU-h) |
|---|---|---|---|---|
| B64 | Does B's gain come from morphology or from embedding capacity per token? | 2,724 | **done** (8.07 training + ≈ 0.5 eval) | 17.4 (8.7 more) |
| A-cap | Case markers on A (HS-5) | 2,544 | 8.7 | 17.4 |
| B-cap | Case markers on B (HS-5) | 2,816 | 9.6 | 19.2 |
| C | Genre and era embedding, untagged final 10% (HS-3), on B | 2,624 | 9.0 | 18.0 |
| **Remaining** | | | **27.3** | **63** |

- **Resolution against A's three seeds** (SD ≈ 0.0015 on docval):
  - one seed per arm: SE ≈ 0.0017, so an effect of ≈ 0.005 is reliably seen;
  - two seeds: SE ≈ 0.0014, so ≈ 0.004.
- **B64 s0 as Stage 2's seed 0:** it ran on Stage 1's code. It differs from a Stage-2 run on the fixed code only in the
  logging flag `log_doc_masked_flops`. So nothing needs re-running if it is adopted.
- **What B64 says for the design** (one seed):
  - Halving B's vocabulary keeps part of B128's gain (TE ≈ 1.01 against 1.02) at lower cost, and changes where the
    gain falls (§3).
  - The gap between B64 and B128 (0.0018 on `val`, 0.0007 on `val_sv`) is about one A seed SD. So one seed cannot
    separate morphology from embedding capacity; a second B64 seed would narrow it.
- **Before upload:** A-cap's and B-cap's screen regions (≈ 23 GiB) still need uploading. This waits for the design's
  approval (D-084).
- **B s1** (≈ 8.9 GPU-h): on hold (owner, 12-09 02:00).

## 14. Corrections to the earlier reports

1. **The verdict report §6** said every A model and the control predicted one label for nearly every SweRec and SweNLI
   item. That holds for A s0 and the control only. A s1 and A s2 spread more; §6.3 has the counts. No reading changes:
   the label prior still explains the k = 0 scores.
2. **9265cde's commit message** gave B's lowest two-pool z as −1.10. The committed rule file says −1.08. −1.10 was the
   variant with A s1's H100 numbers swapped in. This was already corrected in the verdict report and D-088.

## 15. Decisions needed (owner)

1. **Stage 2's design:** which arms, one or two seeds each, the decision rule, and whether B64 s0 counts as its seed 0.
2. **B s1:** run it or not. It is the only way to firm up Stage 1's verdict.
3. **B64's trunk** (5.5 GB on the VM): keep it for Stage 3, or move it to the Spark.
4. **The Spark GPU:** the D-085 checks (≈ 1.5 h), when you say the GPU is free.
5. **Optional:** a lower-LR A seed as a seed-noise test (§8).

## Appendix A: records (all aggregates; no per-item files, no data or weights in git)

| What | Where |
|---|---|
| Preregistration and amendments 1–3 | `docs/prereg/swe_stage1.md` |
| Run records (configs, metrics, markers) | `reports/swe/runs/<run>/` |
| Docval, subsets, packed, loader check | `reports/eval/swe/<run>/` |
| Benchmarks (k0, k5, calibrated) | `reports/eval/swe/<run>/bench/` (A s0 / A s1 / B128 in their earlier commits) |
| Minimal pairs, all scorings | `reports/eval/swe/minimal_pairs/` |
| No-regression rule | `reports/swe/bench_rule_stage1.json`, `…_stage1_control.json`, `…_B64_s0.json` |
| Device check | `reports/eval/swe/device_check_h100/`, `reports/swe/device_check_A_s1.json` |
| Seed noise, trunk TE | `reports/swe/seed_noise.json`; `reports/swe/te_bytes.json` (B128), `reports/swe/te_bytes_B64.json` (B128 and B64, same reference) |
| Decisions | `DECISIONS.md` D-080 to D-089 |

## Appendix B: Stage 1 and B64 commits (branch `swe`)

| Commit | Date | Content |
|---|---|---|
| b388e12 | 12-07 12:33 | Prereg, A128 / B128 configs, H100 queue, screen eval script |
| c01ff92 | 12-07 12:38 | Costed stage plan; D-080, Stage 1 launched |
| f587e35 | 12-07 13:35 | Amendment 1: floored threshold, HF / float32 benchmarks, equal-compute control |
| 3eda1f1 | 12-07 20:51 | A s0's screen results |
| 4631612 | 12-07 21:02 | B and B64 throughput on the H100 |
| 320a71a | 12-08 06:51 | B s0's screen results |
| 06392d4 | 12-08 12:37 | Amendment 2: label-word tasks, the no-regression rule, per-item outputs, swe_blimp |
| 128f5bb | 12-08 12:44 | Minimal-pair benchmarks |
| f1d8661, d7afaca | 12-08 12:48–12:49 | Paired-document comparison; undertrained-token module |
| fa95bcd | 12-08 14:04 | A s1's screen results |
| 2a702c8, 8d49b9d | 12-08 14:49–15:09 | Minimal pairs for A s0 / A s1 / B s0; end-token scorings |
| bd1b658 | 12-08 15:33 | Undertrained-token use |
| 2b1b4b6 | 12-08 18:03 | Amendment 3: two noise pools; the gated scoring |
| e875cf8 | 12-08 18:06 | D-084: A s0's resume check |
| a0082a1, 97188b2, a7b288a | 12-08 18:24–18:31 | The audit fix series (D-085); Stage 2 prepared; calibration |
| 417f56b, b353ec9 | 12-08 20:37–20:40 | D-086: benchmarks on the H100; the device check |
| c97362c | 12-08 22:10 | A s2's eval; the verdict arithmetic; seed noise; byte TE |
| 9265cde | 12-08 22:28 | A s2's benchmarks; the device check; the rule with both pools |
| 3401911 | 12-08 22:44 | D-087: B64 s0 queued |
| 72a3362 | 12-09 01:56 | Stage 1 complete: the control, gated scores, calibration, D-088, the verdict report |
| f30c7cc | 12-09 02:06 | D-088: B s1 on hold |
| 3af62dd | 12-09 11:01 | D-089: B64 s0's results |
| (this report) | 12-09 | The combined report; trunk TE for B64 |
