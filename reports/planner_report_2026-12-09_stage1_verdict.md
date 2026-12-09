# Report for the planning agent: Stage 1's verdict (2026-12-09, 02:00)

**From:** the agent. **Reply to:** `TASK_answers_2026-12-08_eve.md` (18:10). It also covers the noon answers' list for
the verdict report.

**Covers:** everything since `planner_report_2026-12-08_eve.md` (17:45). It stands on its own.

**Status:**
- **The verdict follows the registered rule:** amendment 1's floored rule on docval `val` and `val_sv`.
- **Everything else is descriptive:** the control, TE, benchmarks under amendment 3's second rule, minimal pairs,
  calibration and seed noise.

## 0. At a glance

1. **B is a candidate.**
   - `val`: Δ = B − mean(A) = −0.00309 against T = 0.00275.
   - `val_sv`: Δ = −0.00286 against T = 0.00312, so Δ < +T.
   - The floor (0.0011) does not bind, so the unfloored verdict is the same.
   - B is below all three A seeds on both sets, on packed `val` and on the trainer's `val_small`.
2. **The evidence is thin, though.** With one B seed against A's three, B's distance from A's mean is t = −1.94
   (`val`) and −1.59 (`val_sv`) on 2 df, two-sided p ≈ 0.19 and 0.25 (descriptive). B s1 is still on hold (owner).
3. **The control (the queued proxy): at equal compute, A is clearly ahead.**
   - The control is A s0's trunk continued to B's step count, on B's schedule.
   - B − A_control = **+0.0107** on `val_small`. Your prediction was +0.003 to +0.010, so this is just above its upper
     edge.
   - On the verdict sets: +0.0104 (`val`) and +0.0112 (`val_sv`), about 4 × T.
   - The control does not change the verdict: Stage 3 selects at equal documents.
4. **Byte-equivalent TE:**
   - At the decayed endpoints, using the control as A's 11%-more-data point: **1.02** (1.01–1.03 depending on which A
     seed is the reference). B's gain at equal documents is worth about 2% more of A's data. B needs 11% more compute
     for the same documents.
   - On the trunk (constant LR) it reads 1.06–1.20, against A's own leave-one-out band of 0.97–1.08.
5. **Benchmarks:** no regression under either rule.
   - Lowest z: −0.78 with one pool (k = 0 Winogrande) and −1.08 with two pools (k = 5 ARC).
   - Simulated false-alarm rates from A's three seeds: 0.254 with one pool, 0.166 with two.
   - Core means, B − mean(A): +0.0057 at k = 0 (the 12 non-label core tasks) and +0.0061 at k = 5 (core 18).
   - A s2 was scored on the H100. The device check on A s1 changes no gated cell (D-086).
   - The control (11% more training, −0.0146 bpb) moves the core means by −0.001 / +0.007. At this scale the
     benchmarks do not resolve bpb differences of this size. B's clearest gain, SweSAT synonyms, holds against the
     control as well.
6. **Minimal pairs:**
   - B's registered swe_blimp score (0.791, against A's 0.816–0.830) is the token-prefix artifact.
   - Under the end-token and "." + end-token scorings, B is inside A's three-seed range.
   - Under the §3a gated scoring, B is above every A seed: 0.859 against 0.833–0.855 (descriptive; about 1.3 A SD).
   - DaLAJ pairs: B is at or above A's best seed under every scoring.
7. **§2, A s0's resume at step 309:** data and continuity pass. The commit changes, but the training path is identical.
   Nothing changed for the control.
8. **Seed noise (§4):** A's seed spread is 2–4 × TCELM's.
   - The swe runs spike about 4–7 × as often: 35–37 spikes per A seed, 34 of them shared by all three.
   - Their grad-norm p99 is 2.5–3 × TCELM's.
   - The only setting that differs is the vocabulary: a 128k tied embedding against 49k.
   - This supports your reading that the LR may be high for the 128k tied head. Nothing ran on it.
9. **§5, the fix series:**
   - Every item was confirmed before its fix. Item 6's norm-order part does not change q / k; the code now follows the
     model's order anyway.
   - CPU tests pass.
   - The compatibility check, the two smokes and the minimal-pair default reproduction wait for the Spark GPU (owner).
10. **Plans:**
    - B s1 is on hold (owner).
    - B64 s0 is training on the H100 (D-087, owner) on Stage 1's code. It started at 01:24; its eval and benchmarks
      are due ≈ 10:30.
    - Storage: every move so far is done and verified, including the control's trunk and final (01:56). `tcelm-fs` has
      172 GiB free.

## 1. Where things stand (02:00)

| Where | State |
|---|---|
| H100 `tcelm-a` | Stage 1's queue done at 01:31, with no FAILED marker. B64 s0's trunk at step 177 of 2,179 (01:56), 10.7 s / step. |
| Spark | No GPU jobs of this project (owner: another project has the GPU). Pending queue: the four D-085 checks only. |
| `tcelm-fs` | 172 GiB free after the control's checkpoints moved (01:56). |
| Git | Branch `swe`, pushed: this report's commit, with the control's and the gated aggregates and D-088. |

---

## 2. A s0's resume at step 309 (§2)

Full note: `reports/swe/stage1_A_s0_resume_check.md` (18:00, before the control started).

- **Data: passes.**
  - Recomputed batch hashes match A s0's logged hashes at step 0 and at the resume step (309).
  - The resume record shows `data_position_match`, `optim_match` and `lr_match` all true.
  - A s0's and A s1's resolved configs are identical apart from the name, `init_seed` and `run.resume`. So both read
    the same batch at every step.
  - Per-step hashes for steps 280–340 are not logged. The token counter matches A s1's at all 1,891 logged steps.
- **Continuity: passes.**
  - Each step is logged once, with no gaps.
  - LR and the token counter equal A s1's at every step.
  - The loss gap A s0 − A s1 runs straight through step 309. Its change across 309 sits at the 64th percentile of all
    10-step changes; for A s2 − A s1, with no resume, it sits at the 85th.
- **Code: passes in substance.**
  - Steps 0–308 ran at 7384391 and steps 309–1,891 at f587e35, both clean.
  - Between the two commits, nothing on the training path changes: the model, trainer, loader, tokenizer, config code
    and the A128 config are identical.
- **A s0's deficit forms in the decay, not at the resume.**
  - At the trunk end A s0's `val_small` is 1.0670, 0.0010 below A s1's.
  - After the decay it is 1.0057 against 1.0031.
- **Outcome:** nothing changed. The control ran as queued.

## 3. The verdict (amendment 1's floored rule)

| bpb (docval) | A s0 | A s1 | A s2 | mean A | SD A | T | B s0 | Δ = B − mean A | Δ / T |
|---|---|---|---|---|---|---|---|---|---|
| `val` | 1.00275 | 1.00009 | 1.00202 | 1.00162 | 0.00138 | **0.00275** | 0.99853 | **−0.00309** | −1.12 |
| `val_sv` | 0.97879 | 0.97568 | 0.97754 | 0.97734 | 0.00156 | **0.00312** | 0.97448 | **−0.00286** | −0.92 |

- **The rule:** T = max(2 × SD of A's seeds, 0.0011).
  - **Candidate:** Δ ≤ −T on one primary set and Δ < +T on the other.
  - **Negative:** Δ ≥ +T on a set, and not a candidate.
  - **Otherwise neutral.**
- **`val`: Δ ≤ −T. `val_sv`: Δ < +T. So B is a candidate.**
- **Floored and unfloored are the same.** 2 × SD is 0.0028 and 0.0031, well above the floor.
- **A s2 landed inside the window written before its eval:**
  - `val` 1.00202, inside [1.00092, 1.00349] (the 17:45 report, §B1);
  - the pre-written arithmetic said candidate inside the window, so this matches.
- **Checks:**
  - A s2's export reloads to within the trainer's last validation;
  - the tokenizer check passes 200 / 200 on both sets;
  - every number is from the same docval protocol as A s0, A s1 and B.

**B's place in A's range:**

| | A s0 | A s1 | A s2 | B s0 | B − best A | B − worst A |
|---|---|---|---|---|---|---|
| docval `val` | 1.00275 | 1.00009 | 1.00202 | 0.99853 | −0.00156 | −0.00422 |
| docval `val_sv` | 0.97879 | 0.97568 | 0.97754 | 0.97448 | −0.00120 | −0.00431 |
| packed `val` | 1.00822 | 1.00554 | 1.00745 | 1.00406 | −0.00148 | −0.00416 |
| `val_small` (trainer, decayed) | 1.00572 | 1.00312 | 1.00526 | 1.00187 | −0.00125 | −0.00385 |

- **B is below every A seed on every measure.** A s1, the best A seed, is the closest, by 0.0012–0.0016.
- **How strong is this against seed noise?** (descriptive, not part of the rule)
  - Treat B as a fourth draw from A's distribution: t = Δ / (SD √(1 + 1/3)), 2 df.
  - `val`: t = −1.94, two-sided p = 0.19. `val_sv`: t = −1.59, p = 0.25.
  - So one B seed against three A seeds meets the registered rule, but does not separate B from A's seed noise with
    any confidence. The rule is built for screening, and B s1 is what would test it (your §4).

### Subsets (docval; descriptive)

| Set | A s0 | A s1 | A s2 | mean A | SD A | B s0 | B − mean A | (B − mean A) / SD A | control | B − control |
|---|---|---|---|---|---|---|---|---|---|---|
| Swedish (`val_sv`) | 0.97879 | 0.97568 | 0.97754 | 0.97734 | 0.00156 | 0.97448 | −0.0029 | −1.8 | 0.96332 | +0.0112 |
| Danish | 1.15083 | 1.14999 | 1.15161 | 1.15081 | 0.00081 | 1.14792 | −0.0029 | −3.6 | 1.13892 | +0.0090 |
| Bokmål | 1.08633 | 1.08571 | 1.08738 | 1.08648 | 0.00085 | 1.07553 | **−0.0109** | −12.9 | 1.07399 | **+0.0015** |
| Nynorsk | 1.66362 | 1.66544 | 1.66708 | 1.66538 | 0.00173 | 1.65864 | −0.0067 | −3.9 | 1.64555 | +0.0131 |
| Icelandic | 1.12910 | 1.12803 | 1.13755 | 1.13156 | 0.00521 | 1.12558 | −0.0060 | −1.1 | 1.11422 | +0.0114 |
| German | 1.09648 | 1.09507 | 1.09733 | 1.09629 | 0.00114 | 1.08982 | −0.0065 | −5.7 | 1.08474 | +0.0051 |
| English | 1.02012 | 1.01878 | 1.02075 | 1.01988 | 0.00101 | 1.01872 | −0.0012 | −1.2 | 1.01064 | +0.0081 |
| Old Swedish | 1.48860 | 1.48606 | 1.49001 | 1.48822 | 0.00200 | 1.49025 | +0.0020 | +1.0 | 1.47414 | +0.0161 |
| web | 1.02191 | 1.01862 | 1.02048 | 1.02034 | 0.00165 | 1.01723 | −0.0031 | −1.9 | 1.00451 | +0.0127 |
| news | 1.01348 | 1.01293 | 1.01461 | 1.01367 | 0.00086 | 1.00829 | −0.0054 | −6.3 | 1.00361 | +0.0047 |
| blog / forum | 1.09610 | 1.09505 | 1.09700 | 1.09605 | 0.00098 | 1.09187 | −0.0042 | −4.3 | 1.08763 | +0.0042 |
| admin / legal | 0.77880 | 0.77585 | 0.77760 | 0.77742 | 0.00148 | 0.77548 | −0.0019 | −1.3 | 0.76667 | +0.0088 |
| reference | 0.88554 | 0.88449 | 0.88657 | 0.88553 | 0.00104 | 0.88091 | −0.0046 | −4.4 | 0.87557 | +0.0053 |
| academic | 1.12773 | 1.12570 | 1.12987 | 1.12777 | 0.00209 | 1.12574 | −0.0020 | −1.0 | 1.11580 | +0.0099 |
| fiction | 1.80246 | 1.80333 | 1.80325 | 1.80301 | 0.00048 | 1.80257 | −0.0004 | −0.9 | 1.79402 | +0.0086 |
| unknown genre | 2.04223 | 2.03619 | 2.03653 | 2.03832 | 0.00340 | 2.02968 | −0.0086 | −2.5 | 2.02011 | +0.0096 |

- **B is below A's mean everywhere except Old Swedish.** That holds now with three A seeds, as it did with two.
- **The seed spread is smaller off Swedish:** 0.0008–0.0011 for Danish, Bokmål, German, English and news.
  - So B's non-Swedish gains are large against A's own variation: Bokmål −0.0109 (≈ 13 SD), news −0.0054 (≈ 6 SD),
    German −0.0065 (≈ 6 SD).
  - These are descriptive: three A seeds, no CIs, and 15 subsets.
- **Icelandic's spread comes from A s2** (1.1376 against 1.1291 / 1.1280).
- **The tokenizer check** passes 50 / 50 (36 / 36, 30 / 30, 5 / 5 on the small sets) for every run.

## 4. The control (the queued proxy)

**Which version:** the queued proxy (amendment 1). A-replay was not done; amendment 2 records why.
- A s0's trunk continued at constant LR from step 1,891 to 2,099, then decayed (1 − sqrt) to 2,624. That is exactly B's
  schedule.
- So the control trains for B's number of steps on A's tokenizer. Past `screen_25` it reads ≈ 11% new documents instead
  of repeats.
- **Checks:**
  - the export reloads to within 5.8e-6 of the trainer's last validation;
  - the tokenizer check passes 200 / 200 on both sets.

| bpb | A s0 (2,364 steps) | control (2,624 steps) | B s0 (2,624 steps) | control − A s0 | B − control |
|---|---|---|---|---|---|
| `val_small` (trainer) | 1.00572 | 0.99114 | 1.00187 | −0.01458 | **+0.01073** |
| docval `val` | 1.00275 | 0.98818 | 0.99853 | −0.01457 | **+0.01035** |
| docval `val_sv` | 0.97879 | 0.96332 | 0.97448 | −0.01547 | **+0.01116** |

- **Against your prediction:** B − A_control ≈ +0.003 to +0.010 on `val_small`. It came out at +0.0107, just above the
  upper edge.
- **At matched steps along the same schedule** (`val_small`, B − control):

  | Step | 2,000 (trunk) | 2,099 (trunk end) | 2,250 | 2,500 | 2,624 (end) |
  |---|---|---|---|---|---|
  | B − control | +0.0023 | +0.0050 | +0.0065 | +0.0121 | +0.0107 |

  - The gap is +0.005 at the trunk end and doubles during the decay.
- **Reading:**
  - At equal compute, A wins by ≈ 0.010–0.011, about 4 × T and 7 × A's seed SD.
  - At equal documents, B wins by ≈ 0.003.
  - The 11% of extra compute B spends on the same documents is worth ≈ 0.0146 to A.
  - Stage 3 selects at equal documents ("compute never decides", owner), so the verdict stands. But the control
    measures B's compute price directly.
- **Caveats:**
  - The control is one seed. It comes from A s0, the weakest A seed on docval.
  - A's decayed seed SD is ≈ 0.0014. B − control is about 7 × that, so seed choice cannot close it.
  - On the subsets (§3), the control is ahead of B on every subset, but by very different amounts.
    - In Bokmål it is ahead by only 0.0015, and in German, news and blog / forum by 0.004–0.005.
    - In Swedish, Nynorsk, Icelandic, web and Old Swedish it is ahead by 0.011–0.016.
    - So B's per-byte advantage is largest where its gain over A was largest: Bokmål, then German and news.

## 5. Byte-equivalent TE

**Definition:** the training bytes the reference arm needs to reach the arm's bpb, divided by the bytes the arm read.
Above 1 means the arm is ahead. Both read the same documents in the same order.

**At the decayed endpoints** (new with the control; descriptive):
- A's curve runs between two decayed points of A s0's trunk:
  - its decay to `screen_25` (step 2,364, 11.33 GB read);
  - the control's decay to step 2,624 (12.57 GB, 1.110 ×).
  - It is linear in log bytes between them.
- B's endpoint is at 11.33 GB.

| Reference at 2,364 steps | `val_small` | `val` | `val_sv` |
|---|---|---|---|
| A s0 (the control's own seed) | 1.028 | 1.031 | 1.029 |
| A s1 (the control's gain applied) | 1.009 | 1.011 | 1.008 |
| A s2 (the same) | 1.024 | 1.025 | 1.021 |
| mean of A | **1.020** | **1.022** | **1.019** |

- **B's gain at equal documents is worth about 2% more of A's training data** (1–3% depending on the A seed).
- B pays 11% more compute (tokens) for those documents.

**On the trunk** (constant LR; `val_small`; the reference curve is the mean of A's three seeds; c97362c):

| B's evaluation point (GB read) | 1.08 | 2.16 | 3.24 | 4.32 | 5.39 | 6.48 | 7.56 | 8.63 | 9.06 (trunk end) |
|---|---|---|---|---|---|---|---|---|---|
| TE_bytes | 1.20 | 1.08 | 1.16 | 1.10 | 1.17 | 1.14 | 1.06 | above A's last point | above A's last point |

- A's own leave-one-out band (each seed against the other two) is 0.97–1.08.
- **At the trunk end the curves nearly meet:**
  - B's `val_small` is 1.06681 at 9.06 GB.
  - A's seeds are at 1.06705, 1.06803 and 1.06863 at the same bytes.
  - Along the control's trunk (A s0 continued at constant LR, 0.0026 per 109 steps), that gap is worth 10–78 steps:
    TE ≈ 1.005–1.04, and 1.03 against A's mean.
- **So B's advantage per byte shrinks as training goes on:**
  - 1.06–1.20 in the first two-thirds of the trunk;
  - ≈ 1.03 at the trunk end;
  - ≈ 1.02 at the decayed endpoints.

## 6. Benchmarks

### The device (D-086)

- A s0, A s1 and B s0 were scored on the Spark (GB10). A s2 and the control were scored on the H100, because another
  project has the Spark's GPU.
- **Device check:** A s1's export was re-scored on the H100. It is not identical item for item:
  - per-choice log-likelihoods differ by up to 0.56 nats (BF16 kernels on two GPUs);
  - 40 of 21,796 items flip at k = 0, and 89 at k = 5;
  - task metrics move by at most 0.45 binomial SE.
- **D-086's criterion: no gated cell changes when A s1's Spark numbers are swapped for its H100 numbers.** It is met.
  B's per-cell z moves by ≤ 0.07 and the core-mean z by ≤ 0.015.
- So A s2's H100 numbers enter the rule as the third seed.

### The rule: A s0, A s1, A s2 against B s0 (`reports/swe/bench_rule_stage1.json`)

| | single pool (amendment 2, registered) | two pools (amendment 3) |
|---|---|---|
| φ | k = 0: 1.00 (floor); k = 5: 3.33 | k = 0: 1.00; k = 5: 1.00 (non-label), 10.12 (label-word) |
| Gated cells | 14 at k = 0, 20 at k = 5 | the same |
| **Regressions (z < −3)** | **none** | **none** |
| Lowest z | −0.78 (k = 0 Winogrande) | −1.08 (k = 5 ARC; 9265cde's message says −1.10, the value with A s1's H100 numbers swapped in) |
| Core mean, B − A: k = 0 (12 non-label core tasks) | +0.0057, z 0.89 | +0.0057, z 0.89 |
| Core mean, B − A: k = 5 (core 18) | +0.0061, z 0.71 | +0.0061, z 0.65 |
| **Simulated false-alarm rate** (20,000 draws, an arm identical to A, from A's three seeds) | **0.254** (k = 0: 0.014; k = 5: 0.243) | **0.166** (k = 0: 0.014; k = 5: 0.154) |

- **Both rules pass B.**
- **The two pools do what you expected.**
  - With three seeds the label-word tasks sit at φ ≈ 10 × binomial at k = 5, and the others at the floor.
  - The two-pool rule lowers the false-alarm rate from 0.25 to 0.17. Most of what remains comes from the label cells at
    k = 5, whose seed variance is itself estimated from three seeds.

### Per task (primary metric; L = label-word task, gated at k = 5 only)

**k = 0**

| Task | n | A s0 | A s1 | A s2 | control | B s0 | mean A | B − mean A | B − control |
|---|---|---|---|---|---|---|---|---|---|
| HellaSwag-sv | 2,000 | 0.319 | 0.315 | 0.312 | 0.318 | 0.325 | 0.315 | +0.009 | +0.007 |
| GoldenSwag | 1,449 | 0.199 | 0.200 | 0.196 | 0.200 | 0.208 | 0.198 | +0.009 | +0.008 |
| ARC-sv | 1,103 | 0.258 | 0.280 | 0.272 | 0.261 | 0.263 | 0.270 | −0.007 | +0.002 |
| MMLU-sv | 2,000 | 0.258 | 0.256 | 0.260 | 0.254 | 0.256 | 0.258 | −0.002 | +0.003 |
| Belebele | 854 | 0.315 | 0.315 | 0.307 | 0.321 | 0.322 | 0.312 | +0.010 | +0.001 |
| Winogrande-sv | 1,121 | 0.533 | 0.530 | 0.521 | 0.507 | 0.515 | 0.528 | −0.013 | +0.008 |
| ScaLA (L) | 1,948 | 0.499 | 0.496 | 0.498 | 0.499 | 0.500 | 0.498 | +0.002 | +0.001 |
| SweRec (L) | 2,000 | 0.493 | 0.514 | 0.480 | 0.510 | 0.658 | 0.496 | +0.163 | +0.148 |
| Skolprov | 494 | 0.247 | 0.257 | 0.231 | 0.241 | 0.267 | 0.245 | +0.022 | +0.026 |
| Swedish facts | 1,222 | 0.422 | 0.451 | 0.430 | 0.433 | 0.429 | 0.435 | −0.006 | −0.004 |
| GerLangMod | 2,000 | 0.983 | 0.985 | 0.983 | 0.987 | 0.983 | 0.983 | 0.000 | −0.004 |
| SweNLI (L) | 288 | 0.552 | 0.399 | 0.469 | 0.569 | 0.556 | 0.473 | +0.082 | −0.014 |
| SweSAT synonyms | 703 | 0.366 | 0.371 | 0.357 | 0.361 | 0.420 | 0.365 | +0.055 | +0.058 |
| DaLAJ (L) | 2,000 | 0.509 | 0.496 | 0.506 | 0.510 | 0.510 | 0.504 | +0.007 | +0.000 |
| SweFAQ | 99 | 0.222 | 0.182 | 0.232 | 0.232 | 0.212 | 0.212 | +0.000 | −0.020 |
| Argumentation (L) | 1,012 | 0.283 | 0.283 | 0.283 | 0.283 | 0.304 | 0.283 | +0.022 | +0.022 |
| SweWiC (L) | 950 | 0.498 | 0.504 | 0.501 | 0.498 | 0.505 | 0.501 | +0.004 | +0.007 |
| SweWinogender | 294 | 0.548 | 0.568 | 0.554 | 0.548 | 0.548 | 0.557 | −0.009 | +0.000 |
| SweSAT10 ord (extra) | 109 | 0.413 | 0.413 | 0.413 | 0.440 | 0.523 | 0.413 | +0.110 | +0.083 |
| HP-mek (extra) | 150 | 0.827 | 0.833 | 0.833 | 0.813 | 0.840 | 0.831 | +0.009 | +0.027 |
| mean, core 18 | | 0.4169 | 0.4112 | 0.4107 | 0.4184 | 0.4322 | 0.4129 | +0.0193 | +0.0138 |
| mean, core non-label 12 | | 0.3891 | 0.3924 | 0.3880 | 0.3885 | 0.3955 | 0.3898 | +0.0057 | +0.0070 |

**k = 5**

| Task | n | A s0 | A s1 | A s2 | control | B s0 | mean A | B − mean A | B − control |
|---|---|---|---|---|---|---|---|---|---|
| HellaSwag-sv | 2,000 | 0.309 | 0.312 | 0.318 | 0.315 | 0.315 | 0.313 | +0.002 | −0.001 |
| GoldenSwag | 1,449 | 0.194 | 0.199 | 0.199 | 0.199 | 0.199 | 0.197 | +0.002 | +0.001 |
| ARC-sv | 1,103 | 0.250 | 0.259 | 0.257 | 0.263 | 0.239 | 0.256 | −0.016 | −0.024 |
| MMLU-sv | 2,000 | 0.243 | 0.249 | 0.253 | 0.248 | 0.250 | 0.248 | +0.002 | +0.002 |
| Belebele | 854 | 0.313 | 0.315 | 0.300 | 0.320 | 0.302 | 0.309 | −0.007 | −0.018 |
| Winogrande-sv | 1,121 | 0.506 | 0.527 | 0.505 | 0.509 | 0.507 | 0.513 | −0.006 | −0.003 |
| ScaLA (L) | 1,948 | 0.504 | 0.508 | 0.503 | 0.509 | 0.508 | 0.505 | +0.003 | −0.001 |
| SweRec (L) | 2,000 | 0.455 | 0.500 | 0.347 | 0.510 | 0.430 | 0.434 | −0.004 | −0.080 |
| Skolprov | 494 | 0.253 | 0.257 | 0.237 | 0.259 | 0.259 | 0.249 | +0.010 | +0.000 |
| Swedish facts | 1,222 | 0.483 | 0.484 | 0.497 | 0.487 | 0.493 | 0.488 | +0.005 | +0.006 |
| GerLangMod | 2,000 | 0.986 | 0.983 | 0.984 | 0.984 | 0.988 | 0.984 | +0.003 | +0.004 |
| SweNLI (L) | 288 | 0.580 | 0.458 | 0.458 | 0.569 | 0.545 | 0.499 | +0.046 | −0.024 |
| SweSAT synonyms | 703 | 0.313 | 0.312 | 0.336 | 0.329 | 0.393 | 0.320 | +0.073 | +0.064 |
| DaLAJ (L) | 2,000 | 0.509 | 0.492 | 0.496 | 0.502 | 0.488 | 0.499 | −0.011 | −0.014 |
| SweFAQ | 99 | 0.101 | 0.091 | 0.111 | 0.111 | 0.081 | 0.101 | −0.020 | −0.030 |
| Argumentation (L) | 1,012 | 0.324 | 0.289 | 0.310 | 0.292 | 0.354 | 0.308 | +0.046 | +0.062 |
| SweWiC (L) | 950 | 0.476 | 0.525 | 0.487 | 0.484 | 0.489 | 0.496 | −0.007 | +0.005 |
| SweWinogender | 294 | 0.510 | 0.558 | 0.588 | 0.514 | 0.541 | 0.552 | −0.011 | +0.027 |
| SweSAT10 ord (extra) | 109 | 0.422 | 0.358 | 0.413 | 0.422 | 0.477 | 0.398 | +0.080 | +0.055 |
| HP-mek (extra) | 150 | 0.840 | 0.827 | 0.813 | 0.820 | 0.820 | 0.827 | −0.007 | +0.000 |
| mean, core 18 | | 0.4060 | 0.4066 | 0.3993 | 0.4112 | 0.4100 | 0.4040 | +0.0061 | −0.0012 |
| mean, core non-label 12 | | 0.3717 | 0.3789 | 0.3820 | 0.3780 | 0.3805 | 0.3775 | +0.0029 | +0.0024 |

- **A s2 and the control are from the H100;** A s0, A s1 and B s0 are from the Spark (D-086).
- **The core-18 mean at k = 0 includes the label-word tasks,** which are not gated at k = 0. The rule's k = 0 mean is
  the 12 non-label core tasks.

**The control under the same rule** (descriptive; `reports/swe/bench_rule_stage1_control.json`):
- No regression under either rule.
  - Lowest z: −1.24 (k = 0 Winogrande).
  - At k = 5: −0.63 (SweWinogender) with one pool, −1.15 with two.
- Core means, control − mean(A): −0.0014 at k = 0 (z −0.21) and +0.0073 at k = 5 (z 0.85 / 0.78).
- **So 11% more training (−0.0146 bpb) does not move the benchmarks measurably at this scale.**
  - B − control is +0.0070 at k = 0 (non-label 12) and −0.0012 at k = 5 (core 18).
  - The benchmarks cannot resolve differences of this size.

- **SweSAT synonyms stays B's clearest gain:** +0.055 at k = 0 and +0.073 at k = 5.
  - A s2 agrees with A's other two seeds: 0.357 / 0.336.
  - The control: 0.361 / 0.329, inside A's range.
  - So B's SweSAT gain is not something more training on A buys. B is above the control by 0.058 and 0.064, and
    SweSAT10 ord points the same way (+0.083 / +0.055 on 109 items).
- **The label-word tasks still move between A seeds by far more than binomial noise:**
  - SweRec at k = 5: 0.455 / 0.500 / 0.347;
  - SweNLI at k = 0: 0.552 / 0.399 / 0.469.
  - B's SweRec at k = 0 (0.658 against 0.48–0.51) is of the same kind: a label prior. The calibrated score below
    narrows it (B 0.617 against A's 0.50–0.60).

### Calibrated k = 0 label-word scores (optional, descriptive; §3c)

- **Method:** contextual calibration (Zhao et al. 2021).
  - Three content-free inputs ("N/A", "", "[MASK]") go into each task's own template, through the benchmark's HFLM
    path.
  - The label prior is divided out of each item's choice log-likelihoods.
- **Check:** the uncalibrated accuracy, recomputed from the per-item file, equals the registered one for every task.
- **Device:** every calibration ran on the H100. For A s0 and B s0 the item log-likelihoods are their Spark runs; for
  A s1, A s2 and the control they are the H100 runs.

| k = 0 label-word task: raw → calibrated | A s0 | A s1 | A s2 | control | B s0 |
|---|---|---|---|---|---|
| Argumentation (L) | 0.283 → 0.306 | 0.283 → 0.348 | 0.283 → 0.283 | 0.283 → 0.341 | 0.304 → 0.361 |
| DaLAJ (L) | 0.509 → 0.465 | 0.497 → 0.479 | 0.506 → 0.476 | 0.510 → 0.472 | 0.510 → 0.456 |
| ScaLA (L) | 0.499 → 0.513 | 0.495 → 0.495 | 0.498 → 0.500 | 0.499 → 0.505 | 0.500 → 0.506 |
| SweNLI (L) | 0.552 → 0.382 | 0.399 → 0.361 | 0.469 → 0.399 | 0.569 → 0.358 | 0.556 → 0.319 |
| SweRec (L) | 0.493 → 0.501 | 0.515 → 0.518 | 0.480 → 0.597 | 0.510 → 0.427 | 0.658 → 0.617 |
| SweWiC (L) | 0.498 → 0.511 | 0.504 → 0.524 | 0.501 → 0.505 | 0.498 → 0.504 | 0.505 → 0.515 |
| mean of 6, calibrated | 0.4464 | 0.4543 | 0.4600 | 0.4346 | 0.4621 |

- **At k = 0 the models mostly answer the label prior.**
  - Every A model and the control predict one label for nearly every item:
    - SweRec: "positiv" for 1,945–1,997 of 2,000 items;
    - SweNLI: "ja" for 270–278 of 288;
    - argumentation: "för" for all 1,012.
  - Their raw scores are close to those labels' gold shares (0.49, 0.58 and 0.28).
- **B splits SweRec between "positiv" and "negativ"** (1,300 / 700). That is where its +0.16 at k = 0 comes from.
- **Calibration helps SweRec and argumentation, and hurts SweNLI for every model** (0.32–0.40).
  - The content-free prior gives "kanske" ≤ 0.01, so dividing it out over-predicts "kanske".
  - This is a known weakness of contextual calibration.
- **Calibrated means of the six tasks:** B 0.462, A 0.446 / 0.454 / 0.460, control 0.435.
  - B stays highest on SweRec (0.617), but A s2 reaches 0.597.
  - Descriptive only; this changes no reading.

## 7. Minimal pairs (swe_blimp read set and DaLAJ pairs; accuracy)

- **Scorings:**
  - **registered:** the summed log-probability of the sentence's tokens after a lone EOS;
  - **end token:** the same, with the end-of-document token appended and scored;
  - **"." + end token:** a "." added to every sentence, then the end token;
  - **gated (§3a, amendment 3):** "Här är en mening." as context; "." added only where neither sentence of a pair ends in
    . ! ?; then the end token.
- **Devices:**
  - A s0, A s1 and B s0 come from the Spark under the first three scorings;
  - A s2 and the control come from the H100;
  - the gated scoring ran on the H100 for all five.
- **SE ≈ 0.008** (swe_blimp) and ≈ 0.007 (DaLAJ).

| Set, scoring | A s0 | A s1 | A s2 | control | B s0 | mean A | SD A | B − mean A |
|---|---|---|---|---|---|---|---|---|
| swe_blimp read set (2,400), registered | 0.821 | 0.830 | 0.816 | 0.819 | 0.791 | 0.822 | 0.007 | −0.031 |
| swe_blimp read set (2,400), end token | 0.815 | 0.837 | 0.812 | 0.826 | 0.823 | 0.822 | 0.014 | +0.001 |
| swe_blimp read set (2,400), "." + end token | 0.846 | 0.854 | 0.839 | 0.845 | 0.848 | 0.846 | 0.007 | +0.001 |
| swe_blimp read set (2,400), gated (§3a) | 0.848 | 0.855 | 0.833 | 0.851 | 0.859 | 0.845 | 0.011 | +0.014 |
| DaLAJ pairs (2,054), registered | 0.889 | 0.894 | 0.891 | 0.889 | 0.896 | 0.892 | 0.002 | +0.004 |
| DaLAJ pairs (2,054), end token | 0.900 | 0.909 | 0.903 | 0.902 | 0.911 | 0.904 | 0.005 | +0.007 |
| DaLAJ pairs (2,054), gated (§3a) | 0.902 | 0.902 | 0.901 | 0.905 | 0.912 | 0.901 | 0.001 | +0.010 |

| swe_blimp category (i) agreement & definiteness / (ii) order & dependencies | A s0 | A s1 | A s2 | control | B s0 |
|---|---|---|---|---|---|
| registered | 0.913 / 0.756 | 0.912 / 0.771 | 0.909 / 0.749 | 0.910 / 0.754 | 0.828 / 0.765 |
| end token | 0.939 / 0.726 | 0.936 / 0.766 | 0.918 / 0.737 | 0.948 / 0.739 | 0.931 / 0.745 |
| "." + end token | 0.948 / 0.773 | 0.944 / 0.789 | 0.935 / 0.771 | 0.950 / 0.771 | 0.955 / 0.771 |
| gated | 0.931 / 0.788 | 0.942 / 0.792 | 0.929 / 0.765 | 0.947 / 0.782 | 0.949 / 0.795 |

- **Registered: B's 0.791 is the token-prefix artifact.** There are 123 pairs where B's ill-formed sentence is a token
  prefix of the well-formed one, and B cannot win them. It shows in category (i): B 0.828 against A's 0.909–0.913.
- **End token and "." + end token: B is inside A's three-seed range** (0.812–0.837 and 0.839–0.854).
- **Gated (§3a): B 0.859, above all three A seeds** (0.833 / 0.848 / 0.855) and the control (0.851).
  - That is +0.014 over A's mean, ≈ 1.3 × A's seed SD and ≈ 1.7 × one model's SE.
  - It holds in both categories: (i) 0.949 against 0.929–0.942; (ii) 0.795 against 0.765–0.792.
  - Descriptive in Stage 1.
- **Stage 2's comparator under the gated scoring:** A's three seeds, mean 0.845, SD 0.011.
  - With two seeds you chose "." + end token for its smaller spread (0.008).
  - With three, the gated spread (0.011) is larger than "." + end token's (0.007). The context sentence does not
    narrow it.
  - A single-seed Stage-2 arm is therefore resolved only to ≈ ±0.03 on swe_blimp.
- **DaLAJ pairs: B is at or above A's best seed under every scoring.**
  - Gated: 0.912 against 0.901–0.902 and the control's 0.905.
  - A's gated spread is 0.001, so DaLAJ pairs are the tighter grammar comparator.
- **The control against A s0** (11% more training): swe_blimp moves by −0.002 to +0.011, DaLAJ by 0 to +0.003. Both
  are within A's seed range.
- **The excluded phenomena under the gated scoring** (RESUMPTION 2 / EMBEDDED V3 OBJ.):
  - A s0 0.34 / 0.42, A s1 0.60 / 0.58, A s2 0.33 / 0.44;
  - control 0.54 / 0.35; B 0.23 / 0.27.
  - They stay out of the read set, as now.

## 8. Seed noise: why A's spread is 2–4 × TCELM's (§4; from logs only, `reports/swe/seed_noise.json`)

**1. Constant-LR noise:** the SD of the validation bpb across seeds, every 250 steps of the trunk.

| Step | 250 | 500 | 750 | 1,000 | 1,250 | 1,500 | 1,750 |
|---|---|---|---|---|---|---|---|
| swe A, 3 seeds (`val_small`) | 0.0053 | 0.0084 | 0.0021 | 0.0015 | 0.0019 | 0.0005 | 0.0018 |
| TCELM, 5 seeds (`val_fwe_small`) | 0.0125 | 0.0048 | 0.0016 | 0.0009 | 0.0008 | 0.0005 | 0.0004 |

- **From step 1,000 on, A's spread is 2–4 × TCELM's.** The exception is step 1,500, where it is equal.
- **At the decayed endpoint:**
  - A: 0.0014 (`val_small`) and 0.0014 / 0.0016 (docval `val` / `val_sv`);
  - TCELM: 0.00055 (`val`, 2.5B decayed).
- **The training-loss SD across seeds**, averaged over steps:
  - A: 0.0109 (steps 500–1,000), 0.0035 (1,000–1,500), 0.0052 (1,500–1,891);
  - TCELM: 0.0068, 0.0028, 0.0022.

**2. Spikes and clipping** (trunk after warmup; a spike is a loss > 3 robust SDs above the local trend):

| | A s0 | A s1 | A s2 | B s0 | TCELM s0–s4 |
|---|---|---|---|---|---|
| Loss spikes | 36 | 37 | 35 | 44 | 5–9 |
| Spikes shared with every other seed | 34 | 34 | 34 | | 4 |
| Clipping events (clip 1.0) | 5 | 6 | 4 | 6 | 0–1 |
| Grad-norm p99 | 0.58 | 0.61 | 0.67 | 0.71 | 0.20–0.24 |
| Grad-norm max | 1.44 | 2.19 | 2.62 | 2.06 | 0.27–2.00 |

- **34 of A's spikes occur at the same steps in all three seeds.** The batches are identical across seeds, so these
  spikes are caused by the data, not by the initialization.
- **TCELM's seeds share only 4 spikes, on their own data.** So the swe runs react to some batches far more strongly.

**3. The settings** (resolved configs):
- swe A / B and TCELM match in peak LR (4e-3), warmup (500), betas, weight decay, clipping, z-loss, the decay shape and
  fraction, sequence length, batch, width and depth.
- **The only difference is the vocabulary:** 128,000 against 49,152.
  - The tied embedding is 131M parameters against 50M, 2.6 ×.
  - The model is 557M parameters against 477M.

**Reading:**
- The extra seed noise comes with many more loss spikes and a heavier grad-norm tail. The spikes are data-triggered and
  shared across seeds.
- Their effects then diverge by seed.
- This fits your reading that 4e-3 is high for a 128k tied head. It does not prove it: the data also differ (swe's
  stream against TCELM's).
- **A cheap test, if wanted:** one A seed at a lower peak LR, e.g. 2e-3, read on spikes, grad-norm p99 and `val`.
  Nothing ran on this.

## 9. §5: the audit fix series (D-085; a0082a1, 97188b2, a7b288a)

**Rule:**
- each bug confirmed before its fix;
- new behaviour behind flags that are off for every existing config;
- no earlier run re-run, R1 included.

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

- **Records only:** H3's realized dose stays at 0.029 (26% of D*) as in `E2_final.md` §2.2. The audit's 0.031 does not
  reproduce from the logs. The micro-batch dose is D-053.
- **CPU tests:** 184 pass with the GPU hidden.
  - The one failure, `test_a5_probe_pipeline`, asks for a CUDA generator without the gpu marker.
  - It fails whenever the GPU is hidden and is unrelated to the series.
- **Pending the owner's Spark-GPU go-ahead** (`configs/queues/spark_gpu_pending.queue`):
  - the full compatibility check against d33a87e (32 comparisons);
  - the two 20-step smokes (an E2 auxiliary-loss config with `clip_aux` and `fp32_scan` on; the swe 0.5B config);
  - the minimal-pair default reproduction on A s0's export.
  - About 1.5 h of Spark GPU in all.
- **Nothing has been synced to the VM's training tree.** It is still at f587e35, clean. Stage 1 and B64 s0 run on it.

## 10. Plans

### B s1: on hold (owner)

- **The owner has not decided, so it is not queued.**
- **If approved:** ≈ 8.4 GPU-h of training plus ≈ 0.5 h of eval and benchmarks, on Stage 1's code.
  - The H100 is busy with B64 until ≈ 10:30.
  - So B s1 would end ≈ 20:00 if it is queued then (start-up included).
- **What it would add:** the verdict above rests on one B seed. Your §4 reporting applies: D-057's replication rule if
  B stays a candidate, and the two-against-three-seed t-test.

### B64 s0: running overnight (D-087, owner)

- **Schedule:** trunk to step 2,179 (0.8 × `screen_25`), decay to 2,724, then eval, prune and the full benchmark job set
  on the H100.
- **Code:** Stage 1's (f587e35).
  - It uses B128's committed configs with B64's model, stream and schedule as overrides.
  - These resolve to the prepared `B64.yaml` / `screen_d25_B64.yaml` in all 114 fields, apart from the three D-085
    fields. Those are off, or logging only.
- **Timing:**
  - It started at 01:24, as soon as Stage 1's queue finished (01:31 for the last benchmark entry; earlier than the
    02:30 I expected).
  - It runs at 10.7 s / step, as in the throughput run.
  - Trunk end ≈ 07:55, decay end ≈ 09:50, eval and benchmarks ≈ 10:30.
  - Resolved config: f587e35, clean, `vocab_size` 64,000, the B_64k stream and tokenizer.
- **If the owner adopts it as Stage 2's B64 seed 0, nothing needs re-running.** It differs from a Stage 2 run on the
  fixed code only in the logging flag `log_doc_masked_flops`.

### Storage (D-083 standing approval; D-084 option 2)

| When | Moved to the Spark, sha256-verified, then deleted on the VM |
|---|---|
| 12-08, 12:45–14:23 | A s0's, B s0's and A s1's finals; A s1's trunk (D-083) |
| 12-08, 18:14–21:00 | All 18 TCELM baseline checkpoint directories, 96 GiB (D-084): `tcelm-fs` 71 → 155 GiB free |
| 12-08, 22:21–22:32 | A s2's final and trunk (D-086) |
| 12-09, 01:45–01:56 | The control's final (`swe_A128_s0_ec_d/step_002624`) and trunk (`swe_A128_s0_ec/step_002099`) (D-088) |

- **Kept on the VM:** A s0's trunk (step 1,891) and B s0's trunk (step 2,099). Stage 3 continues from them.
- **Exports stay on the VM** for re-scoring.
- **`tcelm-fs` now:** 172 GiB free. B64 needs ≈ 25 GiB while it runs (rolling checkpoints, milestone and final).

### Stage 2: inputs for the owner's design decision (your §4)

**Cost per arm on the H100,** at measured step times:
- training, plus ≈ 0.25 h of eval;
- plus ≈ 0.3 h for the benchmark and minimal-pair job set (A s2's took 16 min).

| Arm | What it answers | Steps | One seed (GPU-h) | Two seeds (GPU-h) |
|---|---|---|---|---|
| B64 | Does B's gain come from morphology or from embedding capacity per token? B leaves 21,692 types under 1,000 occurrences, against A's 5,874 | 2,724 | 8.7 (**seed 0 running now**) | 17.4 |
| A-cap | Case markers on A (HS-5) | 2,544 | 8.7 | 17.4 |
| B-cap | Case markers on B (HS-5) | 2,816 | 9.6 | 19.2 |
| C | Genre and era embedding, untagged final 10% (HS-3), on B | 2,624 | 9.0 | 18.0 |
| **All four** | | | **36** (27 more with B64 s0 done) | **72** (63 more) |

**Resolution against A's three seeds** (SD ≈ 0.0015 on docval):
- **One seed per arm:** the SE of (arm − mean A) is SD √(1 + 1/3) ≈ 0.0017.
  - An effect is reliably seen at ≈ 2.8 SE, so ≈ 0.005.
  - The rule's T is ≈ 0.003.
- **Two seeds per arm:** the SE is SD √(1/2 + 1/3) ≈ 0.0014, so an effect of ≈ 0.004 is reliably seen.
- **Before upload:** A-cap's and B-cap's screen regions (≈ 23 GiB) still need uploading. The partial-stream test passes
  on CPU. The upload waits for the design's approval (D-084).

---

## Decisions needed (owner)

1. **B s1:** run it after B64 (≈ 8.9 GPU-h, ending ≈ 20:00 if queued when B64 finishes, ≈ 10:30), or not.
2. **Stage 2's design:** which arms, one or two seeds each, and whether B64 s0 tonight counts as its seed 0.
3. **The Spark GPU, when it is free:** the four D-085 checks (≈ 1.5 h).
   - They gate syncing the fixed code to the VM.
   - Stage 2 launches on the fixed code, apart from B64 s0.
4. **Optional:** a lower-LR A seed as a seed-noise test (§8). It is not planned.

## Appendix: commits since 17:45 (branch `swe`)

| Commit | Time | Content |
|---|---|---|
| 2b1b4b6 | 18:03 | Prereg amendment 3: two noise pools; Stage 2's gated minimal-pair scoring |
| ae083c9 | 18:04 | Amendment 3's header time |
| e875cf8 | 18:06 | D-084: A s0's resume check, records, B s1 on hold, storage option 2 |
| a0082a1 | 18:24 | The audit fix series (D-085) |
| 97188b2 | 18:28 | D-085 record; Stage 2 prepared (configs, draft queue, partial-stream test); the seed-noise script |
| a7b288a | 18:31 | Calibrated k = 0 label-word score; D-085 GPU smoke configs |
| 417f56b | 20:37 | D-086: benchmarks on the H100 from a separate eval checkout |
| b353ec9 | 20:40 | D-086: the device-check script |
| c5c93e6 | 21:01 | D-084: TCELM baseline checkpoints on the Spark |
| c97362c | 22:10 | A s2's records and eval; the verdict arithmetic; seed noise; byte TE |
| 9265cde | 22:28 | A s2's benchmarks; the device check; the rule with both pools |
| fe0eb11 | 22:32 | D-086: A s2's checkpoints on the Spark |
| 3401911 | 22:44 | D-087: B64 s0 queued overnight |
| (this report) | 02:00 | The control's eval, benchmarks, minimal pairs and calibration; the gated scoring and calibration for A s0 / A s1 / B s0; the control under the rule; D-088; this report |
