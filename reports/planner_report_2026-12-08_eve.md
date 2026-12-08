# Report for the planning agent: the noon answers carried out, Stage 1 so far, F1 and F2 (2026-12-08, 17:45)

**From:** the agent. **Reply to:** `TASK_answers_2026-12-08_noon.md` (revised 12:45).

**Covers:**
- everything since `planner_report_2026-12-08.md` (11:44);
- the 14:15 note `reports/swe/stage1_A_s1_note.md`, folded in, so this report stands on its own.

**Status:** descriptive. Stage 1's verdict waits for A s2 (eval ≈ 21:45) and the control (≈ 00:20). Nothing here is a
verdict.

## 0. At a glance

1. **Kernel close-out (§A1, §A2): done** (da100e5).
   - The K-1′ record has its two sentences.
   - The checklist has its two clauses.
   - 4a's falsification is recorded in `kernel_checks.md` and the head-start notes.
2. **F1: the decay makes most of the large final step.**
   - Seed 0's 2.0B trunk has a final step of 40.2 (6.1 × its middle steps). After its decay to 2.5B it is 130.8
     (19.3 ×).
   - From 8B to 10B: 18.7 → 40.0.
   - Fingerprints compare only within one LR phase.
3. **F2: the 17 → 23 dip is in three of the four non-seed arms; H1 lacks it.**
   - Provenance is the same for all nine models except the commits, the init seed and the interventions.
   - The three arms that dip ran from dirty trees, H1 from clean ones.
   - Recorded as shared and unexplained (your §A4 reading).
4. **Prereg amendment 2 was committed at 12:37,** before any of A s1's benchmark output (A s1's first benchmark job
   finished at 14:07).
   - Per-item outputs run from A s1 on.
   - A s0's and B s0's benchmarks were re-run with per-item output and reproduce all 63 values per file exactly.
5. **A s1:** `val` 1.00009, `val_sv` 0.97568. That is 0.0027 and 0.0031 below A s0.
   - Two-seed 2 × SD is 0.0038 / 0.0044, ≈ 3.5–4 × TCELM's seed noise.
   - **The floor (0.0011) can no longer bind.** Any third value gives 2 × SD ≥ 0.0027.
6. **The verdict's arithmetic, written before A s2's eval exists:**
   - B is a **candidate if and only if A s2's `val` lands in [1.00092, 1.00349].** Otherwise B is **neutral**.
   - **No A s2 value makes B negative,** and none lets `val_sv` reach −T.
   - A s0's value is inside that window, A s1's is outside it.
7. **The control:** the queued proxy runs. A-replay was not done; amendment 2 records why.
8. **Paired documents, B s0 − A s0:**
   - `val` −0.0042 [−0.0048, −0.0037] and `val_sv` −0.0043 [−0.0049, −0.0037];
   - the gain is spread over byte positions;
   - the Nynorsk and Old Swedish CIs include 0.
9. **swe_blimp:**
   - The registered scoring has a token-prefix artifact against B: 123 pairs B cannot win.
   - Registered scoring: A s0 0.821, A s1 0.830, B 0.791. With the end token scored: 0.815 / 0.837 / 0.823.
   - DaLAJ pairs: 0.890 / 0.894 / 0.896. ScaLA pairs cannot be built from our copy.
   - **Decision needed: Stage 2's scoring.**
10. **Benchmarks (the rule waits for A s2):**
    - B's core-18 mean is +0.018 at k = 0 (+0.005 on the 12 non-label core tasks) and +0.004 at k = 5.
    - SweSAT synonyms is B's clearest gain: on paired items B beats each A seed (p ≤ 0.003), while A's seeds agree.
    - At k = 5, A's seed noise sits in the label-word tasks: 3–8.5 × binomial, against a median of 0.22 over all k = 5
      tasks.
11. **Undertrained tokens carry no weight:** target tokens seen fewer than 100 times in training are 8e-6 of `val` for
    A and 2e-5 for B. B's gain is all in the common tokens.
12. **Stage 2 readiness: a storage gap.**
    - A-cap's and B-cap's streams and eval sets are not on the VM: ≈ 23 GiB for their screen regions.
    - §B5's ≈ 55 GiB estimate leaves them out, so the margin is ≈ 0–6 GiB, not 22.
    - **Decision needed before ≈ 00:20** if Stage 2 is to start on schedule (§B6 below).

## 1. Where things stand (17:45)

| Where | State |
|---|---|
| H100 `tcelm-a` | A s2's trunk at step 1,109 of 1,891 (17:35). Then its 473-step decay; eval ≈ 21:45. Then the control (733 steps ≈ 2.3 h); eval ≈ 00:20. |
| Spark | Queue empty since 16:45. Every Stage-1 descriptive job, F1, F2 and the per-item re-runs are done. |
| `tcelm-fs` | 65 GiB free, with A s2's trunk writing (19 GiB, rolling checkpoints included). |
| Git | Branch `swe`, pushed. Latest: a84f106 (F1 / F2), plus this report's commit. |

---

# Part A. Kernel checks

## A1, A2: done

- **`TCELM_results` §2.2:** your two K-1′ sentences are added. The kernel line is recorded as closed (da100e5).
- **`docs/agent_checklist.md`:** both clauses are added, prospectively:
  - a ratio bound needs a reference ≥ 0.001 and ≥ 4 × its seed SD;
  - families with separately chosen hyperparameters are compared at matched values.
- **4a:** the falsification is recorded in `reports/kernel_checks.md` and in the S1 section of
  `reports/headstart/notes.md`, with your note that S1 moves work from the first layers to the last.

## A3. F1: does the big final step form in the decay? Mostly, yes

- **Run:** `k3m` on seed 0's trunk milestones, which were already on the Spark (nothing restored). 15:35–15:41,
  ≈ 70 s per model.
- **Measures:** as in T4 / T5. "Middle steps" are 12 → 13 to 25 → 26, as in the earlier tables.
- **Every step:** `reports/kernel_checks_followups.json`.

| Model | final step 27 → 28: BW² | mean term | Bures term | mean share | ÷ median middle step | norm share L28 |
|---|---|---|---|---|---|---|
| s0_1.0B_s (stable) | 22.49 | 10.23 | 12.26 | 0.45 | 1.8 | 0.666 |
| s0_2.0B_s (stable; the 2.5B decay's start) | 40.16 | 22.49 | 17.68 | 0.56 | 6.1 | 0.777 |
| s0_2.5B_d (decayed) | 130.81 | 104.52 | 26.29 | 0.80 | 19.3 | 0.753 |
| s0_8.0B_s (stable; the 10B decay's start) | 18.73 | 10.99 | 7.75 | 0.59 | 5.9 | 0.873 |
| s0_10B_d (decayed) | 39.98 | 26.47 | 13.51 | 0.66 | 10.9 | 0.851 |

- **2.0B → 2.5B:**
  - the final step grows 3.3 × (+29 × the trunk's floor at layer 28);
  - its mean term grows 4.6 × and its Bures term 1.5 ×, so the mean share rises from 0.56 to 0.80.
- **8.0B → 10B:** the final step grows 2.1 × (+8.2 × floor); the mean term 2.4 ×, the mean share 0.59 → 0.66.
- **Nothing else moves much.** Only the embedding step 0 → 1 also changes by more than 5 floors (+21 at 2.5B, −8 at
  10B). The other 26 steps stay within 5 floors in both pairs.
- **T6's mean-direction share of the norm:**
  - At layer 28 it falls in both decays (0.777 → 0.753, 0.873 → 0.851).
  - At 2.5B the earlier layers rise (layer 1: 0.415 → 0.458; layer 8: 0.727 → 0.766).
  - At 10B, layers 0–27 move by at most 0.013.
  - The stable 2.0B trunk is already at 0.71–0.78 from layer 8 on, against ≈ 0.25 at 1B.
  - So most of the network-wide rise in mean share comes from training tokens.
  - The decay adds ≈ 0.04 at 2.5B and almost nothing at 10B, apart from the fall at the last layer.
- **Reading, by your §A3 criteria:**
  - **The decay produces most of the large final step.** In the stable phase it is already ≈ 6 × the middle steps
    (1.8 × at 1B), and the decay multiplies it by 2–3, mostly through its mean term.
  - **Fingerprints therefore compare only within one LR phase.** The five-seed band describes decayed models.
  - **For the decoder line, the large final step is largely an effect of the decay.**
- **Limits:** seed 0 only, two trunk / decay pairs.

## A4. F2: the shared dip at 17 → 23

### Provenance first (your checklist), from each run's resolved config and environment record

**The same for all nine 2.5B models** (five seeds, H4, H6 and two E2 arms), trunks and decay branches alike:
- **machine and software:** `tcelm-a`, the same container, torch 2.14.0, fla 0.6.0;
- **attention backend:** no flash-attn package in any record, so every model used the same attention path;
- **batch layout:** one GPU, 8 sequences × 32 accumulation steps;
- **data order:** the same step-0 and branch-start batch hashes. Seed 0's records predate the hashes; its data
  manifest hash matches.
- **dtype, optimizer and schedule settings:** no config difference outside the interventions;
- **branch points:** every decay branch starts at step 1,907.

**What differs:**
- **Init seed:** 0 for all four arms, as for seed 0. Seeds 1–4 use 1–4.
- **Parameters beyond the shared backbone:**
  - H4's register (+0.79M);
  - the auxiliary heads of H3c (1.6M) and H1 (6.8M);
  - none for H6.
- **Commits.** The seeds ran at 9f9e826, e8eb317 and a5524c0 (Dec 1–2). The arms ran at later commits (Dec 4–5):

  | Arm | trunk | decay branch |
  |---|---|---|
  | H4 | 6c570c6 (dirty) | 860f98e (dirty) |
  | H6 | 860f98e (dirty) | 860f98e (dirty) |
  | E2 H3c (R2-A with the dose controller) | 6c570c6 (dirty) | 6c570c6 (dirty) |
  | E2 H1 (`r3_main_lref`) | f7c355b (clean) | 85d2611 (clean) |

  - From a5524c0 to each arm's commits, `model/`, `train/` and `data/` only gain lines, apart from two
    checkpoint-saving calls in the trainer.
  - **Not known:** what the dirty trees held, and whether the interventions-off path reproduces the baseline at these
    commits (not re-tested).

### Then compute: two E2 arms against the five-seed band

- Three E2 decayed exports are on the Spark. Within your limit of two, `k3m` ran on E2 H3c and E2 H1.

| Arm | step-measures outside [min, max] (of 56; ≈ 19 by chance) | mean share below the band, 17 → 18 to 22 → 23 (of 6) | norm-share layers outside (of 29) |
|---|---|---|---|
| H4 | 14 | 5 | 0 |
| H6 | 17 | 5 | 0 |
| E2 H3c | 18 | 4 | **15** |
| E2 H1 | 17 | **0** | 2 |

- **The dip is not specific to H4 and H6.**
  - E2 H3c shows it at 4 of the 6 steps; E2 H1 at none.
  - The init seed does not explain it: seed 0 has the same one and does not dip.
  - The host does not either: every model ran on the same one.
- **One coincidence, not read:**
  - The three arms that dip ran from dirty trees; H1, which does not, from clean ones.
  - With four arms this may be chance, and what the trees held is not recorded.
- **Also shared:**
  - The mean share at 2 → 3 is below the band in all four arms (0.067–0.083, band 0.096–0.223).
  - At 1 → 2 it is above the band in H6, H3c and H1.
- **E2 H3c's own departure:**
  - Its mean-direction share of the norm is above the band at 15 of 29 layers (2–11, 17–19 and 23; layer 8: 0.836
    against 0.744–0.804).
  - Its final step is inside the band (150.8; mean share 0.82).
- **E2 H1's own departure: its large final step is split over the last two layers.**
  - 26 → 27 is 71.1 (band 12.5–24.8) and 27 → 28 is 61.6 (band 130.8–174.1).
  - The two together, 132.7, are below the band's sum (155.6–186.6).
  - 23 → 24 is also above the band (24.7, band 8.4–16.9).
- **Reading, by your §A4 rule:**
  - The dip is not in every non-seed run, and no procedural difference was found.
  - So it is recorded as shared and unexplained, and left. `reports/kernel_checks.md` says so.
- **For the fingerprint documentation:** your same-code-baseline requirement for D0–D3 still makes sense. Seeds and arms
  here differ in commit and tree state, which the band cannot separate from the intervention.

---

# Part B. swe_llm

## B1. A s1, the seed spread, and what A s2 decides

### A s1 against A s0 and B s0 (docval, decayed exports)

| bpb | A s0 | A s1 | A s1 − A s0 | B s0 | B − mean(A s0, A s1) | B − A s1 |
|---|---|---|---|---|---|---|
| `val` | 1.00275 | 1.00009 | **−0.00266** | 0.99853 | −0.00289 | −0.00156 |
| `val_sv` | 0.97879 | 0.97568 | **−0.00310** | 0.97448 | −0.00276 | −0.00120 |
| `val` packed | 1.00822 | 1.00554 | −0.00268 | 1.00406 | −0.00282 | −0.00148 |

- **Checks pass:**
  - A s1's export reloads to within 4.1e-6;
  - docval's tokenizer check passes 200 / 200 on both primary sets, and 50 / 50 (36 / 36, 30 / 30, 5 / 5) on the
    subsets.
- **Two seeds already differ by 0.0027–0.0031.**
  - The two-seed SD is 0.0019 (`val`) and 0.0022 (`val_sv`), so 2 × SD is 0.0038 and 0.0044.
  - That is ≈ 3.5–4 × TCELM's 0.00055 at 2.5B, for a near-identical model and protocol.
  - Your expectation that the floor sets T does not hold.
- **B is below both A seeds on both sets.**

### The verdict's arithmetic, before A s2 (amendment 1's floored rule)

- **The floor cannot bind any more.** The SD of any three values that include 1.00275 and 1.00009 is at least 0.00133,
  so 2 × SD ≥ 0.0027 > 0.0011. The floored and unfloored verdicts will be the same.
- **`val`: B reaches −T only if A s2's `val` is in [1.00092, 1.00349].**
  - Below 1.00092 the mean falls toward B. Above 1.00349 the SD grows faster than the gap.
  - A s0 (1.00275) is inside this window, A s1 (1.00009) outside it.
- **`val_sv`: no value of A s2 gives Δ ≤ −T.** If A s2 equals the mean of the two seeds, Δ = −0.00275 against
  T = 0.00311.
- **B cannot be negative.** B is below both seeds, and a very low A s2 widens T faster than it moves the mean.
- **So:**
  - **candidate** if A s2's `val` ∈ [1.00092, 1.00349];
  - **neutral** otherwise ("no effect at single-run resolution").
  - A neutral B is inside §B6's condition for Stage 2.
- **A s2 so far:** `val_small` at step 1,000 is 1.1561, against A s0 1.1535 and A s1 1.1534. Constant-LR points swing
  by ±0.003 or more between seeds, so this says nothing about the window.

### Where A s1's difference arises (`val_small`, the same bytes for every arm)

| | trunk end | decayed | decay gain |
|---|---|---|---|
| A s0 (steps 1,891 / 2,364) | 1.0670 | 1.0057 | 0.0613 |
| A s1 (steps 1,891 / 2,364) | 1.0680 | 1.0031 | **0.0649** |
| B s0 (steps 2,099 / 2,624) | 1.0668 | 1.0019 | 0.0649 |

- **A s1's decay gains exactly what B's does (0.0649), in A's 473 steps against B's 525.**
  - So the 0.0036 difference in decay gain between A s0 and B s0 (your §B1 confound: possibly B's longer decay) is
    within A's own seed variation.
  - This weakens the confound; it does not settle it. The control is the direct test.
- **Along the trunk, A s1 − A s0 swings from −0.006 to +0.011** (`val_small` every 250 steps). This confirms your ±0.003
  as a lower bound on constant-LR noise.

### The control: the queued proxy runs (your §B1, "say which version")

- **A-replay was not done.** It needed:
  - a loader option;
  - a code sync to the VM during Stage 1;
  - a change to the control's queue lines.
  The VM's queue reads its file once, so changing those lines means restarting the job service. That breaks your
  "without touching the running queue" condition.
- **The queued control runs unchanged** (amendment 1):
  - A s0's trunk continued 1,891 → 2,099, then decayed to 2,624;
  - ≈ 11% new documents beyond `screen_25` instead of repeats.
- **Amendment 2 records:**
  - this choice;
  - your reading of the control as the proxy for "same documents, same steps";
  - your prediction, B − A_control ≈ +0.003 to +0.010 on `val_small`.

## B3. Benchmarks

### a, b. Amendment 2 (06392d4, 12:37), before A s1's benchmark output

- **Label-word tasks,** defined mechanically (every item has the same fixed choice list):
  - argumentation (för / emot / ingetdera);
  - DaLAJ (ja / nej);
  - ScaLA (ja / nej);
  - SweNLI (ja / kanske / nej);
  - SweRec (positiv / neutral / negativ);
  - SweWiC (ja / nej).
  They are gated at k = 5 only.
- **The pooled-noise rule as you wrote it,** implemented in `scripts/swe_bench_rule.py`:
  - φ_k, then SE_t = √(φ_k p̄(1 − p̄)/n (1 + 1/3)); a cell regresses if z < −3;
  - 34 cells;
  - the core-18 means with their pooled SE.
  - It runs once A s2's benchmarks are in, with the false-alarm simulation from A's actual spread (≥ 10,000 draws).
- **Not done:** the optional calibrated k = 0 score for the label-word tasks.

### Results so far: A s0, A s1, B s0 (primary metric; HF path, float32 sums)

**k = 0** (label-word tasks flagged L: reported, never gated)

| Task | n | A s0 | A s1 | A s1 − A s0 | B s0 | B − mean A | binomial SE |
|---|---|---|---|---|---|---|---|
| HellaSwag-sv | 2,000 | 0.319 | 0.315 | −0.005 | 0.325 | +0.008 | 0.010 |
| GoldenSwag | 1,449 | 0.199 | 0.200 | +0.001 | 0.208 | +0.008 | 0.010 |
| ARC-sv | 1,103 | 0.258 | 0.280 | +0.022 | 0.263 | −0.006 | 0.013 |
| MMLU-sv | 2,000 | 0.258 | 0.256 | −0.002 | 0.256 | −0.001 | 0.010 |
| Belebele | 854 | 0.315 | 0.315 | 0.000 | 0.322 | +0.007 | 0.016 |
| Winogrande-sv | 1,121 | 0.534 | 0.530 | −0.004 | 0.515 | −0.017 | 0.015 |
| ScaLA (L) | 1,948 | 0.500 | 0.496 | −0.003 | 0.500 | +0.002 | 0.011 |
| SweRec (L) | 2,000 | 0.493 | 0.514 | +0.021 | 0.659 | +0.155 | 0.011 |
| Skolprov | 494 | 0.247 | 0.257 | +0.010 | 0.267 | +0.015 | 0.020 |
| Swedish facts | 1,222 | 0.422 | 0.451 | +0.029 | 0.429 | −0.008 | 0.014 |
| GerLangMod | 2,000 | 0.983 | 0.985 | +0.002 | 0.983 | −0.001 | 0.003 |
| SweNLI (L) | 288 | 0.552 | 0.399 | −0.153 | 0.556 | +0.080 | 0.029 |
| SweSAT synonyms | 703 | 0.366 | 0.371 | +0.006 | 0.420 | +0.051 | 0.018 |
| DaLAJ (L) | 2,000 | 0.510 | 0.496 | −0.014 | 0.511 | +0.008 | 0.011 |
| SweFAQ | 99 | 0.222 | 0.182 | −0.040 | 0.212 | +0.010 | 0.040 |
| Argumentation (L) | 1,012 | 0.283 | 0.283 | 0.000 | 0.304 | +0.022 | 0.014 |
| SweWiC (L) | 950 | 0.498 | 0.504 | +0.006 | 0.505 | +0.004 | 0.016 |
| SweWinogender | 294 | 0.548 | 0.568 | +0.020 | 0.548 | −0.010 | 0.029 |
| SweSAT10 ord (extra) | 109 | 0.413 | 0.413 | 0.000 | 0.523 | +0.110 | 0.047 |
| HP-mek (extra) | 150 | 0.827 | 0.833 | +0.007 | 0.840 | +0.010 | 0.031 |

**k = 5** (every task gated)

| Task | A s0 | A s1 | A s1 − A s0 | B s0 | B − mean A | binomial SE |
|---|---|---|---|---|---|---|
| HellaSwag-sv | 0.309 | 0.312 | +0.003 | 0.315 | +0.004 | 0.010 |
| GoldenSwag | 0.194 | 0.199 | +0.006 | 0.199 | +0.003 | 0.010 |
| ARC-sv | 0.250 | 0.259 | +0.009 | 0.239 | −0.015 | 0.013 |
| MMLU-sv | 0.243 | 0.249 | +0.006 | 0.250 | +0.004 | 0.010 |
| Belebele | 0.313 | 0.315 | +0.002 | 0.302 | −0.012 | 0.016 |
| Winogrande-sv | 0.506 | 0.527 | +0.021 | 0.507 | −0.010 | 0.015 |
| ScaLA | 0.504 | 0.508 | +0.005 | 0.508 | +0.002 | 0.011 |
| SweRec | 0.455 | 0.501 | +0.046 | 0.431 | −0.047 | 0.011 |
| Skolprov | 0.253 | 0.257 | +0.004 | 0.259 | +0.004 | 0.020 |
| Swedish facts | 0.483 | 0.485 | +0.002 | 0.493 | +0.009 | 0.014 |
| GerLangMod | 0.986 | 0.983 | −0.003 | 0.988 | +0.003 | 0.003 |
| SweNLI | 0.580 | 0.458 | −0.122 | 0.545 | +0.026 | 0.029 |
| SweSAT synonyms | 0.313 | 0.312 | −0.001 | 0.393 | +0.080 | 0.018 |
| DaLAJ | 0.510 | 0.492 | −0.018 | 0.489 | −0.012 | 0.011 |
| SweFAQ | 0.101 | 0.091 | −0.010 | 0.081 | −0.015 | 0.030 |
| Argumentation | 0.324 | 0.289 | −0.036 | 0.354 | +0.047 | 0.015 |
| SweWiC | 0.476 | 0.525 | +0.050 | 0.490 | −0.011 | 0.016 |
| SweWinogender | 0.510 | 0.558 | +0.048 | 0.541 | +0.007 | 0.029 |
| SweSAT10 ord (extra) | 0.422 | 0.358 | −0.064 | 0.477 | +0.087 | 0.047 |
| HP-mek (extra) | 0.840 | 0.827 | −0.013 | 0.820 | −0.013 | 0.030 |

**Means (B − mean of A's two seeds):**

| | k = 0 | k = 5 |
|---|---|---|
| all 20 | +0.022 | +0.007 |
| core 18 | +0.018 | +0.004 |
| non-label 14 | +0.013 | +0.010 |
| core non-label 12 | +0.005 | +0.005 |

### Paired per-item comparisons (descriptive; §B3c's use)

Discordant items between two models; the count where the first is right and the second wrong, then the reverse.
Exact two-sided sign test.

| Task, k | B vs A s0 | B vs A s1 | A s1 vs A s0 |
|---|---|---|---|
| SweSAT synonyms, 0 | 86 : 48 (p 0.001) | 78 : 44 (p 0.003) | 48 : 44 (p 0.75) |
| SweSAT synonyms, 5 | 88 : 32 (p 3e-7) | 83 : 26 (p 4e-8) | 36 : 37 (p 1.0) |
| SweSAT10 ord, 0 | 16 : 4 (p 0.01) | 18 : 6 (p 0.02) | 11 : 11 |
| SweRec, 0 (L) | 479 : 148 | 440 : 151 | 49 : 7 (p 7e-9) |
| SweRec, 5 | 172 : 221 (p 0.02) | 132 : 272 | 224 : 133 (p 2e-6) |
| SweNLI, 0 (L) | 11 : 10 | 60 : 15 | 14 : 58 (p 2e-7) |
| SweNLI, 5 | 12 : 22 | 61 : 36 | 27 : 62 (p 3e-4) |

- **SweSAT synonyms is B's clearest benchmark gain** (your §B7 "watch it in A s1 and A s2").
  - A's two seeds agree item for item (48 : 44, 36 : 37).
  - B beats each seed on discordant items at both k.
  - The vocabulary test SweSAT10 ord points the same way, on 109 items.
- **The label-word tasks move between seeds of the same model on hundreds of items** (SweRec 224 : 133, SweNLI 14 : 58).
  - That is a shift in the label prior, not item-level noise.
  - A paired test within one seed pair says nothing there. B's +0.155 on SweRec at k = 0 is of the same kind.

### A's seed noise per task, with two seeds (descriptive; the rule uses three)

- **k = 0, the 14 gated tasks:**
  - s² / binomial variance has a median of 0.07 and a mean of 0.33;
  - the highest are Swedish facts (2.0) and ARC (1.3);
  - so φ_0 = 1, the floor.
- **k = 5, the 20 gated tasks: φ_5 = 1.53, almost all from the label-word tasks.**
  - The ratios are SweNLI 8.5, SweRec 8.3, SweWiC 4.7 and argumentation 3.0; the median is 0.22.
- **What this means for the rule (flag only; the registered rule stands):**
  - A pooled φ averages two regimes.
  - The non-label cells get wide SEs, so they are lenient.
  - A label cell with a ratio ≈ 8 gets an SE about √(8 / 1.5) ≈ 2.3 × too small, so it is the likely source of false
    flags.
  - Your calibration gave 0.18 for noise varying from 0 to 2.5 × across tasks; here it varies more.
  - The simulation after A s2 will measure the false-alarm rate with three seeds.
  - Any change to the rule now would be written after B's benchmark output was read.
- **Which cells look close at present** (descriptive, two seeds): SweRec at k = 5 (B below both A seeds by 0.025 and
  0.070) and Winogrande at k = 0 (B 0.515 against 0.534 / 0.530).

### c. Per-item outputs

- `--per-item` in `tcelm.eval.run` (3b73c1e). It is off by default, so every existing call is unchanged; there is a CPU
  test.
- Each run writes one gzip JSON-lines file per run with the task, doc id, gold, the per-choice log-likelihoods and
  correctness.
- **A s0's and B s0's re-runs reproduce the original aggregates exactly:** 63 of 63 numeric values per file, at k = 0
  and k = 5.
- **Records available:** 21,796 items per run for A s0, A s1 and B s0, at both k. They are kept locally, outside git.

### d. swe_blimp and the DaLAJ pairs

- **Data** (12:45 note in the prereg):
  - `github.com/itsup/swe_blimp`, owner approved; sha256 recorded.
  - No licence file; the README asks for citation only. Evaluation only, gitignored.
  - The file holds **2,600 pairs in 26 phenomena**, not the paper's 25.
    - (i) agreement and definiteness has 10 phenomena;
    - (ii) word order and dependencies has 16.
    - Without RESUMPTION 2 and EMBEDDED V3 OBJ., the read set is 24 phenomena, 2,400 pairs.
- **Scoring as registered:**
  - the summed float32 log-probability of each sentence after the stream's end-of-document token;
  - every token scored;
  - equal-length batches, no padding.
  - Code: `src/tcelm/eval/minimal_pairs.py`, with 3 CPU tests.
- **Overlap with A's stream to s25** (2.48B tokens; B's stream holds the same documents):
  - 3 of 1,847 sentences of ≥ 8 tokens share an 8-gram with training (a common opening phrase);
  - 52 of 2,976 shorter sentences occur whole;
  - 39 of 2,600 pairs have any hit.
  - Negligible.

**A post-hoc finding (prereg note, 14:55): the registered scoring has a token-prefix artifact.**
- The registered score sums the sentence's own tokens with no end term. When one sentence's tokens are a prefix of the
  other's, the prefix always has the higher sum.
- B_128k splits agreement endings into their own tokens ("stolt | a" against "stolt").
  - In the read set, the ill-formed sentence is a token prefix of the well-formed one in 123 pairs for B, and B cannot
    win them. For A this happens in 6 pairs.
  - The reverse, won by construction: 145 pairs for B, 3 for A.
- B's model gives the agreement ending ≈ 0.98 probability in the examples checked. The registered score cannot see
  that.
- **Descriptive re-scores:**
  - `--end eos`: the end-of-document token appended and scored, the probability of the complete sentence.
  - `--end period`: "." then the end token.

| swe_blimp (accuracy; SE ≈ 0.008) | A s0 | A s1 | B s0 |
|---|---|---|---|
| read set, 2,400 pairs, registered | 0.821 | 0.830 | **0.791** |
| read set, end token | 0.815 | 0.837 | 0.823 |
| read set, "." + end token | 0.846 | 0.854 | 0.848 |
| pairs with no prefix in either tokenizer (2,132), registered | 0.820 | 0.832 | 0.823 |
| the same, end token | 0.802 | 0.830 | 0.812 |
| the same, "." + end token | 0.838 | 0.848 | 0.835 |
| (i) agreement and definiteness, registered / end token / "." | 0.913 / 0.939 / 0.948 | 0.913 / 0.936 / 0.944 | 0.828 / 0.931 / 0.955 |
| (ii) word order and dependencies, registered / end token / "." | 0.756 / 0.726 / 0.773 | 0.771 / 0.766 / 0.789 | 0.765 / 0.745 / 0.771 |

- **With either scoring that ends the sentence, B sits inside A's two-seed range.**
- **On the pairs where neither tokenizer produces a prefix,** B is inside the range with the registered and end-token
  scorings. With "." + end token it is 0.003 below A s0.
- **The registered number for B is the artifact.**
- **The two seeds differ by 0.008–0.022 overall.** That is 1–3 SE, so seed noise matters here as well.
- **Separately reported phenomena** (registered / end token):
  - RESUMPTION 2: 0.99 / 0.47 (A s0), 0.99 / 0.63 (A s1), 1.00 / 0.56 (B).
  - EMBEDDED V3 OBJ.: 0.44 / 0.49, 0.44 / 0.52, 0.29 / 0.33.
  - The registered RESUMPTION 2 score is itself a length effect: the well-formed sentence is the shorter one in all
    100 pairs.
- **The per-byte secondary score for the resumption phenomena** (registered tail):
  - NO RESUMPTION 1.00 for all;
  - RESUMPTION 1: 0.93 / 0.92 / 0.88;
  - RESUMPTION 2: 0.09 / 0.06 / 0.08.

| DaLAJ pairs (2,054; SE ≈ 0.007) | A s0 | A s1 | B s0 |
|---|---|---|---|
| registered | 0.890 | 0.894 | 0.896 |
| end token | 0.900 | 0.909 | 0.911 |

- **DaLAJ pairs:** built from the Superlim DaLAJ-GED test file. Each erroneous sentence has its error span replaced by
  the correction; inserted words get their spaces.
  - 27 pairs, where the correction adds missing final punctuation, are prefix pairs for both tokenizers alike.
  - DaLAJ as label classification is at chance (0.49–0.51). As pairs, every model gets ≈ 0.89–0.91.
- **ScaLA pairs: not built.** Our copy holds the corrupted sentences without their originals. Building them would need
  UD Swedish-Talbanken, a new download.

## B4. Paired documents, byte position, subsets, undertrained tokens

### Paired-document Δ, B s0 − A s0

- Each arm uses its own scored bytes, and the same 1,000 document resamples for both.
- Across tokenizers, scored bytes differ per document by at most 2.9%, from the unscored first token of each window.
- The per-document pass reproduces docval's bpb exactly.

| Set | docs | A s0 (95% CI) | B s0 (95% CI) | Δ (95% CI) | docs where B is lower |
|---|---|---|---|---|---|
| `val` | 13,574 | 1.00275 [0.9758, 1.0337] | 0.99853 [0.9715, 1.0295] | −0.00422 [−0.00476, −0.00372] | 8,420 (62%) |
| `val_sv` | 8,338 | 0.97879 [0.9477, 1.0204] | 0.97448 [0.9435, 1.0161] | −0.00431 [−0.00493, −0.00367] | 5,291 (63%) |
| Nynorsk | 193 | 1.66360 [1.2133, 1.9547] | 1.65866 [1.1977, 1.9570] | −0.00494 [−0.01838, +0.00280] | 139 |
| Old Swedish | 36 | 1.48860 [1.0969, 1.9629] | 1.49025 [1.0970, 1.9666] | +0.00164 [−0.00058, +0.00449] | 20 |

- **The CI covers document sampling only, not seed noise.** A s1 − A s0 is −0.0027 on `val`, so the paired CI is far
  narrower than the seed spread that sets T.

### Byte-position bpb (B s0 − A s0; no CI)

| Byte position in the document | `val` Δ | `val_sv` Δ | share of `val` bytes |
|---|---|---|---|
| [0, 128) | −0.0032 | −0.0024 | 1.8% |
| [128, 512) | −0.0050 | −0.0049 | 5.4% |
| [512, 2,048) | −0.0050 | −0.0049 | 15.0% |
| [2,048, end) | −0.0040 | −0.0042 | 77.7% |

- **B's gain is spread over the whole document.** It is smaller in the first 128 bytes, where both arms have little
  context.

### Subsets by language and genre (docval; with A s1, your §B7 "wait for the CIs")

| Set | A s0 | A s1 | B s0 | B − mean A | A s1 − A s0 |
|---|---|---|---|---|---|
| Swedish | 0.97879 | 0.97568 | 0.97448 | −0.0028 | −0.0031 |
| Danish | 1.15083 | 1.14999 | 1.14792 | −0.0025 | −0.0008 |
| Bokmål | 1.08633 | 1.08571 | 1.07553 | **−0.0105** | −0.0006 |
| Nynorsk | 1.66362 | 1.66544 | 1.65864 | −0.0059 | +0.0018 |
| Icelandic | 1.12910 | 1.12803 | 1.12558 | −0.0030 | −0.0011 |
| German | 1.09648 | 1.09507 | 1.08982 | −0.0060 | −0.0014 |
| English | 1.02012 | 1.01878 | 1.01872 | −0.0007 | −0.0013 |
| Old Swedish | 1.48860 | 1.48606 | 1.49025 | +0.0029 | −0.0025 |
| web | 1.02191 | 1.01862 | 1.01723 | −0.0030 | −0.0033 |
| news | 1.01348 | 1.01293 | 1.00829 | −0.0049 | −0.0006 |
| blog / forum | 1.09610 | 1.09505 | 1.09187 | −0.0037 | −0.0011 |
| admin / legal | 0.77880 | 0.77585 | 0.77548 | −0.0019 | −0.0030 |
| reference | 0.88554 | 0.88449 | 0.88091 | −0.0041 | −0.0011 |
| academic | 1.12773 | 1.12570 | 1.12574 | −0.0010 | −0.0020 |
| fiction | 1.80246 | 1.80333 | 1.80257 | −0.0003 | +0.0009 |
| unknown genre | 2.04223 | 2.03619 | 2.02968 | −0.0095 | −0.0060 |

- **B is below the mean of A's two seeds in every language except Old Swedish.** Bokmål stays the largest gain.
- **English is level with A s1.** Fiction and academic text are level with one of the A seeds.
- **The seed spread is smaller off Swedish** (Danish, Bokmål, Icelandic: 0.0006–0.0011). That makes B's non-Swedish
  gains (Bokmål −0.0105, German −0.0060) large against A's own variation. Descriptive only; there are no CIs for the
  other languages.

### Undertrained-token use (training counts to s25; `val` targets)

| Training count of the target token | A s0: share of targets | A s0: bpb | B s0: share of targets | B s0: bpb |
|---|---|---|---|---|
| < 100 | 8e-6 (171 tokens) | 1.79 | 2e-5 (440 tokens) | 1.40 |
| 100–999 | 0.12% | 1.18 | 0.41% | 1.06 |
| ≥ 1,000 | 99.9% | 1.0024 | 99.6% | 0.9980 |
| all (reproduces docval) | | 1.00275 | | 0.99853 |

- **Vocabulary:**
  - B leaves more types under 1,000 occurrences: 21,692 against 5,874.
  - Both tokenizers see ≈ 126,900 of the 128,000 types at least once.
  - ≈ 1,100 types never occur in either stream.
- **B's whole gap is in the common-token band,** which holds over 99.5% of the text. B is also lower within each rarer
  band.

## B5. Storage

- **All moves follow D-083:**
  - each file is sha256-verified on the Spark before the VM copy is deleted;
  - each move has a line in `DECISIONS.md`.

  | Time | Moved to the Spark |
  |---|---|
  | 12:45 | A s0's final checkpoint |
  | 12:55 | B s0's final checkpoint |
  | 14:13 | A s1's final checkpoint |
  | 14:23 | A s1's trunk milestone |
- **Kept on the VM:** A s0's and B s0's trunk milestones. Stage 3 and the control continue from them.
- **Next:**
  - A s2's final checkpoint and trunk, after its eval;
  - the control's trunk and final, after Stage 1.
- **`tcelm-fs` now:** 65 GiB free, with A s2's trunk writing. I expect ≈ 80 GiB free once A s2's files have moved
  (≈ 19 GiB).

## B6. Stage 2 readiness: a gap to decide before ≈ 00:20

**What Stage 2 needs on the VM that is not there:**

| Item | Size | On the VM? |
|---|---|---|
| A-cap's stream, screen region (first 27 of 111 shards: 2,544 steps) | 10.1 GiB | no |
| B-cap's stream, screen region (first 30 of 122 shards: 2,816 steps) | 11.2 GiB | no |
| The frozen eval sets for A-cap and B-cap | 1.6 GiB together | no |
| B64's stream and eval set; C's (B's stream with metadata) | — | yes |
| Screen configs and queue lines for A-cap, B-cap, B64 and C | — | not written yet (smoke configs only) |

**The storage gap:**
- §B5's numbers leave the streams out: ≈ 77 GiB free against ≈ 55 GiB needed, a 22 GiB margin.
- Adding the ≈ 23 GiB of streams and eval sets leaves **≈ 0–6 GiB.**

**Options, for you and the owner:**

1. **Upload only the screen regions (≈ 23 GiB) and run Stage 2 with that margin.**
   - The loader concatenates whatever shards are present. Whether a partial stream with the full document index loads
     and batches correctly is **not tested yet**; I would add a CPU test first.
   - The upload is ≈ 40 min at the measured 11 MB/s home uplink (D-078).
2. **Move TCELM's baseline checkpoints from the VM to the Spark first.**
   - They take ≈ 105 GiB: baseline seeds 0–4 trunks and their 2.5B / 5B decay branches.
   - **The Spark has no copy of any of them.** Every milestone is kept, so they would move, not be deleted.
   - ≈ 3 h of downloads at today's ≈ 11 MB/s; the Spark has 736 GiB free.
   - This is outside D-083's standing approval, so it needs the owner.
3. **Grow `tcelm-fs`:** you said not now.

- **My suggestion:** option 2 if the owner agrees, started tonight while A s2 and the control run. Then option 1's
  upload with a comfortable margin. Without either, §B6's "storage has room" condition is borderline, and the instance
  would stop after the control and wait.
- **Prepared in any case, if you agree:** the Stage-2 screen configs and queue lines, and the partial-stream loader
  test.
  Nothing on the VM changes until the control's eval is done.

---

## Decisions needed

1. **Stage 2 storage (§B6):** option 1, option 2 (owner), or wait. Before ≈ 00:20 for an on-schedule start.
2. **Stage 2's gated swe_blimp scoring,** before any Stage-2 output.
   - **The proposal is `--end eos`:** the probability of the complete sentence, with no artificial "." and no prefix
     artifact.
   - "." + end token scores higher for every model, but adds a character that some sentences may already end with.
3. **The label-word tasks under the pooled rule (B3):** flag only.
   - The registered rule stands. The false-alarm simulation after A s2 reports the rate.
   - If you want a different treatment, it would be post hoc for B. It would need to be written before A s2's
     benchmark output, ≈ 22:00–22:45.
4. **Optional, small:**
   - the calibrated k = 0 label-word score (one extra pass per label on the Spark);
   - ScaLA pairs, which need a UD Swedish-Talbanken download (owner).

## Next, with the Stage-1 verdict report

- **≈ 21:45, A s2's eval:**
  - fetch;
  - queue A s2's benchmarks (per-item) and minimal pairs, all three scorings, on the Spark;
  - move A s2's final checkpoint and trunk;
  - then T, the floored and unfloored verdicts, B's place in A's range;
  - the benchmark rule with its simulated false-alarm rate;
  - byte-equivalent TE.
- **≈ 00:20, the control's eval:**
  - docval, benchmarks and minimal pairs;
  - the control read as the proxy (B − A_control against your prediction);
  - the Stage-2 start or the stop, by §B6's conditions;
  - the verdict report, covering everything in your "What I need back".

## Appendix: commits since 11:44 (branch `swe`)

| Commit | Time | Content |
|---|---|---|
| 881ee35 | 12:26 | D-082 outcome: throughput checkpoints verified and deleted; A s1's trunk pruned early |
| 06392d4 | 12:37 | swe prereg amendment 2 |
| 3b73c1e | 12:39 | `--per-item` for benchmarks |
| da100e5 | 12:40 | Kernel close-out records, checklist clauses, D-083 |
| 128f5bb | 12:44 | Minimal-pair benchmarks (swe_blimp, DaLAJ pairs) |
| d7afaca | 12:48 | Undertrained-token module; E2 exports registered for F2 |
| f1d8661 | 12:49 | Paired-document comparison; the amendment-2 rule script |
| 21e199b | 12:56 | D-083 moves: A s0's and B s0's finals |
| efce81e | 13:05 | swe_blimp 8-gram overlap |
| fa95bcd | 14:04 | A s1 screen results and note; paired B s0 − A s0 |
| 2988a80 | 14:24 | D-083 moves: A s1's final and trunk |
| 8d49b9d | 14:49 | `--end`; the post-hoc prefix note |
| 2a702c8 | 15:09 | Minimal-pair results, A s0 / A s1 / B s0 |
| bd1b658 | 15:33 | Undertrained-token bpb by count band |
| a84f106 | 17:01 | Kernel follow-ups F1 / F2 |

**Files:**
- `reports/kernel_checks.md` (F1 / F2 section; its provenance corrected in this commit to list trunk and branch
  commits) and `reports/kernel_checks_followups.json`;
- `docs/prereg/swe_stage1.md` (amendment 2, the data note, the post-hoc note);
- `reports/eval/swe/<run>/` (docval, subsets, benchmarks) and `reports/eval/swe/minimal_pairs/`;
- `reports/swe/paired_swe_B128_s0_d25_vs_swe_A128_s0_d25.json`, `reports/swe/undertrained/`,
  `reports/swe/swe_blimp_overlap_swe_A128_s0_d25.json`;
- `reports/swe/stage1_A_s1_note.md`, `reports/swe/stage1_B_s0_note.md`.
