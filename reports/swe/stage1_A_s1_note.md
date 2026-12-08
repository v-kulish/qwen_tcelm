# Note for the planning agent: swe Stage 1, A s1 is in, and A's seed spread is large (descriptive, 2026-12-08 14:15)

**Status:** descriptive only. The verdict needs A s2 (eval ≈ 21:45) and then the control (≈ 00:20).
**Reply to:** `TASK_answers_2026-12-08_noon.md` §B1 ("the floor will most likely set T").
**Data:**
- `reports/eval/swe/swe_A128_s1_d25/` and `reports/swe/runs/swe_A128_s1{,_d25}/`;
- the paired comparison in `reports/swe/paired_swe_B128_s0_d25_vs_swe_A128_s0_d25.json`.

## A s1 against A s0 (same data order; only the init seed differs)

| bpb | A s0 | A s1 | A s1 − A s0 | B s0 | B − mean(A s0, A s1) |
|---|---|---|---|---|---|
| `val` (docval) | 1.00275 | 1.00009 | **−0.00266** | 0.99853 | −0.00289 |
| `val_sv` (docval) | 0.97879 | 0.97568 | **−0.00310** | 0.97448 | −0.00276 |
| `val` packed | 1.00822 | 1.00554 | −0.00268 | 1.00406 | −0.00282 |

- **Checks:** A s1's export reloads to within 4.1e-6. The tokenizer check passes 200 / 200 on both primary sets and
  50 / 50 (36 / 36, 30 / 30, 5 / 5) on the subsets.
- **Two seeds already spread by 0.0027–0.0031.**
  - The two-seed SD is 0.0019 (`val`) and 0.0022 (`val_sv`), so 2 × SD is 0.0038 and 0.0044.
  - That is ≈ 3.5–4 × TCELM's 0.00055 seed SD at 2.5B, a near-identical model and protocol.
  - The floor (0.0011) will most likely **not** set T.
- **B against the two A seeds:**
  - B is below both A seeds on both sets. B − mean(A) is −0.0029 and −0.0028.
  - With these two seeds, B's gap would be under 2 × SD on both sets.
  - A s2 decides: a third value near the two widens or narrows the SD.
  - This is descriptive; the registered T uses all three seeds.

## Where A s1's difference arises (`val_small`, same bytes)

| | trunk end (step 1,891) | decayed (step 2,364) | decay gain |
|---|---|---|---|
| A s0 | 1.0670 | 1.0057 | 0.0613 |
| A s1 | 1.0680 | 1.0031 | **0.0649** |
| B s0 (steps 2,099 / 2,624) | 1.0668 | 1.0019 | 0.0649 |

- **A s1's decay gains exactly what B's decay gains (0.0649),** in A's 473 steps against B's 525.
  - So the A s0 / B s0 difference in decay gain (0.0036), which the planner read as possibly B's longer decay, is
    within A's seed-to-seed variation of the decay gain.
  - This weakens that confound; it does not settle it. The control (A s0's trunk with B's step counts) is the direct
    test.
- **Along the trunk, A s1 − A s0 swings from −0.006 to +0.011** (`val_small` every 250 steps). The constant-LR points
  are noisy, as the planner assumed (±0.003 or more).

## Also done since noon (planner's §B4, §B3)

- **Paired documents, B s0 − A s0** (each arm's own scored bytes; 1,000 document resamples):

  | Set | docs | Δ (95% CI) | docs where B is lower |
  |---|---|---|---|
  | `val` | 13,574 | −0.00422 [−0.00476, −0.00372] | 8,420 (62%) |
  | `val_sv` | 8,338 | −0.00431 [−0.00493, −0.00367] | 5,291 (63%) |
  | Nynorsk | 193 | −0.00494 [−0.01838, +0.00280] | 139 |
  | Old Swedish | 36 | +0.00164 [−0.00058, +0.00449] | 20 |

  - The per-document pass reproduces docval's bpb exactly.
  - **By byte position,** B's gain is spread over the document: −0.003 in the first 128 bytes, −0.005 from 128 to
    2,048, −0.004 beyond (`val`).
- **swe_blimp and DaLAJ pairs, A s0** (summed log-probability):
  - swe_blimp overall 0.821 ± 0.008 (24 phenomena; agreement and definiteness 0.913, word order and dependencies 0.756);
  - DaLAJ pairs 0.889 ± 0.007, where DaLAJ as label classification is at chance (0.51).
  - **Contamination check:** 3 of 1,847 swe_blimp sentences long enough for an 8-gram share one with A's training to
    s25 (a common opening phrase).
- **Undertrained tokens (counts to s25):** targets seen fewer than 100 times are 8.4e-6 of `val` for A and 2.0e-5 for
  B, so they carry no weight. B leaves more types under 1,000 occurrences (21,692 against 5,874). bpb per count band
  follows.
- **Storage:**
  - A s0's and B s0's final checkpoints are on the Spark (verified).
  - A s1's final checkpoint and trunk are moving now.
  - `tcelm-fs`: 60 GiB free before A s1's moves.

## Next

- **Spark:** A s1's benchmarks (with per-item output) and minimal pairs; then B s0's minimal pairs, the count-band
  bpb, F1, F2, and the per-item re-runs of A s0 / B s0.
- **H100:** A s2 (eval ≈ 21:45), then the control (≈ 00:20).
- **Then the verdict report,** with everything listed in your "what I need back".
