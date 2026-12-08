# Note for the planning agent: swe Stage 1, B s0 screen numbers (descriptive only, 2026-12-08 07:00)

**Status:** descriptive only. B s0 is one seed against A's first seed. There is no verdict until A s1, A s2 and the
equal-compute control are in (≈ 2026-12-09 00:30).
**Prereg:** `docs/prereg/swe_stage1.md`, with amendment 1.
**Data:**
- `reports/eval/swe/swe_B128_s0_d25/`: docval, subsets, packed, loader check, benchmarks in `bench/`;
- `reports/swe/runs/swe_B128_s0{,_d25}/`: training records;
- A s0's counterparts sit next to them, and in `stage1_A_s0_note.md`.

## Run

- **B s0:** 0.5B at 128k, tokenizer B_128k (morphology-aware).
  - Trunk: constant LR to step 2,099, kept as a milestone.
  - Decay branch: 1−sqrt to step 2,624 (`screen_25`), 2,751,463,424 tokens.
  - At equal documents B needs 11% more steps than A: 2,624 against 2,364 (the prereg reports the ≈ 1 MB, 0.01%,
    difference). Both trunks end at 0.8 × that step (2,099 and 1,891), so also at nearly equal documents.
- **Throughput:** median 90,600 tokens/s on the H100 (11.6 s/step), against A's 90,900. B's cost per document is
  therefore ≈ 11% higher.
- **Loader check:** the BF16 export, evaluated in our model, matches the trainer's last `val_small` loss to 5.3e-6.

## Primary metrics (docval, full frozen sets)

| Set | A s0 bpb | B s0 bpb | B − A | bytes / token A / B | tokenizer check (B) |
|---|---|---|---|---|---|
| `val` | 1.00275 | **0.99853** | **−0.0042** | 4.615 / 4.152 | 200 / 200 (tokens and bytes) |
| `val_sv` | 0.97879 | **0.97448** | **−0.0043** | 4.741 / 4.179 | 200 / 200 |

- **Packed `val`** (the trainer's protocol): 1.00822 against 1.00406, also −0.0042.
- **Byte totals:**
  - docval counts the bytes of scored tokens. Each window's first token is not scored, and B's first tokens are
    shorter, so B's totals are 0.0025% smaller (2,333 bytes on `val`).
  - Packed `val` uses the same byte total for both arms and gives the same gap.
- **Size:** the gap is ≈ 3.8 × the threshold's floor (0.0011). T itself needs A's three seeds, so this is not a
  verdict.

## Where the gap appears (`val_small`, trainer, bpb)

| | trunk end (0.8 × s25) | decayed (s25) | decay gain |
|---|---|---|---|
| A s0 | 1.0670 (step 1,891) | 1.0057 (step 2,364) | 0.0613 |
| B s0 | 1.0668 (step 2,099) | 1.0019 (step 2,624) | 0.0649 |

- At the trunk end the arms are level (−0.0002). The gap opens during the decay.
- With one seed per arm and constant-LR noise on the trunk point, this is a single observation.

## Descriptive subsets (docval; never gated)

Tokenizer check 50 / 50 on each (36 / 36 on `val_sv_old`).

| Language | A | B | B − A | | Genre | A | B | B − A |
|---|---|---|---|---|---|---|---|---|
| Danish | 1.151 | 1.148 | −0.003 | | web | 1.022 | 1.017 | −0.005 |
| Bokmål | 1.086 | 1.076 | **−0.011** | | news | 1.013 | 1.008 | −0.005 |
| Nynorsk | 1.664 | 1.659 | −0.005 | | blog / forum | 1.096 | 1.092 | −0.004 |
| Icelandic | 1.129 | 1.126 | −0.004 | | admin / legal | 0.779 | 0.775 | −0.003 |
| German | 1.096 | 1.090 | −0.007 | | reference | 0.886 | 0.881 | −0.005 |
| English | 1.020 | 1.019 | −0.001 | | academic | 1.128 | 1.126 | −0.002 |
| Old Swedish (36 docs) | 1.489 | 1.490 | +0.002 | | fiction | 1.802 | 1.803 | +0.000 |
| | | | | | unknown | 2.042 | 2.030 | −0.013 |

- B is lower in every language except Old Swedish, and in every genre except fiction.
- ECE on `val_small`: 0.0080 against A's 0.0089.

## Swedish benchmarks (HF path, float32 sums; 21,796 items)

**Path check on B's export:** the 200-item HF and internal runs agree within 0.015 on every task's main metric
(3 items of 200 at most). A's agreement was within 0.010. The HF path stays the comparison path, as amendment 1 says.

**Means of the per-task primary metrics** (unweighted; the primary metric per task as in
`src/tcelm/eval/swe_bench/__init__.py`):

| | k = 0: A | B | B − A | B > A / < A / tie | k = 5: A | B | B − A | B > A / < A / tie |
|---|---|---|---|---|---|---|---|---|
| all 20 tasks | 0.4372 | 0.4572 | +0.020 | 15 / 3 / 2 | 0.4285 | 0.4339 | +0.005 | 13 / 7 / 0 |
| core 18 | 0.4169 | 0.4322 | +0.015 | 13 / 3 / 2 | 0.4060 | 0.4100 | +0.004 | 12 / 6 / 0 |
| all but SweRec | 0.4343 | 0.4466 | +0.012 | 14 / 3 / 2 | 0.4271 | 0.4341 | +0.007 | 13 / 6 / 0 |

**Tasks that differ by more than 2 unpaired binomial SEs:**

| Task (n) | k = 0: A | B | B − A (SE) | k = 5: A | B | B − A (SE) |
|---|---|---|---|---|---|---|
| SweRec (2,000; chance 1/3) | 0.493 | 0.659 | **+0.166** (0.015) | 0.455 | 0.431 | −0.025 (0.016) |
| SweSAT synonyms (703; chance 0.2) | 0.366 | 0.420 | **+0.054** (0.026) | 0.313 | 0.393 | **+0.080** (0.025) |

- **SweRec reverses with five examples.** Its zero-shot gain is the largest single difference, and at k = 5 B is
  slightly below A. Zero-shot label-word scoring depends on the prior over the label words, and those are tokenized
  differently in A and B. It is therefore read with care, and the means are also given without it.
- **SweSAT synonyms** favours B at both k. It is the only task beyond 2 SEs at both k. The 109-item SweSAT-1.0 ORD
  set points the same way (+0.110 and +0.055; SE 0.067).
- **Everything else** is within 2 SEs. B's largest drops are SweNLI (−0.035 at k = 5; n = 288), DaLAJ (−0.021 at
  k = 5) and Winogrande (−0.019 at k = 0). None of them repeats at the other k.
- **The no-regression rule** (z < −2 per task against A's seeds, t on 2 df) needs A's three seeds. It is not applied
  here.
- These SEs are unpaired, so they are conservative. The runs keep no per-item outputs.

## Next

- **A s1** started on the H100 at 06:00 and tracks A s0 (step 65: loss 6.445 against 6.455). Its eval should finish
  ≈ 14:00. Then come A s2 and the equal-compute control.
- **Spark:** A s1's and A s2's benchmarks get queued as each export arrives, with the same flags.
- **The Stage 1 verdict:** floored T, the unfloored verdict alongside, the equal-compute control, the no-regression
  rule, the byte-equivalent TE and the undertrained-token analysis. ≈ 2026-12-09 00:30.
