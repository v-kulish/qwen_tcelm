# Note for the planning agent: swe Stage 1, A s0 screen numbers (descriptive only, 2026-12-07 evening)

**Status:** descriptive only. There is no verdict until A s1 and A s2 are in (≈ 2026-12-08 21:45); B s0 ends
≈ 2026-12-08 05:45.
**Prereg:** `docs/prereg/swe_stage1.md`, with amendment 1.
**Data:** `reports/eval/swe/swe_A128_s0_d25/` (docval, subsets, packed, loader check) and
`reports/swe/runs/swe_A128_s0{,_d25}/` (training records).

## Run

- **A s0:** 0.5B at 128k, tokenizer A_128k.
  - Trunk: constant LR to step 1,891, kept as a milestone.
  - Decay branch: 1−sqrt to step 2,364 (`screen_25`), 2,478,833,664 tokens.
- **Throughput:** median 90,900 tokens/s on the H100 (11.5 s/step), trunk and branch alike.
- **Loader check:** the BF16 export, evaluated in our model, matches the trainer's last `val_small` loss to 1.7e-5.

## Primary metrics (docval, full frozen sets)

| Set | bpb | tokens | bytes | bytes / token | tokenizer check |
|---|---|---|---|---|---|
| `val` | **1.00275** | 20,250,123 | 93,455,810 | 4.615 | 200 / 200 (tokens and bytes) |
| `val_sv` | **0.97879** | 15,561,090 | 73,777,444 | 4.741 | 200 / 200 |

- Packed `val` (the trainer's protocol, cross-document context): 1.00822.
- These are A's first seed. Its threshold T needs all three seeds: T = max(2 × SD, 0.0011).

## Descriptive subsets (docval; never gated)

Tokenizer check 50 / 50 on each (36 / 36 on `val_sv_old`). No CIs yet; the document-bootstrap CIs come with the
Stage 1 report.

| Language | bpb | | Genre | bpb |
|---|---|---|---|---|
| Danish `val_da` | 1.151 | | web | 1.022 |
| Bokmål `val_nb` | 1.086 | | news | 1.013 |
| Nynorsk `val_nn` | 1.664 | | blog / forum | 1.096 |
| Icelandic `val_is` | 1.129 | | admin / legal | 0.779 |
| German `val_de` | 1.096 | | reference | 0.886 |
| English `val_en` | 1.020 | | academic | 1.128 |
| Old Swedish `val_sv_old` (36 docs) | 1.489 | | fiction | 1.802 |
| | | | unknown | 2.042 |

## `val_small` curve (trainer, bpb)

| Step | 250 | 500 | 750 | 1,000 | 1,250 | 1,500 | 1,750 | 1,891 (trunk end) | 2,000 | 2,250 | 2,364 (decayed) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bpb | 1.588 | 1.325 | 1.218 | 1.154 | 1.121 | 1.110 | 1.068 | 1.067 | 1.041 | 1.013 | 1.006 |

The decay branch (473 steps) takes `val_small` from 1.067 to 1.006, a gain of 0.061 bpb.

## Next

- **Swedish benchmarks:**
  - First, the HF path (float32 sums) is validated against the internal path on this export (200 items per task).
  - Then the full 21,796-item set, zero- and 5-shot, HF path.
  - Queued on the Spark now. This is descriptive until A's seeds are in.
- **B and B64 throughput:** measured on the H100 now, before B s0 starts. A separate short note follows.
- **The Stage 1 verdict** (floored T, the unfloored verdict alongside, and the equal-compute control): after A s2 and the
  control, ≈ 2026-12-09 00:30.
