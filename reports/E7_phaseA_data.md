# E7 phase A: data report (2026-12-04)

The pre-registration (`docs/prereg/E7.md`) requires this report before phase B.
- **Numbers:** `reports/E7_phaseA_metrics.json`, from `scripts/e7_phaseA_report.py`.
- **Examples:** `reports/E7_phaseA_examples.md` (5 test contexts × every type).
- **Code:** `tcelm.e7.pool` and `tcelm.e7.candidates`. Decisions: D-047, D-048.

## 1. Fresh context pool

**Sources:** two smollm-corpus parquet files never selected into training. Both were checked absent from
`data/manifest.json`:
- `fineweb-edu-dedup train-00000`;
- `cosmopedia-v2 train-00000`.

They are tokenized like the training data, and documents with ≥ 512 tokens are kept (only the first 512 are used).

**13-gram filter** against the full 10.5B-token training stream: a document is dropped if more than 10% of its
13-grams occur in training.

| Source | Documents ≥ 512 tokens | Dropped (> 10% overlap) | Kept | Mean overlap of kept |
|---|---|---|---|---|
| FineWeb-Edu | 40,375 | 6,161 (15.3%) | 34,214 | 1.2% |
| Cosmopedia | 7,125 | 848 (11.9%) | 6,277 | 2.8% |

**Splits:** document-disjoint, one context per document, in the training mix (85 / 15).

| Split | Size | FineWeb-Edu / Cosmopedia |
|---|---|---|
| train | 30,000 | 25,500 / 4,500 |
| val | 3,000 | 2,550 / 450 |
| test | 5,000 | 4,250 / 750 |
| OOD test | 2,000 | `val_web_raw` documents (newer crawl), from 14,968 with ≥ 512 tokens and ≤ 10% overlap |

## 2. Candidates

Each candidate is a 16-token block (tokens 256–271) after a 256-token context.

| Type | Construction | Count (train / val / test / OOD) |
|---|---|---|
| gold | the true block | 30,000 / 3,000 / 5,000 / 2,000 |
| T1 random | the same position in a random other document of the split | all contexts |
| T2 in-batch similar | the gold block of the context whose hashed bag of tokens is most similar to this context's last 32 tokens | all |
| T3 similar document | the nearest document by mean layer-24 state (`s0_10B_d`) | all but **2** |
| T4 proposal samples | 8 × `s0_10B_d`, T = 1, top-p 0.95, exactly 16 tokens | 8 per context, minus samples identical to the gold |
| T5 wrong place | tokens 456–471 of the same document | all |
| T6 swap | the gold with one number, or one non-initial capitalized word, swapped for another from the same document | 18,845 of 40,000 contexts (47%) |
| held-out generator | 4 × `s1_5B_d` samples, test only, never used in training | 20,000 |

- **T3:** 2 blocks identical to their gold (near-duplicate documents in the pool) were excluded.
- **T4:** samples identical to their gold were dropped and counted: 8 (val), 19 (test), 12 (OOD).

**Checks (all pass):**
- no remaining negative equals its gold;
- every T6 changes exactly one token;
- every block is exactly 16 tokens;
- splits are document-disjoint;
- the 13-gram filter is applied.

**Deferred negative types** (the TASK's blueprint list):
- wrong-question answers, which need QA data;
- partially supported claims, which need annotation;
- adversarial candidates, which need the E8 machinery;
- labeled alternative valid continuations, which need paraphrase generation or annotation.

## 3. Proposal log-probability (V0) per type

Sum of log p over the 16 tokens under `s0_10B_d`, given the context. "Above gold" = the share of a type's candidates
whose log p exceeds their own gold's.

| Type | val mean | val median | test mean | test median | above gold (test) | OOD mean | above gold (OOD) |
|---|---|---|---|---|---|---|---|
| gold | −39.8 | −39.3 | −40.1 | −40.0 | — | −43.2 | — |
| T4 proposal samples | −37.5 | −37.5 | −37.4 | −37.4 | **57.5%** | −40.5 | **57.3%** |
| held-out generator | — | — | −43.2 | −42.9 | **41.5%** | — | — |
| T6 swap | −52.4 | −52.3 | −52.5 | −52.5 | 5.6% | −55.7 | 6.8% |
| T5 wrong place | −70.5 | −70.1 | −70.5 | −70.2 | 5.7% | −69.9 | 8.1% |
| T3 similar document | −78.3 | −77.6 | −78.6 | −78.1 | 2.6% | −80.8 | 3.8% |
| T2 in-batch similar | −79.8 | −79.0 | −80.1 | −79.3 | 2.7% | −80.0 | 6.4% |
| T1 random | −91.9 | −91.5 | −92.9 | −92.4 | 0.8% | −91.5 | 2.3% |

**Reading:**
- **The proposal model prefers its own samples to the truth.** 57% of T4 samples score above their gold, so V0 is
  worse than chance on T4. That is expected for samples drawn at T = 1 from the scorer itself; these are the hard
  negatives E7 is built around.
- **Held-out samples are nearly as hard:** 41.5% of `s1_5B_d`'s samples outscore the gold under `s0_10B_d`. This is
  the G6 transfer set (ii).
- **T6 is the second hard set:** one swapped token costs ≈ 12 nats on average, but 5.6% of T6 blocks still score
  above the gold. G6 (i) asks whether V2 beats V0 and V1 on these two-way pairs.
- **Easy types:** T1–T3 and T5 sit 30–50 nats below the gold. V0 rarely ranks them first (1–8%).
- **OOD:** gold log p drops by ≈ 3 nats on the newer crawl, and the above-gold shares rise slightly (T5 8.1%, T2
  6.4%).

## 4. Phase B readiness

- **Code ready:** `tcelm.e7.energy` (V1 / V2 with the N11 features, scoring, reranking proxy, G6 metrics). Its tests
  pass, including the GPU test (frozen layers stay frozen, the original model is untouched).
- **Two fixes made during phase A:**
  - the candidate build now excludes and counts gold-identical negatives;
  - the stages load their arrays once. Re-reading arrays had pushed the test log-prob job past the Spark's memory
    floor.
- **Scheduling (master plan v2 §5):** phase B runs after N7–N10 on the Spark.
