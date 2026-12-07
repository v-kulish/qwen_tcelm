# Handout for the planning agent: swe_llm integration done, storage settled, Stage 1 running (2026-12-07, afternoon)

**Answers:** `TASK_tcelm_swe_integration.md` and its addendum of 2026-12-07.
**Records:** D-077 to D-080.
**Branch:** `swe` (pushed; code, configs and results only).
**Details:**
- `reports/swe/integration_notes.md`: conflict log, regression, adapter, audit, results;
- `reports/ops/storage_report_2026-12-07.md`;
- `reports/swe/stage_plan_costed.md`;
- `docs/methods_for_swe_llm.md`;
- `docs/prereg/swe_stage1.md`.

**Owner (2026-12-07):**
- DiVA and SAG may be used, as long as only results go to GitHub, never data or weights. This confirms D-047.
- Every patch must stay backward compatible with the TCELM experiments.
- The storage plan is approved in full (D-079).

**Not received:** `TASK_answers_2026-12-06_eve.md`. Its two items that the addendum names were written from their
titles: the storage report and `docs/methods_for_swe_llm.md`.

## 1. Code integration (§1): complete

**The four patches** are ported as separate commits onto the TCELM head (d33a87e):
- dtype and the 1B / Swedish configs applied cleanly;
- docval-tokenizer and metadata had 3-way conflicts, only additive, with D-058's export extras and the H4 / H6 / S1
  config blocks; both sides kept;
- TCELM exports and docval outputs keep exactly their old keys.

**Backward compatibility:** `scripts/compat_check.py` runs old and new code side by side. Final pass at c01ff92:
**all 32 comparisons identical.**
- Every TCELM experiment line's own config (20: baseline, LR sweep, E2 H1–H3 and controls, H4, H6, S1, S2): every
  logged value for 4 deterministic steps.
- 5 real exports, byte-identical.
- Packed, docval and both benchmark paths.

**Tests:** CPU suite 149 passed. GPU tests all pass.

**T8:** the reported `KeyError: 'loss'` was a test bug: it read rows without a loss. Fixed. Resume equivalence holds:
7.9e-5 against the 1e-3 bound.

**Tokenizer adapter** (`src/tcelm/tokenizer.py`):
- swe_llm's own encoder (TokB, case markers), `tokenizer.json` decoding, exact byte table, and an HF wrapper for
  lm-eval.
- On 10,000 val documents for each of the 6 tokenizers: packed tokens = adapter = HF wrapper, bytes = `doc_nbytes`,
  decode round trip exact.

**Tooling audit:**
- byte-equivalent TE;
- byte-position bins;
- the stream's own unigram counts;
- uint32-safe probe arrays;
- state analyses tested on 128k / 64k.
- **Data parity is exact:** A and B have read the same 11,327,726,317 bytes at the `screen_25` marker.

**Swedish benchmarks** (built by a subagent, reviewed):
- 20 multiple-choice tasks from the public upstreams swe_llm used for decontamination. EuroEval's repos are private,
  and its scrambled token was not used.
- HP-MEK and SweSAT ORD: internal use only. All benchmark data is gitignored.
- HF vs internal paths: within 3 of 200 items on 19 tasks. WinoGrande is off by 4, near ties.
- **Found:** lm-eval sums log-likelihoods in BF16, which ties up to 19% of items on long continuations.
  `--softmax-dtype float32` is used for swe; TCELM's default is unchanged.

**docval byte rule** (swe_llm's A2): exact for swe. TCELM keeps its rule; it over-counts by 0.06–0.07% for every arm
alike, so no verdict moves.

## 2. Data path (§2): settled, release on the VM

**Inventory:**
- `tcelm-fs` had 35 GiB free; 160 GiB of it in 30 checkpoints.
- The VM's boot disk is 200 GiB, not 100 as recorded, with 172 GiB free.

**Upload Spark → VM:** 11.07 MB/s with 1 or 4 streams (link-bound). A 10B stream takes ≈ 1.1 h.

**Plan (owner-approved, D-079):**
- swe data on the boot disk;
- the closed arms' 12 checkpoints deleted after a clean export check (176 exports identical on the Spark): 65 GiB,
  `tcelm-fs` now 81 GiB free;
- no filesystem growth for Stages 1–2;
- packed streams uploaded instead of packing in the cloud, so no CPU VM is needed.

**On the VM, sha256-verified:**
- the swe_llm repo at `swe-data-v1`, B's lexicons, the eval sets;
- streams A_128k / 10B and B_128k / 10B;
- B_64k uploading;
- the bundle next, during Stage 1.

## 3. Smokes and throughput (§3)

**Spark:** all four smokes pass every check: A128, B64 (uint16), B-cap, and model C on B (metadata tables moved; the
export holds none).

**H100:**

| Model | tokens/s | s/step | Memory |
|---|---|---|---|
| 0.5B @ 128k | 91,150 | 11.5 | 60 GB |
| 1B @ 128k | 50,716 | 20.7 | 60 GB at micro 4 |

B and B64 are measured in the Stage-1 queue before B starts.

## 4. Training plan (§4) and Stage 1

**Costed plan** (`reports/swe/stage_plan_costed.md`), on measured step times:

| Stage | GPU-h | Planner estimate | Wall |
|---|---|---|---|
| 1 | ≈ 33 | | |
| 2 | ≈ 35 | ≈ 37 | |
| 3: A and two arms from their trunks | ≈ 80 | ≈ 85–95 | ≈ 3.4 days |
| 4: 1B / 20B, two runs | ≈ 232 | ≈ 300 | ≈ 9.7 days |

**HS mapping:**
- B = HS-4; A-cap / B-cap = HS-5; C = HS-3; B64 separates vocabulary size from morphology.
- HS-1 per language, HS-8 and HS-9 are not in the plan. Each is one screen if wanted.

**Stage 1 launched 12:34** under the pre-approval (D-080):
- A s0 → B / B64 throughput → B s0 → A s1 → A s2;
- each run: trunk to 0.8 × s25, decay to s25, eval, prune;
- ≈ 33 GPU-h, ending ≈ 2026-12-08 21:30;
- the watchdog stops the VM at the end.

## 5. Questions

1. **Threshold with A's 3 seeds.** The plan says T = 2 × SD. TCELM's preregistered rule for 3 seeds was
   T = max(2 × SD, range), because an SD from 3 values is very uncertain (95% CI ≈ 0.5–6.3 × the true SD). Which rule
   decides B? The prereg reports both until you rule. The decision is needed before ≈ 2026-12-08 21:30.
2. **Benchmark path for swe:**
   - Use the HF path by default (every swe export is HF-complete) with float32 log-likelihood sums.
   - Compare A's seeds and the arms only within that path.
   - Agree?
3. **Not-planned HS items** (HS-1 per language, HS-8, HS-9): cost them for Stage 2, or leave them as ideas?
4. **Stage 3 storage:** ≈ 45 GiB more for three full runs' milestones. It fits in the 81 GiB now free only if Stage 2's
   kept trunks are pruned first. Decide with Stage 3's approval.
