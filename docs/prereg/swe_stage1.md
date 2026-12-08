# Preregistration: swe Stage 1 (A × 3 seeds + B), the morphology-aware tokenizer at equal documents

**Status:** committed before any Stage-1 run starts. Changes go in as dated amendments below.
**Sources:**
- `TASK_tcelm_swe_integration.md` §4;
- the addendum of 2026-12-07 (§2 screen protocol, §3 Stage 1 pre-approved once §1's regression and the smokes pass,
  §4 evaluation);
- D-057 (single-seed policy);
- `docs/methods_for_swe_llm.md`.

**Data:** the release `swe-data-v1`; streams verified with `sha256sum -c` on the VM before use (D-079).

## 1. Question

Does tokenizer B (morphology-aware, B_128k) give a better model than tokenizer A (byte-level BPE, A_128k) when both
have read the same documents? Model: 0.5B at 128k vocabulary (`configs/model/swe_0p5b_v128k.yaml`). Everything except
the tokenizer and its stream is identical.

## 2. Runs

Order on the H100: A s0 → B s0 → A s1 → A s2. Each run is one trunk plus one decay branch.

| Run | Config | Init seed | Trunk to (0.8 × s25) | Decay branch to (s25) |
|---|---|---|---|---|
| A s0 | `configs/train/swe/A128.yaml` + `screen_d25_A128.yaml` | 0 | step 1,891 | step 2,364 |
| B s0 | `configs/train/swe/B128.yaml` + `screen_d25_B128.yaml` | 0 | step 2,099 | step 2,624 |
| A s1, A s2 | as A s0, with `train.init_seed=1` / `2` | 1 / 2 | 1,891 | 2,364 |

**Schedule:**
- TCELM's baseline recipe: warmup 500, peak LR 4e-3, global batch 2^20 tokens.
- The trunk runs at constant LR and keeps its step-0.8 × s25 checkpoint as a milestone, for reuse by a full 10B run
  (Stage 3).
- The branch decays 1−sqrt to 0 and ends at the stream's `screen_25` marker step.

**Data parity:**
- Both streams order the same documents.
- At the marker's token offset, A and B have read the same 11,327,726,317 bytes. At the whole-step ends used here
  (2,364 for A, 2,624 for B), the difference is about 1 MB (0.01%), which is reported.
- No SAG: SAG rows start after 80% of the stream.
- No metadata (`model.metadata` false).
- Seeds 1–2 change only the init; the data order is the same.

**In-training validation:** `val_small` every 250 steps. Its curve feeds the byte-equivalent TE.

**Exports:** at each branch end (decayed). The export carries the stream's tokenizer.

## 3. Primary metrics and verdict

**Primary metrics:**
- Per-document bpb (docval, `tcelm.eval.run docval`) of the decayed export, on the frozen `val` (overall) and `val_sv`
  (Swedish). Full sets.
- Exact token bytes from the stream's tokenizer. docval's tokenizer check must pass on the first 200 documents of each
  set.

**Comparator:** A's 3-seed mean at its screen end. Δ = B − mean(A); negative is better.

**Threshold:** T_S = 2 × SD_S, the sample SD (ddof 1) of A's 3 seeds on set S, as the plan states.
- **Open point for the planner (flagged in `docs/methods_for_swe_llm.md` §3):** TCELM's preregistered rule for 3
  seeds was T_S = max(2 × SD_S, range of the 3 seeds), because an SD from 3 values is very uncertain.
- If the planner amends this before B's verdict is computed, the amendment applies. Either way, both thresholds are
  reported.

**Verdict (D-057):**
- **Candidate:** Δ ≤ −T on at least one primary set and Δ < +T on the other.
- **Negative:** Δ ≥ +T on at least one set, and not a candidate.
- **Neutral:** otherwise ("no effect at single-run resolution, ±T").

**Also reported:**
- Δ vs A s0 on paired documents, with a document-bootstrap CI (1,000 resamples);
- B's place in A's seed range.

## 4. Descriptive readouts (no verdict)

**Bpb breakdowns:**
- Per-language bpb: `val_{sv,da,nb,nn,is,de,en}`.
- Old Swedish (`val_sv_old`, 36 documents) and Nynorsk: document-bootstrap CIs; never gated.
- Per-genre bpb, with `dialogue` and `acad_hum` merged into `other`.

**Byte-equivalent TE** (`tcelm.analysis.te_bytes`):
- B's `val_small` trunk curve against A's 3-seed mean, with A's leave-one-out band.
- Bytes from each stream's own `doc_meta.npz`.

**Byte-position bpb** (`tcelm.analysis.doc_bpb sc <id> <export> --sets val val_sv`), next to the token-position bins.

**Undertrained-token use:**
- The share of `val` target tokens whose training count up to the screen end is below 100, from the stream's own
  counts up to step s25.
- The bpb on those tokens, per tokenizer.

**Benchmarks:**
- The Swedish task set (`src/tcelm/eval/swe_bench/`): zero- and 5-shot log-likelihood.
- HF path. If HF and internal paths disagree on the A s0 export, the internal path is used.
- Validated on A s0's export before any comparison (addendum §4).
- No-regression rule: z < −2 per task against A's seeds; t on 2 df with one-sided p; the comparison count is stated.

**Throughput:** tokens/s and bytes/s per arm.

## 5. Budget and stopping

**Measured on the H100** (`configs/train/swe/tput_*`, 2026-12-07):
- 0.5B @ 128k: 91,150 tokens/s, 11.5 s/step.
- A screen ≈ 2,364 × 11.5 s ≈ 7.6 h.
- B screen ≈ 2,624 steps ≈ 8.4 h (B's own throughput run confirms this before B starts).
- **Stage 1 ≈ 31 h of training plus ≈ 2 h of evaluation**, against the planner's estimate of ≈ 34 h plus evals.

**Stop and report if:**
- any training loss is non-finite;
- a stream fails its checksum;
- docval's tokenizer check fails.

## 6. Amendments

### Amendment 1 (2026-12-07 15:40; planner's answers `TASK_answers_2026-12-07_swe.md` §1, §2, §5; owner). Committed before any decayed Stage-1 eval exists.

**§3 threshold, replaced:**
- **T_S = max(2 × SD_S, 0.0011 bpb)**, with SD_S the sample SD (ddof 1) of A's 3 seeds on primary set S.
- The floor is TCELM's measured threshold at 2.5B tokens (2 × 0.00055) for a near-identical model, schedule and
  protocol.
- **The floored verdict decides.**
- **Reported alongside:** A's 3-seed SD next to TCELM's 0.00055, and the verdict without the floor (descriptive).
- **Correction:** the "open point" in §3 is void. For 3 values the range never exceeds 2 × SD, so TCELM's
  max(2 × SD, range) equals 2 × SD.

**§4 benchmarks, replaced:**
- The HF path is the default (every swe export is HF-complete), with float32 log-likelihood sums
  (`--softmax-dtype float32`).
- A's seeds and the arms are compared within that path only.
- The internal path is a cross-check, not a fallback.

**New run: the equal-compute control (descriptive), queued after A s2:**
- A s0's trunk resumed from its step-1,891 checkpoint (optimizer state included). It runs at constant LR to step
  2,099 (0.8 × B's s25) as `swe_A128_s0_ec`.
- Then a decay branch to step 2,624 (B's s25 step count) as `swe_A128_s0_ec_d`
  (`configs/train/swe/screen_d_ec_A128.yaml`).
- Evaluated exactly like the screens.
- Cost: 733 steps ≈ 2.3 GPU-h; Stage 1 ≈ 35 GPU-h.
- **Report:** B against A at **equal documents** (primary, the verdict) and at **equal compute** (this control,
  descriptive). This control reads A's documents beyond `screen_25`.

**Trunk checkpoints:** the queue's prune step (`scripts/p6_prune.sh`) deletes only rolling checkpoints. Every run's
0.8 × s25 stop checkpoint is a milestone (`update == stop_at` in the trainer) and is kept with its optimizer state.
Stage 3 and this control continue from it.

### Amendment 2 (2026-12-08 12:37; planner's answers `TASK_answers_2026-12-08_noon.md` §B1, §B3; owner). Committed before any of A s1's benchmark output exists.

**State at commit:**
- A s0 and B s0 are evaluated, docval and benchmarks.
- A s1 is in its decay branch; it has no export yet.
- Nothing below has been computed on any run.

#### §4 benchmarks, label-word tasks

- **Definition, applied mechanically to `data/swe_bench/<task>/test.jsonl`:** a task is a label-word task when every
  item has the same fixed list of choice strings.
- **That gives six tasks:**

  | Task | Fixed choices |
  |---|---|
  | argumentation | för / emot / ingetdera |
  | DaLAJ | ja / nej |
  | ScaLA | ja / nej |
  | SweNLI | ja / kanske / nej |
  | SweRec | positiv / neutral / negativ |
  | SweWiC | ja / nej |

  - All other tasks have item-specific choices; Winogrande uses partial scoring.
- **Label-word tasks are gated at k = 5 only.** Their k = 0 results are reported, flagged, and never gated.
- **Optional, descriptive:** a calibrated k = 0 score for the label-word tasks. It uses contextual calibration (Zhao et
  al., 2021) or PMI against a content-free prompt (Holtzman et al., 2021), at one extra scoring pass per label.

#### §4 the no-regression rule, replaced

The registered per-task rule (z < −2 against A's 3 seeds, t on 2 df) would flag ≈ 4.5 of 40 cells for an arm
identical to A. The replacement pools the noise across tasks and uses a strict per-cell threshold.

1. **Gated cells:**
   - every task at k = 5 (20);
   - the 14 non-label tasks at k = 0.
   - That is 34 cells. From Stage 2, swe_blimp adds one zero-shot cell (below).
2. **Noise per k:** φ_k = max(1, mean over that k's gated tasks of s²_t ÷ [p̄_t(1 − p̄_t)/n_t]).
   - s²_t is the sample variance (ddof 1) of A's 3 seeds on task t.
   - p̄_t is their mean; n_t is the number of items.
3. **Per cell:** SE_t = √(φ_k · p̄_t(1 − p̄_t)/n_t · (1 + 1/3)) and z = (arm − p̄_t) / SE_t. **A cell regresses if
   z < −3.**
4. **Primary metric per task:** as in `src/tcelm/eval/swe_bench/__init__.py`. HF path, float32 sums, as amendment 1.
5. **Reported, descriptive:** the core-18 mean at k = 5, and at k = 0 without the label-word tasks. Each has its
   pooled SE: √(φ_k (1 + 1/3) Σ_t p̄_t(1 − p̄_t)/n_t) / m.
6. **Required check:** once A s2's benchmarks are in, the false-alarm rate of this rule is simulated with A's actual
   per-task spread, and reported next to the rule's result for B.
   - The simulation draws an arm identical to A: per-seed true accuracies with A's excess seed variance, then binomial
     items.
   - It counts P(any cell flags) over the 34 cells, from ≥ 10,000 draws.
   - The planner's calibration: 0.04–0.10 for seed noise 0–2 × binomial; 0.18 for noise varying from 0 to 2.5 × across
     tasks.

#### §4 per-item outputs

- **From A s1 on,** every benchmark run saves per-item log-likelihoods and correctness next to its aggregate JSON.
- **A s0's and B s0's benchmarks are re-run with per-item output** when the Spark is idle, below Stage 1's own jobs.
  The aggregates must reproduce exactly.
- **Use:** paired, descriptive comparisons. Not part of any rule.

#### §4 swe_blimp, Swedish minimal pairs (descriptive in Stage 1; gated from Stage 2)

- **Data:** the Swedish Benchmark of Linguistic Minimal Pairs (Sjons, Heinat & Kurfali, LREC 2026): 25 phenomena × 100
  pairs.
  - Evaluation only, gitignored like the other benchmark data. The license is recorded when the data is fetched.
  - An 8-gram overlap check against the training streams is reported.
- **Primary score:** per pair, the summed log-probability of each full sentence, in float32.
  - Both arms score with the same context prefix: the end-of-document token their streams use between documents.
  - Every token of the sentence is scored.
  - A pair is correct when the well-formed sentence has the higher sum.
  - The per-token mean is not used, because it changes with how each tokenizer splits the differing word.
- **Secondary:** the per-byte mean, for the three resumption phenomena.
- **Read:**
  - overall accuracy;
  - two category means: (i) agreement and definiteness, (ii) word order and dependencies;
  - single phenomena, descriptive only.
  - RESUMPTION2 and EMBEDDED V3 OBJ. are reported separately and never read for differences between arms.
- **Stage 1:** all five exports, descriptive.
- **From Stage 2:** one gated zero-shot cell under the pooled rule.
- **Also, if our copies hold the original sentence for each erroneous one:** minimal-pair versions of DaLAJ and ScaLA,
  scored the same way, descriptive.

#### §2 the equal-compute control: the queued version runs

- **The planner's preferred control is "A-replay":** same documents, same steps.
  - It needs a new loader option, and a code sync to the VM while Stage 1 runs.
  - It also needs a change to the control's queue lines. The VM's queue reads its file once, so that means restarting
    the job service.
  - The planner's condition was that the running queue not be touched. So it does not run.
- **The control runs as queued** (amendment 1): A s0's trunk continued 1,891 → 2,099, decayed to 2,624.
  - It reads ≈ 11% new documents beyond `screen_25` instead of repeats.
  - It is reported as the proxy for "same documents, same steps": "how much of B's gain is extra updates".
  - If it matches B within T, the report flags it and the owner decides about Stage 3 (D-083).
- **The planner's prediction,** written before the control is read and not part of any verdict:
  - B − A_control on `val_small` is about +0.003 to +0.010; the control matches or passes B.
  - Level would not surprise; B ahead by ≥ T would.

*Data note (2026-12-08 12:45), before any minimal-pair output:*
- **swe_blimp:** `swe_blimp_v1.csv` was fetched from `github.com/itsup/swe_blimp` (owner approved; sha256 c0eb7dc4…f287).
  - The repository has no licence file; its README asks only for the citation.
  - The file holds 2,600 pairs in 26 phenomena × 100, not the paper's 25 × 100.
  - Category (i), agreement and definiteness, has 10 phenomena: double definiteness and the article- and
    adjective-noun agreement sets.
  - Category (ii) has the other 16. Without RESUMPTION 2 and EMBEDDED V3 OBJ., the read overall score covers 24
    phenomena (2,400 pairs).
- **DaLAJ pairs:** 2,054, from the Superlim DaLAJ-GED test file: each erroneous sentence with its error span replaced by
  the correction.
  - For insertions, the inserted word gets its spaces, and inserted punctuation attaches to the word on its left.
- **ScaLA pairs:** not built. Our copy holds the corrupted sentences without the originals, which would need UD
  Swedish-Talbanken.
- **Code:** `src/tcelm/eval/minimal_pairs.py`.

*Post-hoc note (2026-12-08 14:55), after B s0's swe_blimp output was read: a token-prefix artifact in the registered
scoring.*
- **The registered scoring sums the sentence's own tokens, with no end term.** When one sentence's tokens are a prefix
  of the other's, the prefix always has the higher sum.
  - B_128k splits agreement endings into their own tokens ("stolt | a" against "stolt"). So in 123 swe_blimp pairs the
    ill-formed sentence is a token prefix of the well-formed one, and B cannot win them; A_128k has 6.
  - Pairs in the other direction are won by construction: 241 for B (145 in the read set), 99 for A (3 in the read
    set).
  - On the pairs where neither sentence is a prefix of the other, A s0 and B s0 score the same: 0.823 and 0.822 (read
    set).
  - B's model assigns the agreement ending ≈ 0.98 probability in the examples checked, which the registered score
    cannot see.
- **DaLAJ pairs:** 27 pairs (a missing final punctuation mark) are prefix pairs for both tokenizers alike.
- **Descriptive, alongside the registered number:** re-scoring with the end-of-document token appended and scored
  (`--end eos`, the probability of the complete sentence), and with "." then the end token (`--end period`).
- **For Stage 2's gated swe_blimp cell, the scoring needs the planner's decision before any Stage-2 output.** The
  proposal is `--end eos`. The registered Stage-1 scoring is not changed here.

*Addition to the post-hoc note (2026-12-08 18:40; planner's answers `TASK_answers_2026-12-08_eve.md` §1):* the
registered scoring (summed log-probability with no end term) was the planner's specification (noon answers §B3d).

### Amendment 3 (2026-12-08 18:40; planner's answers `TASK_answers_2026-12-08_eve.md` §3a, §3b; owner). Committed before any of A s2's benchmark or minimal-pair output exists.

**State at commit:**
- A s2 is in its trunk (step ≈ 1,300 of 1,891). It has no export and no benchmark output.
- A s0's, A s1's and B s0's benchmarks and minimal pairs are evaluated and have been read.

#### §4 the no-regression rule: two noise pools

- **Decided after B s0's benchmark output had been read,** on the structure of A's seed noise only.
  - With A's two seeds at k = 5, the label-word tasks' between-seed variance is 3–8.5 × binomial: the seeds shift their
    label priors.
  - The other tasks have a median of 0.22 × binomial.
  - A single pool makes the label cells too strict and the others too lenient.
- **The rule:** φ is estimated separately for the label-word tasks (amendment 2's six) and for the other tasks. Each is
  floored at 1.
  - At k = 0 only the other tasks are gated, so only their pool is used.
  - At k = 5 both pools are used.
  - Each cell's SE uses its own pool's φ. The core-18 mean's SE is √((1 + 1/3) Σ_t φ_pool(t) p̄_t(1 − p̄_t)/n_t) / m.
  - Everything else is amendment 2's: the SE formula, z < −3, the 34 cells, the core-18 means.
- **Stage 1 reports both rules,** each with its false-alarm simulation from A's three seeds:
  - the registered single-pool rule (amendment 2);
  - the two-pool rule.
- **From Stage 2 on, the two-pool rule is the rule.**
- **Code:** `scripts/swe_bench_rule.py` computes both; tests in `tests/test_swe_bench_rule.py`.

#### §4 swe_blimp and DaLAJ pairs: the gated scoring from Stage 2

- **The context:** the fixed sentence **"Här är en mening."** at the document start, replacing the lone EOS. A lone EOS
  at position 0 never occurs in training.
  - The sentence is scored after the context and one space: tokens(context + " " + sentence).
  - The context's own tokens must be a prefix of that encoding. This was checked on every swe_blimp and DaLAJ-pair
    sentence for A_128k, B_128k, B_64k, Acap_128k and Bcap_128k: no exception.
  - Only the target sentence's tokens and its ending are scored.
  - The same text is used for every tokenizer.
- **The ending:**
  - "." is added to both sentences of a pair only if neither ends with final punctuation (. ! ?).
  - Then the end-of-document token is appended and scored.
  - For DaLAJ pairs whose correction is the final punctuation, the "." stays where it belongs, and the end token
    removes the prefix artifact.
- **Unchanged:** the read set (RESUMPTION 2 and EMBEDDED V3 OBJ. reported apart), the categories, float32 log-softmax
  summed in float64.
- **Command:** `python -m tcelm.eval.minimal_pairs --end pair --prefix "Här är en mening."`. The defaults (`--end none`,
  no `--prefix`) remain the registered Stage-1 scoring. Their token ids are identical to the registered construction
  for all 27,924 scored strings under A_128k and B_128k.
- **Before Stage 2:**
  - all five Stage-1 exports are re-scored with it;
  - A's three seeds under it are Stage 2's comparator;
  - the Stage-1 report gives B's numbers under all four scorings (registered, end token, "." + end token, gated),
    descriptively.
