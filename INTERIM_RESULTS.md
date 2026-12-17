# Interim results (2026-12-15)

**Status:** interim. This file collects the results so far in one place. It adds no new analysis: every number is
quoted from the report or decision cited next to it, and where a summary and a primary report differ, the primary
report wins.

| Line | State | Primary record |
|---|---|---|
| TCELM intervention program (E0–E7, A-track, head-start screens) | **final**, closed at this scale (tag `tcelm-interventions-2026-12`) | [`reports/TCELM_results_2026-12.md`](reports/TCELM_results_2026-12.md) |
| swe_llm tokenizer screens (Stage 1, B64, Bm) | **in progress**: Stage 1 and two extra screens done; Stage 2/3 not started | `reports/planner_report_2026-12-09_stage1_verdict.md`, `..._B64_s0.md`, `reports/planner_report_2026-12-10_Bm_s0.md` |
| Runs hosted for the Prelude project (X-d0, Part C Stage 1) | **done**; Part C ended at its first gate | `DECISIONS.md` D-093 to D-100 |

Terms used throughout:
- **bpb** is bits per UTF-8 byte of held-out text, so lower is better.
- **docval** means each document is scored from its first token.
- **TE** (token-equivalent) is the baseline data an arm's loss is worth, divided by the data the arm read. TE > 1
  means the arm is ahead.
- **Δ** is arm minus baseline mean, in bpb.

---

## 0. At a glance

1. **TCELM baseline.** A 476.7M-parameter hybrid model (21 Gated DeltaNet layers and 7 gated-attention layers, Qwen3.5
   layout) was trained from scratch: 5 seeds to 2.5B tokens, 3 to 5B and 1 to 10B. Its seed noise is small (SD 0.00055
   bpb on `val_fwe_clean`). Twice that is the bar every intervention had to clear.
2. **No TCELM intervention beat the baseline at 2.5B tokens.** Seven training arms were screened: three
   future-state losses, a context register, slow DeltaNet heads and two initialization head starts. Two were
   negative, three neutral, and two head starts did not qualify. Two analysis gates failed as well: contextual
   displacement (E4) and energy reranking (E7).
3. **Descriptive findings replicate across 7 models in two external families.** The late-layer state has a slow
   document component, but it is a minority of the variance. Lookahead beyond a running mean is one token deep.
   Gated DeltaNet memory is limited by overwriting, not by decay.
4. **swe_llm Stage 1.** The morphology-aware tokenizer B_128k beats byte-level BPE A_128k at equal documents:
   −0.0031 bpb on `val` and −0.0029 on `val_sv`, against thresholds of 0.0028 / 0.0031. That makes B a *candidate*
   under the registered rule, with one B seed against three A seeds. At equal compute, A is clearly ahead: B needs
   11% more steps for the same documents, and A continued to B's step count is 0.010–0.011 bpb better than B.
5. **The two extra screens.** B_64k lies between A and B_128k. Bm_128k is *neutral* (+0.0002 / +0.0001). Metrics of
   morphological alignment order the three B-family tokenizers the same way as their bpb gains; token overhead does
   not.
6. **Prelude Part C (latent plans), Stage 1.** All five C1 runs trained and evaluated. Gate G0 failed: the best learned
   posterior at ≤ 128 bits (R128) gained 3.22% (Swedish) and 2.14% (English), against the 6% / 3% the gate required.
   By the preregistration, Part C stops after C1.
7. **Compute.** About 248 H100 GPU-hours in all (§4).

---

## 1. TCELM intervention program (final)

Full report: [`reports/TCELM_results_2026-12.md`](reports/TCELM_results_2026-12.md). Index of the detailed reports:
[`reports/README.md`](reports/README.md).

### 1.1 Baseline (E0)

- **Model:** 476,720,592 parameters, 28 layers `[Gated DeltaNet × 3, gated attention] × 7`, d = 1,024, the SmolLM2
  tokenizer (49,152 tokens) with tied embeddings.
- **Data:** FineWeb-Edu-dedup (85%) and Cosmopedia-v2 (15%), 10.5B tokens.
- **Recipe:** AdamW, a WSD schedule, 2^20-token batches, peak LR 4e-3 (from a 4-point sweep).

| Scale | Seeds | `val_fwe_clean` bpb | `val_web_raw` bpb | Benchmark mean (8 tasks, 0-shot) |
|---|---|---|---|---|
| 2.5B (decayed) | 5 | 0.8776 (SD 0.0005) | 0.9187 (SD 0.0007) | 0.463 |
| 5B (decayed) | 3 | 0.8407 (SD 0.0003) | 0.8819 (SD 0.0005) | 0.490 |
| 10B | 1 (seed 0) | 0.8129 | 0.8542 | 0.506 |

**Noise floor:** T = 2 × the 5-seed SD at 2.5B, which is 0.00110 (`val_fwe_clean`) and 0.00130 (`val_web_raw`) bpb.
Source: `reports/E0_baseline.md` §3, `reports/E0_tables.md`.

### 1.2 Interventions at 2.5B tokens (one seed each, judged against the 5-seed band)

| Arm | What it changed | Δ `val_fwe_clean` (× T) | Verdict |
|---|---|---|---|
| H1 (E2) | future-state auxiliary loss, multi-horizon | +0.00305 (2.8) | negative |
| H2 (E2) | the same target at a quarter of the dose | +0.00089 (0.8) | neutral |
| H3 (E2) | residual (lookahead) target with a dose controller | +0.00070 (0.6) | neutral, flagged (ran at ≈ 26% of the intended dose) |
| H4 (A-1) | context register: 6 EMAs written into layer 15 | −0.00020 (−0.19) | neutral (used, but redundant) |
| H5 (A-3) | conv mixer in layers 1–3 | — | not run (its pre-check failed at 10B) |
| H6 (A-2) | protected slow DeltaNet heads | +0.00230 (2.1) | negative, and not a valid test (protection failed in 16 of 42 heads) |
| S1 (HS-2) | log-unigram output bias at init | trunk only, TE 0.979 at 1B tokens | does not qualify (the head start lasted ≈ 75 steps) |
| S2 (HS-13) | mimetic attention init | trunk only, TE 1.003 at 1B tokens | does not qualify |

Source: `reports/TCELM_results_2026-12.md` §3.0; `reports/E2_final.md`; `reports/h4_a1/h4_note.md`;
`reports/h6_a2/h6_note.md`; `reports/headstart/notes.md`.

### 1.3 Analyses of the baseline

| Analysis | Result | Report |
|---|---|---|
| E1 geometry, A1 two timescales | The slow document component rises with depth and reaches 0.18–0.24 of the whitened variance at the last layer, in 7 models. The residual is fast and less Markov than the state. | `reports/E1_geometry.md`, `reports/A1_two_timescale.md` |
| Lookahead | Beyond a running mean of the past, future states are linearly predictable only at k = 1. | `reports/A1_two_timescale.md` §5.6 |
| DeltaNet memory | Overwriting, not decay, sets the memory span, in ours and in two Qwen3.5 models. | `reports/A1_two_timescale.md` §5.5 |
| EJ dynamics | Lag-1 dynamics are mostly symmetric ("gradient-like") in whitened coordinates. | `reports/EJ_baseline_verdict.md` |
| X1, SmolLM2 across training | Lookahead gain and influence distance grow with model size at equal tokens, not with tokens (252B → 3T). | `reports/X1_note.md` |
| E4 contextual displacement | **G4 fails.** Displacement is not better organized than the state itself; syntax is much worse (−0.133). | `reports/E4_displacement.md` |
| E7 energy reranking | **G6 fails.** The energy head detects machine text; it is not a consistency checker. | `reports/E7_phaseB.md` |
| R1 blind head-reading study | Not started (parked); the truth set is sealed and not in git. | `docs/prereg/R1.md` |

---

## 2. swe_llm tokenizer screens (branch `swe`)

**Question:** does a morphology-aware tokenizer give a better Swedish model than byte-level BPE when both models have
read the same documents?

**Setup:**
- **Model:** a 0.5B model at 128k vocabulary, 557,460,944 parameters with tied embeddings (`swe_0p5b_v128k`; the
  64k arm uses the same body).
- **Recipe:** TCELM's.
- **Schedule:** a trunk at constant LR to 0.8 × the screen end, then a 1−sqrt decay branch to the screen end.
- **Data:** the `swe-data-v1` release. Every arm reads the same documents, 11,327,726,317 bytes, to within one step.
  The step counts differ only because the tokenizers differ.

**Verdict rule** (prereg `docs/prereg/swe_stage1.md`, amendment 1):
- The metric is docval bpb on `val` (the whole held-out set) and `val_sv` (its Swedish part).
- T_S = max(2 × SD of A's three seeds, 0.0011): 0.00275 on `val` and 0.00312 on `val_sv`.

| Arm | Tokenizer | Steps | Docval `val` | Docval `val_sv` | Δ `val` | Δ `val_sv` | Verdict |
|---|---|---|---|---|---|---|---|
| A s0 / s1 / s2 | A_128k, byte-level BPE | 2,364 | 1.00275 / 1.00009 / 1.00202 | 0.97879 / 0.97568 / 0.97754 | — | — | reference (mean 1.00162 / 0.97734; SD 0.00138 / 0.00156) |
| B128 s0 | B_128k, morphology-aware | 2,624 | 0.99853 | 0.97448 | **−0.00309** | **−0.00286** | **candidate** (below all three A seeds on both sets) |
| B64 s0 | B_64k, the same approach at 64k | 2,724 | 1.00029 | 0.97517 | −0.00133 | −0.00217 | would not be a candidate (orientation only; Stage 2's rule is not registered) |
| Bm128 s0 | Bm_128k, swe_llm's second morphology-aware 128k tokenizer | 2,390 | 1.00184 | 0.97742 | +0.00022 | +0.00008 | **neutral** (registered, `docs/prereg/swe_Bm.md`) |
| Control | A s0's trunk continued to 2,624 steps on B's schedule | 2,624 | 0.98818 | 0.96332 | −0.01344 | −0.01402 | descriptive: equal compute with B |

Source: `reports/swe/bm/results.json`; D-088, D-089, D-094.

**How strong is B128's result?** With one B seed against three A seeds, B's distance from A's mean is t = −1.94
(`val`) and −1.59 (`val_sv`) on 2 df, two-sided p ≈ 0.19 / 0.25 (descriptive). B s1 was put on hold by the owner.

### 2.1 Byte-equivalent TE at the decayed endpoint

TE here uses the control as A's point with 11% more data. Each value is the mean over the three A seeds as reference.

| Arm | `val_small` | `val` | `val_sv` | Training time (h) |
|---|---|---|---|---|
| B128 | 1.021 | 1.022 | 1.020 | 8.43 |
| B64 | 1.005 | 1.010 | 1.015 | 8.07 |
| Bm | 0.996 | 0.998 | 1.000 | — |
| A (per seed) | — | — | — | 7.57 |

B128's gain at equal documents is worth about 2% more of A's data, but B128 needs about 11% more compute for the same
documents. On the trunk (constant LR), B128's TE reads 1.06–1.20, against A's own leave-one-out band of 0.97–1.08.

### 2.2 By language (docval Δ against mean A; A's SD in brackets)

| Set | B128 | B64 | Bm |
|---|---|---|---|
| Swedish (0.0016) | −0.0029 | −0.0022 | +0.0001 |
| Danish (0.0008) | −0.0029 | +0.0026 | +0.0025 |
| Bokmål (0.0008) | **−0.0109** | −0.0063 | −0.0063 |
| Nynorsk (0.0017) | −0.0067 | **−0.0126** | −0.0020 |
| Icelandic (0.0052) | −0.0060 | −0.0039 | −0.0021 |
| German (0.0011) | −0.0065 | +0.0012 | −0.0036 |
| English (0.0010) | −0.0012 | +0.0058 | +0.0037 |
| Old Swedish (0.0020) | +0.0020 | −0.0017 | +0.0065 |

Source: `reports/swe/bm/results.json`. The genre breakdown (web, news, blog/forum, admin/legal, reference, academic,
fiction) is in the same file and in `reports/planner_report_2026-12-09_stage1_verdict.md`.

### 2.3 Benchmarks and minimal pairs

**Benchmarks** (the swe benchmark suite at k = 0 and k = 5): no regression for any arm under the registered rule
(z < −3, and z < −3.65 for Bm).
- Lowest z: B128 −1.08, B64 −1.61, Bm −1.61.
- Core means against A:

  | Arm | k = 0 | k = 5 |
  |---|---|---|
  | B128 | +0.0057 | +0.0061 |
  | B64 | −0.0037 | +0.0055 |
  | Bm | +0.0050 | +0.0023 |

- At this scale the benchmarks do not resolve bpb gaps of this size. The control, with 11% more training and −0.0146
  bpb, moved the core means by only −0.001 / +0.007.
- B's clearest single gain, SweSAT synonyms, also holds against the control.

**Gated minimal-pair accuracy** (prereg amendment 3, descriptive):

| | A s0 / s1 / s2 | Control | B128 | B64 | Bm |
|---|---|---|---|---|---|
| swe_blimp | 0.848 / 0.855 / 0.833 | 0.851 | 0.859 | 0.865 | 0.849 |
| DaLAJ pairs | 0.902 / 0.902 / 0.901 | 0.905 | 0.912 | 0.905 | 0.908 |

The registered swe_blimp scoring has a token-prefix artifact: B_128k splits agreement endings, which gives 123 pairs
that B cannot win. Under that scoring B reads 0.791, against A's 0.816–0.830. On non-prefix pairs A and B are equal.

### 2.4 Diagnostics

- **Morphological alignment:** rare-stem visibility and boundary precision order B128 > B64 > Bm, as Δbpb does.
  Token overhead does not predict Δbpb. Bm makes rare stems visible about half as often as B
  (`reports/swe/tokenizer_metric_validation.md`).
- **Robustness to perturbed text** (`reports/swe/tok_robustness.md` §4):
  - old spelling costs every B-family arm 0.006–0.009 bpb more than A;
  - under 3% OCR noise, B128 and Bm pay about 0.011 extra and B64 nothing extra;
  - split compounds cost the B family less than A;
  - the CPU damage metric does not predict the bit cost.
- **Rare tokens:** tokens seen fewer than 1,000 times carry under 1% of the bytes, and the B family models them better
  than A. Bm's gap to B128 comes from tokens seen at least 1,000 times.
- **Training noise:**
  - A's seed SD is 2–4 × TCELM's;
  - the swe runs spike 4–7 × as often, and their grad-norm p99 is 2.5–3 × TCELM's;
  - the only setting that differs is the 128k tied embedding, which suggests the LR may be high for it (untested);
  - in 10 of A's 12 shared spike batches, one public-domain Swedish piece of 141k–230k tokens holds 19–35% of the
    batch loss, spread over the whole piece (`reports/swe/spike_sources.md` §6);
  - B64, at about half the embedding size, spikes within A's and B128's range (48 spikes in 1,679 trunk steps), so
    vocabulary size alone does not explain the noise.
- **Engineering checks:**
  - backward compatibility with the TCELM code (`scripts/compat_check.py`): 32 of 32 comparisons identical;
  - export logits against the training forward: cosine ≥ 0.99998;
  - the evaluation harness, tagged `swe-harness-v1`, reproduces scores item for item.

### 2.5 Open

- **Stage 2** on the H100 waits for the owner.
- **B128 s1** is on hold (owner, "Not now").
- **After Bm:** Bm s1 or a write-up that closes the tokenizer study (owner).
- **Stage 3** (a full 10B run) selects at equal documents, so the Stage-1 verdict stands despite the equal-compute
  control.

---

## 3. Runs hosted for the Prelude project

The Prelude 9B study is a separate project, with its own repository and preregistrations. Its X-d0 and Part C steps
ran on this repository's H100 queue.
- **Code:** pinned bundles, each sha256-checked.
- **Model:** `openeurollm/prelude-base`, checked against the hub's sha256.
- **What is kept here:** results only; Prelude's data and weights are not in this repository.

### 3.1 X-d0: FuRA fine-tune of `prelude-base` (arms A, B, C)

- **Steps passed:** LR pilot, three arms, merges, evaluations.
- **Dev loss:** arm A 1.871, arm B 1.872, arm C 1.869 (split depth 27).
- **Merge checks on the larger sample:** `bits_rel_diff` 1.9e-4 (A), 2.1e-5 (C) and 2.3e-4 (B), all passing.
- **Compute:** ≈ 20.5 of 30 H100-h.
- **Source:** D-093 to D-097. The analysis is in the Prelude project.

### 3.2 Part C, Stage 1 (latent plans), C1

**What C1 does:**
- A writer model is conditioned on a latent plan.
- The plan comes either from an oracle (e5 embeddings, or the true state) or from a learned posterior at a target rate
  of 8, 32 or 128 bits.
- Each run trains 3,125 steps at the registered sizes (25,000 examples per language).
- **Metric:** the relative gain in bits per test boundary over a writer with no plan. n = 1,196 (sv) / 1,209 (en).

| Run | sv gain | en gain | Rate (bits, sv / en) |
|---|---|---|---|
| e5 oracle | 1.76% | 1.07% | — |
| state oracle | 6.05% | 4.26% | — |
| R8 | 0.29% | 0.12% | 7.9 / 6.8 |
| R32 | 1.70% | 1.14% | 29.2 / 32.4 |
| R128 | 3.22% | 2.14% | 130 / 136 |

- **Gate G0 fails.** It required the best learned posterior at ≤ 128 bits to gain ≥ 6% (sv) or ≥ 3% (en); the best,
  R128, gained 3.22% / 2.14%.
- **Part C stops after C1, as preregistered.** There is no C2. The owner ended Part C on 2026-12-15.
- **Other observations:**
  - in all three rate runs the KL collapsed early (β started at 1 with no warm-up) and recovered as the rate
    controller lowered β;
  - R32's IWAE bounds with the standard prior are below the no-plan writer (−5.6% sv / −3.7% en at k = 64).
- **Compute:** ≈ 27.9 of 40 H100-h, with five preemptions, all resumed from the last 100-step checkpoint.
- **Source:** D-098, D-099, D-100.

---

## 4. Compute ledger (one preemptible H100, Nebius)

| Line | GPU-h | Source |
|---|---|---|
| TCELM baseline: LR sweep, seed 0 to 10B with branches, seeds 1–4 | ≈ 96 | `reports/TCELM_results_2026-12.md` §1.5 |
| TCELM interventions: E2 (pilot, H1–H3), A-track (H4, H6), head starts (S1, S2) | ≈ 49 | the same |
| swe Stage 1: A × 3, B128, the control, evaluations | ≈ 35 (costed estimate) | D-080, D-081 |
| swe B64 s0 | ≈ 9 | D-089 |
| swe evening task: D-085 checks, Bm s0, post jobs, restarts | ≈ 11.0 of 13 | D-094, D-095 |
| Prelude X-d0 | ≈ 20.5 of 30 | D-097 |
| Prelude Part C Stage 1 (setup and C1) | ≈ 27.9 of 40 | D-099 |
| **Total** | **≈ 248** | |

The DGX Spark (GB10) ran the smaller jobs, mainly evaluations, analyses and CPU work. Those hours are not counted.

---

## 5. Where things stand

**Compute and storage:**
- The H100 (`tcelm-a`) is stopped, and nothing is queued.
- **Kept on the VM's shared filesystem until the owner decides** (deleting any of it needs the owner):
  - Bm's six rolling checkpoints (≈ 37 GiB);
  - X-d0's merged models and checkpoints;
  - Part C's saved cores (13.2 GiB), its five checkpoints (≈ 0.9 GB each) and its state files.

**Owner decisions still open:**
- swe Stage 2;
- Bm s1, or a write-up that closes the tokenizer study;
- the deletions listed above.

**What is published:** only results go to GitHub. Training data, model weights and per-item benchmark outputs stay
local (`.gitignore`; D-077).
