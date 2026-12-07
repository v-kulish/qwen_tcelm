# TCELM methods carried over to the swe_llm runs

**For:** the planning agent, the owner and swe_llm. The swe_llm models are trained, evaluated and analysed in this
repository (owner decision 2026-12-06). This note lists the TCELM methods those runs use, what changes for them, and
the lessons that cost TCELM time. The rules themselves live in `DECISIONS.md`, `docs/prereg/` and
`docs/agent_checklist.md`; this note points there.
**Code:** branch `swe`. Every swe option is off by default, and the TCELM code paths are unchanged
(`reports/swe/compat_*.json`).

---

## 1. Training protocol

**Model and optimizer** (`configs/model/tcelm_476m.yaml`, `configs/train/baseline.yaml`):
- 28 layers, `[GDN, GDN, GDN, GatedAttn] × 7`, d 1,024, tied embeddings.
- AdamW (β 0.9 / 0.95, wd 0.1 on 2-D weights only), grad clip 1.0, z-loss 1e-4.
- WSD schedule: warmup 500, constant peak LR 4e-3, then a 1−sqrt decay to 0 over the last 20%.
- Global batch 256 × 4,096 = 2^20 tokens per step; BF16 autocast with FP32 master weights.

The swe model configs (`configs/model/swe_{0p5b,1b}_v{128k,64k}.yaml`) change only the vocabulary and, for 1B, the
width. Parameter counts are tested.

**Decay branches** (`configs/train/branches/decay_2p5B.yaml`):
- A trunk runs at constant LR, and a checkpoint is kept at the branch point.
- A branch resumes from it with `decay_start` = the branch step and `total_steps` = the end. The decay is the final
  20% of the branch's total, so 2.0B → 2.5B for d2.5B.
- `run.branch_of` refuses to start a branch without its checkpoint.

**Swe screens** (addendum §2) use the same shape, scaled to the stream's `screen_25` marker:
- trunk to 0.8 × s25 steps, decay over the remaining 0.2 × s25;
- s25 differs by tokenizer (A_128k 2,364; B_128k 2,624; B_64k 2,724; A-cap 2,544; B-cap 2,816 steps).
- **Data parity is exact at the marker's token offset.** Checked on the real streams:
  - A_128k and B_128k have read the same 11,327,726,317 bytes there (`src/tcelm/analysis/te_bytes.py`).
  - At whole steps (the marker's `step`, rounded down), the two differ by about 1 MB, which is 0.01%.
  - Use the manifest's `step` as the branch end, and report the byte difference.

**Resumes and stops:**
- Stop with an absolute `train.stop_at_step`, never a relative one (D-052).
- A resume restores the LR schedule, the data position and the optimizer exactly. This is checked at each resume
  (the D-060 note), and T8 is the test (addendum §5; result in §8 below).
- The loader reads one global batch beyond `stop_at_step` (swe_llm review A4). The streams' 5% margin covers it.

**Deterministic data order:**
- Step s reads sequences s·G … (s+1)·G − 1 of the stream, in order (`BatchPlan`).
- So "documents seen" is a prefix of the frozen list, and the per-step batch hash is logged.
- Init seeds set the weights only. Seeds 1 and 2 of a noise floor change the init and keep the data order, as
  TCELM's baseline seeds did.

## 2. Evaluation protocols

| Protocol | What | Bytes | Where |
|---|---|---|---|
| **Packed** (in-training val, `internal`) | Validation stream packed like training, 4,096-token sequences across document boundaries | `doc_nbytes` (exact) | `trainer.evaluate`, `tcelm.eval.run internal` |
| **Per-document** (`docval`, the verdict protocol) | Each document is its own sequence from position 0, in 4,096-token windows. bpb = Σ NLL / ln 2 / bytes of the predicted tokens | Token byte table | `tcelm.eval.run docval` |
| **Benchmarks** | lm-eval multiple choice: the HF path, or the internal path (our forward through HFLM, D-058) | n/a | `bench`, `bench-internal` |

**The token byte table for swe runs:**
- Exact UTF-8 bytes per id from the tokenizer's byte-level vocabulary. EOS and the case markers count 0.
- docval checks the first 200 documents of each set: tokenization equals the packed tokens, and bytes equal
  `doc_nbytes`. It refuses to run otherwise.
- The adapter check passes on 10,000 val documents for each of the 6 release tokenizers
  (`reports/swe/tokenizer_check.json`).

**TCELM's own docval keeps its historical byte rule** (a token holding part of a multi-byte character counts as 3
bytes):
- On TCELM's sets it over-counts bytes by 0.060–0.069% (`val_fwe*`, `val_web_raw*`) and 0.016% (`val_cosmo_small`).
  Absolute docval bpb is low by the same fraction.
- Every TCELM arm and seed uses the same rule on the same documents, so differences, thresholds and verdicts are
  unaffected: a 0.002 bpb difference moves by about 1e-6.
- The packed protocol was always exact.
- Data: `reports/swe/tcelm_docval_bytes_check.json`.

**Thin subsets** (addendum §4): Nynorsk test, old Swedish (36 val / 15 test documents) and Gutenberg (val only).
- Report them with document-bootstrap CIs (`tcelm.analysis.doc_bpb.paired_delta`, 1,000 resamples) and never gate
  on them.
- Merge `dialogue` and `acad_hum` into `other` in the evaluation config.

## 3. Verdicts (D-057, adapted for swe)

**Single-seed screens:**
- One run per arm (seed-0 init, same data order), compared with the reference's seed mean.
- Δ = arm − reference mean, in per-document bpb (negative is better). For swe the primary metrics are frozen `val`
  overall and Swedish (addendum §2).
- **Equal-compute control** (planner's answers §5): under data parity an arm with more steps also gets more compute.
  - A s0's trunk is continued at constant LR to 0.8 × the arm's s25, then decayed to the arm's s25 step count.
  - B against A at equal documents is the verdict. B against this control (equal compute) is descriptive.
  - The same control is run for every Stage-2 arm whose step count differs from A's by more than 5%.
- **Candidate:** Δ ≤ −T on at least one primary metric and Δ < +T on the other.
- **Negative:** Δ ≥ +T on at least one primary metric, and not a candidate.
- **Neutral:** everything else, reported as "no effect at single-run resolution (±T)".

**Replication** (candidates only):
- Seeds 1 and 2 of the arm, plus its controls.
- Promote if the 3-seed mean beats the reference mean by more than T, all three seeds are below the reference mean,
  and the arm beats its controls by more than T.

**Threshold with a 3-seed reference** (planner's answers of 2026-12-07 §1, owner;
`docs/prereg/swe_stage1.md` amendment 1):
- **T_S = max(2 × SD_S of A's 3 seeds, 0.0011 bpb)** per primary metric.
  - The floor is TCELM's measured threshold at 2.5B tokens (2 × 0.00055).
  - An SD from 3 values is sometimes very small. Without the floor, a null arm would be a false candidate ≈ 11% of
    the time, against ≈ 3% with TCELM's 5-seed comparator.
- **Reported alongside:** A's SD next to TCELM's 0.00055, and the verdict without the floor (descriptive).
- **Correction of this note's first version:** TCELM's n = 3 rule, max(2 × SD, range), is not stricter. For three
  values the range is at most 2 × SD (ddof 1), so the two rules coincide.

**Also reported for every arm:**
- Δ against seed 0 on paired documents, with a bootstrap CI;
- the arm's place in the seed range;
- per-position bpb (§4);
- benchmarks as a no-regression check (§5).

## 4. Readouts (descriptive; they change no verdict)

**TE (token-equivalent)** (`scripts/te_readout.py`):
- TE = the reference's tokens needed to reach the arm's bpb ÷ the arm's tokens. The reference curve is the seed mean,
  linear in log tokens; first crossing.
- Comes with a leave-one-out seed band.
- **Same tokenizer only.**

**TE_bytes (byte-equivalent)** (`src/tcelm/analysis/te_bytes.py`):
- The same quantity in training bytes: the bytes the reference arm needs to reach the arm's bpb ÷ the arm's bytes.
- Bytes come from the stream's own `doc_meta.npz` `n_bytes`, linear inside the document being read.
- Valid across tokenizers because the val documents are shared (swe_llm D-054), so bpb is per byte of the same text.
- Tested on synthetic curves with a known shift.

**Per-position bpb** (`tcelm.analysis.doc_bpb sc`):
- Token-position bins [0, 32), [32, 128), [128, 512), [512, end).
- Byte-position bins [0, 128), [128, 512), [512, 2,048), [2,048, end), by the byte offset at which the predicted
  token starts. Use these to compare tokenizers at the same text position.
- Swe exports: `sc <id> <export> --sets val val_sv` takes the run's val dir and exact bytes.

**Paired documents:**
- `paired_delta`: per-document totals, bootstrap CI.
- Late-bloomer criteria for memory arms: A-track amendment of 2026-12-05.

**Vocabulary statistics** (S-e, frequency deciles, output-bias priors) come from the stream's own
`unigram_counts.npz` (`src/tcelm/analysis/vocab.py`). A swe run without one is an error, never a silent fallback to
TCELM's counts.

**State analyses** (N7, X2, X4, X5):
- Vocabulary-independent. Tested on 128k and 64k models with uint32 / uint16 val streams
  (`tests/test_swe_tooling.py`).
- Probe token arrays keep the stream's dtype.
- The E1 framework around them (probe sets from TCELM's val sources, the PCA transforms in `configs/e1.yaml`) is
  TCELM-specific. A swe probe set would be new work.

## 5. Benchmarks

**Two paths** (D-058):
- **HF:** the export in transformers.
- **Internal:** our forward behind lm-eval's HFLM. Use it for any export whose forward HF cannot reproduce
  (`hf_complete: false`).
- Request building, encoding and scoring are lm-eval's in both.

**Validation:**
- On 200 items per task, 6 of 8 TCELM tasks agreed within 1 item. WinoGrande differed by 4 (near-ties).
- On full sets the 5-seed means agreed within a fraction of a seed SD.
- **Never compare across paths:** an arm on the internal path is compared with the reference recomputed on the
  internal path.

**Swe exports:**
- They carry the stream's `tokenizer.json`. `tcelm_export.json` names the tokenizer, and both paths then hand HFLM
  the adapter, so TokB / case-marker encodings equal training.
- The Swedish task set (`src/tcelm/eval/swe_bench/`) is built from the public upstream sources swe_llm used for
  decontamination (EuroEval's own repositories are private).
- Validate the path on Stage 1's A export before any comparison uses it (addendum §4).

**The no-regression rule** (D-066, `scripts/bench_flag.py`):
- swe default: the HF path with float32 log-likelihood sums (`--softmax-dtype float32`); A's seeds and the arms are
  compared within that path only (planner's answers §2).
- Per task, z = (arm − reference mean) / SD; z < −2 is a regression.
- Also report each task as t on n − 1 degrees of freedom with its one-sided p, and state the number of task × arm
  comparisons. With 3 A seeds that is 2 df, not TCELM's 4.
- A mean-based flag across tasks. Benchmarks are a flag, not a gate.

## 6. Seed bands and single-run cautions (learned in TCELM)

- **Single-layer exceedances are weak evidence** (D-074). With 5 seeds, a sixth model falls outside their [min, max]
  about one time in three per layer. With 3 seeds it is one time in two. Report patterns across layers.
- **Compare checkpoints within the same LR phase** (D-074, X1). The decay raises the document-context share and
  lowers the lookahead gain, so a stable checkpoint against a decayed one confounds the two.
- **Circuit placement is fragile** (S1, S2). Small init changes moved seed 0's layer-12 induction head. Circuit
  comparisons need a seed band.
- **A step-0 check on 8 sequences is noisier than a 2% tolerance** (S2). It did not predict even the sign of the
  full-batch gradient-norm difference. Use the full first batch.
- **Read gaps in token (or byte) terms.** A shrinking bpb gap across stages is not catching up (TE amendment).

## 7. Operations

**Spark:**
- One GPU job at a time, across projects: `scripts/memguard.sh` holds `~/.spark_gpu.lock`.
- A job starts only with ≥ 45 GB free for 3 minutes, and is killed below 20 GB available.
- Never `pkill -f` with a pattern from your own command line.
- Never edit a running script or queue file in place.

**H100 VM:**
- A watchdog fetches records before any stop and restarts a stopped VM whose job is not done.
- An abort watcher reads only the new log bytes and stops watchdog → job → VM on a preregistered rule
  (`scripts/hs_abort_watch.py`).
- Sync code only from a clean tree (D-072); the run records `dirty`.
- Pull exports in parallel chunks with sha256 checks (`scripts/pfetch.sh`).

**Before deleting anything on the VM:**
- `scripts/vm_export_check.sh` confirms that every export has a byte-identical Spark copy and that nothing refers to
  the paths.
- Each deletion needs the owner's approval.

**Code changes:**
- `scripts/compat_check.py --old <rev>` runs every TCELM experiment line's config (baseline, E2 H1–H3 and controls,
  H4, H6, S1, S2, LR sweep) for 4 deterministic steps with the old and new code, and compares every logged value.
- It also re-exports real exports, and compares the packed, docval and both benchmark paths.
- Attention runs on `sdpa_math` there, because the varlen FlashAttention backward is not bitwise deterministic run to
  run.

**Data never goes into git** (the repository is public).
- Streams, the bundle, SAG, DiVA material, benchmark items and weights stay on the Spark and the private cloud
  filesystem.
- Only code, configs, checksums and results are committed (owner, 2026-12-07).

## 8. Status of the reference issues swe_llm raised (addendum §5)

| Issue | Status at `swe` HEAD |
|---|---|
| T8 resume test failing at `2cabdb9` (`KeyError: 'loss'`) | see `reports/swe/integration_notes.md` (run on the GPU after the regression check) |
| Exports ship SmolLM2's tokenizer | fixed for swe runs (`data.tokenizer`); TCELM exports unchanged by design |
| docval counts a partial-UTF-8 token as 3 bytes | fixed for swe runs (exact table); TCELM keeps its rule, effect 0.06% and verdict-neutral (§2) |
| uint16 hard-coded in readers | dtype from `stream_meta.json` (patch 1) and in the analysis token arrays |
| `verify` with relative train dirs | falls back to `<manifest dir>/<train.dir>` (patch 1) |
