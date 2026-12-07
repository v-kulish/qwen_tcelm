# swe_llm integration, §1 (code): conflict log, regression, adapter, tooling audit

**Branch:** `swe`, from `e0-baseline` at d33a87e (the "current main"; this repository has no `main` branch).
**Brief:** `TASK_tcelm_swe_integration.md` §1, and the addendum of 2026-12-07.
**Owner (D-077):**
- every patch stays backward compatible with the TCELM experiments;
- DiVA and SAG may be used;
- only results go to GitHub.

## 1. The four swe_llm patches (written against `2cabdb9`)

| Commit | Patch | Applied | Conflicts and resolution |
|---|---|---|---|
| ffaccbc | `qwen_tcelm_dtype.patch` | cleanly | none |
| 9839022 | `qwen_tcelm_r3_docval_tokenizer.patch` | 3-way | `export_hf.export_state_dict` (below) |
| c3e1d86 | `qwen_tcelm_r4_metadata.patch` | 3-way | `ModelConfig`; trainer helpers (below) |
| cf99aab | `qwen_tcelm_r5_1b_config.patch` | cleanly | none (new configs; `bench --model-config`) |

**Patch 2, `export_state_dict`:**
- Since `2cabdb9`, D-058 had added `tcelm_extra.safetensors` (modules outside the HF layout: MTP head, H4 register,
  S1 output bias) and `hf_complete` (false for H4 / H6). The patch replaced the same lines with the tokenizer choice.
- **Resolution:** keep both. The tokenizer choice replaces only the SmolLM2 tokenizer save. Extras and `hf_complete`
  are written for every export.
- With `data.tokenizer` "" (every TCELM config), `tcelm_export.json` keeps exactly its old keys. Swe exports add
  `"tokenizer"`.
- docval's output gets a `"tokenizer"` key only for swe runs, so TCELM outputs keep their key set.

**Patch 3, the two conflicts:**
- **`ModelConfig`:** the metadata fields sit next to the H4 (`context_register`), H6 (`slow_heads`) and S1
  (`output_bias`) blocks added since `2cabdb9`. The conflict was only additive; both sides kept.
- **`trainer.py`:** `meta_ids_for` sits next to the dose controller's `ControlledSchedule` and `_group_sq_mb`. Both
  kept.
- Every other hunk applied as written:
  - the `init_from` missing-keys filter;
  - both forward calls (`meta_ids=meta_ids_for(...)`);
  - `evaluate` with `<set>` and `<set>_meta`;
  - the loader's `meta_ids`.

**Areas the brief named, checked against the patches:**
- **D-058** (export extras, `hf_complete`, the internal benchmark path): merged as above. The re-export of real
  H4 / H6 / S1 / S2 exports is byte-identical with the old code (§2).
- **The register (H4) and H6 modules:** no overlap with the patches. Their configs train bit-identically (§2).
- **Fetch tooling** (`e2_fetch.sh`, `pfetch.sh`): reads no tokens; unaffected.
- **TE readout** (`scripts/te_readout.py`): unchanged (token TE for same-tokenizer comparisons). The byte version is
  a new module (§4).
- **Per-position scripts** (`analysis/doc_bpb.py`, `scripts/sc_arm_compare.py`): token bins unchanged, byte bins
  added (§4).

**uint16 readers added since `2cabdb9`** (beyond what patch 1 covers):
- `analysis/extract.py` (probe token arrays) and `analysis/cross_model.py`: now use the stream dtype.
- `e7/pool.py` (E7's TCELM-only data) and the trainer's synthetic test stream: left as they are (TCELM data, small
  vocabularies).

## 2. Regression: backward compatibility with the TCELM experiments

`scripts/compat_check.py --old d33a87e` (result: `reports/swe/compat_d33a87e.json`).

**Training:**
- Every TCELM experiment line's own config at full model size, on synthetic data: baseline, LR sweep, E2 runs 1–7
  with the quarter-dose and seed variants, H3 R2-A, H4 and its control, H6, S1, S2.
- 4 deterministic steps each, run with the old and the new tcelm package from the same directory.
- **Pass = every logged value identical:** loss, grad norm, every diagnostic (160 keys per step), and the step-0
  parameter fingerprint.
- Attention runs on `sdpa_math`, because the varlen FlashAttention backward is not bitwise deterministic run to run.
  Checked: two runs of the same code differ at step 2 with it, and are identical with `sdpa_math`.
- **Result (first pass, 20 configs): all 20 identical.**

**Exports:** baseline s0 2.5B, H4 (register, `tcelm_extra`), H6 (slow heads), S1 (output bias), S2, re-exported from
their weights by both versions. **All 5 byte-identical.**

**Evaluation**, old vs new on the baseline s0 2.5B export:
- packed protocol (with and without frequency deciles and ECE);
- docval (200 documents);
- the HF benchmark path and the internal path (100 items per task);
- docval and the internal path on the H4 export.
- First pass: the HF path identical. The other jobs failed with both versions alike: the baseline branch's run
  directory on the Spark holds only its exports, so `--config` was missing in the check script.
- Fixed; the final pass runs on the final commit (§5).

**Tests:**
- The CPU suite: 149 passed, 3 xfailed.
- GPU tests (T8 resume, metadata bit-identity, export parity T7, the state analyses on 128k / 64k, E2 bit-identity):
  queued on the Spark; results in §5.

## 3. Tokenizer adapter (§1.3)

**What it is** (`src/tcelm/tokenizer.py`):
- `get_tokenizer("")` is TCELM's SmolLM2 tokenizer, loaded exactly as before.
- `get_tokenizer("swe:<name>")` wraps swe_llm's own offline encoder through `swellm.tokload.load` (from the swe_llm
  repository at the tag): `TokB` for B / B-cap, the case-marker wrapper for A-cap, the plain HF tokenizer for A.
  Decoding goes through `tokenizer.json`, with markers re-applied.
- `token_bytes()`: exact bytes per id; EOS and markers count 0.
- `hf_tokenizer()`: a `PreTrainedTokenizerFast` for lm-eval's HFLM whose `encode`, batched `__call__` and `decode` go
  through the swe encoder.

**Where it is used:**
- docval and hfval load it for swe tokenizer directories.
- `bench` and `bench-internal` hand it to HFLM for swe exports (`tcelm_export.json` names the tokenizer).
- Every TCELM export keeps the old code path.

**Check** on the first 10,000 val documents of each of the 6 release tokenizers (`scripts/swe_tokenizer_check.py` →
`tokenizer_check.json`):
- packed tokens = adapter encoding (docval's check);
- token bytes = `doc_nbytes`;
- HF wrapper `encode` = batched padded call = packed;
- `decode(encode(text))` = text.
- **All 6 pass.** Unit tests: `tests/test_swe_tooling.py`.

## 4. Tooling audit (§1.4)

| Item | Change | TCELM |
|---|---|---|
| TE across tokenizers | `src/tcelm/analysis/te_bytes.py`: byte-equivalent TE with a leave-one-out band. Bytes from the stream's `doc_meta.npz` `n_bytes`. Data parity checked on the real streams: A_128k and B_128k reach the same 11,327,726,317 bytes at the `screen_25` marker | `te_readout.py` unchanged |
| Per-position bpb | byte-position bins [0, 128), [128, 512), [512, 2,048), [2,048, end) next to the token bins; swe val dirs and exact bytes from the export's config | token bins and numbers unchanged |
| Vocabulary statistics | the stream's own `unigram_counts.npz` (`analysis/vocab.py`): eval frequency deciles, S-e (`SE_COUNTS`), the S1 fingerprint (`HS_COUNTS`). A swe run without counts raises an error | `data/unigram_counts.npz` as before |
| State analyses (N7, X2, X4, X5) | probe token arrays in the stream dtype. GPU test on 128k and 64k models with uint32 / uint16 val streams: states, running means, ridge dynamics, exact DeltaNet retention, influence by distance | unchanged |
| Benchmarks | `--num-fewshot`, `--include-path` for the Swedish task YAMLs | defaults = TCELM |
| docval bytes (swe_llm A2) | exact for swe | TCELM keeps its rule: over-counts by 0.06–0.07%, the same for every arm, verdict-neutral (`tcelm_docval_bytes_check.json`) |

**Not ported:** E1's core metrics (`analysis/core.py`: R6, frequency tables with 49,152 hard-coded), E4 and E7 data
paths. They are TCELM-specific; a swe version would be new analysis work.

## 5. Results pending (filled in when they finish)

- GPU tests at `swe` HEAD (queue job `swe_gpu_tests`), including **T8** (addendum §5).
- The four Spark smokes (§3.1).
- The final regression pass at the final commit (the eval part above).
- The Swedish benchmark path (§1.5).
