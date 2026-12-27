# Preregistration: Phase 0 Addendum (`P0.8`) — Non-Linear / Discontinuous Tokenization (`Track 3C · NL-Tok`)

- **Date:** 2026-12-27
- **Status:** Frozen BEFORE executing any `P0.8` tokenizer training or evaluation
- **Parent Blueprint:** [`docs/Adaptive_Compression_TwoClock_Blueprint.md`](../Adaptive_Compression_TwoClock_Blueprint.md) (Track 3C Addendum)
- **Hardware & Isolation:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `nice -n 10`, `<= 4` worker threads), **0 GPU-hours**, zero impact on running Spark GPU queue (`p1_s2_ctrl_d2p5B` / `phase1_local_spark.md`) and disk floor `>= 500 GB` free (`D-066`).

---

## 1. Scientific Questions & No-Fix vs. Fix Ablations

Track 3C asks whether relaxing the contiguous free-monoid concatenation assumption of BPE into **MDL-gated Skip-BPE** with non-linear decoding yields genuine net compression, lower held-out entropy, and better alignment with discontinuous linguistic/code structure—after isolating every confound identified in Blueprint guards `M24`–`M27`:

1. **Control Isolation (`M25`):** Always compare against **both** `B0` (standard regex byte-level BPE) **and** `B1-MW` (SuperBPE/BoundlessBPE-style two-stage contiguous cross-whitespace BPE) at **exact equal `V_total`** (counting every auxiliary token `</slot>`, `<GAP=k>` inside `V_total`). On Swedish (`SV`), additionally anchor against existing `swe_llm` `A_64k` vs. morphological `Bm_64k`.
2. **Delimiter Tax Ablation (`M24`, No-Fix vs. Fix #1):** Compare **`NL1-raw`** (naive arity-1 `[a □ b] … </slot>`, which suffers `−2 + 1 + 1 = 0` token-length savings on single-token pairs) directly against **`NL1-fixed`** (zero-delimiter fixed-child-arity `[a □_c b]` for `c ∈ {1, 2}` saving `−1` full LM step per match, plus `NL1-hybrid` adding variable `</slot>` for `c ≥ 3`).
3. **Inline Tag vs. Factored Dual-Head Ablation (`M24`/`M26`, No-Fix vs. Fix #2):** Using **collision-free relative open-slot indexing** (which supports arbitrarily crossing spans `A_1 … B_1 … A_2 … B_2` bijectively with zero collision risk), compare **`NL2a`** (inline `<GAP=k>` token in stream, paying `−2 + 1 + 1 = 0` step tax) against **`NL2b`** (factored conditional `(tok_id, gap_k)` predicted in one step, strictly charging conditional gap entropy `−log_2 P(k | tok)` in BPB).
4. **Early vs. Late Merge Onset Ablation (`M27`, No-Fix vs. Fix #4):** Compare **late-stage** Skip-BPE (enabling discontinuous competition at `0.80·V_total`, tailored for inter-word syntax) against **early-stage** Skip-BPE (enabling at `0.15·V_total` / `2k` base subwords, allowing intra-word Semitic root-template and Swedish double-definiteness patterns to form before contiguous BPE memorizes surface forms).
5. **Competition Policy Ablation:** Compare **Unified MDL competition** (contiguous cross-whitespace and discontinuous merges competing directly on net bits saved `ΔL_merge − H(gap | a, b)`) against **Quota-reserved discontinuous allocation** (`α ∈ {5%, 15%}` of `V_total`).

---

## 2. Five-Domain Typology Matrix & Data Splits

Strict document-hash disjoint `train / dev / test` splits (`~80% / 10% / 10%`, zero document overlap, `M13`), ~10–15 MB clean UTF-8 per domain (`< 200 MB` total disk):

| Domain | Text Source | Gold Linguistic / Structural Probe | Primary Discontinuous Phenomena |
|---|---|---|---|
| **English (`EN`)** | Local `/home/dianegative/swe_llm/data/tok_sample_v2/fineweb_edu.parquet` | `UD_en_ewt` test (`compound:prt`) + regex correlatives | Phrasal verbs (*pick … up*), *not only … but also*, quotes/parens |
| **Swedish (`SV`)** | Local `/home/dianegative/swe_llm/data/tok_sample_v2/fineweb2hq_swe.parquet` | `UD_sv_talbanken` test (`compound:prt`, double definiteness `det`+`Definite=Def`) | Split *partikelverb* (*tycker inte om*), double definiteness (*den stora röda bilen*), *varken … eller* |
| **German (`DE`)** | Local `/home/dianegative/swe_llm/data/tok_sample_v2/fineweb2hq_deu.parquet` | `UD_de_gsd` test (`compound:prt`, `aux`…verb *Satzklammer*) | Verbal brackets (*hat … gelesen*, *gibt … auf*) |
| **Arabic (`AR`)** | Streamed lightweight slice of `HuggingFaceFW/fineweb-2` (`arb_Arab`) | `UD_ar_padt` test (triliteral lemma/root-family sharing + word fertility) | Non-concatenative consonantal roots + vocalic templates |
| **Hebrew (`HE`)** | Streamed lightweight slice of `HuggingFaceFW/fineweb-2` (`heb_Hebr`) | `UD_he_htb` test (lemma/root-family sharing + word fertility) | Non-concatenative consonantal roots + prefix/infix templates |
| **Code & Markup (`Code`)** | Local Python source files + HTML/XML (`docs/*.html` + Python stdlib/repo + lightweight HF HTML/Python slice if needed) | AST / regex paired delimiters (`(...)`, `[...]`, `{...}`, `<tag>…</tag>`, `def …: … return`, `if …: … else:`) | Exact nested structural brackets & tags |

**Sweep Grid:**
- **Primary matrix:** All 6 domains × `V_total ∈ {8192, 32768}` × `W = 6` across `B0`, `B1-MW`, `NL1-raw`, `NL1-fixed`, `NL1-hybrid`, `NL2a`, `NL2b` (plus `early` vs. `late` onset on `SV`, `AR`, `HE`, `DE`).
- **Window & large-vocab sensitivity:** `W ∈ {3, 6, 12}` and `V_total = 65536` on `SV`, `DE`, `AR`, and bilingual `EN+SV` (50/50 byte-matched).

---

## 3. Exact Mathematical Definitions & Mandatory Metrics

1. **Exact Lossless Round-Trip (`100.00%` pass required):**
   - Assert `decode(encode(doc)) == doc` byte-for-byte on 100% of held-out test documents AND on synthetic adversarial edge cases (nested depth 5, crossing pairs `A1 B1 A2 B2`, multi-byte UTF-8, Arabic/Hebrew RTL, zero-width chars, empty strings).
2. **True Sequence Compression (`bytes / LM_step`):**
   - `B0`, `B1-MW`, `NL1-raw`, `NL1-fixed`, `NL1-hybrid`, `NL2a`: `total_utf8_bytes / total_emitted_tokens` (counting every `</slot>` and `<GAP=k>` token).
   - `NL2b`: `total_utf8_bytes / total_lm_steps` (1 step per `(tok, gap_k)` emission).
3. **Held-Out Empirical Code-Length (Unigram `H_1` & Smoothed Bigram `H_2`, in bits per raw UTF-8 byte):**
   - Fit empirical unigram and interpolated Kneser-Ney/Witten-Bell bigram probabilities strictly on `train` encoded stream; score cross-entropy on `test` encoded stream divided by exact test UTF-8 bytes.
   - For `NL2b`, add exact conditional gap cross-entropy `-log_2 P_train(k | tok)` (Laplace-smoothed over `k ∈ {0..W-1}`) for every arity-1 emission in `test`.
   - For `NL1-raw` / `NL1-hybrid` / `NL2a`, every `</slot>` and `<GAP=k>` token is natively scored in the stream's `H_1` and `H_2`.
4. **Vocabulary Utilization & Rényi Efficiency (`α = 2.5`):**
   - Fraction of `V_total` active on test, fraction of discontinuous vocabulary active on test, and Rényi efficiency `H_2.5(p) / log_2(|V_active|)`.
5. **Prompt-Boundary Split Audit (`PBP`, 2,000 random UTF-8 character-aligned cuts on test):**
   - `pbp_mismatch_rate`: fraction of prefix cuts `x[:p]` where `encode(x[:p])` differs from the tokens covering `x[:p]` in `encode(x)`.
   - `pbp_open_frame_rate`: fraction of prefix cuts landing strictly inside an open discontinuous pair `(i < cut < j)`.
   - `pbp_mean_rewrite_tokens`: mean number of prefix tokens rewritten when appending the suffix.
6. **Gold Discontinuous Capture Rate:**
   - On UD test sentences (`en_ewt`, `sv_talbanken`, `de_gsd`), fraction of gold discontinuous dependency pairs (`compound:prt` with surface distance `>= 2`; Swedish `det` + `Definite=Def` noun with `>= 1` intervening modifier; German `aux` + head verb with `>= 2` intervening tokens) where **both** surface elements are jointly captured by a single discontinuous token.
   - On `AR`/`HE` UD test sentences, word fertility (`LM_steps / word`) and same-lemma/root discontinuous token reuse across distinct surface inflections.
   - On `Code`, fraction of balanced delimiter/keyword pairs (`(...)`, `<tag>…</tag>`, `def …: … return`) captured by discontinuous tokens.

---

## 4. Preregistered GO / KILL Gate for Track 3C (`Tier C-NL` Spark `110M` & NAISS `280M × 6B`)

- **GO (Unlock Track 3C for `110M` Spark & `280M` NAISS):**
  1. `100.0%` byte-exact lossless round-trip across all 6 domains and unit tests;
  2. At least one fixed architecture (`NL1-fixed`, `NL1-hybrid`, or `NL2b`) strictly beats `B0` on `bytes / LM_step` **AND** strictly beats **both** `B0` and `B1-MW` on held-out smoothed bigram `H_2` (bits/byte, including all delimiter/gap bits) on **`>= 2` of `{SV, DE, AR, HE, Code}`** at `V = 32k` without regressing `EN` held-out `H_2` by `> 1.0%`;
  3. Clear positive discontinuous capture on `SV`/`DE`/`Code` (or fertility/root win on `AR`/`HE`) above `B1-MW`;
  4. `pbp_open_frame_rate <= 25%` (confirming mid-frame splits are bounded and tractable via `10–15%` stochastic derivation dropout).
- **CONDITIONAL / NARROW GO:** If wins hold **only** on high-discontinuity / small-vocab regimes (`V = 8k` or `AR`/`HE`/`Code`/`DE`) and are neutral on `32k` `EN`/`SV`, restrict Phase 1/2 GPU spend to those targeted domains + `V = 8k–32k` rather than general `EN` pretraining.
- **KILL:** If neither `NL1-fixed` nor `NL2b` can beat `B1-MW` on held-out `H_2` (bits/byte) on at least 2 domains even after fixing the `M24` delimiter tax and `M27` early-onset issue, publish the `P0.8` negative result (including the exact `-2+1+1=0` & MDL gap-entropy trade-off) and do not spend GPU hours on Track 3C.
