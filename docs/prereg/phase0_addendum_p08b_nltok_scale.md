# Preregistration: Phase 0 Addendum B (`P0.8b`) — Track 3C (`NL-Tok`) High-Vocab (`32k–512k`), Careful Gap Limits & Scope/Data-Informed Merge Heuristics

- **Date:** 2026-12-27
- **Status:** Frozen BEFORE executing any `P0.8b` tokenizer training or evaluation
- **Parent Documents:**
  - [`docs/Adaptive_Compression_TwoClock_Blueprint.md`](../Adaptive_Compression_TwoClock_Blueprint.md) (Track 3C Addendum — Re-scoped from `P0.8` v1)
  - [`docs/prereg/phase0_addendum_p08_nltok.md`](phase0_addendum_p08_nltok.md) (`P0.8` v1 unconstrained baseline, 169 CPU runs)
- **Hardware & Isolation:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `nice -n 10`, `<= 4` worker threads), **0 GPU-hours**, zero impact on active Spark GPU queue (`phase1_local_spark.md`). All live caches and checkpoints live strictly under gitignored `data/p08b_nltok/` so `git status` remains 100% clean (`dirty: false`) for `launch_guard`.

---

## 1. Why `P0.8` v1 Was Premature as a Final `KILL` for Natural-Language Track 3C

`P0.8` v1 (`169` CPU runs, `100.0%` lossless round-trip) validated `M24` (the `-2+1+1=0` delimiter tax) and showed that `NL1-fixed` / `NL2b` beat both `B0` and `B1-MW` on `bytes/LM-step` on **6/6 domains** and on unigram `H_1` on **5/6 domains** (winning every metric on `Code`). However, post-hoc error analysis exposed **three structural flaws** in `P0.8` v1 that prevented a fair test on natural language:

1. **Small-Corpus `V^2` Bigram Sparsity Bias:** On `8 MB` train splits, even **contiguous `B1-MW` (SuperBPE)** *lost* to `B0` on absolute-discounted count bigram `H_2` across `EN` (`+0.0080` bpb), `SV` (`+0.0079`), `DE` (`+0.0066`), and `EN+SV 64k` (`+0.0300`), despite SuperBPE improving real neural LLM perplexity in prior literature (Liu et al., 2025). Count-based bigrams at `8 MB` penalize multi-word and discontinuous vocabularies whenever rarer tokens split bigram counts.
2. **Sub-Scale Vocabulary Regime (`V <= 64k`):** At `V = 32k`, contiguous subwords and high-frequency multi-word phrases consume almost the entire budget, leaving discontinuous frames to fight for scraps. At **modern frontier vocabulary scales (`128k`, `256k`, `512k`)** with SuperBPE-style capped base vocabs (`onset = cap64k` vs `late`), contiguous merges hit diminishing returns earlier and far more budget opens up for genuinely compositional discontinuous frames (`[a □ b]`).
3. **Unguided Cross-Sentence & Stopword-Noise Merges:** `P0.8` v1 allowed Skip-BPE merges to span freely across sentence endings and commas, learning cross-sentence junk (`['.' □_1 ' har']`, `['. The' □ ' is']`, `[',' □ ',']`) and raw-frequency low-PMI stopword pairs (`[' the' □ ' of']`, `PMI ≈ 2.2`). Recent pretraining & tokenization research shows that respecting **explicit or data-informed phrase/sentence boundaries** improves structural learning and pretraining efficiency (*Think in Sentences* `xseg` [Liu et al., ACL]; *Thought Gestalt* [arXiv:2512.25026]; Dyck/parenthesized structural warmups [Hu et al., 2025; Jiang et al., 2026]; context-aware *CoBPE* [Reif, Kaplan & Schwartz, COLM Oct 2026]).

---

## 2. Three New Data-Informed Mechanisms Tested in `P0.8b`

All mechanisms preserve **100.0% deterministic byte-exact bijection** with zero decoder changes (verified in `tests/test_nltok.py`, 18/18 PASS):

1. **Deterministic Scope Walls (`scope_mode`):** Partition `c_ids` at deterministic wall tokens (`scope_wall_ids`) and encode each scope independently, guaranteeing **`0.0%` open frames across sentence/clause walls** (`pbp_clause_open_frame_rate == 0.0`):
   - `doc` — unconstrained document scope (`P0.8` v1 baseline);
   - `punct_clause` — hard sentence/clause walls (`".!?;\n\r"` for prose, `"\n\r;"` for `Code`);
   - `phrase_punct` — explicit clause & phrase punctuation walls (`".!?;:,\n\r"` — mimicking explicit sentence/phrase bracketing while preserving balanced `()`, `[]`, `""`);
   - `entropy_clause` — unsupervised data-informed **bidirectional branching-entropy walls**: computes exact `min(H_left(t), H_right(t))` over adjacent corpus bigrams (excluding mid-word continuation subwords and matched brackets so determiners like `' the'` / `' den'` / `' det'` and suffixes are never walled off), unioning top high-branching clause/phrase separators (up to `top_mass_frac = 6%` corpus mass) with hard `.!?;\n\r` walls.
2. **Data-Informed Merge Quality Guards:**
   - **PMI Gate (`min_pmi ∈ {0.0, 2.0, 3.5}` bits):** Rejects incidental high-frequency stopword co-occurrences (`[' the' □ ' of']`, `PMI ≈ 2.2`) while selecting true grammatical/idiomatic discontinuous frames (`[' as' □ ' as']`, `[' på' □ ' sätt']`, `[' har' □ 'at']`, `[' at' □ ' time']`, `PMI >= 3.5`).
   - **Balanced-Delimiter Guard (`ban_punct_pairs = True`):** Rejects unbalanced punctuation-only pairs (`[',' □ ',']`, `['.' □ ',']`) while preserving matched balanced delimiters (`()`, `[]`, `{}`, `""`, `“”`, `„“`, `<>`).
   - **Careful Gap Limits:** Sweeps both **`NL1-fixed` child-arity sets** (`fixed_gaps ∈ {(1,), (1,2), (1,2,3,4)}`) and **`NL2b` window × conditional gap-entropy caps** (`W ∈ {2, 4, 6}` × `max_gap_entropy ∈ {None, 1.0, 1.5}` bits) so only tight, predictable discontinuous frames are admitted.
3. **Scaled Corpora + Modern Adaptive-Backoff Code-Length Evaluators:**
   - **10× larger training corpora** from existing local parquets (zero downloading):
     - `SV` (`fineweb2hq_swe.parquet`): **`80 MB` train / `4 MB` test** (document-hash disjoint, `M13`)
     - `EN` (`fineweb_edu.parquet`): **`80 MB` train / `4 MB` test**
     - `DE` (`fineweb2hq_deu.parquet`): **`48 MB` train / `3 MB` test**
     - `Code` (local Python + HTML/XML): **`16 MB` train / `2 MB` test**
   - **Four exact Shannon code-length metrics** (all strictly charging `</slot>`, `<GAP=k>`, and `NL2b`'s conditional gap entropy `-log_2 P(k | tok)` on the FULL train split):
     - `h1_total_bpb` (unigram MDL),
     - `h2_total_bpb` (Abs-Discount `D=0.75`, matching `P0.8` v1),
     - `h2_wb_total_bpb` (**Witten-Bell** adaptive backoff),
     - `h2_kn_total_bpb` (**Kneser-Ney** continuation-probability backoff — primary CPU proxy).

---

## 3. Experimental Grids (CPU-Only, ~1–2.5 hours total, 0 GPU-h)

### Grid 1 — Large-Vocab Scaling (`V_total ∈ {32768, 131072, 262144, 524288}` on `SV` & `EN`)
Compare at every vocabulary size (`min_count = 3`):
- `B0` (standard regex byte-level BPE)
- `B1-MW` (`onset = cap64k`, SuperBPE-style fixed base at `<= 64k` so cross-whitespace capacity scales with `V`)
- `B1-MW` (`onset = late`, `0.80·V` base — isolates `cap64k` vs `late` onset at `128k` & `256k`)
- `NL1-fixed` (`cap64k`, `punct_clause`, `fixed_gaps=(1,2)`, `min_pmi=2.5`, `ban_punct_pairs=True`, `unified`)
- `NL1-fixed-g4` (`cap64k`, `punct_clause`, `fixed_gaps=(1,2,3,4)`, `min_pmi=3.0`, `ban_punct_pairs=True`, `unified`)
- `NL1-fixed-ent` (`cap64k`, `entropy_clause`, `fixed_gaps=(1,2)`, `min_pmi=2.5`, `ban_punct_pairs=True`, `unified`)
- `NL2b` (`cap64k`, `punct_clause`, `W=4`, `min_pmi=2.5`, `max_gap_entropy=1.25`, `ban_punct_pairs=True`, `unified`)

### Grid 2 — Careful Gap-Limit & Smart Heuristic Ablation (`V_total = 131072` on `SV`, `EN`, `DE`, `Code`)
Isolates each lever one at a time on `NL1-fixed` and `NL2b` (`cap64k` for prose, `late` for `Code` at `32k` & `131k`):
- **Scope-wall ladder:** `doc` (unconstrained) vs `punct_clause` vs `phrase_punct` vs `entropy_clause`
- **PMI & punct-guard ladder:** `min_pmi ∈ {0.0, 2.0, 3.5}` × `ban_punct_pairs ∈ {False, True}`
- **Gap-limit ladder:** `NL1-fixed` `fixed_gaps ∈ {(1,), (1,2), (1,2,3,4)}`; `NL2b` `W ∈ {2, 4, 6}` × `max_gap_entropy ∈ {None, 1.0, 1.5}`
- **Allocation check:** `unified` vs `quota (5%, 10%)`

---

## 4. Preregistered Decision Gate (Re-Scoped Track 3C)

1. **PROMOTE TO NEURAL LM TIE-BREAKER (`Tier C-NL` `110M` Spark):** Unlocked if on **at least 1 natural language (`SV`, `EN`, or `DE`) at `V >= 128k`** (or across `SV` + `Code`), a scoped/data-informed `NL1-fixed` or `NL2b` configuration:
   - Passes `100.0%` lossless round-trip AND achieves **`pbp_clause_open_frame_rate == 0.0%`** with `pbp_open_frame_rate <= 25%`;
   - Strictly beats **both `B0` and `B1-MW`** on `bytes/LM-step` **AND** on unigram `H_1`; AND
   - Either **(a)** strictly beats `B1-MW` on Kneser-Ney `H_2_kn` (or Witten-Bell `H_2_wb`) bpb, **OR (b)** closes the `P0.8` v1 `H_2` gap vs `B1-MW` to **`<= +0.0020 bpb`** on `H_2_kn` while improving Rényi efficiency (`α=2.5`) or gold UD discontinuous capture (recognizing that any remaining `<= 0.002` bigram gap may flip positive under a real neural Transformer that attends over full clauses!).
2. **NAISS PROMOTION:** Contingent on beating both `B0` and `B1-MW` in real neural LM held-out BPB (or matching BPB while improving discontinuous syntactic probes + throughput) in the byte-matched `110M` Spark tie-breaker.
3. **FINAL KILL (PROSE):** If even at `V = 128k–512k` with clause/entropy walls, PMI/gap-entropy gating, and Kneser-Ney smoothing on `80 MB` corpora, every `NL` variant trails `B1-MW` by `> +0.0040 bpb` on `H_2_kn` with no compensating compression/UD upside, close prose Track 3C permanently as a comprehensive scaling negative result and keep only `Code` `NL1-fixed` + `SV` `B1-MW`.
