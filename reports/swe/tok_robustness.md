# Tokenizer robustness to small input corruptions (the planner's addendum 2026-12-09 evening §2; CPU, descriptive)

**Script:** `scripts/swe_tok_robustness.py`; numbers in `reports/swe/tok_robustness.json`. Job 7 (robustness in bits,
on the H100, 2026-12-10): `reports/swe/robust_bpb.json`; see §4.

**Setup:**
- **Tokenizers:** A_128k, B_128k, B_64k, Bm_128k and Bm_64k, through the pinned swellm 0.2.0 (B-family encoders
  asserted).
- **Text:** 2,000 `val_sv` documents (numpy `default_rng(0)`; 2.44M words) and all 36 `val_sv_old` documents (0.60M
  words, clean only).
- **Perturbations:** as the addendum lists them; the exact rule set is in the script's docstring.
- **Checks:** every tokenizer encodes pre-tokens independently, so word-level and document-level counts agree (checked
  on 30 documents per tokenizer: identical).
- **Word stems:** swellm's analyzer with B_128k's lexicon and its `gold_pieces`, read only.

## 1. Token cost of a perturbation (total tokens, perturbed / clean)

| Perturbation (words changed) | A_128k | B_128k | B_64k | Bm_128k | Bm_64k |
|---|---|---|---|---|---|
| OCR 1% (123k) | 1.047 | **1.038** | 1.040 | 1.056 | 1.054 |
| OCR 3% (345k) | 1.136 | **1.110** | 1.115 | 1.158 | 1.153 |
| Title Case, every word (2.05M) | 1.126 | **1.061** | 1.095 | 1.145 | 1.195 |
| UPPER CASE spans, ≈ 10% of words (214k) | 1.064 | **1.040** | 1.060 | 1.068 | 1.084 |
| lower-cased sentence starts (127k) | 0.999 | 1.000 | 0.998 | 0.998 | 0.996 |
| old spelling, 6 rules (118k) | 1.023 | **1.015** | 1.017 | 1.027 | 1.027 |
| särskrivning, space (89k) | 1.025 | 1.020 | **1.018** | 1.026 | 1.024 |
| särskrivning, hyphen (89k) | 1.049 | 1.042 | **1.040** | 1.051 | 1.048 |

**Clean tokens per word:**

| | A_128k | B_128k | B_64k | Bm_128k | Bm_64k |
|---|---|---|---|---|---|
| `val_sv` | 1.448 | 1.645 | 1.699 | 1.464 | 1.554 |
| `val_sv_old` | 1.843 | 1.975 | 2.059 | 1.872 | 1.992 |

**Reading:**
- B degrades least in relative terms, because its clean segmentation is already finer.
- Bm degrades most: its merged frequent forms are single tokens that break into several pieces when a character
  changes.
- Bm still uses fewer tokens than B in absolute terms in every perturbed condition here. For example, under OCR 3%:
  1.464 × 1.158 = 1.70 tokens per word against B's 1.645 × 1.110 = 1.83.

## 2. Non-local damage: segmentation changes outside the edited characters' tokens

Share of changed words whose token boundaries change outside the clean tokens that overlap the edit:

| Perturbation | A_128k | B_128k | B_64k | Bm_128k | Bm_64k |
|---|---|---|---|---|---|
| OCR 1% | **0.048** | 0.301 | 0.299 | 0.112 | 0.148 |
| OCR 3% | **0.049** | 0.289 | 0.287 | 0.105 | 0.140 |
| Title Case | **0.010** | 0.028 | 0.039 | 0.013 | 0.017 |
| lower-cased starts | 0.104 | **0.074** | 0.114 | 0.112 | 0.157 |
| old spelling | **0.017** | 0.245 | 0.237 | 0.051 | 0.071 |
| särskrivning, space | **0.091** | 0.304 | 0.319 | 0.105 | 0.168 |
| särskrivning, hyphen | **0.074** | 0.292 | 0.302 | 0.090 | 0.139 |

(Not defined for UPPER CASE, where every character is edited.)

**Reading:**
- This is the analyzer effect the addendum asked about. When an edit takes a word out of B's lexicon, the whole word
  loses its analysis and is re-spelled with fill tokens, so about 30% of edited words change shape beyond the edit.
  Under old spelling the share is 24%.
- A's BPE confines the damage to the edited token (5%).
- Bm sits close to A (10–11% under OCR; 5% under old spelling). Its merges make most frequent words independent of the
  analysis.

## 3. Stems and fallback

**Stem kept.** These are words whose clean segmentation shows the analyzer's lexicon stem as a token. The table gives
the share that still has it after the perturbation, for edits outside the stem only (n in parentheses: the stem words
under OCR 3% whose edits all fall outside the stem):

| Perturbation | A_128k | B_128k | B_64k | Bm_128k | Bm_64k |
|---|---|---|---|---|---|
| OCR 3% (n: 593 / 21,754 / 20,705 / 2,981 / 4,445) | 0.66 | 0.32 | 0.29 | 0.18 | 0.18 |
| old spelling | 0.47 | 0.02 | 0.02 | 0.10 | 0.06 |
| särskrivning, space | 0.97 | 0.92 | 0.93 | 0.90 | 0.92 |

- With all edits counted, almost no stem survives OCR noise in any tokenizer (≤ 0.03), because most edits fall inside
  the stem.
- Under Title Case, stems survive in 0.83–0.91 of words, and under lower-cased starts in 0.90–0.97.
- **Fallback** (words of ≥ 3 characters ending up only in single-character or byte pieces): ≤ 0.3% in every condition.
  It is highest for Bm_64k under UPPER CASE (0.29%).

## 4. Relation to the per-subset Δbpb (descriptive)

Docval Δbpb against mean A (A's SD in parentheses):

| Subset | A SD | B128 | B64 | Bm128 |
|---|---|---|---|---|
| `val_sv_old` | 0.0020 | +0.0020 | −0.0017 | **+0.0065** |
| `val_genre_unk` | 0.0034 | −0.0086 | −0.0078 | +0.0052 |
| `val_genre_fiction` | 0.0005 | −0.0005 | −0.0104 | −0.0009 |

**What the CPU metrics suggest, with three arms only:**
- B128's one subset loss, Old Swedish, goes with its large non-local damage under old spelling (0.245) and its 7%
  more tokens per word on `val_sv_old` than A.
- B64 has the same damage but gains on Old Swedish. So the damage alone does not predict the loss.
- Bm has A-like robustness and A-like token counts on `val_sv_old` (1.87 against 1.84). If robustness mattered, Bm's Old
  Swedish Δ should have sat near A's.
- **Result (Bm s0, 2026-12-10):** it doesn't. Bm loses the most of the three arms on Old Swedish: +0.0065, 3.3 of A's
  SDs, on 36 documents. Its non-local damage under old spelling is the lowest of the B family (0.051). So robustness to
  old spelling does not predict the Old Swedish result. Neither does the token count (Bm 1.87 tokens per word, B64
  2.06 with a gain).
- §3's analysis across all 15 subsets: `reports/swe/tokenizer_metric_validation.md`. With three arms, the robustness
  metrics can't be told apart from the arm itself.

**Job 7, bits under perturbation (H100, 2026-12-10; `scripts/swe_robust_bpb.py`, `reports/swe/robust_bpb.json`):**
- **Setup:** 1,000 `val_sv` documents, clean and under three perturbations: OCR 3%, old spelling, and särskrivning
  (20% of compounds split).
- **Readout:** Δbpb = perturbed − clean per model. A's three seeds give the band. It took 0.2 GPU-h (12 min), after the
  out-of-memory fix (one window per log-softmax; the first try on 2026-12-10 ran out of memory after 36 s).

| Δbpb (perturbed − clean) | A mean (SD) | B128 | B64 | Bm128 |
|---|---|---|---|---|
| clean bpb (not a Δ) | 1.0198 (0.0020) | 1.0178 | 1.0181 | 1.0213 |
| OCR 3% | 0.4866 (0.0030) | **0.4985** (+0.0119, 3.9 SD) | 0.4877 (+0.0012) | **0.4974** (+0.0108, 3.6 SD) |
| old spelling | 0.0972 (0.0006) | **0.1060** (+0.0088) | **0.1028** (+0.0056) | **0.1039** (+0.0067) |
| särskrivning | 0.1062 (0.0011) | **0.1016** (−0.0046, −4.2 SD) | 0.1049 (−0.0013) | 0.1039 (−0.0023) |

(In parentheses: the arm − A's mean, and that difference in A's SDs. The B-family arms have one seed each.)

- **Old spelling costs every B-family arm 0.006–0.009 more bits per byte than A, Bm included.** A's SD there is small
  (0.0006), so all three are far outside A's band.
- **The CPU damage metric (§2) does not predict the bit cost:**
  - Under OCR, B64 has B128's damage (0.287 against 0.289) and pays no extra bits. Bm has a third of the damage
    (0.105) and pays as much as B128.
  - Under old spelling, Bm's damage is A-like (0.051 against A's 0.017; B128's is 0.245), yet its extra cost sits
    between B64's and B128's.
- **Token cost doesn't predict it either:** Bm's OCR token cost is the highest of the four (1.158), B64's is 1.115.
- **Särskrivning goes the other way:** splitting compounds costs the B-family arms fewer bits than A. B128 has the
  largest damage there (0.304) and the smallest cost.
- **Old spelling is not a stand-in for real Old Swedish:**
  - The synthetic perturbation ranks the arms B128 > Bm > B64 by extra cost.
  - Real `val_sv_old` ranks them Bm (+0.0065) > B128 (+0.0020) > B64 (−0.0017).
  - B64 pays for synthetic old spelling and gains on the real texts.
