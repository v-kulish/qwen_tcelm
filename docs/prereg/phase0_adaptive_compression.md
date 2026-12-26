# Phase 0 Preregistration: Adaptive Compression & Two-Clock Hybrid Diagnostics

- **Date:** 2026-12-24
- **Status:** FROZEN before any Phase 0 real-model execution (amendments appended as dated addenda only)
- **Hardware:** Local DGX Spark (`spark-e63b`, NVIDIA GB10, 121 GiB unified memory, 0 H100-hours)
- **Parent Blueprint:** `docs/Adaptive_Compression_TwoClock_Blueprint.md`
- **Standing Rules Applied:** `docs/agent_checklist.md` (D-024 GPU memory guard & `~/.spark_gpu.lock`, D-056 OOM +300, D-062 single GPU job at a time & per-doc storage, D-066 >= 500 GB disk floor, D-085 exact UTF-8 bytes, Prelude `<eos>` doc-start convention `DOC_START=2`, strict dev/test document-hash splitting).

---

## 1. Pinned Checkpoints & Datasets

### 1.1 Prelude 9B Checkpoints (`openeurollm/prelude-base`, Qwen3 36L / d=4096 / 32Q:8KV / 262,272 vocab)
All checkpoints verified on disk under `~/.cache/huggingface/hub/models--openeurollm--prelude-base/snapshots/` with identical `BASE_CONFIG` (`rope_theta=100000`, `max_position_embeddings=4096`):
- **`post-anneal`** (`stage2-step_1192093`, 10.0T tokens): commit `87fcd6ea1c131b38ae795661d49126f910ea5ff8`
- **`pre-anneal`** (`stage1-step_0953312`, 8.0T tokens): commit `cfd208a204dad51e1959d81d7a57e1d21b860ce2`
- **`stable_2.6T`** (`stage1-step_0307200`, 2.577T tokens): commit `10e8df74c030e80dcd8963882cc7240f7676e5cf`
- **`fixture`** (code-path smoke only): `/home/dianegative/prelude9b_tests/fixtures/tiny_prelude`

### 1.2 Evaluation Corpora (Document-Hash Split, Exact UTF-8 Bytes)
All Prelude evaluations score documents independently as `<eos> + text[:4095]` (no packing) and store per-document `(bits, bytes, tokens)` for 2,000-resample document-bootstrap 95% CIs (`prelude9b.scoring.bootstrap_ratio`):
1. **`en_parl` (2026 UK/EU parliamentary speeches):** `prelude9b_tests/prelude/probe_sets/en.jsonl` (400 docs; `dev=97`, `test=303`, `sha1(id) % 4 == 0`).
2. **`sv_parl` (2026 Swedish Riksdag speeches):** `prelude9b_tests/prelude/probe_sets/sv.jsonl` (400 docs; `dev=101`, `test=299`).
3. **`web25` (2nd non-parliamentary genre, English CC-MAIN-2025-26 web prose):** extracted from `qwen_tcelm/data/val/val_web_raw.texts.parquet` filtering documents with `>= 1024` Prelude tokens, deterministic first 240 qualifying docs, split by `sha1(doc_id) % 4 == 0` into `dev` (~60) and `test` (~180).
4. **`long_pg19` (4k-context books for `P0.2` sliding-window scans):** extracted from `qwen_tcelm/data/val/val_long.texts.parquet` (PG-19 books truncated to full `4095` text tokens + `<eos>` = `4096`), deterministic split by `sha1(doc_id) % 4 == 0`.

**Copy-token definition (applied uniformly across `P0.2`, `P0.4`, `P0.5`, `P0.6`, `P0.7`):**
A predicted text token at index `t` (`t >= 4`) is labeled a **copy token** iff the 5-gram `(x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1}, x_t)` occurred strictly earlier in the same document at some end index `t' < t`. We further split copy tokens into **short-range copies** (`t - t' <= 128`) and **long-range copies** (`t - t' > 128`). All other text tokens at `t >= 4` are **non-copy tokens**.

---

## 2. Experiment Specifications, Predictions & Decision Rules

### `P0.1` — Block Skip (Full vs. Attention vs. MLP), 258 Sink-Head Ablation & Logit Lens
- **Sample:** `N_test = 64` test docs per set (`en_parl`, `sv_parl`, `web25`; 192 docs total, up to 1,024 tokens/doc for full 36×3 sweep = 108 passes + 1 baseline + sink ablations; plus full-length check up to 4,095 tokens on baseline & sink ablations). Every run logs exact `Δbpb = bpb_perturbed - bpb_base` and paired bootstrap 95% CI.
- **Interventions on `post-anneal`:**
  1. Single-block skips `b ∈ 0..35`: `(a) full block`, `(b) self_attn only`, `(c) mlp only`.
  2. Logit lens at every residual stream state `l ∈ 0..36`: `M.base.norm(h_l)` → `M.lm_head` exact-bytes bpb.
  3. Ablation of the **258 sink heads** (`p11_heads.json` `scores["sink"] > 0.5`):
     - `(a) zero` pre-`o_proj` slices,
     - `(b) mean` pre-`o_proj` slices (means fit strictly on `dev` docs),
     - `(c) mask_pos0` (4D per-head causal mask blocking key `k=0` for `q >= 1` ONLY on the 258 sink heads).
  4. **Matched random-head control:** 258 non-sink heads matched per-layer count (where a layer has `> 16` sink heads, fill remaining from nearest layers with non-sink heads, seeded) under identical `{zero, mean, mask_pos0}` ablations (3 random draws reported).
- **Predictions (`H1`):**
  - MLP skips exceed Attention skips across middle blocks (reflecting 78% MLP parameter share).
  - Attention skips show distinct functional peak(s) vs. early/late blocks.
  - Sink-head mean-ablation and `mask_pos0` cost markedly less than matched random-head ablations (testing whether late-layer sinks are low-cost garbage-collector heads).

### `P0.2` — Sliding-Window Scan with Sink & Opening Controls
- **Sample:** Full 4k-length test docs (`L = 4096`): `N = 32` `long_pg19` + `N = 32` longest `en_parl` + `N = 32` longest `sv_parl` + `N = 32` longest `web25` (128 docs total; all `>= 1536` tokens, with `long_pg19` strictly `4096` tokens).
- **Interventions:** Replace one layer `b ∈ 0..35` at a time with sliding window `W ∈ {128, 2048}` under 3 causal masks:
  1. `pure`: `0 <= q - k < W`
  2. `+sinks`: `(0 <= q - k < W) or (k < 4)`
  3. `+opening`: `(0 <= q - k < W) or (k < 32)`
- **Stratification:** Report `Δbpb` overall, on **long-range copy tokens (`dist > 128`)**, on **short-range copy tokens**, and on **non-copy tokens**, plus `sv_parl` vs. `en_parl` vs. `web25` vs. `long_pg19`.
- **Predictions (`H2`):**
  - Under `+sinks`, long-range attention sensitivity (`W=128`) peaks in a contiguous middle band (~blocks 11–21, matching Chattopadhyay 2026's Qwen3-8B layers 13–21) and drops sharply in blocks 20–34 once pos 0–3 stay visible.
  - Long-range copy tokens suffer far larger `Δbpb` than non-copy tokens in the middle band.
- **Decision rule:** Define the empirical **Long-Range Attention Band `[b_lo, b_hi]`** as the contiguous 9-block band maximizing summed `+sinks` `W=128` `Δbpb` (with ties broken by long-range copy `Δbpb`).

### `P0.3` — Checkpoint Splice (`2.6T` & `pre-anneal` → `post-anneal`)
- **Cuts:** `k ∈ {4, 8, 12, 16, 18, 24, 27, 30}` (lower `0..k-1` from early checkpoint; upper `k..35 + norm + lm_head` from `post-anneal`).
- **Four joins fit strictly on `dev` (`en_parl` + `sv_parl` + `web25` dev docs, ~48 docs, 512 tok/doc):**
  1. `none` (identity)
  2. `procrustes` (exact orthogonal matrix `Q = U V^T`, SVD of `X^T Y`)
  3. `linear` (ridge regression `X W + b`, `α` chosen on held-out 20% of dev)
  4. `mlp` (residual bottleneck MLP `4096→512→4096`, zero-init residual, trained on dev MSE to `h_k^{post}` + CE through frozen upper `post-anneal` blocks)
- **Controls:**
  1. **Explicit embedding source:** natural (`early` embeddings) AND `post-anneal` embeddings fed into `early` blocks `0..k-1` at `k ∈ {8, 12, 18}`.
  2. **Reverse splice:** lower `0..k-1` from `post-anneal` + upper `k..35 + head` from `pre-anneal` (with Procrustes join) at `k ∈ {12, 18, 24, 30}` to test whether decay gain resides in upper blocks.
  3. **Self-stitch control:** `post-anneal → post-anneal` through the exact same join code (`Δbpb` must be `<= 0.0005` for `none`/`procrustes`).
- **Decision rule (`H4`):** Select `L_E` for Track 1 `S1/S2` as the deepest cut `k` (`<= 18`, proportional depth `<= 50%`) where `pre-anneal → post-anneal` Procrustes splice incurs `< 15%` of the total `pre-anneal`→`post-anneal` decay gap (`bpb_pre - bpb_post`).

### `P0.4` — Held Middle (Full-Block vs. Attention-Only vs. Chunk-Averaged)
- **Bands tested:**
  1. Empirical band `[b_lo, b_hi]` from `P0.2` (9 blocks),
  2. Blueprint nominal band `[13, 21]` (if different from `P0.2` winner),
  3. Control: random non-overlapping 9-block band (or importance-matched shifted band from `P0.1`).
- **Chunk sizes:** `K ∈ {2, 4, 8, 16}`.
- **Modes (all strictly causal — verified by unit test mutating token `t+1` and checking `max|Δlogits[<=t]| == 0`):**
  1. `hold_full`: compute full band delta `Δ_t = h_{b_hi+1, t} - h_{b_lo, t}` at chunk start `t_0 = floor(t/K)*K`, hold constant across `[t_0, t_0 + K - 1]`.
  2. `hold_attn_only`: inside every block `b ∈ [b_lo, b_hi]`, hold `self_attn` output from `t_0 = floor(t/K)*K` while keeping **`mlp` strictly per-token**!
  3. `shift_avg_full` & `shift_avg_attn`: strictly-shifted previous-chunk mean of `Δ` (or `self_attn` outputs) over chunk `m-1` applied to chunk `m` (exact Two-Clock shifted latency simulation!).
  4. **Upper recalibration check:** fit a lightweight residual linear/low-rank adapter (`4096 → 256 → 4096`) at `b_hi+1` strictly on `dev` CE for `K=4` (`hold_full` vs. `hold_attn_only`) to separate zero-shot shift from irreducible information loss.
- **Decision rule (`H3`):** If `hold_attn_only` at `K=4` has `<= 0.5×` the `Δbpb` of `hold_full` (and remains `< 0.5×` after dev recalibration), `TC-H3` in Phase 1B uses chunk-4 attention + per-token MLPs; otherwise `TC-H3` adds 2 local SWA (`W=128`) layers in `D`.

### `P0.5` — Matched Public Recurrent vs. Dense Probes (`H9`)
- **Models:**
  - **Local tier (already on disk, 0 download):** `TCELM 0.48B s0_10B` (3:1 GDN hybrid) vs. `SmolLM2-360M` / `SmolLM2-1.7B` (dense); `Qwen3.5-0.8B-Base` & `Qwen3.5-2B-Base` (3:1 GDN hybrids) vs. `Prelude 9B` (dense).
  - **Matched 7B / 2.8B public tier (download only if disk stays >= 540 GB free after download, commit-pinned):** `allenai/Olmo-3-1025-7B` (dense) vs. `allenai/Olmo-Hybrid-7B` (GDN hybrid), plus `state-spaces/mamba-2.8b-hf` (or `mamba2-2.7b`) if supported natively in `.venv`.
- **Measurements:**
  1. Copy-token vs. non-copy `docval bpb` (`long_range dist > 128`, `short_range`, `non-copy`) on `en_parl`, `web25`, `long_pg19`.
  2. `P9` look-ahead (`[z_t; m_t]` over `m_t` for `k ∈ {1, 2, 4, 8, 16, 32}`) at matched relative depths `r ∈ {0.25, 0.5, 0.75, 1.0}`.
  3. **Matched-capacity GDN matrix-state readout (`H9`):** On GDN layers, extract recurrent state `S_t` and active readout `o_t = S_t q_t` (or top-256 PCA of flattened `S_t` fit on dev — strictly matched to 256-dim `z_t` / `m_t` predictor capacity!). Measure whether adding `m_t` on top of `[z_t; S_t^{256}]` or `[z_t; o_t]` adds `ΔR² < 0.01` (subsumption criterion for `H9`).

### `P0.6` — Causal Local-Dictionary Headroom & Stability Audit (`LZ-0`, CPU-Only)
- **Algorithm:** Strictly causal, prefix-consistent per-document local macro-token table (`reset` at `<doc>` boundary):
  - Sweep `n_max ∈ {2, 3, 4}`, promotion threshold `c_min ∈ {2, 3}`, max local vocab `M ∈ {128, 256, 512}`.
  - At byte/token step `t`, a candidate n-gram `g` starting at `t` is eligible to be merged ONLY if `g` already appeared `>= c_min` times strictly ending at indices `< t` (causal) and is present in the live LRU/frequency-capped table `D_t` (`|D_t| <= M`). Left-to-right greedy longest match guarantees exact **prefix consistency** (unit-tested on 100% of random boundary cuts!).
- **Corpora:** `val_fwe_clean` (4k), `val_long` PG-19 (4k AND 32k), `swe_llm` `val_texts.parquet` (4k), and local Python code files (4k).
- **Mandatory Stability Audit:** For 50 docs per corpus, apply 1-token random substitution at position `p ∈ [256, 2048]` and measure boundary flips in `[p, p+16]`, `[p+16, p+128]`, `[p+128, end]` and whole-doc avalanche fraction (docs where `> 5%` of boundaries beyond `p+128` flip).
- **GO / KILL Gate for Track 3B (`LZ-Pre`):**
  - **GO** iff ALL hold for at least one `(n_max, c_min, M)` setting:
    1. Position savings **>= 8.0% at 4k** on `val_fwe_clean` or `swe_llm` (OR **>= 15.0% at 32k** on `val_long`);
    2. Macro-token spans cover **>= 30%** of repeated 5-gram copy tokens (`X-c` overlap);
    3. Avalanche fraction beyond `p+128` is **< 10%** (perturbation stays local) AND 100% of prefix-consistency / lossless-roundtrip unit tests pass.
  - Otherwise **KILL `LZ-Pre`** (reallocate its ~14 H100-h to Track 2 / 3A replication).

### `P0.7` — Internal Latent-Compressor Zoo on Prelude 9B (NTT + SNCM 4-Axis Benchmark)
- **Input states:** Real Prelude 9B `post-anneal` 4-token chunk states at the entry of `P0.2`'s middle band `b_lo`: `u_m = concat(h_{b_lo, 4m..4m+3}) ∈ R^{16384}` projected via learned linear `W_pool: R^{16384} → R^{1024}` (and reconstructed back via `W_unpool: R^{1024} → R^{16384}` so downstream splice into `b_lo..35` is direct!). Split strictly by document (`dev` train, `test` eval across `en_parl`, `sv_parl`, `web25`).
- **Zoo (7 models = 5 core + 2 SNCM ablations):**
  1. `C0_Cont`: Continuous autoencoder (`d_c=1024`), MSE + cosine recon loss.
  2. `C1_SIGReg_Curv`: Continuous autoencoder + **SIGReg** (sliced Epps–Pulley isotropic Gaussian) + **2nd-order temporal curvature** `L_curv = mean(‖z_{m+2} - 2z_{m+1} + z_m‖²)`.
  3. `C2_RFSQ`: 4-stage Residual FSQ (`levels=[8,5,5,5]` / matched bitrate ~40 bits/chunk).
  4. `C3_VQ_EMA`: 1-NN EMA Vector Quantizer (`V=2048`, 11 bits/chunk, dead-code revival) + 4-level RVQ-EMA (`4 × 11 = 44 bits/chunk`, matched bitrate to `s=4` OMP).
  5. `C4_OMP_Signed`: **SNCM `s=4` Signed OMP** (`V=2048`, signed correlation `⟨r, d_i⟩`, joint Cholesky LS refit, **coherence cap `τ <= 0.60`**, **decoupled STE** `u + (û - sg[u])`).
  6. `C4a_OMP_Unsigned` *(ablation)*: Same as `C4` with unsigned `|⟨r, d_i⟩|`.
  7. `C4b_OMP_NoCap` *(ablation)*: Same as `C4` without coherence cap `τ <= 0.60`.
- **4-Axis Evaluation (all on held-out `test`):**
  - **Axis 1 (Reconstruction):** Relative MSE (`MSE / signal power`), cosine sim, AND linear probe token-ID accuracy (`code-only` vs. `code + prev_token` reported separately).
  - **Axis 2 (Perturbation stability & dictionary health):** Flip rate under `ε ∈ {0.05, 0.10, 0.20} σ` Gaussian noise on pre-quantized latents (and soft retention `1/(1+d)` for continuous), codebook utilization %, negative LS weight %, max off-diagonal Gram `|cos|`.
  - **Axis 3 (Latent geometry / NTT utility):** Input-to-latent **Population RSA** (Spearman correlation of pairwise Euclidean/correlation RDM upper triangles, 200 subsampled chunks × 10 seeds) + linear probe `R²` predicting chunk `m+1` state from `c_m`.
  - **Axis 4 (Downstream Prelude LM utility):** Splice reconstructed `û_m` back into Prelude 9B at layer `b_lo` (`h_{b_lo, 4m..4m+3} ← û_m`) and run exact UTF-8 `docval Δbpb` (overall, copy vs. non-copy) through frozen layers `b_lo..35` + `lm_head`!
- **GO / KILL Gate for Option C-ii (`TC-S1`):**
  - **GO** iff `C4_OMP_Signed` (or `C2_RFSQ`) satisfies ALL:
    1. Beats 1-NN `C3_VQ_EMA` on **Axis 4 downstream Prelude `Δbpb`** (paired bootstrap CI excludes 0) AND outperforms `C4a_OMP_Unsigned` on noise flip-rate;
    2. Noise flip-rate at `ε = 0.10 σ` stays `<= 2.0×` `C3_VQ_EMA`;
    3. Negative LS weights `== 0.0%` (`< 0.5%`), utilization `>= 50%`, Gram `max|cos| <= 0.62`;
    4. Achieves `>= 10×` bit compression vs. bf16 continuous `1024`-D latent (`16,384 bits → <= 1,638 bits`).
  - Otherwise **KILL `TC-S1`** (retain `TC-C1` continuous SIGReg+`L_curv` as sole Option C arm).
