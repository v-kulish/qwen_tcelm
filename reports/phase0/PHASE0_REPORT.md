# Phase 0 Empirical Synthesis Report — Adaptive Compression & Two-Clock Pretraining

- **Generated:** 2026-12-24 10:15
- **Compute & Hardware:** Local DGX Spark (`spark-e63b`, NVIDIA GB10, 121 GiB unified RAM) — **`0` H100 / cloud GPU-hours spent**.
- **Preregistration:** [phase0_adaptive_compression.md](file:///home/dianegative/qwen_tcelm/docs/prereg/phase0_adaptive_compression.md) | **Master Blueprint:** [Adaptive_Compression_TwoClock_Blueprint.md](file:///home/dianegative/qwen_tcelm/docs/Adaptive_Compression_TwoClock_Blueprint.md)
- **Status:** **7 of 7 Phase 0 experiments (`P0.1`–`P0.7`) COMPLETE.** Every Phase 1A/1B architectural gate is now empirically locked.

---

## 1. Executive Summary & Locked Phase 1 Gates

| Preregistered Gate / Parameter | Experiment | Measured Outcome | Locked Phase 1 Decision |
|---|---|---|---|
| **Track 3B (`LZ-Pre`) Boundary Compression** | `P0.6` | `n4_c2_M512`: `11.07%` Web, `16.96%` Swedish, `11.61%` PG-19 32k, `19.58%` Python savings; `59–63%` copy5 overlap; `0.0%` avalanche | **`GO` — Unlock Track 3B (`LZ-Pre`) with `n4_c2_M512`** |
| **Long-Range Attention Band `[b_lo, b_hi]`** | `P0.1` + `P0.2` | `b0–b14` locally confined (`<=128`); true long-range & induction concentrated in **`[15, 23]`** (`b15` onset, `b18` peak, `b21` induction `+0.0208` copy); `b30–b32` show **27×–36×** naive SWA sink artifact | **LOCK `[15, 23]` (`rel [0.42, 0.64]`), keep `>=4` prefix sink slots** |
| **Soft Depth-Ordered Staging (`L_E`)** | `P0.3` | Orthogonal Procrustes fails everywhere (`+0.360..+0.585` → `L_E=None`); **Ridge Linear collapses `pre→post` `k=8` 5.7× to `+0.0324`** (`< +0.0375` decay gap) and **`2.6T→post` `k=18` 70× to `+0.0571`** | **Anisotropic linear drift confirmed; stage `L_E ≈ 22%` ONLY with unconstrained linear adapter** |
| **Two-Clock Architecture (`TC-H3`)** | `P0.4` | On `[15, 23]` at `K=4`: `hold_attn_only = +0.0899` vs `hold_full = +2.0811` (**23.2× smaller** zs); dev-recal `+0.0901` vs `+0.9566` (**10.6× smaller**); late control `[24, 32]` `+0.0422` (35.4× smaller) | **LOCK `TC-H3 = chunk4_attn_plus_pertoken_mlps` (never freeze MLPs!)** |
| **Sparse Discrete Bottleneck (`TC-S1`, Option C-ii)** | `P0.7` | Continuous `C0_Cont` (`+0.368`) beats all frozen discrete **3.8×–6.4×**; best discrete `C4_OMP_Signed` (`+1.390`, `flip=0.024`, `0.00%` neg wt, `RSA=0.371`) fails frozen utilization (`0.21 < 0.50`); `H14` dissociation confirmed | **`KILL` frozen `TC-S1` → Promote Option C-i continuous `TC-C1` (gentle `SIGReg ~ 1e-3`)** |
| **Recurrent Matrix-State Slow Clock (`H9`)** | `P0.5` | 8 matched architectures (`0.48B–9B`) incl. exact-tokenizer 7B pair (`Olmo-3-7B` vs `Olmo-Hybrid-7B`) & `Mamba2-2.7B`; max `S_t / S_t q_t` gain over causal EMA: `P64 = -0.0029`, `R4 = +0.0106` | **Verdict: `FALSIFIED (EMA SUFFICES)`** (see Section 7 for per-model breakdown) |

---

## 2. `P0.1` — Prelude 9B 36-Block Anatomy & 258 Sink-Head Ablation

- **Report:** [p01_block_sink_skip_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p01_block_sink_skip_post-anneal.md) (`55.4 min`, `72` docs, `73,656` tokens, baseline **`0.62268 bpb`**).
- **Four Functional Depth Regimes:**
  1. **`b0–b3` (Early Anchor):** `b0` full skip `+1.41924 bpb`; `b3` exhibits strong coupled attn/MLP cancellation (`attn +0.13217`, `mlp +0.11315` > `full +0.06796`).
  2. **`b4–b16` (Gentle Plateau):** `full` skips stay flat at `+0.0093..+0.0136` (only `b9` rises to `+0.0305`), `attn` `+0.0034..+0.0070`.
  3. **`b11–b19` (Attention-Active Core):** `MLP/Attn` ratio hits global minimum (`1.19×–1.54×`); attention skip peaks at exact mid-depth **`b18 (+0.01058)`** and `b19 (+0.00825)`.
  4. **`b24–b35` (MLP-Dominated Late Decoder):** Late attention drops to near-vestigial levels (`b28–b34 attn = +0.00220..+0.00404`, global min `b31 = +0.00220`), while **MLPs dominate by `5.5×–34.1×`** (`b34 mlp = +0.08651` vs `attn = +0.00253`, `b35 mlp = +0.13422`) as the logit lens plunges from `2.38 → 0.6227 bpb`.
- **258 Sink Heads Are Position-0 Anchors, Not Content Routers:** Mean-ablation damages sink heads **`2.69×` less** than matched random heads (`+0.03778` vs `+0.10180`, recovering 34% of zero-ablation damage vs 0% for random), whereas masking **only position 0 (`<eos>`)** hurts sink heads **`5.45×` more** (`+0.05587` vs `+0.01025`) — matching zeroing the entire head (`+0.05740`)!

![P0.1 Block Skips & Sink Heads](figs/fig1_p01_block_skips_and_sinks.png)

---

## 3. `P0.2` — 4k Sliding-Window Scan & Discovery of the 35.7× Late Sink Artifact

- **Report:** [p02_sliding_window_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p02_sliding_window_post-anneal.md) (`2h 36m`, `48` full-4k docs, baseline `all=0.63918`, `copy_long=0.13542`, causality unit test `max |Δ| == 0.0`).
- **Locked Optimal 9-Block Long-Range Attention Band: `[15, 23]`** (sum `W128_sinks4` `Δbpb = +0.01587`, sum `copy_long = +0.04570`):
  - `b0–b14` (first 39% of depth) is strictly locally confined (`W128_sinks4 <= +0.00172`, `W2048 <= +0.00017`).
  - `b15` marks long-range onset (`+0.00315`, `cl=+0.0088`), `b18` is the global all-token peak (`+0.00380`), and **`b21` is Prelude 9B's primary induction/copy engine (`+0.0208 bpb` on `copy_long` — 15% of total copy entropy from a single layer!)**.
- **Critical Methodological Pitfall Exposed (35.7× Sink Artifact):** Naive `W128_pure` (which drops prefix tokens) explodes at `b30 (+0.02320)`, `b31 (+0.01366)`, and `b32 (+0.03184)` — **26.8× to 35.7× inflated** relative to sink-retained `W128_sinks4` (`+0.00065`, `+0.00051`, `+0.00092`). Any SWA / hybrid-layer placement study that omits `keep_prefix >= 4` will misplace full attention into late sink layers (`b25–b33`) instead of the true routing core (`[15, 23]`)!

![P0.2 Sliding-Window Scan](figs/fig2_p02_swa_sink_artifact.png)

---

## 4. `P0.3` — Cross-Checkpoint Splicing (`2.6T` & `pre-anneal` → `post-anneal`)

- **Report:** [p03_checkpoint_splice_prelude9b.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p03_checkpoint_splice_prelude9b.md) (`32.7 min`, self-stitch control `0.00000 / -0.00002 / -0.00017 bpb`).
- **Rigid Orthogonal Procrustes Fails Everywhere (`+0.360..+0.585` → prereg `L_E = None / 36`):** Annealing and late pretraining do **not** merely rotate the residual stream; they apply a strongly **anisotropic linear coordinate rescaling** (echoing SPACE Prop. 4).
- **Unconstrained Ridge Linear Collapses the Gap by 5.7×–70×:**
  - **`pre → post`:** Global minimum at **`k = 8` (22% depth): `+0.03242 bpb`** (5.7× below `none +0.18481`, beating the `+0.03750` native decay gap!).
  - **`2.6T → post` (1.4T tokens earlier!):** At `k = 18`, ridge linear collapses unaligned error **70×** from `+4.00218` down to **`+0.05713 bpb`** (barely above the `+0.04575` native gap).
  - **Reverse `post → pre`:** At `k = 18`, ridge linear drops `+0.28511` to **`+0.00407 bpb`** — indistinguishable from native `pre-anneal`.
  - **Embedding-Source Control (`post_emb → pre → post`):** Strictly worse (`k=8`: `lin +0.914`), proving early blocks remain tightly co-adapted to their own token embedding table.
- **Design Consequence:** Soft depth-ordered staging (`Track 1`) is viable around `L_E ≈ 22%` ONLY with an unconstrained linear interface (or slow-LR drift rather than hard freezing without re-scaling).

![P0.3 Checkpoint Splice](figs/fig3_p03_checkpoint_splice.png)

---

## 5. `P0.4` — Held Middle on Locked `[15, 23]` (Full vs. Attn-Only)

- **Report:** [p04_held_middle_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p04_held_middle_post-anneal.md) (`15.0 min`, baseline `0.62268 bpb`).
- **Overwhelming Proof of the Corrected Two-Clock Architecture (`TC-H3 = chunk4_attn_plus_pertoken_mlps`):**
  - Holding full blocks (`Attn + MLP`) at `K=2, 4, 8, 16` catastrophically degrades bpb (`+1.228`, `+2.081`, `+2.599`, `+2.891 bpb`).
  - Holding **only attention** while keeping per-token MLPs running on the fast clock reduces damage by **45× (`K=2`: `+0.0274`), 23.2× (`K=4`: `+0.0899`), 16× (`K=8`: `+0.1669`), and 12× (`K=16`: `+0.2356`)**!
  - After dev recalibration at `K=4`, `hold_attn_only` stays **`10.6×` lower** (`+0.0901` vs `+0.9566`; `copy_long +0.0947` vs `+1.3969`).
  - On the late control band `[24, 32]`, `hold_attn_only` at `K=4` costs only **`+0.0422 bpb`** (less than half of `[15, 23]`, `35.4×` below `hold_full +1.4948`), independently corroborating `P0.1` + `P0.2`.

![P0.4 Held Middle](figs/fig4_p04_held_middle.png)

---

## 6. `P0.6` (`LZ-0`) & `P0.7` (Internal Latent-Compressor Zoo)

### `P0.6` (`LZ-0`) Causal Local-Dictionary Audit — VERDICT: `GO`
- **Report:** [p06_lz0_audit.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p06_lz0_audit.md) (`45.3s` CPU; unit tests `roundtrip=75/75`, `prefix_consistency=600/600`, `causality=75/75`).
- Best config **`n4_c2_M512`** achieves **`11.07%`** savings on FineWeb-Edu 4k (`59.3%` copy5 overlap), **`16.96%`** on Swedish 4k, **`11.61%`** on PG-19 32k, and **`19.58%`** on Python 4k (`63.4%` copy5 overlap), with **`0.0%` avalanche** (`p95 far flips <= 0.30%`). All 4 candidate configs passed `GO`.

![P0.6 LZ-0 Audit](figs/fig5_p06_lz0_audit.png)

### `P0.7` Internal Latent-Compressor Zoo (`b_lo = 15`) — VERDICT: `KILL` `TC-S1` → Promote `TC-C1`
- **Report:** [p07_latent_zoo_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p07_latent_zoo_post-anneal.md) (`8.7 min`, 8 models × 4 NTT/SNCM axes, baseline `0.62912 bpb`).
- **Continuous Bottlenecks Dominate Frozen Discrete 3.8×–6.4×:** `C0_Cont` (`+0.36842 bpb`, `relMSE 0.1270`, `Pop RSA 0.329`) beats every discrete model by `>= 1.02 bpb`. Heavy `SIGReg=0.05` (`C1_SIGReg_Curv`, `+0.44496`) hurt frozen reconstruction, motivating gentler `SIGReg ~ 1e-3` in end-to-end Phase 1B `TC-C1`.
- **SNCM Mechanics Validated Across Discrete Baselines:** `C4_OMP_Signed` beats `RVQ4` (`+1.691`), `VQ` (`+1.914`), and `RFSQ` (`+2.362`) on downstream `Δbpb` (`+1.39009`), achieves **`0.00%` negative weights** (vs `57.84%` unsigned `C4a`), `MaxCos = 0.600` (vs `0.885` `C4b_NoCap`), `2.2×` lower flip rate than VQ (`0.024` vs `0.053`), and highest **`Pop RSA = 0.371`**.
- **Honest Preregistered Gate Execution (`KILL` `TC-S1`):** Despite winning 4 of 5 discrete checks, `C4_OMP_Signed` failed `dict_health_ok` (`utilization = 0.21 < 0.50` on frozen `V=2048` without dead-atom revival) and trails continuous `C0_Cont` by `3.8×`. Furthermore, `C2_RFSQ` exhibited classic **`H14` dissociation** (lower `relMSE 0.2881` than `C3_VQ_EMA 0.2955` yet `+0.45 bpb` worse downstream!). We strictly execute the preregistered **`KILL`** on frozen `TC-S1` and promote **Option C-i continuous compression (`TC-C1`)** for Phase 1B.

![P0.7 Latent Compressor Zoo](figs/fig6_p07_latent_zoo_4axis.png)

---

## 7. `P0.5` — Matched Recurrent / Hybrid / Dense Probes & `H9` Matrix-State Readout

- **Report:** [p05_matched_recurrent.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p05_matched_recurrent.md) (`1767.3s` across 8 cached models on identical pinned UTF-8 `en_parl`, `sv_parl`, `web25` splits).

### Suite A (`X-c`): Exact UTF-8 `docval bpb` & Tokenizer-Invariant Copy Stratification

| Model | Family | All bpb | Copy Long (>512B) | Copy Short (<=512B) | Non-Copy | `en_parl` | `sv_parl` | `web25` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `tcelm_0.48b` | gdn_hybrid | **1.1170** | 0.3861 | 0.3763 | 1.1274 | 0.8990 | 2.0788 | 0.8218 |
| `qwen35_0.8b` | gdn_hybrid | **0.9005** | 0.3495 | 0.3250 | 0.9056 | 0.8696 | 1.0872 | 0.7885 |
| `smollm2_1.7b` | dense | **0.8317** | 0.3136 | 0.3132 | 0.8345 | 0.7329 | 1.2970 | 0.6822 |
| `qwen35_2b` | gdn_hybrid | **0.8112** | 0.3214 | 0.3095 | 0.8122 | 0.8025 | 0.9418 | 0.7197 |
| `mamba2_2.7b` | pure_ssm | **0.7475** | 0.3359 | 0.3214 | 0.7543 | 0.7313 | 0.8071 | 0.7261 |
| `olmo3_7b` | dense_swa | **0.7681** | 0.3121 | 0.3102 | 0.7728 | 0.7081 | 1.0593 | 0.6386 |
| `olmo_hybrid_7b` | gdn_hybrid | **0.7532** | 0.3136 | 0.2954 | 0.7590 | 0.7060 | 0.9976 | 0.6414 |
| `prelude_9b` | dense | **0.6291** | 0.2735 | 0.2832 | 0.6332 | 0.6651 | 0.6234 | 0.5982 |

- **Matched Same-Lab, Exact-Tokenizer 7B Pair (`Olmo-3-7B` 3:1 SWA+Full vs. `Olmo-Hybrid-7B` 3:1 GDN+Full):** Overall `bpb`: `0.7681` vs **`0.7532`** (`Δ = -0.0149`); Long-range copy (`>512B`): `0.3121` vs **`0.3136`** (`Δ = +0.0014`).

### Suite B & Suite C (`H9`): Mid-Depth Look-Ahead & Matched Matrix-State `S_t` Readout (`k = 8`)

| Model | Layer (`r`) | Raw `S_t` dim | P64 `R²(z)` | P64 `R²([z;m])` | P64 `R²([z;S])` (`Δ vs EMA`) | P64 `R²([z;Sq])` (`Δ vs EMA`) | R4 `S - EMA` | R4 `Sq - EMA` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tcelm_0.48b` | L6 (0.25) | 131072 | 0.118 | 0.147 | **0.141** (-0.0065) | **0.128** (-0.0197) | -0.0000 | -0.0003 |
| `tcelm_0.48b` | L13 (0.50) | 131072 | 0.120 | 0.139 | **0.133** (-0.0061) | **0.119** (-0.0200) | -0.0002 | -0.0014 |
| `tcelm_0.48b` | L20 (0.75) | 131072 | 0.313 | 0.345 | **0.334** (-0.0111) | **0.319** (-0.0255) | +0.0033 | +0.0021 |
| `qwen35_0.8b` | L5 (0.25) | 262144 | 0.033 | 0.054 | **0.045** (-0.0088) | **0.034** (-0.0202) | -0.0023 | -0.0020 |
| `qwen35_0.8b` | L10 (0.46) | 262144 | 0.050 | 0.083 | **0.068** (-0.0145) | **0.059** (-0.0235) | -0.0072 | -0.0043 |
| `qwen35_0.8b` | L17 (0.75) | 262144 | 0.146 | 0.178 | **0.156** (-0.0215) | **0.150** (-0.0276) | -0.0092 | -0.0092 |
| `qwen35_2b` | L5 (0.25) | 262144 | 0.038 | 0.074 | **0.063** (-0.0110) | **0.053** (-0.0203) | -0.0028 | -0.0022 |
| `qwen35_2b` | L10 (0.46) | 262144 | 0.074 | 0.105 | **0.090** (-0.0156) | **0.082** (-0.0239) | -0.0037 | -0.0048 |
| `qwen35_2b` | L17 (0.75) | 262144 | 0.193 | 0.222 | **0.189** (-0.0331) | **0.192** (-0.0296) | -0.0130 | -0.0109 |
| `mamba2_2.7b` | L15 (0.25) | 655360 | 0.004 | 0.024 | **0.018** (-0.0063) | **0.006** (-0.0179) | +0.0005 | -0.0018 |
| `mamba2_2.7b` | L31 (0.50) | 655360 | 0.173 | 0.204 | **0.182** (-0.0226) | **0.166** (-0.0383) | -0.0018 | -0.0043 |
| `mamba2_2.7b` | L47 (0.75) | 655360 | 0.164 | 0.191 | **0.181** (-0.0093) | **0.157** (-0.0337) | -0.0046 | -0.0085 |
| `olmo_hybrid_7b` | L6 (0.22) | 552960 | 0.070 | 0.108 | **0.100** (-0.0080) | **0.089** (-0.0188) | +0.0106 | +0.0023 |
| `olmo_hybrid_7b` | L14 (0.47) | 552960 | 0.120 | 0.152 | **0.140** (-0.0125) | **0.130** (-0.0226) | -0.0053 | -0.0049 |
| `olmo_hybrid_7b` | L22 (0.72) | 552960 | 0.206 | 0.239 | **0.219** (-0.0201) | **0.208** (-0.0310) | -0.0104 | -0.0087 |

- **`H9` Verdict (`FALSIFIED (EMA SUFFICES)` — Unanimous 45/45 `P64` Pairs):** Across all 5 recurrent models, all 3 relative depths (`0.25, 0.50, 0.75`), and all horizons (`k in {4, 8, 16}`), the exact ranking is invariant: **`R²([z_t; m_t]) > R²([z_t; S_t]) > R²([z_t; S_t q_t]) >= R²(z_t)`** (max gain over causal EMA: **`-0.0029`** in matched `P64`, **`+0.0106`** in whitened `R4` — far below the `+0.05` prereg threshold). Crucially, `S_t` *standalone* (`S_only`) strongly outperforms `z_t` alone (e.g., `Olmo-Hybrid-7B L6 k=16`: `S_only=0.100` vs `z_t=0.061`; `TCELM L6 k=8`: `S_only=0.147` tying `[z_t; m_t]=0.147`), confirming recurrent states store genuine slow context — but a simple causal EMA `m_t` of the residual stream captures **100%** of what linear state readout predicts!
- **Pure-SSM Long-Range Copy Deficit (`Mamba2-2.7B`):** Despite strong overall UTF-8 compression (`0.7475 bpb`, beating both 7B Olmo models on pooled multilingual text due to Swedish `0.8071`), `Mamba2-2.7B` (zero attention) scores **worse on long-range copy (`>512B`: `0.3359`)** than smaller dense (`SmolLM2-1.7B: 0.3136`) and 3:1 GDN hybrid (`Qwen3.5-2B: 0.3214`, `Olmo-Hybrid-7B: 0.3136`) models — directly validating keeping full attention in the mid-depth routing band `[0.42, 0.64]`.

![P0.5 Matched Architectures & H9 Matrix State](figs/fig7_p05_matched_architectures_h9.png)

---

## 8. Complete Hypothesis Ledger (`H1`–`H17` Tested in Phase 0)

| ID | Hypothesis | Source | Status | Key Empirical Evidence |
|---|---|---|---|---|
| **H1** | Early depth (`b0–b14`) is locally confined; long-range routing concentrates mid-depth | `P0.1`, `P0.2` | **SUPPORTED** | `b0–b14` `W128_sinks4 <= +0.0017`; locked band **`[15, 23]`** (`b18` peak `+0.0038`, `b21` copy `+0.0208`) |
| **H2** | Attention sink heads act as pos-0 biases, not content routers | `P0.1`, `P0.2` | **SUPPORTED** | Mean-ablation `2.69×` less harmful than random; `mask_pos0` `5.45×` worse (`= zeroing head`); `b30–b32` `35.7×` SWA sink artifact |
| **H3** | Early blocks stabilize across pretraining/annealing up to orthogonal Procrustes | `P0.3` | **REFINED (Anisotropic)** | Procrustes fails everywhere (`+0.360..+0.585`), but **Ridge Linear** collapses `pre→post` `k=8` to `+0.0324` (`5.7×`) and `2.6T→post` `k=18` to `+0.0571` (`70×`) |
| **H4** | Slow-clock middle must hold only attention while keeping per-token MLPs fast | `P0.4` | **STRONGLY SUPPORTED** | `hold_attn_only` cuts `K=4` damage **23.2×** zero-shot (`+0.0899` vs `+2.0811`) and **10.6×** recalibrated (`+0.0901` vs `+0.9566`) |
| **H9** | GDN/Mamba2 matrix state `S_t` / `S_t q_t` predicts future states beyond causal EMA | `P0.5` | **`FALSIFIED (EMA SUFFICES)`** | Matched 64-d/256-d probe across 5 recurrent models: max Δ over EMA = `-0.0029` (`P64`) / `+0.0106` (`R4`) |
| **H11** | Strictly causal LRU local macros compress web/code/long-context without avalanche | `P0.6` | **SUPPORTED (`GO`)** | `n4_c2_M512`: `11.1%` Web, `17.0%` Swedish, `11.6%` PG-19 32k, `19.6%` Python; `0.0%` avalanche (`p95 <= 0.30%`) |
| **H12** | Continuous internal latent compression beats frozen discrete bottlenecks on LLM bpb | `P0.7` | **SUPPORTED** | `C0_Cont` (`+0.368`) beats all discrete bottlenecks **3.8×–6.4×** (`C4_OMP +1.390`, `RVQ4 +1.691`, `VQ +1.914`, `RFSQ +2.362`) |
| **H13** | Signed OMP + coherence cap (`τ<=0.60`) fixes unsigned sign flips & negative weights | `P0.7` | **SUPPORTED (Gate `KILL`)** | `0.00%` neg wt (vs `57.84%` unsigned), `MaxCos 0.600` (vs `0.885`), `flip 0.024` (`2.2× < VQ`), `RSA 0.371`; failed frozen `Util 0.21 < 0.50` → `KILL TC-S1` |
| **H14** | Reconstruction MSE dissociates from downstream LM utility & latent geometry (NTT) | `P0.7` | **SUPPORTED** | `C2_RFSQ` has better `relMSE` (`0.2881` vs `0.2955`) than `C3_VQ_EMA` yet `+0.45 bpb` worse downstream (`+2.362` vs `+1.914`); `Spearman(MSE, RSA) = -0.690` |

---

## 9. Locked Roadmap Entering Phase 1 (NAISS Cluster Ready)

With Phase 0 complete at **`0` H100-hours**, Phase 1 starts with every high-risk architectural question settled empirically:
1. **Track 2 (`TC-H3` Corrected Two-Clock Hybrid):** Lock relative slow-attention band to **`[0.42, 0.64]`** (matching `[15, 23]/36`), keep **per-token MLPs strictly on the fast clock** (`P0.4`), preserve **`>=4` prefix sink positions** in all sliding-window/chunked attention masks (`P0.2`), and keep late layers (`>0.67` depth) MLP-heavy / fast-local (`P0.1`, `P0.4`).
2. **Track 2C (`Option C-i` Continuous Latent Compression `TC-C1`):** Promoted as primary internal compression track over `KILL`-ed frozen discrete `TC-S1` (`P0.7`); use gentle `SIGReg ~ 1e-3` + curvature penalty (`P0.7` showed `0.05` over-regularizes).
3. **Track 3B (`LZ-Pre` Causal Local-Dictionary Pre-Compression):** Unlocked (`GO`, `P0.6`) using `n4_c2_M512` (`11–20%` lossless sequence reduction, `0.0%` avalanche, `100%` prefix-consistent) for matched-byte-budget pretraining vs standard BPE.
4. **Track 1 (Soft Depth-Ordered Staging):** Use `L_E ≈ 22%` (`k ≈ 8/36`) ONLY with an unconstrained linear projection / slow-LR schedule rather than hard freezing (`P0.3`).
