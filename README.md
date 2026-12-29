# qwen_tcelm — Adaptive Compression, Two-Clock Hybrids & Small-LM Pretraining Research

An open, preregistered pretraining and architecture research repository studying **where adaptive, multi-rate compression belongs in language model pretraining**, built on a unified PyTorch / Flash Linear Attention (`fla`) stack in the Qwen3.5 hybrid layout (`[Gated DeltaNet × 3, Gated Attention]`, weights directly loadable into `transformers`' `Qwen3_5ForCausalLM`).

> **Scope of this branch (`phase1-adaptive-compression`):** Hosts the active **Adaptive Compression & Two-Clock Pretraining** program (Phases 0, 1, and 1B complete; Phase 2 `0.5B` scaling underway), building directly on two completed foundation studies in the same codebase:
> - **TCELM 0.48B** (tag `tcelm-interventions-2026-12`): 5-seed hybrid baseline, internal-state geometry/dynamics analyses, and 7 preregistered training interventions.
> - **swe_llm 0.5B** (branch `swe`): Morphology-aware vs. byte-level BPE Swedish tokenizer screens (`swe-data-v1`), plus hosted evaluation/training runs for the external **Prelude 9B** project.
>
> **Published artifacts:** Code, configs, preregistrations, evaluation harnesses, exact run metrics/JSONs, and synthesis reports are tracked in git. Raw training data, model weights, and per-item benchmark dumps stay local.

### Reading Guide

| Document | Contents |
|---|---|
| [`docs/Adaptive_Compression_TwoClock_Blueprint.md`](docs/Adaptive_Compression_TwoClock_Blueprint.md) | Master architectural blueprint, formal specifications, compute math, and hypothesis register (`H1`–`H22`) *(interactive HTML: [`Adaptive_Compression_TwoClock_Blueprint.html`](docs/Adaptive_Compression_TwoClock_Blueprint.html))* |
| [`reports/phase0/PHASE0_REPORT.md`](reports/phase0/PHASE0_REPORT.md) | Complete Phase 0 diagnostic synthesis (`P0.1`–`P0.7`, 7 publication figures) |
| [`reports/phase0/p08b_nltok_scale_audit.md`](reports/phase0/p08b_nltok_scale_audit.md) | 116-run (`32k–512k`) non-linear tokenization (`NL-Tok`) scaling & confound audit |
| [`docs/twoclock_latent_reasoning_roadmap.md`](docs/twoclock_latent_reasoning_roadmap.md) | Clock-stride scaling, Phase 0 latent probes (`0A–0C`), `SIGReg v2` fix pack, and non-greedy latent reasoning items (`1–4`) |
| [`reports/TCELM_results_2026-12.md`](reports/TCELM_results_2026-12.md) & [`INTERIM_RESULTS.md`](INTERIM_RESULTS.md) | Final TCELM 0.48B report and consolidated `swe_llm` / Prelude summaries |
| [`DECISIONS.md`](DECISIONS.md) & [`docs/prereg/`](docs/prereg/) | Timestamped decision ledger and preregistered experimental gates |

---

## Key Findings at a Glance

1. **Zero-cost Phase 0 probes settled core architectural boundaries before cluster spend.** Across `P0.1`–`P0.7` on OpenEuroLLM Prelude 9B and 7 external models (`0.48B–9B`):
   - True long-range attention & induction localize to mid-depth **`[0.42, 0.64]`** (`b15–b23` of 36), while omitting `>= 4` prefix sink slots in sliding-window scans causes a **27×–36× late-layer sink artifact** (`b30–b32`).
   - Holding **only attention** at chunk stride `K = 4` while keeping per-token MLPs fast reduces degradation **23.2× zero-shot** (`10.6×` recalibrated) relative to freezing full middle blocks — locking the dual-stream `TC-H3` architecture.
   - Across all 5 recurrent models tested (`45/45` depth × horizon pairs), reading Gated DeltaNet / Mamba-2 matrix state `S_t` **never beats a simple causal EMA** on mid-depth lookahead (`H9` falsified).
   - Continuous internal bottlenecks beat all frozen discrete quantizers (`Signed OMP`, `RVQ`, `VQ`, `RFSQ`) by **3.8×–6.4×** (`P0.7`), triggering a preregistered `KILL` on frozen discrete `TC-S1` and promoting continuous `TC-C1`.
2. **3:1 Gated DeltaNet / Full Attention (`B1`) dominates both dense (`B0`) and pure-GDN (`B2`) at `280M × 6B`.** `B1` beats dense `B0` by **`−0.0171 bpb`** on `val_fwe` (`0.8509` vs. `0.8680`) with **2.9× smaller 4k cache** (`22.2` vs. `64.0 MB`) and far stronger long-range KV retrieval (`85.9% / 60.9%` vs. `50.0% / 31.2%`), while pure-GDN `B2` collapses to `0.0%` synthetic KV exact match.
3. **Soft depth-ordered staging (`Track 1 · S2`) delivers direct cooldown savings without myopia.** Freezing the bottom `21–25%` of layers during the final 20% WSD (`1−√`) decay saves **`+16.1%` wall-clock throughput** and **`−16.2%` peak VRAM** at `0.48B` for `+0.0020 bpb` (and *improves* synthetic KV NLL); at `280M × 6B`, plain hard-freezing costs `+0.0039 bpb` with verbatim copy unchanged. Adding a residual linear `StageAdapter` recovers `< 0.0002 bpb`, so plain hard-freeze wins on simplicity and zero inference cost.
4. **Two-Clock hybrids (`Track 2`) confirm the `P0.4` dual-stream law, expose a 4-D `SIGReg` collapse trap, and unlock latent test-time scaling once cured (`Phase 1B v2`).**
   - At `280M × 6B`, dual-stream `TC-H3` (`0.8567`) and `TC-C1` (`0.8569`) beat `B2` (`0.8590`), dense `B0` (`0.8680`), and full chunk-rate `TC-H2`/`TC-H1` while using `7%` fewer FLOPs/tok and `11%` faster 4k prefill than `B1`, though trailing `B1` by `+0.0058 bpb` and lagging on `kv_3800` retrieval.
   - Diagnostic Probe `0A` revealed that 1D sliced `SIGReg v1` collapsed `TC-C1` onto **4 slow Gaussian dimensions** (`PR = 3.86`, `d99 = 4`).
   - Replacing it with **`SIGReg v2`** (per-channel variance floor + off-diagonal isotropy + standardized curvature) restored full-rank geometry (**~150× higher participation ratio**, `PR = 459–612`, `d99 = 735–746 / 768`) across all `110M × 2B` Phase 1B v2 models:
     - **`TC-C1-Loop v2`** comes within `+0.0034 bpb` of `B1`, beats `B1` on `kv_1024` (`26.6%` vs. `17.2%` EM) and `kv_3800` (`4.7%` vs. `0.0%`), and **monotonically improves KV retrieval across test-time thinking loops `T_think = 1 → 8`**.
     - **`TC-C1-FM v2`** (next-chunk world model + conditional OT flow matching, zero inference overhead when dropped) raises **`kv_1024` EM to `40.6%` (`+23.4 pp` over `B1`)** on `copy_lookup` (and `42.2%` vs. `B1`'s `29.7%` under beam `B = 4`), while running faster than `B1` (`0.79` vs. `0.85` GFLOP/tok).
5. **Causal local macro-compression (`Track 3B · LZ-Pre`) works mechanically but loses to probability-mass splitting.** At `280M × 6B`, `LZ-Pre` achieves `10.1%` sequence compression and nearly ties `B1` on repetitive `val_cosmo` (`+0.0015 bpb`), but lags on `val_fwe` (`+0.0154 bpb`) and `copy_long` (`0.3553`). Our diagnostic audit isolated the root cause: when a local macro target is active, the base first-token `u_1` still outscores the true macro **`48.6%` of the time**, wasting **`1.76 bits`** per macro target, alongside `27.9%` teacher-forced boundary skipping on synthetic KV values.
6. **Non-linear / discontinuous tokenization (`Track 3C · NL-Tok`) achieves `100%` valid crossing-span generation and `~15%` compression in a `110M` bilingual `SV+EN` pilot.** Factored dual-head `NL2b` (`(tok_id, gap_k)`) reaches **`100.0%` valid free-generation decode rate**, `5.64` bytes/tok (vs. `4.92` for standard BPE `B0`), only `0.0010 bpb` gap-head overhead, and `93.4%` discontinuous minimal-pair accuracy (`99.2%` on Swedish double definiteness). On `NL1-fixed`, `15%` stochastic derivation dropout cuts aggregate BPB by **`−0.0175` to `−0.0216 bpb`**.

---

## Methodology

### 1. Research Question & Three Compression Axes

Standard autoregressive subword Transformers lock three choices together before training begins: (1) a fixed, contiguous subword boundary, (2) a uniform per-token depth clock across every block and KV cache, and (3) a uniform optimization schedule across all layers. We relax each axis **independently first** under preregistered pass/kill gates, composing only verified winners:

| Axis | Track | Mechanism | Core Hypothesis Tested |
|---|---|---|---|
| **Training schedule** | **Track 1 (`S2` Soft Staging)** | Freeze bottom `21–25%` of layers during the final 20% WSD (`1−√`) LR cooldown (with/without residual linear `StageAdapter`) | Lower layers stabilize early; top-only decay saves backward FLOPs & VRAM without hard gradient-cut myopia |
| **Internal depth clock & latent space** | **Track 2 (`TC-H* / TC-C1 / Loop / FM / Pyr / Dyn`)** | Per-token Gated DeltaNet + anchor attention in `E`/`D`; chunk-rate (`K=4`, pyramidal `2→4→8`, or causal dynamic) global attention in mid-depth `R` (`[0.42, 0.64]`), optionally regularized by `SIGReg v2` + latent recurrence / world-model FM | Reallocate FLOPs & KV cache from uniform token-rate layers into cheap slow-clock computation and test-time latent reasoning without sacrificing long-range lookup |
| **Input/output boundary (dynamic)** | **Track 3B (`LZ-Pre`)** | Strictly causal, prefix-consistent per-document LRU macro-token table (`n ≤ 4`, `c_min = 2`, `M = 512`) embedded via a zero-init residual `HashMeanEPHN` hypernetwork | Compress document-local repetitions online (`11–20%`) and relieve DeltaNet overwriting while keeping exact base-vocab UTF-8 BPB |
| **Input/output boundary (non-linear)** | **Track 3C (`NL-Tok`)** | MDL-gated Skip-BPE over discontinuous frames `(a, □, b)` (split syntax, double definiteness, paired delimiters), decoded via zero-delimiter fixed-arity `NL1-fixed` or collision-free crossing-capable dual-head `NL2b` (`(tok_id, gap_k)`) | Break the contiguous free-monoid assumption at matched `V = 128k` against standard BPE (`B0`) and contiguous multi-word SuperBPE (`B1-MW`) |

*(Track 3A — Curriculum Implicit Neural Tokenizers — is specified in the blueprint and held pending Track 3B/3C outcomes.)*

### 2. Measurement Protocol & Anti-Confound Guardrails

Because prior work and our own `TCELM` / `swe_llm` studies showed that **Stage-1 compression/reconstruction metrics sharply dissociate from downstream LM utility** (`H14`), every experiment enforces a standardized evaluation and accounting discipline:

- **Exact UTF-8 `docval bpb` (tokenizer-invariant):** Bits per raw UTF-8 byte scored from document start on pinned validation splits (`val_fwe`, `val_cosmo`, `val_web_raw` at `~25M` tokens each for English; `val_sv` + `val_en` for bilingual `NL-Tok`). Any auxiliary bit cost (such as `NL2b`'s conditional gap head `−log2 P(k_t | ctx_<t, tok_t)`) is strictly summed into total BPB.
- **Copy & associative-retrieval stratification:** Every checkpoint is evaluated on `copy_long` (repeated n-grams `> 128B` / `> 512B`), `copy_short`, `noncopy`, and synthetic key-value associative lookup at `ctx ≈ 1024` (`kv_1024`) and `ctx ≈ 3800` (`kv_3800`) — exposing silent lookup collapse that aggregate BPB hides.
- **Iso-Data vs. Iso-FLOP & Systems Accounting:** Every run logs exact total training FLOPs/token (backbone + embeddings + auxiliary heads), effective KV layers and total cache footprint (KV + recurrent DeltaNet state) at `S = 4096`, and 4k prefill latency. Tokenization arms (`Track 3C`) are evaluated at **both** matched raw UTF-8 bytes (**Iso-Data**) and matched training steps/FLOPs (**Iso-FLOP**).
- **Dynamic gradient-dose calibration (`D-062`):** Auxiliary losses (`SIGReg`, curvature, world-model/FM) use a proportional controller targeting a fixed ratio of auxiliary-to-CE gradient norm (`D* = 0.05`) so interventions neither vanish nor destabilize pretraining.
- **Manifold & export fidelity checks:** Latent spaces are audited for participation ratio (`PR`), effective dimensionality (`d90 / d99`), pairwise cosine, and linear predictability (`R²`); every exported checkpoint must pass `M14` HF-reload parity (`logit_cos >= 0.99999`).
- **Two-stage screening:** Zero-cost diagnostic gates (`Phase 0`, local DGX Spark GB10) lock architectural bounds before Chinchilla-regime `280M × 6B` (`~21` tokens/param) and `110M × 2B` screens on NAISS Berzelius Hopper (`H200`).

### 3. Corrected Two-Clock Architecture (`Track 2`)

```text
Fast Encoder E (per-token GDN [+ anchor Attn], layers 0..b_lo-1):
    h_t = E(x_{<=t})                                              ∀ t ∈ {1..T}

Causal Chunk Pooling (stride K=4, pyramidal K=2→4→8, or causal dynamic gate):
    u_m = Pool(h_{mK+1 .. (m+1)K})                                once per chunk m
    c_m = Bottleneck(u_m)                                         (optional SIGReg v2 + Curv / FM head)

Slow Reasoner R (mid-depth band [0.42, 0.64], T_think ∈ {1..8} loops, >=4 prefix sink slots):
    z_m = R_Attn(z_{<m}, c_{<=m}; T_think)                        (in TC-H3/C1: per-token MLPs stay on fast stream!)

Strictly Causal Injection into Fast Decoder D (m(t) = last completed chunk strictly < t):
    h̃_t = h_t + g · RMSNorm(U · z_{m(t)})
    p(x_{t+1} | x_{<=t}) = softmax(W_head · D(h̃_{<=t}))           exact UTF-8 bpb
```

- **`TC-H1` vs. `TC-H2` vs. `TC-H3`:** `TC-H1` (concat+proj pool) and `TC-H2` (mean pool) run entire blocks (`Attn + MLP`) in `R` at chunk rate `K = 4`. **`TC-H3`** (dual-stream, locked by `P0.4`) runs *only attention* in `R` at chunk rate while keeping **per-token MLPs on the fast stream**. `TC-H3 (GDN E/D)` strips all token-level attention outside `R` to test the pure zero-bypass KV floor (`EffKV = 1.0`, `16×` smaller KV than dense `B0`).
- **Phase 1B v2 (`SIGReg v2` + Extensions):** After Probe `0A` caught 4-D carrier collapse in 1D sliced `SIGReg v1`, **`SIGReg v2`** adds a per-channel variance floor (`var_weight = 0.5`), `log1p` off-diagonal correlation isotropy (`iso_weight = 0.15`), and channel-standardized curvature (`curv_ratio = 0.05`). On this full-rank manifold, Phase 1B tests:
  - **`TC-C1-Loop v2`:** Cycles `T_think ∈ {1, 2, 4}` chunk-rate passes through `R` during training; evaluates test-time compute scaling across `T_think ∈ {1, 2, 4, 6, 8}`.
  - **`TC-C1-FM v2`:** Jointly trains a deterministic next-chunk dynamics predictor (`h = 1, 2`) and conditional optimal-transport flow-matching velocity head (`hidden = 512`) on `R`'s exit latents (auxiliary head adds `0` inference cost when omitted).
  - **`TC-Pyr v2`:** Pyramidal multi-scale clock `K = 2 → 4 → 8` across the 3 layers of `R`.
  - **`TC-Dyn v2`:** Causal 2-layer `[x_t, x_t − x_{t−1}]` + cosine boundary router (`min_span = 2`, `max_span = 12`) with H-Net rate-balance loss targeting `K̄ = 4.0`.

---

## Current Results

### 1. Phase 0 — Zero-Cost Architectural Gates (`0` Cluster GPU-hours)

All Phase 0 diagnostics (`P0.1`–`P0.7` on OpenEuroLLM Prelude 9B and 7 external models `0.48B–9B`; `P0.8` / `P0.8b` CPU tokenizer audits) completed locally on DGX Spark before launching cluster training.

| Experiment | Target Question | Key Measured Outcome | Locked Gate Decision |
|---|---|---|---|
| **`P0.1` + `P0.2`** | Block anatomy, 258 sink heads & 4k sliding-window scan (Prelude 9B) | `b0–b14` locally confined (`<= +0.0017 bpb`); long-range & induction peak in **`[15, 23]`** (`b18` peak `+0.0038`, `b21` induction `+0.0208` copy); naive SWA without prefix sinks causes a **27×–36× artifact** at `b30–b32` | **LOCK `R` band `[0.42, 0.64]`**; always keep **`>= 4` prefix sink slots** |
| **`P0.3`** | Cross-checkpoint splicing (`2.6T` & `pre-anneal` → `post-anneal`) | Orthogonal Procrustes fails everywhere (`+0.360..+0.585`); Ridge linear cuts `pre→post` `k=8` **5.7×** (`+0.0324`, below decay gap) and `2.6T→post` `k=18` **70×** (`+0.0571`) | Anisotropic linear drift confirmed; test Track 1 `S2` around `L_E ≈ 21–25%` ± linear adapter |
| **`P0.4`** | Held middle on `[15, 23]`: full block vs. attention-only (`K = 4`) | `hold_attn_only` = `+0.0899` vs. `hold_full` = `+2.0811` (**23.2× smaller** zero-shot; **10.6× smaller** after recalibration); late control `[24, 32]` `+0.0422` (**35.4× smaller**) | **LOCK `TC-H3`** (chunk-rate attention + **per-token MLPs**) |
| **`P0.5`** | Matched recurrent/hybrid/dense (`0.48B–9B`) & `H9` matrix-state `S_t` readout | Across 8 models (incl. exact-tokenizer `Olmo-3-7B` vs. `Olmo-Hybrid-7B`, `0.7681` vs. `0.7532 bpb`), `S_t` / `S_t q_t` **never beats causal EMA** (`45/45` `P64` pairs, max `Δ = −0.0029`); pure-SSM `Mamba2-2.7B` trails smaller hybrids on `copy_long` | **`H9` FALSIFIED** (causal EMA suffices); confirms keeping global attention in mid-depth |
| **`P0.6`** | Causal per-doc LRU macro audit (`LZ-0`, 4 domains) | `n4_c2_M512`: `11.1%` Web, `17.0%` Swedish, `11.6%` PG-19 32k, `19.6%` Python savings; `59–63%` copy5 overlap; `0.0%` avalanche; `100%` prefix-consistent | **`GO` — Unlock Track 3B (`LZ-Pre`)** |
| **`P0.7`** | Internal latent-compressor zoo at `b_lo = 15` (8 models × 4 axes) | Continuous `C0_Cont` (`+0.368`) beats all frozen discrete **3.8×–6.4×** (`C4_OMP +1.390`, `RVQ4 +1.691`, `VQ +1.914`, `RFSQ +2.362`); `C4_OMP` fails utilization (`0.21 < 0.50`); `RFSQ` confirms `H14` MSE-vs-bpb dissociation | **`KILL` frozen `TC-S1`** → Promote continuous **`TC-C1`** |
| **`P0.8` / `P0.8b`** | `NL-Tok` scaling & confound audit (`116` runs, `V ∈ {32k..512k}`, `SV/EN/DE/Code`) | `116/116` byte-exact round-trip; confirms `M24` (`−2+1+1=0` delimiter tax on `NL1-raw`); clause walls cut `Clause_open` to `0.0%`; `NL1-fixed` & `NL2b` beat matched `B0` & `B1-MW` on `5/5` primary `128k–256k` cells (`B/step`, `H1`, `H2_KN`) | **`STRICT PASS` — Promote `NL1-fixed` & `NL2b` to Track 3C LM pilot** |

---

### 2. Phase 1 — `280M × 6B` Chinchilla-Regime Screen (`12/12` Arms, NAISS H200)

All primary models share a 16-layer, `d = 1024`, `ffn = 2816` backbone with SmolLM2 vocabulary (`V = 49,152`), trained for `5,722` steps (`6.000B` tokens = `~21` tokens/param, WSD `1−√` decay over the final 20% from `4.8B`) on FineWeb-Edu-dedup (85%) + Cosmopedia-v2 (15%). All `12/12` exports passed `M14` reload parity. Reports live in [`reports/naiss_phase1/`](reports/naiss_phase1/).

| Arm | Track / Architecture | Params | Train GFLOP/tok | 4k Cache (`EffKV`) | `val_fwe` bpb ↓ | `val_cosmo` bpb ↓ | `val_web_raw` bpb ↓ | `copy_long` bpb ↓ | `kv_1024` EM ↑ | `kv_3800` EM ↑ | 4k Prefill (ms) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B1`** *(primary anchor)* | 3:1 GDN / FullAttn (`12 GDN + 4 Attn`) | 266.7M | 1.75 | 22.2 MB (`4.0`) | **0.85090** | **0.49477** | **0.90316** | **0.2126** | **85.9%** | **60.9%** | 30.1 |
| **`B2`** | Pure GDN (`16 GDN`, lookup floor) | 273.1M | 1.70 | 8.3 MB (`0.0`) | 0.85896 | 0.49925 | 0.91060 | 0.3041 | 0.0% | 0.0% | 35.3 |
| **`B0`** | Dense Gated Attention (`16 Attn`) | 247.5M | 1.89 | 64.0 MB (`16.0`) | 0.86796 | 0.51176 | 0.91997 | 0.2215 | 50.0% | 31.2% | **14.4** |
| **`B1 @ 4B`** | `B1` decayed at `4.0B` (TE/FE curve) | 266.7M | 1.75 | 22.2 MB (`4.0`) | 0.86923 | 0.51483 | 0.92039 | 0.2184 | 71.9% | 51.6% | 30.4 |
| **`S2-Freeze`** | Track 1: bottom 4/16 frozen during `4.8B→6B` decay | 266.7M | 1.75* | 22.2 MB (`4.0`) | 0.85499 | 0.49820 | 0.90725 | 0.2130 | 81.2% | 50.0% | 29.4 |
| **`S2-Freeze+Lin`** | Track 1: `S2-Freeze` + L4 residual `StageAdapter` | 267.8M | 1.75* | 22.2 MB (`4.0`) | 0.85484 | 0.49807 | 0.90709 | 0.2131 | 82.8% | 48.4% | 30.6 |
| **`TC-H3`** | Track 2: dual-stream chunk-4 attn (`L7..10`) + fast MLPs | 266.1M | 1.63 | 20.7 MB (`4.0`) | 0.85666 | 0.49757 | 0.90902 | 0.2189 | 56.2% | 4.7% | 26.9 |
| **`TC-C1`** | Track 2: `TC-H3` + `SIGReg+Curv` v1 (`D-062`) | 266.1M | 1.63 | 20.7 MB (`4.0`) | 0.85686 | 0.49955 | 0.90923 | 0.2192 | 57.8% | 9.4% | 27.1 |
| **`TC-H2`** | Track 2: mean-pool full chunk-4 `R` (`L7..10`) | 263.0M | **1.47** | 20.7 MB (`4.0`) | 0.86126 | 0.50607 | 0.91426 | 0.2163 | 20.3% | 1.6% | 26.1 |
| **`TC-H1`** | Track 2: concat-pool full chunk-4 `R` (`L7..10`) | 270.3M | 1.48 | 20.7 MB (`4.0`) | 0.86409 | 0.50893 | 0.91636 | 0.2179 | 45.3% | 7.8% | 26.6 |
| **`TC-H3 (GDN E/D)`** | Track 2: zero-bypass (pure GDN in `E`/`D`, chunk-4 `R` only) | 271.0M | 1.59 | **10.2 MB (`1.0`)** | 0.86307 | 0.50304 | 0.91523 | 0.3147 | 0.0% | 0.0% | 31.3 |
| **`LZ-Pre`** | Track 3B: `B1` + causal `n4_c2_M512` macros + `HashMeanEPHN` | 268.6M | 1.75 | 22.2 MB (`4.0`) | 0.86625 | 0.49623 | 0.91472 | 0.3553 | 4.7% | 1.6% | 35.7 |

*\*`S2` arms freeze layers `0..3` (25% of depth) during the final 20% cooldown, reducing backward compute and activation VRAM on those steps. Full-scale `0.48B` Track 1 confirmation ([`track1_s2_0p48B_summary.md`](reports/phase1_local/track1_s2_0p48B_summary.md)): freezing bottom `6/28` layers (`21.4%`) during `2.0B → 2.5B` cooldown yielded **`+16.1%` steady tok/s**, **`−16.2%` peak VRAM**, `+0.00198 bpb` 3-split mean, and **improved** `kv_1024` / `kv_3800` NLL (`−0.013` / `−0.028 nats`), while `StageAdapter` recovered only `−0.00007 bpb`.*

**Key Phase 1 takeaways:**
- **`P0.4` validated at scale (and 105M-token smokes overturned):** In the 105M-token Spark smoke ([`tier_a_summary.md`](reports/phase1_local/tier_a_summary.md)), `TC-H2` ranked #1 (`−0.052 bpb` vs. `B1`). At full Chinchilla `6B` tokens, the ordering flipped cleanly to match `P0.4`: dual-stream **`TC-H3` (`0.8567`)** and **`TC-C1` (`0.8569`)** beat full chunk-rate `TC-H2` (`0.8613`) and `TC-H1` (`0.8641`), and `TC-H1` concat-pooling preserved more than twice `TC-H2`'s synthetic KV retrieval (`45.3%` vs. `20.3%`, confirming `H8`).
- **Token-level anchor attention is required for exact copying:** Stripping all token-level attention outside `R` (`TC-H3 GDN E/D`, `EffKV = 1.0`, `10.2 MB` cache) matches pure-GDN `B2`'s retrieval collapse (`0.0%` KV EM, `copy_long = 0.3147`). Keeping full-resolution attention anchors flanking `R` is therefore locked into Phase 2 designs.
- **Mechanistic diagnosis of `LZ-Pre` ([`diag_lz_pre_280m.json`](reports/naiss_phase1/diag_lz_pre_280m.json)):** `LZ-Pre` genuinely learns and relies on macro representations — disabling local macros at eval (`p_local = 0`) worsens `val_fwe` by `+0.0687 bpb` (`0.8634 → 0.9321`), and multi-token targets achieve strong compression (`0.336 bpb` on `len = 4` macros). Its deficit vs. `B1` comes from **three concrete mechanisms**:
  1. **Output probability-mass splitting:** At active macro positions, the base first-token `u_1` still beats the true macro `48.6%` of the time (`mean_p_true_macro = 0.240` vs. `mean_p_first_base_u1 = 0.177`), costing **`1.76 bits`** per macro target.
  2. **Boundary skipping on KV retrieval:** `27.9%` of gold value tokens fall inside merged macros and are skipped under teacher forcing (`64/64` prompts).
  3. **CPU encoding bottleneck:** Online macro encoding consumes `39.7%` of forward wall time.

---

### 3. Phase 1B — Latent Manifold Fix Pack, Test-Time Looping & Clock Extensions (`110M × 2B`, `11/11` Arms)

#### Phase 0 Latent Probes on `280M` Checkpoints ([`phase0_latent_probes_280m.json`](reports/phase0_latent_probes/phase0_latent_probes_280m.json))
Before launching Phase 1B, three eval-only probes on the completed `280M × 6B` checkpoints diagnosed why `TC-C1` underperformed on long-range KV retrieval:
- **Probe `0A` (Manifold Geometry):** Unregularized `TC-H3` maintained a rich `1024`-d manifold (`PR = 163.1`, `d99 = 939`, `h=1` Ridge `R² = 0.374`), whereas **`TC-C1` collapsed onto 4 inflated slow Gaussian directions** (`PR = 3.86`, `d99 = 4`, `raw_norm = 4,804`) because 1D sliced Epps–Pulley can be satisfied by a low-rank Gaussian while `curv_ratio = 0.25` rewarded low-D drift.
- **Probe `0B` (Boundary Alignment):** Predictive entropy + `min_span = 2` achieved **`86.5%` word-start alignment** (`+12.3 pp` vs. fixed `K = 4`) and `19.1%` end-of-chunk punctuation (`~2×` fixed `K = 4`).
- **Probe `0C` (Zero-Retraining Chunk Beam Search):** Chunk-level beam search (`B = 4`) lifted `280M TC-C1` `kv_1024` exact match by **`+14.1 pp`** (`57.8% → 71.9%`).

#### `110M × 2B` Micro-Screen: `SIGReg v1` vs. Anti-Collapse `SIGReg v2` ([`reports/naiss_phase1b_110m/`](reports/naiss_phase1b_110m/))

All arms share a 12-layer, `d = 768`, `ffn = 2048` backbone (`~128M` total / `90M` non-embedding params), trained for `1,907` steps (`2.000B` tokens) on NAISS H200.

| Arm | Variant & Clock Structure | GFLOP/tok | 4k Cache (`EffKV`) | Manifold `PR` (`d99` / 768) | `val_fwe` bpb ↓ | `val_cosmo` bpb ↓ | `val_web_raw` bpb ↓ | `kv_1024` EM ↑ | `kv_3800` EM ↑ | 4k Prefill (ms) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B1`** *(control)* | 3:1 GDN / FullAttn (`9 GDN + 3 Attn`) | 0.85 | 15.5 MB (`3.0`) | — | **0.94713** | **0.60153** | **0.99632** | 17.2% | 0.0% | 22.7 |
| **`TC-C1-Loop v2`** | `SIGReg v2` + looped `R` (`T ∈ {1,2,4}`, eval `T=4`) | 0.84 | 13.7 MB (`2.8`) | **573.3** (`738`) | **0.95052** | **0.60443** | **1.00027** | 26.6% | 4.7% | 28.0 |
| **`TC-C1-FM v2`** | `SIGReg v2` + world model + OT Flow Matching | **0.79** | 13.7 MB (`2.8`) | **545.6** (`739`) | 0.95200 | 0.60580 | 1.00169 | **40.6%** | 4.7% | 21.1 |
| **`TC-Pyr v2`** | `SIGReg v2` + pyramidal `R` (`K = 2 → 4 → 8`) | 0.80 | 14.2 MB (`2.9`) | **601.3** (`746`) | 0.95293 | 0.60676 | 1.00255 | 9.4% | 1.6% | 21.9 |
| **`TC-C1-LoopFM v2`** | `SIGReg v2` + Loop + FM combo | 0.84 | 13.7 MB (`2.8`) | — | 0.95306 | 0.60749 | 1.00233 | 26.6% | 1.6% | 29.1 |
| **`TC-Dyn v2`** | `SIGReg v2` + causal dynamic gate (`min_span=2`) | **0.79** | 13.7 MB (`2.8`) | **458.8** (`740`) | 0.95337 | 0.60700 | 1.00350 | 21.9% | 1.6% | 23.8 |
| **`TC-C1 v2`** | `SIGReg v2` + fixed `K = 4` dual-stream `R` | **0.79** | 13.7 MB (`2.8`) | **612.1** (`735`) | 0.95345 | 0.60701 | 1.00332 | 0.0% | 0.0% | **20.9** |
| *`TC-C1-FM v1`* *(collapsed)* | `SIGReg v1` + world model + FM | 0.79 | 13.7 MB (`2.8`) | *4.6 (`5`)* | 0.95297 | 0.60597 | 1.00285 | 37.5% | 3.1% | 20.6 |
| *`TC-C1 v1`* *(collapsed)* | `SIGReg v1` + fixed `K = 4` | 0.79 | 13.7 MB (`2.8`) | *3.9 (`4`)* | 0.95345 | 0.60679 | 1.00328 | 23.4% | **6.2%** | 21.0 |
| *`TC-C1-Loop v1`* *(collapsed)* | `SIGReg v1` + looped `R` | 0.84 | 13.7 MB (`2.8`) | *13.4 (`15`)* | 0.95368 | 0.60681 | 1.00355 | 10.9% | 1.6% | 28.2 |
| *`TC-Pyr v1`* *(collapsed)* | `SIGReg v1` + pyramidal `K = 2 → 4 → 8` | 0.80 | 14.2 MB (`2.9`) | *4.7 (`5`)* | 0.95444 | 0.60764 | 1.00434 | 14.1% | 3.1% | 21.6 |

**Latent reasoning & test-time scaling findings ([`phase1b_latent_reasoning_eval_110m.json`](reports/naiss_phase1b_110m/phase1b_latent_reasoning_eval_110m.json)):**
- **Full-rank manifold restoration (`SIGReg v2`):** Every v2 arm maintains `PR = 459–612`, `d99 = 735–746 / 768`, `top1_var_share <= 0.025`, and near-zero pairwise cosine (`0.0005–0.0014`) — a **~150×** increase in effective rank over `v1`.
- **Genuine test-time loop scaling (`TC-C1-Loop v2` vs. `v1`):** On the latent-eval suite, scaling test-time loops `T_think = 1 → 2 → 4 → 6 → 8` on `TC-C1-Loop v2` monotonically improves associative retrieval — `kv_1024` NLL drops `0.773 → 0.762 → 0.756 → 0.749 → 0.748` (`35.9% → 37.5%` EM), `kv_3800` NLL drops `1.549 → 1.539 → 1.521 → 1.508 → 1.499`, and `val_fwe_small` peaks at `T = 4` (`0.96844 → 0.96797`) — whereas collapsed `Loop v1` shows zero scaling (`kv_1024` NLL flat at `1.203 → 1.204`, `3–5%` EM).
- **World-model supervision & beam search (`TC-C1-FM v2`):** Jointly training the next-chunk dynamics + FM head dramatically strengthens retrieval (**`40.6%` greedy `kv_1024` EM vs. `B1`'s `17.2%`** on `copy_lookup`, and **`31.3% → 42.2%`** from `B = 1 → 4` on the latent-eval beam suite vs. `B1`'s `25.0% → 29.7%`) while running faster than `B1`. On the full-rank manifold, the deterministic `h = 1` world-model head beats persistence (`R² = 0.269` vs. `0.156`, `cos = 0.638` vs. `0.582`), while multi-step Heun ODE sampling in 768-D still requires tuning (`R² < 0`).

---

### 4. Track 3C (`NL-Tok`) — `110M` Bilingual `SV+EN` Pilot (`V = 128k`)

Completed 5-arm pilot (`110M` non-embedding hybrid, `V = 128,000` bilingual Swedish + English, [`reports/phase1_local/nltok_pilot/summary.md`](reports/phase1_local/nltok_pilot/summary.md)), comparing standard BPE (`B0`), contiguous multi-word SuperBPE (`B1-MW`), fixed-arity discontinuous `NL1-fixed` (`0%` and `15%` derivation dropout), and crossing-capable factored dual-head `NL2b` (`(tok_id, gap_k)`) under both **Iso-FLOP** (`325.6M` tokens) and **Iso-Data** (`1.60 GB` raw UTF-8).

| Arm | Regime | `val_sv` bpb ↓ | `val_en` bpb ↓ | Combined bpb ↓ | Gap-Head bpb | Bytes/tok ↑ | Valid Free-Gen ↑ | Discont. MP All ↑ (`SV-PV` / `SV-DD` / `EN-PC` / `Delim`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`B0`** (standard BPE) | Iso-FLOP | **1.1077** | **1.1240** | **1.1158** | 0.0000 | 4.92 | 100.0% | 94.1% (`89.1 / 99.2 / 88.3 / 100.0`) |
| **`B1-MW`** (SuperBPE) | Iso-FLOP | 1.1125 | 1.1305 | **1.1215** | 0.0000 | 5.61 | 100.0% | 92.4% (`90.6 / 96.9 / 82.0 / 100.0`) |
| **`NL2b`** (dual-head) | Iso-FLOP | 1.1144 | 1.1323 | **1.1234** | 0.0010 | 5.64 | **100.0%** | 93.4% (`90.6 / 99.2 / 83.6 / 100.0`) |
| **`NL1-fixed` (drop 15%)** | Iso-FLOP | 1.1197 | 1.1378 | **1.1287** | 0.0000 | **5.68** | 99.2% | 93.0% (`82.8 / 100.0 / 89.1 / 100.0`) |
| **`NL1-fixed` (drop 0%)** | Iso-FLOP | 1.1357 | 1.1567 | **1.1462** | 0.0000 | **5.68** | 99.2% | **95.7%** (`92.2 / 99.2 / 91.4 / 100.0`) |
| **`B1-MW`** (SuperBPE) | Iso-Data | 1.1319 | 1.1498 | **1.1408** | 0.0000 | 5.61 | 100.0% | 93.2% (`89.8 / 96.9 / 85.9 / 100.0`) |
| **`NL2b`** (dual-head) | Iso-Data | 1.1366 | 1.1515 | **1.1440** | 0.0010 | 5.64 | **100.0%** | 93.5% (`91.4 / 99.2 / 83.6 / 100.0`) |
| **`NL1-fixed` (drop 15%)** | Iso-Data | 1.1414 | 1.1586 | **1.1500** | 0.0000 | **5.68** | 99.2% | 92.6% (`85.2 / 100.0 / 85.2 / 100.0`) |
| **`NL1-fixed` (drop 0%)** | Iso-Data | 1.1607 | 1.1826 | **1.1716** | 0.0000 | **5.68** | 98.4% | **95.9%** (`90.6 / 99.2 / 93.8 / 100.0`) |

- **`NL2b` solves structural validity:** Unlike stack-based `NL1-fixed` (`0.8–1.6%` invalid free generations), `NL2b`'s open-slot bijection yields **`100.0%` valid generations** with only `0.0010 bpb` gap-head cost, `+14.6%` higher bytes/tok than `B0`, and stronger discontinuous minimal-pair accuracy than `B1-MW` (`93.4%` vs. `92.4%`, `99.2%` on Swedish double definiteness).
- **Derivation dropout substantially improves BPB:** Adding `15%` stochastic derivation dropout to `NL1-fixed` improved combined BPB by **`−0.0175 bpb` (Iso-FLOP)** and **`−0.0216 bpb` (Iso-Data)**, motivating the follow-up `NL2b` derivation-dropout sweep currently running.

---

### 5. Completed Foundation Studies in This Repository

- **TCELM 0.48B (closed at scale, tag `tcelm-interventions-2026-12`, [`reports/TCELM_results_2026-12.md`](reports/TCELM_results_2026-12.md)):**
  - *Baseline (`E0`):* 476.7M-param `[GDN × 3, Gated Attn] × 7` trained to 2.5B (5 seeds, `0.8776 bpb`, `SD = 0.00055`, noise floor `T = 0.00110`), 5B (3 seeds, `0.8407`), and 10B (1 seed, `0.8129`).
  - *Interventions:* `0 / 7` training interventions beat the baseline at 2.5B tokens (3 future-state aux losses `E2`, context register `H4`, protected slow heads `H6`, unigram & mimetic inits `S1`/`S2`), and two analysis gates (`E4` contextual displacement, `E7` energy reranking) failed.
  - *Descriptive laws (replicated across 7 models in 2 external families):* late-layer slow document component is `18–24%` of whitened variance; linear lookahead beyond a running mean is 1 token deep; Gated DeltaNet memory is bounded by **overwriting, not decay** (directly motivating Track 2 and Track 3B).
- **swe_llm 0.5B (branch `swe`, [`INTERIM_RESULTS.md`](INTERIM_RESULTS.md)):**
  - Morphology-aware `B_128k` (`4.67` B/tok) beat byte-level BPE `A_128k` (`5.52` B/tok) at equal documents (`−0.0031 bpb` `val`, `−0.0029` `val_sv`, 1 vs. 3 seeds), while `A_128k` beat `B_128k` by `0.013–0.014 bpb` at equal compute (`B` needs `11%` more steps). `Bm_128k` was neutral (`+0.0002 bpb`).
- **Prelude 9B hosted runs (`X-d0` & `Part C Stage 1`, [`INTERIM_RESULTS.md`](INTERIM_RESULTS.md) §3):**
  - Latent-plan writer `C1` failed gate `G0` (best 128-bit posterior `R128` gained `3.22%` sv / `2.14%` en vs. `6% / 3%` required) and stopped as preregistered.

---

## Repository Layout

```text
configs/
  data/             dataset specs (FineWeb-Edu + Cosmopedia-v2, swe-data-v1)
  model/            model blueprints (tcelm_476m, p1_280m_b0/b1/b2, p1_110m_b1, p1_110m_nltok_128k, swe_*)
  train/phase1/     Phase 1 (280M x 6B), Phase 1B (110M x 2B v1/v2), Track 1 S2, Track 3C NL-Tok configs
  train/            original TCELM baseline, seeds, E2, A-track, headstart, and swe configs
src/tcelm/
  model/            model.py, kernels.py, loss.py, twoclock.py (H1/H2/H3/Loop/Pyr/Dyn), lz_pre.py (EPHN + LRU macros)
  hooks/            aux.py, flops.py, targets.py, latent_reg.py (SIGReg v1/v2 + Curv), latent_fm.py (World Model + OT FM)
  nltok/            codec.py (Skip-BPE, NL1-fixed, NL2b open-slot bijection), metrics.py
  train/            trainer.py (WSD, soft staging, DDP, resume), optim.py, checkpoint.py, bench.py
  eval/             run.py (docval, hfval, bench), copy_lookup.py, export_hf.py, minimal_pairs.py, swe_harness.py
  data/             download.py, prepare.py, loader.py, verify.py, tokenizer_checks.py
  analysis/ e2/ e4/ e7/   representation probes, dose controller (D-062), and TCELM analyses
scripts/
  phase0/           P0.1–P0.8b diagnostic scripts and synthesis report builder
  naiss/            SLURM + DDP launch kits for NAISS Berzelius Hopper (Phase 1, Phase 1B, Track 3C, diagnostics)
  launch.sh, smoke.sh, compat_check.py, sync_data.sh, sync_ckpt.sh, cloud_preflight.sh
docs/               Adaptive Compression Blueprint (.md/.html), latent reasoning roadmap, prereg/
reports/            phase0/, phase1_local/, phase0_latent_probes/, naiss_phase1/, naiss_phase1b_110m/, swe/, TCELM reports
tests/              acceptance, hooks, DDP, two-clock, LZ-Pre, NL-Tok, and swe unit/integration suites
```

---

## Reproducibility & Quickstart

### Environment

Validated on **DGX Spark** (`aarch64`, GB10, CUDA 13.0) and **NAISS Berzelius Hopper** (`x86_64`, NVIDIA H200, CUDA 12.9, `fla 0.6.2`):

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.0
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install -e .
```

Multi-arch container build (NGC PyTorch base):
```bash
docker buildx build --platform linux/arm64,linux/amd64 -f docker/Dockerfile -t <registry>/tcelm:0.1 --push .
```

### Data Preparation & Verification

```bash
.venv/bin/python -m tcelm.data.download --config configs/data/smollm_10b.yaml   # seeded file selection + sha256
.venv/bin/python -m tcelm.data.prepare tokenize --workers 4                     # per-file token bins
.venv/bin/python -m tcelm.data.prepare build --workers 8                        # val carve-out, dedup, shards, manifest
.venv/bin/python -m tcelm.data.verify                                           # sha256 vs data/manifest.json
.venv/bin/python -m pytest tests -q -m "not slow"                               # fast acceptance suite
```

### Training & Evaluation

Single entrypoint on single-GPU or multi-GPU (`torchrun` + DDP):

```bash
# Phase 1 280M x 6B (e.g., B1 hybrid anchor or TC-H3 dual-stream two-clock)
scripts/launch.sh configs/train/phase1/naiss_280m_6b_b1.yaml
scripts/launch.sh configs/train/phase1/naiss_280m_6b_tc_h3.yaml

# Phase 1B 110M x 2B v2 (anti-collapse SIGReg v2 + looped R or world-model/FM)
scripts/launch.sh configs/train/phase1/naiss_110m_2b_tc_c1_loop_v2.yaml
scripts/launch.sh configs/train/phase1/naiss_110m_2b_tc_c1_fm_v2.yaml

# Evaluate exact-bytes docval, copy/KV lookup, and HF-export reload parity
.venv/bin/python -m tcelm.eval.run docval --exact-bytes --ckpt <export_dir> --out <out.json>
.venv/bin/python -m tcelm.eval.copy_lookup --ckpt <export_dir> --out <out.json>
```

For multi-node / SLURM submission on NAISS Hopper, see [`scripts/naiss/README.md`](scripts/naiss/README.md).

---

## Status (2026-12-29)

- **Phase 0 (`P0.1`–`P0.8b` + latent probes `0A–0C`):** Complete.
- **Phase 1 (`280M × 6B`, `12/12` arms + `LZ-Pre` audit + `0.48B` Track 1 `S2`):** Complete.
- **Phase 1B (`110M × 2B`, `11/11` v1/v2 arms + latent reasoning eval suite):** Complete.
- **Track 3C (`NL-Tok` `110M` `SV+EN` pilot):** Core 5-arm pilot complete; `NL2b` derivation-dropout sweep in progress.
- **Next (Phase 2):** Scaling selected Two-Clock (`TC-C1-Loop v2`, `TC-C1-FM v2`, `TC-Pyr v2`, `TC-Dyn v2`, plus `K = 8` stride checks with full-resolution anchor attention) alongside `B1` to `~0.5B` (and subsequently `>= 1B`), paced under the NAISS Hopper allocation policy ([`docs/twoclock_latent_reasoning_roadmap.md`](docs/twoclock_latent_reasoning_roadmap.md)).
