# Preregistration: Phase 1 Local Spark Screen & NAISS Readiness

- **Date:** 2026-12-26
- **Status:** Frozen before any Phase 1 training run launches
- **Workspace:** `/home/dianegative/qwen_tcelm` (hardware: single NVIDIA GB10 / DGX Spark, 82 TFLOP/s dense BF16, 128 GB unified memory; disk floor `>= 500 GB` free per `D-066`)
- **Governing blueprint:** [`docs/Adaptive_Compression_TwoClock_Blueprint.md`](../Adaptive_Compression_TwoClock_Blueprint.md) (including Phase 0 Locked-Gate Addendum)
- **Prior empirical evidence:** [`reports/phase0/PHASE0_REPORT.md`](../../reports/phase0/PHASE0_REPORT.md) (`P0.1`–`P0.7b`)

---

## 0. Scope & Goals

This preregistration locks every local DGX Spark Phase 1 experiment executed prior to NAISS cluster access. It covers three tiers:

1. **Track 1 (`S2` Soft Staging on `0.48B`):** Immediate real-scale test of freezing bottom layers `0..5` (`21.4%` of 28 layers, matching `P0.3`'s `8/36 = 22.2%`) during the final 20% WSD decay (`2.0B -> 2.5B`, 477 steps = `0.50B` tokens) starting from `runs/baseline_s0/checkpoints/step_001907/model.pt`.
2. **Tier A (280M Smokes, Unit Tests & Calibrations):** Full implementation, bit-exact causality verification (`M10`), `export_hf` reload verification (`cos >= 0.99998`, `M14`), 256-seq step-0 parity checks (`M21`), 100-step GPU smokes at `280M` for all NAISS Day-1 arms (`B0`, `B1`, `B2`, `TC-H1`, `TC-H2`, `TC-H3`, `TC-C1`, `LZ-Pre`), and 300-step `D-062` dose-controller check for `TC-C1` (`M20`).
3. **Tier C (`110M × 2B` Full-WSD Micro-Screen + Intact-Optim `S2`):** Chinchilla-optimal (`~20 tpp`) from-scratch training runs (`1,907` steps = `2.00B` tokens with 20% `1-sqrt` decay from step `1,526`) comparing `B1` (3:1 GDN hybrid), `TC-H3` (locked dual-stream chunk-4 attention + per-token MLPs on `[0.42, 0.64]` with `>= 4` prefix sinks), `TC-C1` (`TC-H3` + gentle `SIGReg` + `L_curv` under `D-062` dose control), and `LZ-Pre` (`n4_c2_M512` strictly causal macro compressor + hash+mean EPHN + causal micro-decoder), plus a zero-confound intact-`optim.pt` `S2` branch off `p1_micro_b1@1526`.

---

## 1. Locked Phase 0 Gates Carried Into Phase 1

All six Phase 0 gates are locked prior to implementation:

1. **Soft Staging & Adapter (`P0.1` + `P0.3`):** Hard freezing bottom `~21–22%` preserves `99.98%` CKA in early layers; a linear boundary adapter recovers `~80%` of downstream drift (unconstrained linear > orthogonal Procrustes by `> 2×` on `Δbpb`).
2. **Two-Clock Window (`P0.2` + `P0.4`):** Chunk-rate `R` placed on relative depth band **`[0.42, 0.64]`** (`16L`: layers `7..10`; `12L`: layers `5..7`), with **`>= 4` prefix sink tokens** preserved intact (`chunk 0` covers positions `0..3` per document segment).
3. **Two-Clock Architecture (`P0.5`):** **Per-token MLPs are mandatory** inside `R`. Primary candidate is **`TC-H3`** (`chunk4_attn_plus_pertoken_mlps`) with synchronized dual streams (zero compounding lag across `L_R` layers); `TC-H1` (concat-pool) and `TC-H2` (mean-pool) are retained as Tier A / NAISS ablations.
4. **Latent Bottleneck (`P0.7` + `P0.7b`):** Continuous bottleneck with **gentle `SIGReg`** (`λ_sig ≈ 1e-4 .. 1e-3`, `λ_curv ∈ [0, 1e-3]`) strictly dominates discrete VQ/FSQ/OMP and unregularized continuous (`P0.7b`: `sig1e-3_c0` improves `Δbpb` by `-0.0238` and RSA `0.304 -> 0.324` over `C0_0_0`, while `λ >= 5e-3` degrades).
5. **Local Compression (`P0.6`):** **`LZ-Pre` locked to `n4_c2_M512`** (`n_max=4`, `min_count=2`, `M_local=512`), `100%` prefix-consistent (`600/600` truncations), giving `11.1%` macro reduction on FineWeb-Edu and `20.0%` on PG-19 books.
6. **Hardware Constraint (DGX Spark GB10):** `attn_backend=varlen` (`torch.nn.attention.varlen.varlen_attn`) mandatory; FlexAttention OOMs Triton shared memory (`114688 > 101376 B`).

---

## 2. Experiment 1: Track 1 `S2` Top-Only WSD Decay on `0.48B`

### 2.1 Confound Resolution (`D-092` `OPTIM_STRIPPED`)
Inspection of `runs/baseline_s0/checkpoints/step_001907` confirmed that `optim.pt` was previously stripped under decision `D-092` (`model.pt`, `rng.pt`, `state.json` remain intact). Comparing a fresh-AdamW `S2` branch directly against the original warm-AdamW `baseline_s0_d2p5B` would introduce an optimizer-state confound (`M1`, `M22`).

Therefore we execute **three identically initialized branches** from `runs/baseline_s0/checkpoints/step_001907/model.pt` over the exact same 477 data steps (`step 1908..2384`, `next_logical_seq=488192`, `0.500B` tokens), all using fresh AdamW (`beta1=0.9, beta2=0.95, wd=0.1, peak_lr=4e-3`) with a **25-step linear re-warmup** (`step 1908..1932`: `0 -> peak_lr`) followed by `1-sqrt` decay (`step 1933..2384`: `peak_lr -> 0`):

| Arm | Run ID | Frozen layers (`no_grad`, zero grad, zero WD) | Boundary adapter | Est. backward FLOP saving |
|---|---|---|---|---|
| Control | `p1_s2_ctrl_d2p5B` | None (all 28 layers trainable) | None | `0.0%` (reference for `S2`) |
| `S2-Freeze` | `p1_s2_freeze_d2p5B` | `layers.0..5` (`6/28 = 21.4%`; `embed_tokens` stays trainable via tied `lm_head`) | None | `~17%` of total step FLOPs (`~21%` of layer backward) |
| `S2-Freeze+Lin` | `p1_s2_freeze_lin_d2p5B` | `layers.0..5` (`6/28 = 21.4%`) | Zero-init residual linear `x + W_a RMSNorm(x)` at input of `layers.6` (`1.05M` params = `0.22%`) | `~17%` of total step FLOPs |

### 2.2 Hypotheses & Verdict Bar
- **Primary metric:** `docval --exact-bytes` bpb on `val_fwe` and `val_web_raw` (plus copy-vs-non-copy `dist > 128` breakdown and `val_long`).
- **Secondary reference:** Original 5-seed `d2p5B` band (`val_fwe_clean = 0.8776 ± 0.00055`, `T = 0.00110`; `val_web_raw = 0.9187 ± 0.0007`, `T = 0.00130`).
- **Pass bar (`S2` worth scaling to NAISS):**
  1. `p1_s2_freeze_d2p5B` or `p1_s2_freeze_lin_d2p5B` stays within `<= +0.0020 bpb` of `p1_s2_ctrl_d2p5B` at equal tokens while achieving `>= 12%` measured wall-clock speedup / FLOP reduction, **OR** beats `p1_s2_ctrl_d2p5B` at equal FLOPs (`FE > 1.0`).
  2. `P0.3` adapter hypothesis confirmed if `p1_s2_freeze_lin_d2p5B` improves over `p1_s2_freeze_d2p5B` by `>= 0.0010 bpb` on `val_fwe`.
  3. Zero-confound check: `p1_s2_ctrl_d2p5B` vs `baseline_s0_d2p5B` gap is reported transparently to quantify the effect of `D-092` optimizer reset.

---

## 3. Experiment 2: Tier A — `280M` Architectures, Unit Tests, Smokes & Calibrations

### 3.1 Model Families (`280M` NAISS Spec: `16L`, `d=1024`, `ffn=2816`, `H=8`, `KV=2`, `head_dim=128`, `V=49152` tied)
- **`B0` (`p1_280m_b0`):** Pure dense GatedAttention (`16/16` full attention).
- **`B1` (`p1_280m_b1`):** 3:1 GDN hybrid (`[linear, linear, linear, full] × 4` = `12` GDN + `4` FullAttn). Primary hybrid baseline.
- **`B2` (`p1_280m_b2`):** Pure GDN (`16/16` Gated DeltaNet).
- **`TC-H1` (`p1_280m_tc_h1`):** `B1` backbone with layers `7..10` (`[0.42, 0.64]`) running chunk-4 concat-pool (`W_dn: 4d -> d` / `W_up: d -> 4d`) + full chunk-rate `R` layers (strictly shifted causal `m(t) = (p//4) - 1`, `>= 4` prefix sinks).
- **`TC-H2` (`p1_280m_tc_h2`):** Same as `TC-H1` with parameter-free causal mean-pool (`K=4`).
- **`TC-H3` (`p1_280m_tc_h3` — locked primary):** `B1` backbone with layers `7..10` using **zero-compounding-lag dual-stream `chunk4_attn_plus_pertoken_mlps`**:
  - Synchronized chunk stream `c_m` (`m = 0..M-1`, covering `[4m, 4m+3]` per doc segment; `c_0` preserves the 4 prefix sink tokens intact) runs alongside per-token stream `x_t`.
  - At each layer `l ∈ [7..10]`: pool `x` into `c_in`, update `c = c + c_in`, run causal chunk-rate GatedAttention (`varlen_attn` with `cu_chunks`), inject strictly preceding chunk output `a_c[m(t)]` (`m(t) = (p//4) - 1`, zero for `p < 4`) via zero-init gated residual into `x_t`, and apply the full per-token SwiGLU MLP to `x_t`.
  - **Properties:** Constant 1-chunk lag (`1..4` tokens) at ANY depth `L_R`; bit-exact causality (`max |Δlogits[<=t]| == 0`); `4×` smaller KV cache in `R` than token-rate attention (`16×` smaller than `B0`).
- **`TC-C1` (`p1_280m_tc_c1`):** `TC-H3` + `SIGRegCurvLoss` on the chunk-stream latents `c` entering `R` (sliced Epps-Pulley isotropic Gaussian `SIGReg` + 2nd-order temporal curvature `L_curv = mean ||c_{m+2} - 2 c_{m+1} + c_m||^2` strictly within document segments), wrapped in `AuxLossRegistry` + `DoseController` (`D-062 Q6`: target global-batch backbone dose `D* = 0.05`, bounded `[λ_ref/32, λ_ref]`).
- **`LZ-Pre` (`p1_280m_lz_pre`):** `B1` backbone wrapped with:
  - Strictly causal, prefix-consistent per-document local macro-token compressor (`n_max=4`, `min_count=2`, `M_local=512`, locked from `P0.6`),
  - INT-style zero-init hash + mean Embedding Prediction Hypernetwork `f_φ` (`N_hash=4, N_bucket=65536`) producing macro embeddings anchored on constituent token mean `Mean(Emb(u_1..u_k))`,
  - Strictly causal local micro-decoder predicting macro-internal tokens `x_{a+r}` (`r=1..k-1`) from `(h_{j-1}, Emb(x_a..x_{a+r-1}))` via the shared tied `lm_head` so total loss is an **exact chain-rule log-likelihood over every raw base token** (exact UTF-8 `bpb`, zero future leakage),
  - Linear `p_local` warmup schedule (`0 -> 1` over first `5%` of training steps).

### 3.2 Mandatory Tier A Gates (Pass/Fail)
1. **Bit-exact causality (`M10`):** For every Track 2 (`TC-H1/H2/H3`) and Track 3B (`LZ-Pre`) architecture, mutating any token at position `t + 1` leaves logits at all positions `<= t` identical to **`0.0` (`max |Δ| == 0.0`)** in FP32 on CPU & CUDA.
2. **Prefix consistency (`M10` / `P0.6`):** `LZ-Pre` compressor passes `100%` (`600/600`) truncation prefix consistency and `100%` lossless roundtrip decode.
3. **Backward compatibility (`compat_check`):** Legacy `TCELM` baseline config produces bit-identical init fingerprint and deterministic training trajectory (`enabled: false` by default for all new configs).
4. **Export & reload fidelity (`M14` / `D-058`):** `export_hf` writes custom modules (`stage_adapter.`, `two_clock.`, `lz_pre.`) to `tcelm_extra.safetensors` with `hf_complete: false`; reloading via `tcelm.eval.run.load_model` matches live model logits with cosine **`>= 0.99998`**.
5. **100-step `280M` Spark smokes + 256-seq step-0 parity (`M21`):** All 8 arms complete 100 steps on Spark without NaN/Inf/OOM, logging exact 3-budget FLOPs & KV bytes/tok.
6. **`D-062` Dose Calibration (`M20`):** `TC-C1` runs 300 steps with `e2_monitor_every=25`; realized global-batch backbone dose `D_hat` settles within `[0.025, 0.10]` (`[0.5×, 2.0×]` of target `D* = 0.05`) without hitting `λ` bounds or degrading `CE` by `> 0.03 nats`.

---

## 4. Experiment 3: Tier C — `110M × 2B` Full-WSD 4-Arm Micro-Screen (+ Intact-Optim `S2`)

### 4.1 Architecture & Training Recipe (`110M` Chinchilla-Optimal `20 tpp`)
- **Model dimensions:** `12L`, `d=768`, `ffn=2048`, `H=6`, `KV=2`, `head_dim=128`, `dn_num_k_heads=6`, `dn_num_v_heads=6`, `dn_head_k_dim=128`, `dn_head_v_dim=128`, `V=49152` tied (`~110M` total params: `37.7M` emb + `72M` body).
- **Two-Clock band at `12L`:** Layers `5..7` (`3/12`, `[0.42, 0.67]`, centered at `54%` depth).
- **Schedule:** `total_steps = 1907` (`2.000B` tokens at `2^20` tok/step), `warmup_steps = 100`, `decay_start = 1526` (`80%` = `1.60B` tok; milestone saved WITH intact `optim.pt`), `1-sqrt` decay over final `381` steps (`20%`). `peak_lr = 4e-3`, `wd = 0.1`, `beta1 = 0.9`, `beta2 = 0.95`, `grad_clip = 1.0`, `z_loss = 1e-4`, `init_seed = 0`, `ckpt_keep = 1`.
- **Disk hygiene (`D-066`):** Free disk kept `>= 500 GB` at all times; after final eval & export, intermediate `optim.pt` files (except `p1_micro_b1@1526` until its `S2` branch completes) are pruned.

### 4.2 Arms
1. **`p1_micro_b1`:** 3:1 GDN hybrid (`[linear, linear, linear, full] × 3`) — primary baseline.
2. **`p1_micro_tc_h3`:** `B1` + locked `TC-H3` dual-stream chunk-4 attention + per-token MLPs on layers `5..7` with 4 prefix sinks.
3. **`p1_micro_tc_c1`:** `TC-H3` + calibrated `SIGRegCurvLoss` under `D-062` dose controller.
4. **`p1_micro_lz_pre`:** `B1` + `n4_c2_M512` strictly causal macro compressor + hash+mean EPHN + causal micro-decoder (`p_local` ramp over steps `1..100`).
5. **`p1_micro_s2_freeze` & `p1_micro_s2_freeze_lin`:** Branched off `p1_micro_b1/checkpoints/step_001526` WITH intact `optim.pt` (`layers.0..2` frozen = `25%` of `12L`), testing zero-confound `S2` decay over steps `1527..1907` (`~3.5h` each).

### 4.3 Unified Evaluation & 3-Budget Reporting (`M1`, `M4`, `M6`)
Every final arm is evaluated on:
1. **`docval --exact-bytes`** on `val_fwe`, `val_web_raw`, `val_cosmo` (and `val_long` 4k position curve).
2. **Copy-vs-non-copy breakdown (`tcelm.eval.copy_lookup`):** Exact UTF-8 `bpb` stratified into `all`, `copy_long` (exact 4-gram match at distance `> 128` tokens within the same doc), `copy_short` (`<= 128`), and `noncopy` (`M6`).
3. **Synthetic KV-lookup recall:** Exact-match accuracy & target-token NLL on 1k- and 4k-token synthetic key-value retrieval prompts (`M6`).
4. **3-Budget Ledger (`M1`):**
   - Budget 1: Equal documents / raw UTF-8 bytes (`bpb` at `2.0B` raw tokens / matched bytes),
   - Budget 2: Equal total training FLOPs (exact `FLOPs_total` including auxiliary heads, EPHN, and micro-decoder; Token-Equivalent `TE` and FLOP-Equivalent `FE`),
   - Budget 3: Inference efficiency (measured KV+recurrent state bytes/token at `L=4096` and prefill/decode latency on Spark).

### 4.4 Promotion Rules for NAISS `280M × 6B`
- **Track 2 (`TC-H3` / `TC-C1`) advances as top NAISS priority** if it matches `B1` within `<= +0.004 bpb` on `val_fwe` AND beats `B1` on `FLOP-matched` (`FE >= 1.0`) or `KV-memory` (`>= 2×` lower KV in `R`) without regressing `copy_long` by `> 0.01 bpb`.
- **Track 3B (`LZ-Pre`) advances to NAISS** if it beats `B1` on `copy_long` (or `val_long`) by `>= 0.005 bpb` OR matches/beats `B1` overall at equal raw bytes while reducing effective backbone tokens by `>= 10%`.
- **Track 1 (`S2`) advances to NAISS** if either `0.48B` or `110M` intact-optim `S2` meets §2.2.
