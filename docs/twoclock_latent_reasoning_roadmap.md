# Two-Clock Scaling & Non-Greedy Latent Reasoning Roadmap

*Logged 2026-12-29 alongside active NAISS Hopper Stage H1 (`280M × 6B`, `~84.3 / 300.0 GPU-h`).*

## 1. Budget Pacing Policy
- **Initial cap:** `300 GPU-h` on NAISS Berzelius Hopper (`berzelius-2026-377`); may expand later once strong findings justify scaling up.
- **Pacing rule:** Do **not** burn through the remaining `~215 GPU-h` hastily. Wait for Stage H1 Wave 1A (`9` primary `280M × 6B` runs + `3` Track 1 branches) and the Spark Track 3C `110M` SV+EN pilot to finish and be fully analyzed before committing Stage H2 runs.
- **Zero-cost / Spark-first prototyping:** Prototype inference-time algorithms (e.g., chunk-level beam search) and tiny architectural smokes locally on DGX Spark (`0 NAISS GPU-h`) before spending Hopper GPU-h.

---

## 2. Clock Stride (`K`) Scaling Plan by Model Size

Larger backbones have wider residual streams and deeper encoders/decoders capable of compressing longer phrase/clause spans without losing local token fidelity:

| Model Scale | Primary Slow-Clock Stride | Additional Strides / Structures to Test |
|---|---|---|
| **~0.25B–0.28B** *(Phase 1)* | **`K = 4`** | Locked primary baseline (`TC-H1/H2/H3/C1/H3-GDN`). Also suitable for low-cost Spark/Hopper prototype tests of **pyramidal clocks** and **dynamic boundaries**. |
| **~0.5B** *(Phase 2A)* | **`K = 4`** | Side-by-side **`K = 8`** check + first scaled comparison of **pyramidal (`K = 2 → 4 → 8`)** and **dynamic/entropy-gated boundaries** (`avg span ~4–6`). |
| **≥ 1.0B** *(Phase 2B / 3)* | **`K = 4`, `K = 8`, `K = 16`** | Prioritize larger spans **`K > 4`** (`K = 8, 16`), deep **pyramidal hierarchies**, and **dynamic/learned boundaries** (`span 1..16`, `avg ~4–8`) where wide residual streams can sustain longer clause/sentence latents. |

### 2B. Architectural Clock Extensions (Confirmed for Testing)

1. **Multi-Scale / Pyramidal Clocks (`K = 2 → 4 → 8` across `R`):**
   - **Idea:** Replace the single `1 → 4` stride jump with a hierarchical cascade inside the slow band `R` — e.g., `K = 2` (phrase-level) → `K = 4` (clause-level) → `K = 8` (sentence/idea-level), mirroring U-Net / hourglass down- and up-pooling with skip residuals back into `D`.
   - **Why test it:** Smooths the information bottleneck (no abrupt `4×` or `8×` drop at one boundary), gives the model explicit multi-timescale memory, and lets `K = 8` or `K = 16` work cleanly even at `0.28B–0.5B` without starving medium-range syntax.
   - **Causality guardrail:** Each downsampling stage `K_1 → K_2` must apply a strict causal 1-chunk shift (every coarse state at tick `m` may only summarize completed finer chunks `< m`, never peeking into tokens of the current chunk).

2. **Dynamic / Entropy-Gated Clock Boundaries (Variable Span `1..12`, avg `~4`):**
   - **Idea:** Tick the slow clock when token-level surprisal/entropy spikes (hard/soft boundary detector from fast encoder `E` or a lightweight learned boundary router, inspired by BLT / H-Net / DTP) rather than at rigid multiples of `4`.
   - **Why test it:** Aligns slow-clock states to real linguistic and semantic units (subwords, words, clauses, code blocks, Swedish compounds / *partikelverb*) instead of chopping mid-word or mid-phrase; spends denser compute on surprising spans and compresses predictable boilerplate into long chunks.
   - **Causality & serving guardrails:**
     - Boundary decisions must depend **strictly on causal past tokens** (`h_{\le t}` from `E`) so streaming inference needs zero lookahead.
     - Include a load-balancing / average-rate regularizer (e.g., targeting mean stride `K̄ ≈ 4` or `8`, bounded span `[1, 12]`) so the gate cannot collapse to `K = 1` (cheating via extra FLOPs) or `K = 12` (starving `R`).
     - Track packed-batching overhead honestly (tokens/sec & bytes/sec at batch size `> 1`, since variable chunk lengths introduce ragged slow-band lengths — a key systems comparison vs. fixed-stride `K` and pyramidal `2 → 4 → 8`).

---

## 3. Non-Greedy Slow-Clock Decoding & Latent Reasoning (Items 1–4)

Because the slow band `R` runs at `L/K` (`4×–16×` fewer positions than the surface token stream), extra compute or search inside `R` is `4×–16×` cheaper than token-level deliberation. All four mechanisms below are queued for staged evaluation:

### Item 1 — Zero-Retraining Chunk-Level Beam Search *(Eval-Only, `0` Training GPU-h)*
- **Idea:** Instead of token-level beam search (which spends beams on shallow lexical phrasing), sample/branch `B` candidate `K`-token chunks from the fast decoder `D`, pool each into its chunk latent `c_{m+1}^{(b)}`, and score/prune beams at **chunk boundaries** (every `K` tokens) using cumulative log-prob and optional 1–2 chunk lookahead.
- **First testbed:** Run directly on the finished Wave 1A Hopper checkpoints (`B1`, `TC-H2`, `TC-H3`, `TC-C1`) on held-out reasoning / long-range coherence / copy-lookup benchmarks.

### Item 2 — Looped Slow-Clock Thinking *(Recurrent `R` / Latent CoT)*
- **Idea:** Loop the slow band `R` (`L7..10`) for `T_think ∈ {1, 2, 4, 8}` iterations on the chunk stream (`c_m^{(t+1)} = R(c_m^{(t)})`) before unpooling to `D`. Train with stochastic or curriculum `T_think` (with step embeddings / residual damping to prevent drift).
- **Why at chunk rate:** At `K = 4`, `4` extra slow-clock loops cost ~`1` token-level layer pass; at `K = 8`, `8` loops cost ~`1` token-level layer pass — enabling dynamic test-time latent compute without emitting surface tokens.

### Item 3 — True Latent-Space Beam Search / MCTS *(World Model over `TC-C1` Latents)*
- **Idea:** Train a lightweight **next-chunk dynamics predictor** `p(c_{m+1} | c_{\le m})` (and optional value/consistency head) directly on `TC-C1`'s smooth, SIGReg + 2nd-order-curvature regularized chunk manifold.
- **Inference:** At chunk `m`, roll out `B` candidate latent plans `H = 4–8` chunks ahead (`16–64`+ tokens of lookahead) purely inside the cheap slow clock, score candidate trajectories (value head + consistency / fast-decoder verification on top candidates), commit the winning `c_{m+1}^*`, and decode its `K` tokens.

### Item 4 — Iterative Latent Refinement *(Conditional Flow Matching / Diffusion in `R`)*
- **Idea:** Replace single-shot deterministic chunk prediction with `4–8` conditional flow-matching or denoising steps over `c_{m+1}` in the `TC-C1` Gaussian latent space (connecting directly to distributional latent modeling in continuous neural tokenizers).
- **Goal:** Turn each slow-clock tick from a greedy snapshot into coarse-to-fine latent refinement, naturally supporting multi-modal future continuations and test-time step scaling.

---

## 4. Phase 0 Probe Findings, v2 Fixes & Post-Phase-1 Two-Group Promotion Policy

*Updated 2026-12-29 after `JOBID 228007` (`reports/phase0_latent_probes/phase0_latent_probes_280m.json`).*

### 4A. Phase 0 Shortcomings Diagnosed & Addressed in Phase 1B v2 Fix Pack
1. **Probe 0A — `TC-C1` 4-D Low-Rank Carrier Collapse:** Unregularized `TC-H3` (`PR=163.1`, `h=1` Ridge `R²=0.374`) and `TC-H2` (`PR=107.3`, `R²=0.489`) maintain rich manifolds, whereas `TC-C1` collapsed onto 4 inflated slow Gaussian directions (`PR=3.86`, `d99=4`, `raw_norm=4,804`) because 1D sliced Epps-Pulley passes a 4-D Gaussian while `curv_ratio=0.25` rewards slow low-D drift.
   - **Fix (`SIGRegCurvLoss v2`):** Per-channel mean/variance floor (`var_weight=0.5`, blocks axis-aligned collapse) + `log1p` off-diagonal correlation isotropy (`iso_weight=0.15`, blocks rotated collapse) + per-channel standardized curvature (`channel_norm_curv=true`, gentler `curv_ratio=0.05`) + live `pr` logging.
2. **Probe 0B — Dynamic Boundary Gate & Throughput:** Predictive entropy + `min_span=2` achieved `86.5%` word-start alignment (`+12.3 pp` vs fixed `K=4`) and `19.1%` end-of-chunk punctuation (`~2×` fixed `K=4`), while raw surprisal degraded mid-word splits (`13.4%`) and fixed thresholds drifted across domains (`K̄=6.45` on Cosmopedia).
   - **Fix (`TC-Dyn v2`):** `dyn_min_span=2`, upgraded 2-layer causal `[x_t, x_t - x_{t-1}]` + cosine gate (`dyn_gate_hidden=64`) with H-Net rate loss (`K̄=4.0`), and `94×` faster bytearray+vectorized boundary scan (`41 ms/step` vs `3,875 ms/step`).
3. **Probe 0C — KV Retrieval Gap vs `B1` (`kv_3800`):** Chunk beam search lifted `TC-C1` `kv_1024` by `+14.1 pp` (`57.8% → 71.9%`) and beat token beam on external `B1` fluency (`0.872` vs `0.918`), but Two-Clock still trails `B1` on long-range exact KV lookup (`kv_3800`).
   - **Fix / Scale Design:** Full-rank `SIGReg v2` restores high-D key/value capacity inside `R`; `TC-Pyr` (`K = 2 → 4 → 8`) preserves fine `K=2` resolution at `R` entry; and at `0.5B`/`1B` (24L–28L) we retain full-resolution FullAttn anchor layers flanking `R`.

### 4B. Post-Phase-1 Two-Group Candidate Selection Policy (Avoid Premature Pruning)
After Phase 1 (`280M × 6B` Wave 1A + `110M × 2B` Phase 1B v1/v2 + Track 3C Spark pilot) finishes, select a **generous, non-narrow slate** of Two-Clock candidates across **two distinct groups** (keeping ~3–4 candidates per group, ~5–7 distinct architectures total alongside `B1`, so experimental setups with stronger scaling curves aren't pruned prematurely):
- **Group 1 — Cheapest at Inference with Good Quality Retention (Pareto-Efficiency Track):** Lowest KV-cache footprint & FLOPs/tok within a tight BPB and retrieval envelope (e.g., `TC-H2` full chunk-rate `R`, `TC-Pyr v2` `K=2→4→8` / `4→8`, `TC-C1 v2` fixed `K=4` / `K=8` at `0.5B+`, `TC-Dyn v2` with `min_span=2`).
- **Group 2 — Best Overall Quality & Latent Reasoning Ceiling:** Strongest BPB + long-range retrieval + test-time compute scaling (e.g., `B1` anchor, `TC-C1 v2`, `TC-C1-Loop v2` with `T_think ∈ {1, 2, 4, 8}`, `TC-C1-FM v2` with full-rank world model + Heun ODE FM, plus top `TC-Pyr v2` / `TC-Dyn v2` contenders if competitive on quality, and orthogonal accelerators like `S2-Freeze` / `LZ-Pre` where justified).

---

## 5. Moving Further Beyond Greedy Decoding on Top of `TC-C1-Loop v2`

*Logged 2026-12-30 alongside 280M `TC-C1-Loop v2 × {B1-MW, NL2b}` Wave 2.*

Currently, `TC-C1-Loop v2` performs **single-trajectory iterative latent refinement** (`T=4/8` slow-clock loops before emitting tokens), while token + `NL2b` `gap_k` emission remains **1-step myopic autoregressive** (greedy `argmax` or single-path top-$p$, with `NL2b` adding only structural forward commitment to the closing half `b` of `[a □ b]`). Three natural non-greedy extensions sit cleanly on top of this stack:

1. **Adaptive Per-Chunk Compute Halting (`ACT` / Entropy-Triggered `T_think`):**
   - Replace fixed `T=4` across all chunks with a lightweight halting gate or surprisal trigger: spend `T=1` on easy/predictable chunks and `T=8–16` on high-entropy decision chunks, keeping mean inference cost near `T ≈ 2` while concentrating latent depth where it matters.
2. **Chunk-Level Beam Search / Best-of-$N$ with Verifier Head:**
   - Branch $B$ candidate trajectories once every $K$ tokens ($K=4$ or $K=8$) instead of every token, score each $K$-token rollout via cumulative log-prob + a lightweight chunk value/verifier head, and prune at chunk boundaries ($K\times$ cheaper than token-level beam search).
3. **Chunk-Parallel Drafting & Speculative Verification:**
   - Condition a lightweight $K$-token parallel draft head (or `MTP` block) on the refined slow-clock chunk state `c_stream` to draft all $K$ fast tokens jointly, then verify/refine in a single fast-stream pass before committing.

---

## 6. Retrofitting Pretrained Open-Source Models (`2B–4B` Dry-Run → `9B–12B`)

*Logged 2026-12-30 for post-Phase-2 / NAISS scale-up planning.*

Rather than pretraining a `9B–12B` model from scratch, both `TC-C1-Loop v2 (K=4)` and `NL2b (p=0.15)` can be retrofitted onto a pretrained open-source **Base** checkpoint (best architectural match: **`Qwen3.5-9B-Base`**, which shares the `3:1 GDN/FullAttn` hybrid; standard dense Transformers such as `Qwen3-8B/14B`, `Llama-3-8B`, or `Gemma/Mistral-12B` also work via standard chunk attention):

- **Zero-Init Residual Graft (`TC-C1-Loop v2`):**
  - Keep all pretrained weights intact; attach the dual slow chunk stream on the middle ~25% of layers with **zero-initialized** slow→fast injection (`c_out_proj`/`offset_out`) and `TwoClockLoopMod.step_proj` so step-0 behavior is identical to the base model.
  - **Stage A (Graft warmup, `1–2B` tok):** Freeze backbone (or `0.1×` LR) and train only the grafted slow-clock projections + `SIGReg v2` (`D-062`), optionally with mild fast-stream middle-band dropout so the backbone recruits the slow clock instead of treating it as a lazy residual.
  - **Stage B (Joint CPT, `25–50B` tok on `8× H200` FSDP):** Unfreeze full backbone with WSD cooldown (and remember to relax `SIGReg v2` `ctrl/lambda` during cooldown!).
- **Additive `NL2b` Extension (Optional, pending Wave 2 + Phase 2 findings):**
  - Preserve the entire base vocabulary; append/repurpose `~4k–16k` high-value SV/EN multi-word + `[a □ b]` tokens initialized via Fast Vocabulary Transfer (`0.5*(E(a)+E(b))`), zero-init `gap_emb`, add tiny `gap_head`, enforce hard chat special-token boundaries (`<|im_start|>`, `<|im_end|>`, `<think>`), and anneal derivation dropout `p: 0.50 → 0.15` over the first `~2B` tok.
- **Required Post-Training Pass (Low Cost vs CPT):**
  - **SFT + DPO (`~15–50 GPU-h` at `9B`):** Required to recover/build chat & instruction following (using staged Swedish post-training data in `/proj/sellma`).
  - **Reasoning RL / GRPO (`~50–150 GPU-h` at `9B`):** Unlocks much larger `T_think = 1 → 4 → 8` test-time scaling gains on math/code/reasoning than web-text CPT alone.
- **Calibrated Hopper `H200` Budgets (`~20M tok/GPU-h` at `9B`, `~14–15M tok/GPU-h` at `12B`):**
  - **Recommended first dry-run (`2B–4B`, `15–20B` tok):** `~200–400 GPU-h` (validates graft recruitment + `T=4 > T=1` vs matched unmodified-base CPT control before committing `9B` compute).
  - **`9B` CPT (`5–10B` feasibility / `25–50B` full adaptation):** `250–500 GPU-h` / `1,250–2,500 GPU-h`.
  - **`12B` CPT (`5–10B` feasibility / `25–50B` full adaptation):** `350–700 GPU-h` / `1,700–3,400 GPU-h`.

---

## 7. Dory 2.0-Inspired `TC-C1-Loop v3` (`v3-1`, `v3-2`, and Parked Lesson 3)

*Logged 2026-12-30 after reviewing NVIDIA Dory 2.0 (`arXiv:2610.12582`).*

Two clean incremental ablations extend `TC-C1-Loop v2` (both include the `D-062` WSD-cooldown fix `target=0.02, cooldown_decay=true` and preserve 100% backwards compatibility with all `v2`/`FM`/`Dyn` configs):

- **`Loop v3-1` (`configs/train/phase1/nltok_280m_tc_loop_v3_1_nl2b_drop15.yaml` — Lessons 1 & 2):**
  1. **Normalized Progress Conditioning + Bounded Anchor + Adaptive-Delta Exit Gate (`TwoClockLoopModV3`):** Sinusoidal encoding of $(\tau_i = i/k, \kappa = k/K)$ driving per-layer 6-way zero-init FiLM modulations inside `R`, convex anchor re-injection $(1-w_{\text{anc}}) c_{i-1} + w_{\text{anc}} c_0$ on loops $i \ge 2$, bottleneck per-chunk/channel adaptive-delta exit gate $c_i = c_{i-1} + \beta_i \odot (r_i - c_{i-1})$ (initialized at $\beta_i \approx 0.5$), and zero-init `R -> D` broadcast modulation.
  2. **Guaranteed 1-Loop Microbatch Anchoring (`loop_one_loop_microbatch=true`):** Guarantees $T_{\text{think}} = 1$ inside every optimizer step while preserving the exact uniform `[1, 2, 3, 4]` marginal (`[1, 2, 3, 4, 1, 2, 3, 4]` at `accum=8` on `4× H200` — zero DDP straggler bubble), eliminating `T=1` quality degradation and gradient variance.
- **`Loop v3-2` (`configs/train/phase1/nltok_280m_tc_loop_v3_2_nl2b_drop15.yaml` — Lessons 1, 2, 4 & 5):**
  4. **Delayed Online Self-Depth Distillation (`loop_distill_mode="ladder"`, `weight=0.05`, `start=25%`, `ramp=10%`, `cooldown_decay=false`):** Teacher-forced forward-KL ladder ($k \to k-1$) on 25% of microbatches (scaled so step-level weight equals `0.05` regardless of `NGPU`/`accum`), reusing the detached Encoder `E` output and distilling both token (`ChunkedLinearKL`, memory-flat over `128k` vocab) and `NL2b` `gap_head` distributions. Post-training on-policy OPD (rollout distillation from `T=4/8 -> T=1`) remains a complementary post-training stage once reasoning traces exist.
  5. **Training-Aligned Last-Loop KV Caching (`loop_last_kv_train_prob=0.50`, `loop_last_kv_eval=true`) + Self-Speculative Decoding (`T=1 -> T=k`):** Eliminates Dory 2.0's zero-shot train/inference KV mismatch (`-1.4` pt drop) by running a `no_grad` pass over `R` to capture final-loop past `(K, V)` and training strictly causally with past final-loop KV + current-chunk live KV (custom `_PastAttnWithLSE` autograd over Flash `varlen_attn`), preserving `1×` KV cache size at any loop depth. Paired with lossless `self_speculative_decode` and `--tc-loop-audit` acceptance rate ($\alpha_{1 \to 4}$) & `T4_last_kv` BPB diagnostics.
- **Parked — Lesson 3 (Delayed Mixed-Depth Switch at ~50% Pretraining):**
  - `loop_zero_init_exit=true` (sets `exit_proj.bias = -8.0` so $\beta_i \approx 3.35 \times 10^{-4}$ and step-0 `T=4` matches `T=1` to `cosine > 0.9999`) is already wired and unit-tested in `TwoClockLoopModV3`.
  - **Revisit trigger:** Bring back up when planning **Phase 2 `0.5B–1B+` multi-billion-token runs** or **`9B–12B` retrofitting** (where branching looped variants off a shared 50% $k=1$ trunk saves tens-to-hundreds of GPU-h). At `280M × 3.25B` (`~6.5 GPU-h`/run), training end-to-end mixed-depth keeps `v3-1` / `v3-2` directly comparable to `Loop v2`.

---

## 8. Parked Follow-Up — Early-Layer Freeze (`S2-Freeze`) × Minimal Pairs & Iso-FLOP Composition

*Logged 2026-12-30 per user request.*

- **Idea:** Once the top `280M` / `0.5B` Two-Clock + `NL2b` candidates are narrowed down, compose **early-layer freezing (`S2-Freeze` — freezing bottom encoder layers during the final decay/late-pretraining phase)** with the selected candidates and evaluate them under a strict **Iso-FLOP** comparison (including the full Stage 3 **minimal-pair suite**: `SV-PV`, `SV-DD`, `EN-PC`, `Delim` across gap lengths `L ∈ {1, 3, 6, 10}`, plus SV/EN BPB).
- **Why worth testing:**
  - In Track 1 (`S2-Freeze`), freezing the bottom `6/28` layers during cooldown ran **16% faster** and beat the matched unfrozen fresh-AdamW control across all validation splits (`~−0.0011` bpb), meaning under **Iso-FLOP** the saved backward compute buys ~16% more tokens / optimizer steps for the slow band `R` and upper decoder `D`.
  - On `Two-Clock + NL2b`, freezing early fast-encoder layers `E` after lexical/morphological representations stabilize lets the extra Iso-FLOP budget go directly into slow-clock latent reasoning (`R`) and long-range discontinuous syntax (`SV-PV`, `SV-DD`, `EN-PC`) — and tests whether freezing `E` preserves or sharpens long-gap minimal-pair margins rather than hurting subword/gap sensitivity.
- **Revisit trigger:** After the `280M` Wave 3 (`FM v2`, `Dyn v2`) + Wave 4 (`Loop v3-1`, `Loop v3-2`) leaderboard locks our winning candidates for Phase 2 (`0.5B+`).

---

## 9. `TC-Dyn v3` & `TC-C1-FM v3` Upgrades (and Parked `FM-6` Composition)

*Implemented 2026-12-30 after Wave 3 diagnostics (`9b3d1f0` + `FM v3` commit).*

- **`TC-Dyn v3` (`configs/train/phase1/nltok_280m_tc_dyn_v3_nl2b_drop15.yaml`):** Strictly non-negative STE rate + bimodality sharpness + clip push-up loss, H-Net causal 1-step chunk smoothing + STE broadcast gate, zero-init `span_emb` + `dyn_max_span: 8`, on-GPU Triton boundary scan, and full `TC-Dyn v3 + Loop v3` composition support.
- **`TC-C1-FM v3` (`configs/train/phase1/nltok_280m_tc_fm_v3_nl2b_drop15.yaml`, Fixes 1–5):**
  1. `x_1`-prediction reparameterization with exact full-rank per-channel `z_tau` skip (`g_z * (z_tau - anchor)`), eliminating `FM v2`'s rank-512 noise bottleneck (`fm_mse` stalled at `1.590 > pi/2 = 1.571`).
  2. Learned `z_bos` document-start latent (`same_doc(..., 1)` includes `m=0` and short clauses) + detached noisy stochastic `l_fm` path (gentle `backbone_grad_scale = 0.05` kept only on clean deterministic `det_h1 / det_h2`).
  3. Logit-normal `tau = sigmoid(N(0, 1))` sampling.
  4. 4-lag causal same-document trajectory context `[z_m, z_m - z_{m-1}, z_hist]` + 2-block AdaLN-Zero modulation (aux head only — zero backbone `GatedAttention` layers replaced).
  5. `K = 8` multi-sample ODE evaluation (`eval_pairs_audit`: mean cos/MSE, best-of-8 cos, pairwise diversity) + inference-time latent lookahead reranker (`rerank_candidates_latent_fm`).
- **Parked — `FM-6` (`TC-Dyn v3 + FM v3` Composition):**
  - `LatentWorldFMLoss` (`fm_version='v3'`) already accepts variable-span `out.chunk_latents` from `h3_dynamic` (`stride = round(dyn_target_stride)`), so composing `FM v3` on top of `TC-Dyn v3` requires only a YAML config once standalone `TC-Dyn v3` and `FM v3` validate individually and tokenizer design is finalized.

---

## 10. Wave 4 Forensics, `TC-C1-Loop v4` Cleanups & Parked Ideas

*Logged 2026-12-30 after forensic inspection of Wave 1–4 Hopper `metrics.jsonl` and checkpoint weights (`model.safetensors` + `tcelm_extra.safetensors`).*

### 10A. Root Causes Identified in Wave 4 (`Loop v3-1` & `v3-2`)
1. **`chunk_rms` 1,300× explosion (`10 → 8,474 / 13,683`, steps 340–800):** Passing `c` through the token-stream SwiGLU `self.mlp` inside `chunk_think_step` with un-bounded `(1 + g_a), (1 + g_m)` (replacing `v2`'s `damp ≈ 0.25`) + additive FiLM shifts blew up `raw_rms(c)`, shrinking scale-invariant `SIGRegCurvLoss` gradients by `~1,000×` and decoupling `R` from `x` (`c_in_proj` cut 2×, `offset_out` driven negative, `KL(T4 || T1) ≈ 1e-4`). Even `Loop v2` exhibited a milder sacrificial-buffer effect (`layers.9.offset_out → -0.9999`).
2. **Pretraining Self-Depth Distillation (`Loop v3-2`) actively collapsed the loop:** Turning shared-weight forward-KL distillation on at 25% immediately drove `loop_beta_mean` down (`0.40 → 0.20`) and crushed `L10 self_attn.o_proj` to `0.015` (`6×` smaller than `Dyn/FM`), while `dd_kl` sat at `1e-5–3e-5`, costing `+30%` GPU-h (`15.6` vs `11.5`) and hurting Iso-Data BPB (`0.9267` vs `0.9247`).
3. **Training-time Last-Loop KV Pass 1 (`loop_last_kv_train_prob=0.5`) was unnecessary pretraining overhead:** `v3-1` (trained with `prob=0.0`) already achieved `±0.000006 bpb` eval parity under `T4_last_kv`.
4. **Other code bugs fixed:** (a) latent `trainer.py` `wsd_cooldown_scale` argument bug (removed with pretraining DD); (b) `trainer.py` `tc_acc` denominator bug (dividing subset-only metrics like `loop_beta_mean`/`loop_anc_mean` by `len(mbs)` instead of per-key count); (c) `DynamicBoundaryGate` `-0.5` cold-start bias offset causing `100%` clipping on steps 1–10 (fixed for `dyn_version='v3'`); (d) `eval_nltok_pilot.py` free-gen truncation artifact (now separates `mid_seq_invalid_rate_pct` vs `tail_cutoff_hole_rate_pct` and makes `--ref-nl1f-tokenizer` optional).

### 10B. Clean `TC-C1-Loop v4` Replacement (`configs/train/phase1/nltok_280m_tc_loop_v4_nl2b_drop15.yaml`)
- **`TwoClockLoopModV4` (`loop_version='v4'`):** Compact `(tau_i, kappa)` sinusoidal MLP → zero-init per-layer additive step bias (`0.27M` params vs `1.83M` in `v3`; zero dead FiLM/broadcast params), bounded per-layer sigmoid damping `sigmoid(-1.1) ≈ 0.25`, scalar `c_0` anchor, and a soft per-chunk RMS ceiling (`<= 1.5 × rms(c_0)`) mathematically blocking `chunk_rms` explosion across any `T = 1..16`.
- **Attention-only `chunk_think_step` (`loop_think_mlp=false`) + single `c_0` pooling (`skip_pool=true`):** Matches `TwoClockDualLayer.forward`'s exact `c` geometry (no token-MLP pollution), eliminates the duplicate `c_in_proj` GEMM and `- c_d0` subtraction hack, and guarantees bit-exact `T=1 == T=4` identity when damping is zeroed.
- **Kept:** Guaranteed `k=1` microbatch anchoring (`loop_one_loop_microbatch=true`), train-matched primary eval (`loop_last_kv_eval=false`) with zero-shot `T4_last_kv` & self-speculative decoding still measured in `--tc-loop-audit`, and `SIGRegCurvLoss` optional `rms_cap=32.0` anti-norm-gaming guardrail.

### 10C. Explicitly Parked Ideas (Removed from Pretraining — Return to in Post-Training or Later Scale-Up)
1. **Self-Depth Distillation (`chunked_linear_kl` in `src/tcelm/model/loss.py`):**
   - **Removed from pretraining.**
   - **When to return:** **Post-training (SFT / reasoning RL / on-policy distillation)** once a looped checkpoint (`0.5B–1B+` or `9B` retrofit) demonstrates a real `T=4/8 > T=1` reasoning lift, OR revisit in **late-stage pretraining** at larger scale *only* with a frozen/EMA teacher rather than early shared-weight pretraining.
2. **Training-Time Last-Loop KV Alignment (`attn_last_loop_kv` / `_PastAttnWithLSE` in `src/tcelm/model/twoclock_infer.py`):**
   - **Removed from pretraining** (eval/inference-time `T4_last_kv` and `self_speculative_decode` remain active and tested).
   - **When to return:** As a **short late-stage CPT / post-training alignment pass** (e.g., final 5–10% of steps) *only* if a deeper or larger looped model develops a measurable `T4` vs `T4_last_kv` eval gap (like Dory 2.0's `-1.4` pt zero-shot gap).
3. **Intra-Chunk Token Mixing & `p < K` First-Chunk Blind-Spot Fix in `TwoClockDualLayer`:**
   - **Observation:** Across `L7–L10`, `TwoClockDualLayer` has no intra-chunk token mixer and outputs `delta_c = 0` for the first `K` tokens of each doc/clause (`tok_read_valid = False`).
   - **When to return:** Phase 2 (`0.5B+`) architectural ablation — e.g., lightweight causal depthwise conv or local sliding-window mixing on the fast `x` stream inside `R`, or pairing `TC-Dyn v3` (`min_span=2`) with `Loop v4`.

---

## 11. Parked Ideas — Inference KV-Cache Reduction for `Dyn` & `FM` (`Phase 2/3`, `0.5B–9B`)

*Logged 2026-12-30 per user request. Targets the `~75%` of Two-Clock KV cache residing in outer `E`/`D` FullAttn layers plus `R`'s chunk KV (excluding SWA and split quantization from this architectural track).*

1. **`Dyn` Track — `Dyn`-Driven DMC + Cross-Layer KV Sharing (`1 + 3`):**
   - **DMC (`Nawrot et al., 2024`, `arXiv:2403.09636`):** Reuse `Dyn v3`'s causal boundary router `p_b(t)` (with optional per-head threshold offset) to merge aged outer FullAttn KV pairs beyond a recent exact window (`p_b < 0.5` merges into the running KV slot; `p_b ≥ 0.5` allocates a new slot).
   - **Cross-Layer KV Sharing (`CLA`, `Brandon et al., 2024` / `Gemma 3n` / `YOCO` / `MiniCache`):** Share KV across adjacent layers inside `R` (and/or upper `D`), leveraging `SIGReg v2`'s smooth, low-curvature chunk manifold (`~2×` additional KV cut).
2. **`FM` Track — `FM`-Surprise-Gated Fine KV + Cross-Layer KV Sharing (`5 + 3`):**
   - **`FM`-Surprise NSA-Style Retention (`DeepSeek NSA 2025` / `ChunkKV` / `SNCM`):** Keep 100% of coarse chunk KV inside `R`, keep a local exact window in outer FullAttn, and beyond that window retain exact token-level outer KV **only for high world-model surprise chunks** (`s_m = ||z_m - z_hat_m||^2` from `FM v3`'s `det_h1`/ODE), evicting predictable boilerplate chunks.
   - **Paired with Cross-Layer KV Sharing (`CLA-2` / `YOCO` / `MiniCache`)** inside `R` / upper `D`.
3. **Standalone Clean Ablation on BOTH `Dyn` & `FM` — Multi-Head Latent Attention (`4`, `MLA` only):**
   - Test **MLA** (*DeepSeek-V2/V3*, optionally *MTLA*) on the FullAttn layers **in isolation (without `1`, `3`, or `5`)** to measure pure low-rank KV compression (`~3.5×` KV cut at `9B` with `d_c = 512 + 64` while keeping 100% full-resolution `128k` attention on every FullAttn layer) cleanly against `1 + 3` and `5 + 3`.
4. **Running-Mean "Summary KV Slots" inside `1 + 3` (`Dyn`-DMC) and `5 + 3` (`FM`-Surprise):**
   - **Mechanism:** Fold evicted (`FM`-Surprise) or aggressively merged (`Dyn`-DMC) aged outer FullAttn `(k, v)` pairs into `2–4` multi-timescale causal EMA summary KV slots (`< 16 KB/layer`: cumulative doc-opening/global mean + slow/medium topic EMAs), accumulating keys over our native **`75%` NoPE slice** (`partial_rotary_factor = 0.25`) with a learned-scaled `log(N_eff)` logit bias to preserve softmax mass (RazorAttention-style).
   - **Depth placement:** Apply most aggressively in **early `E` (`0–25%`)** and **top `D` (`82–100%`)** (`~5–10%` aged exact retention + `2–4` summary slots), moderately in **mid-`D` (`~62–82%`, Prelude 9B `depth 0.75` peak)** (`~15–20%` high-surprise exact + `4` summary slots) and **late `E`**, while leaving **`R` (`38–62%`)** 100% intact (already `1/K` compressed + `CLA-2`).

---

## 12. Parked Idea — Dynamic Column-Block Freezing & Dense Sub-Specialization (`Phase 2`, `0.5B+`)

*Logged 2026-12-30 per user request (not scheduled yet; Phase 2 forensic-first track).*

- **Step 1 — Dense Checkpoint Forensics (`0.5B` TC run):**
  - Save `~20–25` lightweight BF16 weight-only checkpoints across a `0.5B` Two-Clock run and analyze weight velocity (`||Δw|| / ||w||`), update directional persistence (`cos(Δw_t, Δw_{t+1})`), and activation/gradient sensitivity **column-wise / block-wise across full depth** (not only layer-wise), correlated against endogenous TC diagnostics (`FM` world-model surprise, `Dyn` boundary density/span, `Loop` `T`-step delta, `SIGReg` spectrum).
- **Step 2 — Hardware-Aligned Iso-FLOP Mechanics (`~30–35%` FLOP savings → `+40–50%` more tokens per GPU-h):**
  - Partition each layer's MLP (`ffn_dim`) and/or Attention/GDN heads into **`G = 4–8` contiguous blocks**.
  - To unlock true `~30–35%` Iso-FLOP and `~40–50%` gradient/activation VRAM savings (vs only `~16%` from skipping `dW` alone), **detach the frozen column block's forward output from `dX`** (*DropBP*-style exact forward, block-sparse backward) — running as 100% dense contiguous Tensor Core GEMMs with near-zero overhead by rotating/selecting active blocks every **`10–50` steps** (keeping AdamW momentum warm).
- **Step 3 — Two Separate Directions to Investigate:**
  1. **Lazy-Column Freezing / Revival (Cost-Saving Track):** Freeze fast-converged or redundant blocks to cut backward FLOPs/VRAM (or redirect plasticity into dormant blocks). Caveat to test explicitly: check whether anti-laziness merely causes overlapping/redundant representations across blocks rather than net Iso-FLOP quality gains.
  2. **Dense Sub-Specialization (Distinct from MoE — Zero Inference Router):** Condition block updates on endogenous Two-Clock signals (`FM` surprise, `Dyn` span, `Loop` `T`) and/or domain/regime characteristics, then evaluate emergent sub-specialization via both **metrics and activation probes** across distinct **languages** (SV vs EN) and **document genres** (**programming/code, historical, scientific, web text** — which demand genuinely different attention patterns and grammatical structures), while keeping inference a single dense matrix GEMM.
     - **Depth & Shared-Core Priors (Literature):** *Tang et al. (ACL 2024, `LAPE`)* shows language/surface-specific FFN neurons naturally concentrate in **bottom (`E`) and top (`D`) layers** while middle layers (`R`) stay largely shared/abstract; *DeepSeekMoE (2024)* and *Superposition (Elhage et al., 2022)* imply keeping **`~50–65%` always-active shared columns** so universal reasoning, superposition capacity, and cross-domain transfer stay intact, reserving only `~35–50%` (concentrated in `E`, `D`, and selected attention heads) for sub-specialized blocks.
     - **Key Feasibility Guardrail — Un-Gated Forward Noise:** Because no discrete router masks off-domain blocks at inference, strictly frozen off-domain blocks never get negative gradient to stay silent and can inject noise. Mitigate by using SwiGLU (`silu(x W_gate)`) as an emergent zero-router gate via a light off-domain gate-suppression L1 term or `~5–10%` unfrozen calibration steps.
     - **Tensor Core Batch Granularity:** Keep every token in a microbatch on the same active block mask by sampling single-genre/single-language microbatches (reusing existing `genre`/`era` metadata hooks in `model.py`) or bucketing docs by mean `FM` surprise / mean `Dyn` span.
     - **Forensic Gatekeeper Before Implementing:** On the `0.5B` checkpoint trajectory, measure `LAPE`-style activation entropy and pairwise gradient cosine conflict across `SV / EN / code / scientific / historical / web` per layer and block to lock the exact shared-vs-specialized split first.

---

## 13. Parked & Recommended Designs — Extending `Loop v4` with `Dyn v3` and `FM v3` (`MP` Comparison Track)

*Logged 2026-12-30 per user request. Separate single-axis compositions (`Loop v4 + Dyn v3` and `Loop v4 + FM v3`) designed to avoid naive gradient/manifold interference and keep Minimal-Pair (`MP`) attribution clean.*

### 13A. `Loop v4 + Dyn v3` Options
- **D1 *(Recommended First)* — Coupled `Dyn → Loop` with `1/T` `p_b`-Grad Normalization:**
  - Placement: `E → tc_dyn_gate (b_lo) → Loop v4 over variable chunks (R) → D`, with `SIGReg v2 + rms_cap` at `R` exit (`b_hi`) (already wired in `src/tcelm/model/model.py`; `reinject_anchor` automatically preserves `span_emb` inside `c_0`).
  - Guardrails: Normalize `p_b`'s gradient entering `init_chunk_state_dynamic` by `1/T` when `T > 1` so `tc_dyn_gate` sees uniform gradient scale across `T ∈ {1..4}`, plus optional `15–25%` `T = 1` warmup lock (with `layer_damp_logits ≈ -3.0` on short runs) so `Dyn v3` locks semantic boundaries before looping begins. Directly addresses `NL2b-U` (`W = 4` frames straddling fixed `K = 4` chunks).
  - Cost vs `B1`: `0.95–0.96×` train FLOPs (`~1.06×` VRAM); `0.98×` `B=1` inference decode (note: ragged decode scheduling at `B > 1`).
- **D2 *(Parked — Inference / Late CPT Follow-Up on D1)* — Surprisal-Adaptive Per-Chunk Depth (`T_m`, `MoR`/`LoopFormer`-style):**
  - Bind per-chunk loop count `T_m` to `Dyn`'s boundary confidence / span length: short high-surprisal chunks (`span = 2–3`) run `T_m = 4–8`, long predictable chunks (`span = 6–8`) run `T_m = 1–2`. Train with D1's uniform `T ∈ {1..4}` first, then activate `T_m` at inference (cuts mean `T̄` from `4 → ~2` while focusing loops on hard pivots) or late CPT.
- **D3 *(Parked — `0.5B–1B+` Only)* — Split-Band `R` (`Dyn` Lower `R`, `Loop` Upper `R`):**
  - Isolates boundary learning from loop gradients completely; only viable once `R` has `≥ 6–8` layers (`R` is `3–4` layers at `110M–280M`).

### 13B. `Loop v4 + FM v3` Options
- **Locked Winner (User Confirmed 2026-12-30):**
  - **`F1a` (`A2`) — `current_maxT`-Only Exit Tap (`z_exit → z_exit`, Preserving Pure-FM `H > 1` Rollouts):** `FM v3` sits at `R` exit (`b_hi`), identical to standalone `FM v3`, firing only on `T == current_maxT` microbatches (`100%` during any `T = 1` lock, `25%` once `T ∈ {1..4}` unlocks, step-level loss normalized cleanly; `detach_fm_backbone=true` on `l_fm`, `backbone_grad_scale=0.03–0.05` on `det_h1/h2`). Preserves `SIGReg v2`'s proven `PR ≈ 440–460` manifold, exact apples-to-apples comparability to standalone `FM v3`, and fast autonomous multi-step `H > 1` latent rollouts (`rollout_latent_world_model`) in `z_exit`-space for future latent beam search / MCTS; `4×` cheaper FM training (`+0.002×` FLOPs).
- **Explicitly Parked `Loop + FM` Alternatives:**
  - **`F1b` (`A3`) *(Parked)* — Asymmetric Exit → Entry Tap (`z_exit^{(T)}(≤m) → c_0(m+1).detach()`):** Conditions on looped exit `z_exit^{(T)}(≤m)` (plus `kappa = T / K_max`) to predict the next chunk's `T`-invariant pooled entry state `c_0(m+1).detach()`. Fires cleanly on 100% of microbatches and *all* `T ∈ {1, 2, 4, 8}`, removes target-gaming risk, and enables cheap two-stage `E`-only candidate pruning, but breaks pure-FM `H > 1` rollouts (requiring slower interleaved `FM → R → FM` cycles).
  - **`A1` *(Parked)* — Pure Entry Tap Before Loop 1 (`c_0 → c_0`):** `100%` `T`-invariant and shapes `E + c_in_proj` before Loop 1 with zero tug-of-war in `R`, but `FM` never sees `R`'s global chunk attention and sends zero shaping gradient into `R`.
  - **`F2` / Track B *(Parked — Phase 2 After `F1a`/`F1b`)* — Active Forward-Pass Predictive-Coding Prior Before Loop 1:** `FM`'s `det_h1(z_{≤m-1})` produces a strictly causal prior `ẑ_m` injected before Loop 1 via a zero-init residual gate (`c_0_in = c_0 + g * (ẑ_m.detach() - c_0)` or prediction error `e_m = c_0 - ẑ_m.detach()`), letting loops focus compute on surprise (*LoopWM / RecFM*-style). Parked for clean `110M` `MP` comparison because putting `det_h1` inside the forward pass adds `+4.9M` active forward params (`+4.2%` at `110M`, shrinking to `+0.6%` at `9B`) and adds circular `FM ↔ R` dynamics best tested once `F1a`/`F1b` is established.
  - **`FM-ODE` Multi-Draw Detached Training Booster (`n_tau >= 2`) *(Parked — Logged 2026-12-31)*:** Because `detach_fm_backbone=True` keeps stochastic `l_fm` gradients off `R`, drawing `n_tau = 2` (or `4`) independent `(z_0, τ)` noise samples per chunk pair inside `LatentWorldFMLoss.forward` doubles (or quadruples) effective ODE training pairs at `< 0.1%` extra training time (zero extra backbone FLOPs) to close the gap between generative `fm_mean`/`fm_max` and `det_h12` on short or `K=8` runs. Parked until `0.5B × 10B` shows whether `5×` more tokens alone is already sufficient.







