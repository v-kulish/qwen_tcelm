# Adaptive Compression and Two-Clock Computation in Language Model Pretraining

**A Unified Engineering Blueprint & Publication Backbone**  
**Date:** 24 December 2026 · **Workspace:** `qwen_tcelm` · **Target Hardware:** Local DGX Spark (GB10, 128 GB) → H100 (~240–280 GPU-h Wave 1–2) → NAISS Clusters (Berzelius / Alvis / Dardel, Wave 3)

---

## Executive Summary

This document specifies a unified experimental program investigating **where adaptive, multi-rate compression belongs in language model pretraining**:

1. **At the input/output boundary (Track 3):** Learning or adapting discrete compression *during* pretraining—spanning **static vocabulary evolution** via *Implicit Neural Tokenizers* (INTs; Minixhofer et al., 2026; **Track 3A**), **dynamic per-document local dictionaries** (causal LZ-style macro-tokens embedded via a hash hypernetwork; **Track 3B**), and **non-linear / discontinuous tokenization** breaking the contiguous free-monoid assumption via Skip-BPE term algebras and factored open-slot decoding (**Track 3C · `NL-Tok`**).
2. **In the middle of depth (Track 2):** Running a **Two-Clock Hybrid** where per-token **Gated DeltaNet** encoder (`E`) and decoder (`D`) layers bracket a chunk-rate (`K = 4`) global-attention reasoner (`R`), evaluated with both **continuous regularized latents** (SIGReg + temporal straightening) and **sparse coherence-bounded dictionary latents** (`s`-sparse signed OMP; Massimino, 2026).
3. **Across the training schedule (Track 1):** **Soft depth-ordered staging** (early encoder freezing and top-only WSD learning-rate decay), replacing hard gradient-cut staging which incurs a documented myopia tax and contradicts role specialization.

### Six Core Findings That Shape This Blueprint

1. **Compute allocation, not foresight.** Empirical measurements on OpenEuroLLM Prelude 9B (10T tokens) and seven smaller models (135M–2B, including TCELM 0.48B) show `0.000–0.002` linear look-ahead beyond a running mean at `k ≥ 4`, and only `0.9–2.3%` next-move information at paragraph starts. A slow middle or learned compressor must earn its keep through **FLOP allocation, KV-cache reduction, copying capacity, or optimization efficiency**, not by foreseeing distant text.
2. **The Shannon / Entropy-Whitening Trap.** Optimal classical lossless compressors (zstd, LZMA, PPM, arithmetic coding) maximize entropy per bit until the compressed stream looks like i.i.d. uniform noise with bit-avalanche sensitivity. Language models require **predictability-preserving, compute-allocating compression**. Our own `swe_llm` study proved these two axes pull apart: `A_128k` (BPE, `5.52` bytes/tok) compressed better and beat morphology-aware `B_128k` (`4.67` bytes/tok) by `0.013 bpb` at equal compute, yet `B_128k` beat `A_128k` by `−0.0031 bpb` at equal documents.
3. **The Stage-1 / Stage-2 Dissociation Law.** Across 47 neural spike tokenizers (*Evaluating Neural Data Tokenizers*, NeurIPS 2026), reconstruction fidelity sharply dissociates from downstream utility (Compressed Sensing scores `0.93` reconstruction yet `0.00–0.03` linear probe `R²` and `0.017` population RSA). In generative text (*SNCM*, Dec 2026), naive sparse coding improves reconstruction and teacher-forced MSE yet degrades free-running perplexity **3–4×** due to noise-induced code flips and exposure bias. **Never gate a compressor on compression ratio, Stage-1 reconstruction, or teacher-forced MSE alone.**
4. **Correcting the Two-Clock Bypass Oversight.** Placing full causal attention in `E` and `D` lets `D` bypass a stale `R` (the exact redundancy observed in TCELM’s H4 context register) while yielding only ~19% KV-cache reduction. Placing **Gated DeltaNet** in `E`/`D` and **global attention exclusively in chunk-rate `R`** cuts KV cache by **~16×** vs. dense (and ~4× vs. 3:1 hybrid) while giving `R` a non-redundant job: exact long-range lookup beyond DeltaNet’s overwriting limit. Non-destructive chunk pooling (`concat + linear` vs. mean-pooling) is the decisive ablation for exact copying.
5. **Soft staging beats hard gradient cuts.** Hard gradient cuts cost `~+0.03` nats per cut at 125M–400M (Moon, 2026), and SOLO’s shared read-only readout fix (`arXiv:2609.35440`) works by making every block a full next-token predictor—the opposite of specialized `E/R/D` roles—to buy multi-node pipeline throughput. By contrast, **early encoder freeze + top-only WSD decay** targets a direct backward-FLOPs saving grounded in Prelude’s decay findings (`P6`, `P9b`, `A5`).
6. **Zero-cost Phase 0 gates before H100 spend.** Seven Spark-only probes (`P0.1`–`P0.7`) resolve `E/R/D` borders, whether middle MLPs must stay per-token, whether local LZ has enough 4k/32k headroom, and whether `s`-sparse signed OMP beats continuous latents *before* spending a single cluster GPU-hour. Moving the Chinchilla-optimal screening bench to **`280M × 6B tokens` (20 tpp, ~10–12 H100-h/run)** fits Phases 0–2 inside **~240–280 H100-hours**, reserving NAISS multi-node allocations for 1B+ / 32k-context confirmation.

---

## 1. Scientific Formulation & Theoretical Foundations

### 1.1 Unifying Question & Architectural Axes

Standard subword autoregressive language models couple three decisions into a single fixed choice made before training begins:

1. **Boundary granularity:** A static, non-neural subword tokenizer `(V, T)` maps UTF-8 bytes `x ∈ B*` to tokens `τ = T(x) ∈ V*` and freezes compute per byte across all domains, scripts, and positions.
2. **Uniform depth clock:** Every token traverses every block `l = 0, …, L − 1` at the same rate (`1` pass per token) and appends to every attention layer’s KV cache.
3. **Uniform training schedule:** Every layer receives gradients and the same learning-rate decay schedule for the entire run, even if lower layers converge early and final decay primarily reshapes the top.

We test relaxing each constraint **independently first**, and only composing winners in Phase 3:

| Axis | Track | What Is Learned / Adapted | Primary Win Mechanism | Primary Risk / Failure Mode |
|---|---|---|---|---|
| **Training depth schedule** | **Track 1 (Soft Staging)** | Freeze bottom `L_E` blocks early; concentrate WSD decay on top | Backward FLOPs saved; better top-layer convergence | Premature freeze locks suboptimal early features (`S-b` trap) |
| **Internal clock & latent bottleneck** | **Track 2 (Two-Clock Hybrid + Option C)** | Per-token Gated DeltaNet `E, D`; chunk-rate (`K=4`) global-attn `R`; continuous regularized (`TC-C1`) or `s`-sparse OMP (`TC-S1`) latents | ~16× KV reduction vs. dense; wider/deeper `R` at matched FLOPs; long-range retrieval | Exact-copy loss under pooling (H12); exposure bias / flip-rate instability in discrete latents |
| **Input/output boundary (static)** | **Track 3A (Curriculum INT)** | Neural tokenizer surrogate `(F_θ(e), G_θ(e))` + hash EPHN `f_φ` updated via xNES during pretraining, frozen before decay | Better FLOPs-vs-bpb Pareto front across morphology, code, math, multilingual | Compute-cheating (shrinking tokens to buy FLOPs); moving-target instability; `β=1` vocab PG divergence |
| **Input/output boundary (dynamic)** | **Track 3B (Causal Local LZ + `f_φ`)** | Document-local repeated n-grams promoted causally to macro-tokens embedded via `f_φ` | Compresses document-local entities/jargon; relieves DeltaNet overwriting on exact repeats | Prefix-inconsistency / flip-rate under edits; sparse macro-token learning; serving complexity if on output |
| **Input/output boundary (structural / non-linear)** | **Track 3C (`NL-Tok`: Skip-BPE + Non-Linear Decoding)** | Statistically discovered discontinuous tokens `(a, □, b)` via MDL Skip-BPE, decoded by prefix stack (`NL1-raw`, `NL1-fixed`) or collision-free open-slot dual-head (`NL2b`) | Captures split syntax (*partikelverb*, *Satzklammer*, double definiteness), non-concatenative roots (AR/HE), and paired delimiters at lower BPB/steps | `-2+1+1=0` delimiter length tax (`M24`); non-prefix-consistent PBP (`M25`); derivation-choice entropy & invalid decodes (`M26`) |

### 1.2 Formal Specifications

#### Track 2: Corrected Two-Clock Hybrid & Internal Latent Compression

Let `x_1, …, x_T` be input tokens partitioned into contiguous fixed chunks of size `K` (default `K = 4`). Let `m(t) = ⌊(t − 1)/K⌋ − 1` denote the index of the **last fully completed chunk strictly preceding token `t`** (with `z_{-1} = 0` for the first chunk `t ≤ K`):

```text
1. Per-token causal encoder (Gated DeltaNet, L_E blocks):
     h_t = E_GDN(x_{≤t})                                              ∀ t ∈ {1..T}

2. Chunk compression (once per K tokens, at chunk m):
     u_m = Pool(h_{mK+1}, …, h_{(m+1)K})                              (concat+proj vs. mean)
     c_m = Bottleneck(u_m)                                            (identity | SIGReg+curv | s-sparse OMP)

3. Chunk-rate global-attention reasoner (L_R blocks, width multiple w, r loops):
     z_m = R_Attn(z_{<m}, c_{≤m}; r loops)                            once per K tokens

4. Per-token causal decoder (Gated DeltaNet [+ optional local SWA], L_D blocks):
     h̃_t = h_t + g · RMSNorm(U · z_{m(t)})                           strictly causal shift
     p(x_{t+1} | x_{≤t}) = softmax(W_head · D_GDN(h̃_{≤t}))           exact likelihood in bpb
```

**Why `D` uses Gated DeltaNet (not full global attention):**
- If `D` uses full causal attention over `h_{≤t}`, `D` has lossless token-level access to the entire past and can bypass `R` (matching TCELM’s H4 redundancy). Moreover, KV cache only drops from `L` to `L_E + L_R/K + L_D` (~19% for 18/9/9).
- With **Gated DeltaNet** in `E` and `D` (constant-size matrix state per head) and **global attention exclusively in `R`**, KV cache shrinks from `L` layers per token to **`L_R / K` layers per token**: for `(L_E, L_R, L_D) = (9, 6, 9)` at `K = 4`, global KV storage is `1.5` layer-equivalents per token (**16× smaller than 24-layer dense `B0`**, **4× smaller than 24-layer 3:1 hybrid `B1`**).
- **Non-destructive chunk pooling (`TC-H1` vs. `TC-H2`):** Naive mean-pooling `u_m = (1/K) ∑ h_t` discards within-chunk order and dilutes rare entity tokens. `TC-H1` concatenates the `K` token states `[h_{mK+1}; …; h_{(m+1)K}] ∈ ℝ^{K·d}` and projects via `W_pool ∈ ℝ^{d_R × Kd}` (initialized orthogonal/scaled by `1/√K`), preserving linear access to every constituent token’s identity and position inside the chunk.

**Option C-i: Continuous Geometry Regularization (`TC-C1`)**  
Following *Evaluating Neural Data Tokenizers* (D’Agostino et al., 2026), *LeJEPA* (Balestriero & LeCun, 2025), and *Temporal Straightening for Latent Planning* (Wang et al., 2026):
```text
L_C1 = L_CE + λ_SIG · L_SIGReg(z) + λ_curv · (1/(M−2)) ∑_{m=1}^{M−2} ‖z_{m+2} − 2 z_{m+1} + z_m‖_2^2
```
where `L_SIGReg` drives the batch distribution of chunk states `z_m` toward a well-scaled isotropic Gaussian via sliced Epps–Pulley statistics, and `L_curv` penalizes discrete second-order curvature (encouraging smooth, linearly extrapolable chunk trajectories without forcing `z_m` to be static). Weights `(λ_SIG, λ_curv)` are **strictly governed by TCELM’s `D-062` gradient-dose controller** (≤ 2–5% of backbone CE gradient norm).

**Option C-ii: Sparse Coherence-Bounded Internal Dictionary (`TC-S1`, gated on `P0.7`)**  
Following *SNCM* (Massimino, 2026), a chunk residual `u ∈ ℝ^d` is represented as an `s`-sparse linear combination (`s = 4`, `s ≪ V_dict`, e.g., `V_dict = 2048`) of unit-norm dictionary atoms `D ∈ ℝ^{d × V_dict}` decoded via batched greedy **signed Orthogonal Matching Pursuit (OMP)**:
1. **Signed atom selection:** At slot `j ∈ {1..s}`, pick `i_j = arg max_i ⟨r^{(j−1)}, d_i⟩` (strictly *signed* inner product, not `|⟨r, d_i⟩|`, preventing 2–6× sign-flip instability under noise).
2. **Joint orthogonal least-squares refit:** On active support `S = {i_1, …, i_j}`, solve `α_S = (D_S^⊤ D_S + ε I)^{-1} D_S^⊤ u` via incremental Cholesky (`O(s^2 d)` per chunk), updating residual `r^{(j)} = u − D_S α_S`.
3. **Pairwise coherence cap (`τ ≤ 0.60`):** After each optimizer step, enforce `max_{a ≠ b} |⟨d_a, d_b⟩| ≤ 0.60` via coherence penalty or Gram projection, eliminating negative least-squares weights (`0.0%` up to `s = 8` in SNCM).
4. **Decoupled Straight-Through Estimator (STE):** Run the OMP loop on detached inputs `sg[u]` and apply a single outer pass-through `û_out = u + (û − sg[u])` so codebook MSE never leaks a shrinking gradient into the encoder `E`.
5. **Optional coupled micro-head (NCP-style aux target):** From `R`’s state `z_m`, predict the *next* chunk’s `s` ordered atom IDs sequentially in one Transformer pass (`h → i_1 → [h, d_{i_1}] → i_2 → … → α̂_S`) with shared vocabulary projection across slots (`D-062` dose-controlled).

#### Track 3A: Curriculum Implicit Neural Tokenizer (`INT-Pre`)

Following Minixhofer et al. (2026, `arXiv:2612.26601`), a frozen 95M-parameter GRU-in-projected-space backbone `H_{θ_0}` maps a continuous tokenizer embedding `e ∈ ℝ^{64}` to:
- **Vocabulary `V = F_{θ_0}(e)`** via breadth-first search over the byte prefix trie (`F^{Edge}`, `F^{Token}`), and
- **Prefix-consistent tokenization `T = G_{θ_0}(e)`** via **Uni-context-gram** potentials `ψ(t, j | x, e) = s(t, e) + k_1(t, e)^⊤ k_2(u_j^⋆, e)` decoded by Viterbi (`u_j^⋆` = longest preceding vocabulary suffix).
- **Dynamic embeddings `Emb(t) = f_φ(t, e, E_LM)`** via a lightweight hash-embedding + per-piece SwiGLU residual anchored on `Mean(Emb_Orig(T_MaxMatch(t)))` (zero-initialized residual `W_d = 0`, `F_i = P = 0`).

During pretraining, `e ~ N(μ, Σ)` is updated by natural policy gradient (xNES) with deterministic reconstruction (`β → 0`, keeping `θ = θ_0` frozen because `β = 1` vocabulary PG diverges; INT App. J) under a **FLOP-elasticity-calibrated reward**:

```text
R_FLOP(τ, V) = log( L_LM(τ^Ref, V^Ref) / L_LM(τ, V) ) + λ_eq · log( |τ^Ref| / |τ| )
```

**Derivation of `λ_eq` (prevents compute-cheating):**  
Suppose on baseline `B0`/`B1` near the target budget, `L_LM ∝ C^{-α}` where `C` is training FLOPs and `α = −d(log L)/d(log C)` is the empirical local scaling slope measured directly from `B1`’s `4B / 6B / 8B` decay branches. Changing sequence length from `|τ^Ref|` to `|τ|` scales token-processing FLOPs proportionally by `|τ| / |τ^Ref|`. To remain neutral on the **equal-FLOP** iso-loss frontier, a `1%` longer sequence (`|τ| = 1.01 |τ^Ref|`) must reduce `L_LM` by at least `α%`. Therefore:

```text
λ_eq := α_emp = − Δ log(bpb_B1) / Δ log(FLOPs_B1)     (typically ≈ 0.04–0.07 on 280M at 6B tokens)
```

Using `λ < λ_eq` lets RL cheat by shrinking tokens to buy extra FLOPs (as on CUTE in INT Table 1, where bytes/tok dropped `3.7 → 1.2`); using `λ = λ_eq` aligns RL directly with equal-FLOP bpb, and `λ = 2·λ_eq` explicitly pushes toward faster inference on the Pareto front.

#### Track 3B: Causal Online Local-Dictionary Compression (`LZ-Pre`)

Static tokenizers (even INTs) cannot compress document-local repetitions—rare proper nouns, technical identifiers, Swedish compounds, or boilerplate phrases that occur 5–50 times inside one document. Classical LZ77/zstd achieves massive compression here, but raw `(distance, length)` backreferences break semantics and cause bit-avalanche.

We bridge classical adaptive dictionary compression and neural LMs via a **strictly causal, prefix-consistent per-document macro-token table `V_doc`**:
- Reset `V_doc = ∅` at every `<doc>` boundary (capacity cap `M = 256` local macro-tokens).
- Maintain exact causal counts of adjacent base-token `n`-grams (`n ∈ {2, 3, 4}`) strictly within the prefix `x_{<t}` already seen. Once an `n`-gram reaches count `≥ c_min` (default `c_min = 2`), register it as macro-token `m = (t_1, …, t_n) ∈ V_doc` using deterministic greedy longest-match / left-to-right non-overlapping merging on subsequent positions `≥ t` (**prefix-consistent by construction**: future tokens never alter past merges).
- **Input embedding:** Compute `Emb(m) = f_φ(t_1, …, t_n, E_LM)` using the same lightweight hash+mean hypernetwork architecture as INT Appendix F (`Mean(Emb(t_i)) + zero-init MLP residual`).
- **Output interface (Wave 1 clean variant):** Compress the *context/prefix* stream into macro-tokens while keeping next-token targets in the base vocabulary (exact UTF-8 bpb with zero exposure-bias or dynamic-softmax confounds; Phase 2/3 can test adding a `256`-way local-macro pointer head).

#### Track 3C: Non-Linear / Discontinuous Tokenization (`NL-Tok`)

Standard tokenizers assume text is a free monoid under contiguous concatenation: `decode(t_1, …, t_m) = s(t_1) ∘ … ∘ s(t_m)`. Real language and code violate contiguity systematically—both *inter-word* (Swedish split *partikelverb* `"tycker inte om"`, Swedish double definiteness `"den stora röda bilen"`, German *Satzklammer* `"hat … gelesen"`, English separable phrasal verbs `"pick … up"`, paired code/HTML delimiters) and *intra-word* (Arabic/Hebrew Semitic consonantal roots `k-t-b` interleaved with vocalic templates).

Track 3C generalizes BPE to **MDL-gated Skip-BPE** over gappy pairs `(a, □, b)` within window `1 ≤ d ≤ W` (strictly competing against a contiguous cross-whitespace **SuperBPE-style control `B1-MW`** at identical total vocabulary budget `V_total`, counting every auxiliary delimiter/gap token inside `V_total`). A discontinuous merge is admitted under Minimum Description Length only when net bits saved exceed gap-specification entropy (`ΔL_merge(a, b) > H(gap | a, b)`). We explicitly compare **no-fix vs. fixed** formalisms:

1. **`NL1-raw` (Naive Nested 1-Hole Slot-BPE, *no-fix ablation*):** Replaces nested `(a, …, b)` with prefix-order `[a □ b] <interior> </slot>`, decoded by an `O(N)` stack machine. **Mathematical catch (`M24`):** Replacing 2 single tokens `(a, b)` with `[a □ b]` + `</slot>` saves `−2 + 1 + 1 = 0` LM tokens! It isolates whether upfront joint commitment lowers BPB despite zero length reduction.
2. **`NL1-fixed` (Fixed-Gap Zero-Delimiter + Hybrid Slot-BPE, *Fix #1*):** Assigns fixed child-arity discontinuous tokens `[a □_c b]` (`c ∈ {1, 2}` direct interior subtrees) that auto-close in the prefix stack decoder with **zero `</slot>` token**, saving `1` full LM step per match (`3 → 2` tokens); optionally pairs with variable `</slot>` fallback for wider gaps `3 ≤ d ≤ W`.
3. **`NL2a` (Inline Gap-Tag BPE, *crossing spans, no-fix ablation*):** Emits `[a □ b] [<GAP=k>]` using **collision-free relative open-slot indexing** (`k` = count of unclaimed surface slots strictly between `i` and `j`; decoder places `a` at first free slot `cur` and `b` at the `(k+1)`-th free slot after `cur`, which is bijective and 100% collision-free even for arbitrarily crossing spans `A_1 … B_1 … A_2 … B_2`). Measures the inline tag sequence-length tax (`−2 + 1 + 1 = 0`).
4. **`NL2b` (Factored Conditional Dual-Head, *crossing spans, Fix #2*):** Uses the exact same collision-free open-slot bijection as `NL2a`, but predicts `(tok_id, gap_k)` in a **single** Transformer step (`−1` LM step per match) via a lightweight conditional gap head `P(k | h_t, Emb(tok_t))`. Exact BPB strictly sums both terms:
   ```text
   Bits_NL2b = ∑_t [ −log_2 P(tok_t | ctx_<t)  +  1[arity(tok_t)=1] · (−log_2 P(k_t | ctx_<t, tok_t)) ]
   ```
5. **`NL3` (Two-Stage Decode-Then-Order, *Phase 2 optional*):** Canonical frame-first LM stream plus lightweight pointer/permutation linearizer (tested only if `NL2b` shows crossing-span gains limited by prefix commitment).
6. **Non-Prefix-Consistency Mitigation (No-Fix vs. Fix #3):** Because lookahead merging breaks prefix consistency (`M25`), Phase 1/2 LMs ablate `0%` (no-fix) vs. `10–15%` **stochastic derivation dropout** during training so models remain calibrated when prompts terminate mid-frame.

### 1.3 Compute & Memory Accounting Formula

Per-token forward cost in dense-block equivalents (at sequence length `S`, ignoring embeddings/LM head, which **must** be counted separately in real FLOP accounting):

```text
Block-equiv FLOPs/tok = c_E · L_E + (r · L_R · w^2) / K + c_D · L_D + c_overhead
KV + State bytes/tok  = (L_E + L_D) · S_recurrent / S  +  (L_R / K) · KV_attn_layer
```

where `c_E, c_D ≈ 0.88–1.0` for Gated DeltaNet relative to attention at `S = 4096` (and much lower at `S = 32k` where attention’s `O(S^2)` term dominates), `w` is reasoner width multiple, `r` is loop count, and `c_overhead` explicitly charges pooling, fusion, hypernetwork `f_φ`, auxiliary heads, and any INT baseline forward passes.

**Total Training FLOPs Ledger (mandatory for every staged/RL/aux arm):**
```text
FLOPs_total = FLOPs_trunk + FLOPs_decay + FLOPs_aux_heads + FLOPs_tokenizer_RL + FLOPs_adapters_or_stages
```
Any claim of beating a baseline must specify whether it holds at:
1. **Equal documents / UTF-8 bytes**,
2. **Equal total training FLOPs (`FE`)**, and
3. **Equal inference FLOPs & KV/state memory at `S = 4k` and `S = 32k`**.

---

## 2. Empirical Grounding from Prior Work in This Repository

Every architectural choice and abort rule in this blueprint is anchored in three empirical studies already completed in this codebase.

### 2.1 OpenEuroLLM Prelude 9B (`36` blocks, `d = 4096`, `10T` tokens, `15` checkpoints)

| Finding | Measured Evidence (sv / en) | Direct Design Consequence |
|---|---|---|
| **No multi-step look-ahead** (`P9`) | Look-ahead increment `[z_t; m_t]` over running mean `m_t` is `0.000–0.002` at every depth, at `2.6T`, `8T`, `10T` tokens, and across 7 models (`135M–2B`). | Abandon foresight as the objective for `R`. Judge by equal-FLOP bpb and KV/latency. `0.000–0.002` is the baseline fingerprint `TC-C1` would have to move. |
| **Fast residual decorrelation at `k ≈ 4`** (`P4`, `P10`) | Running mean `m_t` overtakes `z_t` predicting `z_{t+k}` from `k = 4` (`0.100` vs `0.094` at state 27); half-influence distance is `2.1` (sv) / `3.1` (en) tokens. | **Caution / Correction:** This proves fast residuals decay in 2–3 tokens—*not* that middle blocks do only slow work (`F3` lag-1 gain is `0.12–0.17` right in states 18–27, and `TA-4` segment heads in blocks 5–19 cost `0.15–0.18 bpb` everywhere). `P0.4` explicitly separates *attention-only* vs. *full-block* slowness. |
| **Weak next-move info & high error asymmetry** (`X-c`, `X-a`, `X-s`, `X-d0`, `Part A`, `C1`) | Move-64 info is `0.135` / `0.055` bits (`2.3%` / `0.9%`, absent at `0.5B`). State oracle saves `+6.05%` / `+4.26%`, C1 learned 128-bit posterior only `+3.22%` / `+2.14%` (`G0` failed). Wrong same-doc state vector `V-doc` costs `−13.7%` / `−8.1%`. | Do not build paragraph-rate clocks at `<2B`. Do not train writers/decoders on oracle-heavy plans (`X-d0` caused `5–10×` over-trust). Never start KL/bottleneck weight at `β = 1` without warm-up (C1 collapsed early). |
| **Decay rebuilds the top; bottom barely moves** (`P6`, `P9b`, `A5`, `P11`) | Final `2T` `1−√` WSD decay delivered `5%` (en) to `8–9%` (other langs) of total improvement, grew last-block `BW²` step `×6.8` (`434 → 2,934`, `64%` mean shift), grew sink heads `4 → 258` (blocks 20–34), and moved blocks 24–29 twice as much (`|Δα| = 0.38`) as blocks 0–11 (`0.19`). | **Directly motivates Track 1 (`S1` early freeze, `S2` top-only decay)** and requires **every pretraining arm to get its own full WSD decay** (and freezing INT / sparse dictionaries *before* the decay). |

### 2.2 TCELM 0.48B (`28` layers, `[GDN × 3, Gated Attn] × 7`, `d = 1024`, `10.5B` tokens)

- **Calibrated baseline & noise floor** ([INTERIM_RESULTS.md](file:///home/dianegative/qwen_tcelm/INTERIM_RESULTS.md), [TCELM_results_2026-12.md](file:///home/dianegative/qwen_tcelm/reports/TCELM_results_2026-12.md)): 5 seeds at `d2.5B` (`0.8776 bpb`, `SD = 0.00055`, `T = 2×SD = 0.00110 bpb`), 3 seeds at `d5B` (`0.8407`), 1 seed at `10B` (`0.8129`). Total H100 spend across the whole repo: `~248 H100-h` (`~33.5 H100-h` per `0.48B × 10B` run at `~103k tok/s`).
- **Overwriting—not decay—limits Gated DeltaNet memory** (`A1 §5.5`, `H6`): Replicated in TCELM and Qwen3.5 0.8B/2B. Protecting decay failed in 16/42 heads because writes still overwrote state. This directly motivates giving DeltaNet an explicit **chunk-rate global attention `R` (Track 2)** and/or **local macro-token dictionary (Track 3B)**.
- **Seven interventions at `2.5B` were neutral or negative** (`H1–H4, H6, S1, S2`): Three future-state aux losses (`E2`), a 6-EMA context register (`H4`: used, but redundant), protected slow heads (`H6`), unigram init (`S1`), mimetic attention init (`S2`). Lesson: **avoid redundant registers when attention already exists, and always dose-calibrate aux losses (`D-062 Q6`).**
- **The undertraining warning (`S-b` pre-check):** Zeroing DeltaNet decay in layers 1–3 passed at `2.5B` (`0.07`) but failed at `10B` (`0.27`, ×3.6 growth). Lesson: screen at **Chinchilla 20 tpp (`280M × 6B`)**, not 5 tpp (`477M × 2.5B`).

### 2.3 `swe_llm` 0.5B (`swe-data-v1`, `11.3 GB` matched documents)

- `A_128k` (byte-level BPE, 3 seeds, `5.52` bytes/tok): `1.00162` (`val`) / `0.97734` (`val_sv`), `SD = 0.00138 / 0.00156`.
- `B_128k` (morphology-aware, `4.67` bytes/tok, `+11%` steps): `−0.00309 / −0.00286 bpb` at equal documents (candidate), **but `+0.01344 / +0.01402 bpb` worse than `A_128k` continued to equal compute**.
- `Bm_128k` (`5.50` bytes/tok): neutral (`+0.00022 / +0.00008`).
- **Design consequence:** Directly provides baseline `B3` for Track 3A’s Swedish INT precursor—testing whether RL-learned tokenization can achieve morphological gains *without* paying the 11% FLOP penalty.

---

## 3. Literature Synthesis (Six Threads)

### Thread 1 · Depth Roles, Block Bypass, and Looped Models
- Standard Transformers self-organize depth softly into detokenization, feature building, ensembling, and residual sharpening (Lad et al., 2024; Csordás et al., 2025), and the relative ordering of block bypass cost persists across training checkpoints (`ρ = 0.906`; Tao et al., 2026).
- Hard-wiring a **prelude–recurrent–coda** sandwich beats full-stack looping (`+12.0` on MATH500 at 730M; B. Huang et al., 2026; Geiping et al., 2025; Ekbote et al., 2026; Leng et al., 2026), and roles can even be retrofitted post-pretraining (Koishekenov et al., 2025; McLeish et al., 2025) or grown via middle stacking (Saunshi et al., 2024).
- **Critical caveat:** Looping buys **parameter efficiency, not FLOP efficiency**, and probing studies show existing looped models do *not* perform iterative latent reasoning—each loop recomputes from prompt states, swapping recurrent state changes ≤ 1.8% of predictions, and two-hop composition never exceeds dense baselines (Lu et al., 2025; Chandradevan et al., 2026). Never use 1-step gradient shortcuts for recurrence (full BPTT scored `87.4%` vs. `56.5%`; Jolicoeur-Martineau, 2025 vs. G. Wang et al., 2025).

### Thread 2 · Staged, Local, and Depth-Ordered Training
- Gradient-isolated block training leaves a sharp likelihood gap (`+0.017` to `+0.046` nats with 2 blocks, `+0.062` to `+0.132` with 4 blocks at 125M–400M; Moon et al., 2026, `arXiv:2610.04867`; Laskin et al., 2020; Y. Wang et al., 2021) caused by **representation myopia** and lack of **backward feature correction** (Allen-Zhu & Li, 2020).
- **SOLO** (Yin et al., 2026, `arXiv:2609.35440`) closes most of that gap at 340M–2B using a **shared read-only copy of the final readout**, unlocking `1.44×` multi-node pipeline throughput by removing update locking. However, SOLO forces every block to predict directly into the final LM-head space—fighting distinct `E/R/D` roles—and independent-block stacking (Sabry et al., 2026) only matched baselines by spending more total compute.
- **Why we pivot to Soft Staging:** Keeping end-to-end gradients while ordering learning across depth—residual warm-up shallow-to-deep (`10.32 → 9.86` ppl at 1.3B; T. Chen et al., 2026), early freezing of converged bottom layers, and end-to-end output alignment rather than layer-wise matching (Mai et al., 2026; Chattopadhyay et al., 2026)—avoids myopia while directly saving compute.

### Thread 3 · Chunk-Rate & Latent-Tokenization Models (LTLMs)
- Frozen external sentence autoencoders fail or struggle badly (LCM Team, 2024: MSE regression mode-averages; H. Hwang et al., 2025: fragile to latent noise; CALM Shao et al., 2025: degrades past `K = 4`).
- **End-to-end chunk-rate models at `K ≈ 4` succeed at matched inference FLOPs:** DLCM (Qu et al., 2025: `10/16w/6` layers, `+2.69` pts over 12 tasks at 1T tokens, though learned boundaries drifted `4× → 1.9×`), Intern-NCP (`arXiv:2609.10715`: `16/8/16`, 8.9B, reaches OLMo-3-7B loss in `51.3%` of tokens using quantized next-concept prediction + residual token stream), BLT (Pagnoni et al., 2025), H-Net (S. Hwang et al., 2026: byte-level dynamic chunking with Mamba-2 local encoder/decoder + Transformer backbone beats BPE at 100B tokens, though training is up to `2×` slower), DTP (Nawrot et al., 2023), and Bolmo (Minixhofer et al., 2026).
- **Serving bottleneck:** Dynamic variable-length LTLMs suffer severe batching overhead at `batch > 1` because items trigger ragged global-model step counts (INT §5). Fixed `K = 4` (Track 2) and static/bounded dictionaries (Track 3) avoid ragged batching.

### Thread 4 · State Space Models, Gated DeltaNet, and Hybrid Layouts
- Selective SSMs (Mamba, Gu & Dao 2023; Mamba-3, Lahoti et al. 2026) and **Gated DeltaNet** (Yang et al., 2024) provide `O(1)` per-step memory and strong content modeling, but any fixed-size state provably needs `Ω(L log D)` bits to copy arbitrary strings (Jelassi et al., 2024)—causing pure Mamba-2 8B to fail lookup past ~500 tokens (Waleffe et al., 2024) and pure recurrent 1B models to trail by `0.10–0.20` nats on repeated 5-grams (Li et al., 2026, `arXiv:2606.20936`).
- **Where attention belongs:** Independent studies converge on the **middle of depth**: interleaved layouts hurt when attention is placed at the front (Bae et al., 2025); converting Qwen3-8B (Prelude’s exact architecture!) to a Gated DeltaNet hybrid showed early layers have near-zero attention importance and kept **layers 13–21** as attention (Chattopadhyay et al., 2026, `arXiv:2605.08301`); 4 attention layers out of 56 beat dense 8B on all 12 tasks (Waleffe et al., 2024); Olmo Hybrid 7B beats Olmo 3 7B by `+0.0646` nats on non-copy content tokens while tying on copy tokens (Li et al., 2026).

### Thread 5 · Learned Discrete Tokenizers & Adaptive Dictionaries
- **Implicit Neural Tokenizers (INTs)** (Minixhofer et al., Dec 2026, `arXiv:2612.26601`): Neural surrogate for static subword tokenizers (`99.6%` boundary F1, `+0.6%` bpb drop-in) + hash-embedding hypernetwork `f_φ` (building on ZeTT 2024, ALM 2025, Cheng et al. 2026). Joint RL (xNES over `e`) improves character understanding (`+15.8` pts on Llama-3.2-1B), math (`+8.6` EM), code FIM (`+12–15` pass@1), and subsumes manual tokenizer transfer across Greek, Korean, Turkish, and Hebrew (`>2×` compression, matching manual BPE accuracy while retaining `8–15` pts more robustness on the original tokenizer). Pretraining from scratch is explicitly noted as open future work.
- **Online vocabulary compression:** `zip2zip` (Geng et al., 2025) and `zip2zip++` (Geng et al., Oct 2026, `arXiv:2610.13605`) demonstrate inference-time adaptive token compression via dynamic n-gram merging + hypernetworks; Dauncey & Wattenhofer (ICML 2026) learn dynamic boundaries via RL; Incremental BPE (Jiang & Gong, `arXiv:2605.30813`) formalizes prefix consistency.

### Thread 6 · Tokenizer Evaluation, Dissociation Laws, and Sparse Coding
- **Evaluating Neural Data Tokenizers** (D’Agostino et al., NeurIPS 2026, `arXiv:2611.38540`): Proposes four desiderata (reconstruction fidelity, downstream utility, cross-instance generalization, compression) across 7 metric axes. Key findings: (i) reconstruction and downstream utility sharply dissociate (Compressed Sensing has `0.93` recon yet collapses on RSA/linear decoding); (ii) continuous Conv-VAE + **SIGReg** (Balestriero & LeCun, 2025) and **second-order temporal straightening** (Wang et al., `arXiv:2603.12231`) outperformed discrete VQ/FSQ/BSQ/LFQ bottlenecks on stability and downstream utility; (iii) deterministic MSE latent regression collapses posterior variance (`D(E[z|x]) ≠ E[D(z)|x]`).
- **Sparse Next-Concept Modeling (SNCM)** (Massimino, Dec 2026; extending NCM `arXiv:2610.14162`): Replaces 1-NN EMA VQ on fine levels with `s`-sparse **signed OMP** (`s = 2–8`, coherence cap `τ ≤ 0.60`, decoupled STE, coupled micro-head, greedy tail-slot decoding), cutting hierarchy depth 44–56% (`K = 9 → 5/4`) and running `1.7–2.1×` faster. Crucially isolates *why* naive sparse compression collapses under exposure bias (2–6× higher noise flip-rates, encoder norm shrinkage from un-decoupled STE, negative LS weights without coherence caps, repetition collapse under 50% conditioning corruption) and maps the **regime boundary**: sparse coding wins only where compression headroom remains and a prefix anchors generation. *(Related geometric note: SPACE—attached double-blind paper—formalizes subspace-projection accounting and orthogonal least squares / OMP overlap diagnostics for concept sets.)*

---

## 4. Falsifiable Hypothesis Register (H1–H18)

| ID | Track | Hypothesis | Current Standing | Settled By |
|---|---|---|---|---|
| **H1** | Roles | Depth in Prelude 9B separates into causal read / integrate / write zones, with distinct attention vs. MLP sensitivity per band. | Supported softly (probes only; no block ablations) | `P0.1` |
| **H2** | Roles | Long-range attention (beyond sinks & opening tokens) peaks around blocks `11–21` in Prelude 9B, matching Qwen3-8B conversion (`13–21`). | Open | `P0.2` |
| **H3** | Clock | Middle-band *attention* updates vary slowly enough to hold every `K=4` tokens, whereas middle *MLPs* require per-token updates. | Open (confounded in original `T0.4`) | `P0.4` |
| **H4** | Staging | Lower blocks (`0..12`) converge early in training; final WSD decay improvement (`5–9%`) lives primarily in upper blocks and LM head. | Open (correlational from `P6/P9b/A5`) | `P0.3`, `S1`, `S2` |
| **H5** | Staging | Soft staging (freezing `E` at 50% trunk or top-only WSD decay) achieves `FE ≥ 1.00` (equal or better bpb per training FLOP) without myopia. | Open | `S1`, `S2` |
| **H6** | Staging | Hard gradient cuts (`T1.2/T1.3`) incur `+0.03+` nat tax per cut and contradict `E/R/D` role specialization unless pipeline parallelism is required. | Supported to 2B (Moon/SOLO); **parked** | *(Optional)* |
| **H7** | Two-Clock | A DeltaNet-`E`/`D` + chunk-4 global-attention `R` hybrid (`TC-H1`) matches `B1` (3:1 hybrid) at equal FLOPs while cutting KV cache `4×` (and `16×` vs. `B0`). | Open | `TC-H1` |
| **H8** | Two-Clock | Non-destructive chunk pooling (`concat + linear`, `TC-H1`) preserves exact copying/lookup far better than mean-pooling (`TC-H2`), resolving H12. | Open | `TC-H1` vs. `TC-H2` |
| **H9** | Recurrent | A Gated DeltaNet layer’s matrix state already subsumes Prelude/TCELM’s running-mean predictor `m_t` (checked via SVD / `S_t q_t` readout). | Open | `P0.5` |
| **H10** | Two-Clock | Looping `R` (`r = 2–4` at `K = 4`) improves quality per parameter and per FLOP *only if* recurrent state is genuinely carried (state-swap test `> 1.8%`). | Open | Phase 2/3 (`TC-H1-loop`) |
| **H11** | Option C-i | Adding dose-controlled SIGReg + 2nd-order temporal straightening (`TC-C1`) improves chunk predictability, bpb, or raises `P9` look-ahead above `0.002`. | Open | `P0.7`, `TC-C1` |
| **H12** | Option C-ii | On mid-depth text chunks, coherence-bounded `s=4` signed OMP (`τ ≤ 0.60`, decoupled STE) beats 1-NN VQ and FSQ on reconstruction *at low flip-rate*. | Open (SNCM regime boundary untested on LM hidden states) | `P0.7` |
| **H13** | Option C-ii | An `s=4` signed-OMP internal bottleneck (`TC-S1`) compresses `R`’s cached state `50–100×` further with `≤ 0.003 bpb` loss vs. `TC-H1` (and zero negative weights). | Open (gated on `P0.7`) | `TC-S1` |
| **H14** | Option C | Stage-1 chunk reconstruction accuracy dissociates from downstream Prelude bpb / linear-probe utility across the `P0.7` compressor zoo. | Strongly predicted (NTT & SNCM) | `P0.7` |
| **H15** | Track 3A | FLOP-calibrated INT adaptation on Swedish (`swe-data-v1`) beats *both* manual `B_128k` (on equal-FLOP bpb) and `A_128k` (on equal-doc bpb). | Open | `INT-Swe` |
| **H16** | Track 3A | Pretraining from scratch with a 3-phase Curriculum INT (`Warmup → Evolve → Lock-in before decay`) with elasticity `λ_eq` beats fixed BPE at equal FLOPs. | Open (explicit open question in INT §6) | `INT-Pre` |
| **H17** | Track 3B | Causal per-document local macro-tokens (`M=256`, `c_min=2`) yield `≥ 8–10%` compression at 4k (`≥ 15%` at 16k+) with bounded prefix-edit flip rate and high overlap with repeated-5-gram copy tokens. | Open | `P0.6` |
| **H18** | Track 3B | Pretraining a DeltaNet hybrid with causal local macro-tokens + hash-EPHN `f_φ` (`LZ-Pre`) cuts DeltaNet’s copy-token loss gap vs. `B0` and widens wins at `16k–32k`. | Open (gated on `P0.6`) | `LZ-Pre`, Phase 3 |
| **H19** | Track 3C | Naive arity-1 `NL1-raw` (`[a □ b] … </slot>`) incurs the `−2+1+1=0` step tax and underperforms `B1-MW` on `bytes/step`, whereas zero-delimiter `NL1-fixed` and factored `NL2b` achieve genuine net compression and held-out MDL/bigram `bpb` wins over *both* `B0` and `B1-MW` on high-discontinuity regimes (`SV`, `DE`, `AR/HE`, `Code`). | **CONFIRMED (`P0.8` v1 + `P0.8b`):** `M24` confirmed across 6/6 domains; with clause walls + PMI/delimiter guards at `V=128k–256k`, `NL1-fixed` beats matched `B0` & `B1-MW (late, r=20/40)` on **5/5** cells (`SV 128k/256k`, `EN 128k/256k`, `DE 128k`) across `B/step`, `H1`, `H2_WB`, and `H2_KN` (plus `Code 32k`). | `P0.8` & `P0.8b` (`reports/phase0/p08b_nltok_scale_audit.md`) |
| **H20** | Track 3C | Early-stage Skip-BPE (enabling discontinuous competition at `V_seed ≪ V_total`) captures Semitic consonantal root-template structure (`AR`/`HE`) and Swedish double-definiteness far better than late-stage Skip-BPE (`0.80·V_total`), which is already saturated by contiguous surface forms. | **Confirmed on intra-word capture (`AR 9.9%`, `SV 8.6%` lemma share; `SV 14.5%` double-def); `onset='late'` (`0.80·V`) wins overall `B/step` & `H2_KN` at `128k–256k`.** | `P0.8` & `P0.8b` (`reports/phase0/p08b_nltok_scale_audit.md`) |
| **H21** | Track 3C | At matched raw UTF-8 bytes and matched total FLOPs (`110M` Spark → `280M × 6B` NAISS), the winning `NL-Tok` arm (`NL1-fixed` or `NL2b`) improves targeted discontinuous syntax (`MultiBLiMP`, Swedish *partikelverb*/double-definiteness, German *Satzklammer*, balanced code) and gap-length loss curves without regressing aggregate `EN`/`SV` BPB vs. `B0` and `B1-MW`. | **PROMOTED (`P0.8b` `STRICT PASS`):** Both **`NL1-fixed` (`late, clause, pmi=3.5, g=1..4`)** and **`NL2b` (`late, clause, pmi=2.5, W=4, H<=1.25`)** advance alongside matched `B0` & `B1-MW (late)` into Spark `110M` (`Tier C-NL`) and NAISS `280M+` kits. | `P0.8b` gate → `Tier C-NL` & NAISS |
| **H22** | Track 3C | Stochastic derivation dropout (`10–15%`) eliminates catastrophic mid-frame Prompt Boundary Problem (PBP) degradation in `NL-Tok` relative to `0%`-dropout `NL-Tok`, at negligible (`≤ 0.002 bpb`) cost to canonical BPB. | **Open & promoted:** Deterministic clause walls already cut `Clause_open` to **`0.0%`** (`PBP_open = 3.7%–5.7%`); `0%` vs `15%` derivation dropout tested directly in `Tier C-NL` & NAISS. | `P0.8b` → `Tier C-NL` |

---

## 5. Baselines, Schedules, and Phased Experimental Plan

### 5.1 Hardware & Cost Calibration

Calibrated directly from `qwen_tcelm`’s H100 ledger (`476.7M × 10B = 2.86×10^{19}` FLOPs → `33.5 H100-h`, effective throughput including evals/checkpoints `≈ 2.37×10^{14}` FLOP/s):
- **Wave 1–2 Chinchilla-optimal screening scale:** **`~280M` parameters × `6B` tokens (`20 tpp`)** = `1.01×10^{19}` FLOPs → **`~10–12 H100-h` per full run** (including decay + evals).
  - Exact config: `24` layers, `d = 896`, SwiGLU hidden `2304`, SmolLM2 `49,152` vocab (tied embeddings `≈ 44M`), `8` query heads / `2` KV groups (`d_head = 112`) or `d_head = 128` (`7` Q / `1` KV or `8` Q / `2` KV at `d=1024, 20L`—verify exact hardware-friendly multiple of 128 for FlashAttention/DeltaNet kernels during smoke test; e.g., **`d = 1024`, `16–18` layers, `d_head = 128`, `8` Q / `2` KV** gives `~265–290M` total params with identical kernel shapes to TCELM!).
  - *Implementation note:* Reusing `d = 1024, d_head = 128` at `16` or `20` layers (e.g., `20L`: `[GDN × 3, Gated Attn] × 5` ≈ `345M` total / `295M` non-emb, or `16L`: `[GDN × 3, Gated Attn] × 4` ≈ `286M` total / `236M` non-emb) keeps **100% kernel compatibility with existing `src/tcelm/` Triton/CUDA kernels**! Let’s lock **`16L, d = 1024` (~286M total, `6B` tokens = `21 tpp`)** as the exact default screening geometry unless `P0.1–P0.4` demands `24L` depth resolution (if `24L` is preferred for finer `E/R/D` splitting, use `d = 768` with `d_head = 128`, `6` Q / `2` KV ≈ `240M` total, `5B` tokens = `21 tpp`, ~9 H100-h/run).
- **Phase 2 Confirmation scale:** `476.7M × 10B` (~`33–35 H100-h`), comparing directly against your existing TCELM `10B` seed-0 baseline (and `5B` 3-seed band).
- **Phase 3 NAISS Multi-Node scale:** `1.0–1.3B × 20–26B` tokens (`20 tpp`, ~`110–140 H100-h` per run, ~`14–18h` wall-clock on an 8×H100/A100 NAISS node) + `16k–32k` long-context continuation.

### 5.2 Anchor Baselines (`B0`–`B3`)

| Baseline | Exact Geometry | Data & Schedule | Seeds | Est. H100-h | Role |
|---|---|---|---|---:|---|
| **`B0` (Dense)** | `24L, d=768` (or `16L, d=1024`), all GQA + QK-norm + RoPE, tied 49k | FineWeb-Edu 85% / Cosmo 15%, `6B` tok, WSD (`5% / 75% / 20% 1−√`) | 3 | ~33 h | Dense copy/lookup ceiling & dense noise floor `T_dense = 2·SD` |
| **`B1` (3:1 Hybrid)** | Same `d, L`, `[Gated DeltaNet × 3, Gated Attn] × (L/4)` (TCELM layout) | Same `6B` tok WSD + **decay branches at `4B` and `8B` on seed 0** | 3 + 2 br. | ~40 h | Primary hybrid baseline, `T_hyb = 2·SD`, empirical **TE/FE curves** & FLOP elasticity `λ_eq` |
| **`B2` (Pure DeltaNet)** | Same `d, L`, 100% Gated DeltaNet (`0` attention layers) | Same `6B` tok WSD | 1 | ~11 h | Copy/lookup failure floor |
| **`B3` (Existing)** | `swe_llm` 0.5B (`A_128k` ×3, `B_128k`, `Bm_128k`, eq-compute `A`) + TCELM 0.48B (`10B`) | Already trained on disk | Existing | **0 h** | Immediate testbed for `INT-Swe` and Phase 2 `10B` confirmation |

### 5.3 Phase 0: Local Spark Probes & Gates (0 H100-h)

Run sequentially through `scripts/spark_queue.sh` / `scripts/memguard.sh` (holding `~/.spark_gpu.lock`, `≥ 45 GB` free RAM).

#### `P0.1` · Block Skip (Attention vs. MLP Split) & Sink-Head Ablation
- **Target:** Prelude 9B `post-anneal` (commit `87fcd6ea`), 2026 parliamentary speeches **plus a second 2026 genre** (e.g., 2026 news/Wikipedia) to remove single-genre bias.
- **Protocol:** (a) Skip full block `b`, (b) skip **attention sublayer only** of block `b`, (c) skip **MLP sublayer only** of block `b` for `b = 0..35`. (d) Ablate the 258 sink heads (blocks `20–34`) via zero-ablation, **mean-ablation**, and masking attention to position `0` only; compare against **importance-matched** (not layer-matched only) random heads. Add a logit lens at every state.
- **Readout:** `Δbpb` per block/sublayer (excluding block 0 from averages), top-1 disagreement, split by document position and language.
- **Decision output:** Separates MLP-critical vs. attention-critical bands.

#### `P0.2` · Sliding-Window Attention Scan with Sink & Opening Controls
- **Target:** Prelude 9B `post-anneal`, documents truncated at `4,096` tokens (verified length `> W`).
- **Protocol:** Replace one layer’s attention at a time with sliding window `W ∈ {128, 2048}` under **three masks**: (1) pure sliding window, (2) window + positions `0–3` visible (sink-preserving), (3) window + positions `0–31` visible (opening-preserving).
- **Readout:** `Δbpb` by layer, split by **copy tokens (repeated ≥4-grams)** vs. **non-copy tokens**, sv vs. en.
- **Decision output:** Pinpoints exact layer band needing global attention (tests `13–21` from Chattopadhyay 2026) and resolves Prelude’s open `P5/P10` Swedish opening-residue question.

#### `P0.3` · Checkpoint Splice (Zero-Shot → Procrustes → Linear → MLP)
- **Target:** Prelude 9B checkpoints on disk: `2.6T` (step 307,200), `8.0T` (`pre-anneal`), and `10.0T` (`post-anneal`). Explicitly document which checkpoint supplies untied input embeddings.
- **Protocol:** Splice lower blocks `0..k−1` from early checkpoint onto upper blocks `k..35` + LM head from `post-anneal` for `k ∈ {4, 8, 12, 16, 18, 24, 27, 30}`. Fit four joins strictly on **dev** documents (scored on **test**): (1) none (zero-shot), (2) **orthogonal Procrustes** (isolates coordinate rotation from functional change), (3) unconstrained linear, (4) small MLP trained to align final-layer hidden states first, then CE. Include reverse splice and **self-stitch control** (`post` onto `post`).
- **Readout:** Test `bpb(k)` per language (report en separately from sv/de/nn); fraction of total decay gain recovered by swapping only upper blocks.
- **Decision output:** Locks freeze depth `L_E` for Track 1 (`S1`, `S2`).

#### `P0.4` · Held Middle (Full-Block vs. Attention-Only vs. Chunk-Averaged)
- **Target:** Prelude 9B `post-anneal`, bands selected from `P0.1/P0.2` (e.g., `18–26`, `13–26`, `13–21`) + importance-matched random control band.
- **Protocol:** Hold band contribution every `K ∈ {2, 4, 8, 16}` tokens under **three modes**:
  1. **Full block held:** `h_b(t) ← h_a(t) + Δ_{m(t)}` where `Δ = h_b − h_a` at the last chunk boundary.
  2. **Attention-only held (MLPs remain per-token):** Hold only attention sublayer outputs inside `a..b` while running all MLPs normally at every token.
  3. **Chunk-averaged delta:** Hold the causal mean of `Δ` over chunk `m(t)`.
  Report **both** frozen and FuRA-adapted upper blocks (saving portable cores per `C0`, trained strictly on dev).
- **Readout:** `Δbpb(K)`, loss by chunk-internal position `0..K−1`, copy vs. non-copy split, and first-32-token document-start split.
- **Decision output:** Directly decides whether `TC-H3` uses chunk-rate attention with per-token MLPs or full chunk-rate blocks.

#### `P0.5` · Public Matched-Architecture Battery (Recurrent State vs. Running Mean)
- **Target:** Public **Olmo 3 7B** vs. **Olmo Hybrid 7B** (Gated DeltaNet hybrid) and Mamba-2 2.7B trio (same 300B tokens).
- **Protocol:** Run Prelude/TCELM `P4`, `P9`, `P10`, `X-c`, adding the recurrent layer’s state as a third predictor alongside `z_t` and `m_t`. **Projection safeguard:** Because Gated DeltaNet’s matrix state `S_t ∈ ℝ^{H × d_k × d_v}` is high-dimensional, compare both top-256 PCA/SVD projection and the layer’s active readout `S_t q_t` at matched 256-dim predictor capacity.
- **Readout:** Look-ahead increment, `R²(S_t → z_{t+k})` vs. `R²(m_t → z_{t+k})`, influence distance, and repeated n-gram copy loss by distance.

#### `P0.6 (LZ-0)` · Causal Local-Dictionary Headroom & Stability Audit (CPU/Spark)
- **Target:** Held-out `val_fwe_clean` (4k), `val_long` PG-19 (4k & 32k), `swe-data-v1` (4k), and Python code (4k).
- **Protocol:** Run strictly causal, prefix-consistent per-document macro-token compression (`n ∈ {2,3,4}`, `c_min ∈ {2,3}`, cap `M ∈ {128, 256, 512}`, reset at `<doc>`).
- **Readout:**
  1. Sequence length reduction `%` at `4k` and `32k` contexts;
  2. Fraction of **repeated 5-gram copy tokens** captured by local macro-tokens;
  3. **Perturbation flip rate:** Mutate 1 random token in the prefix and measure % of downstream macro-token boundaries that flip (SNCM guardrail).
- **Go / Kill Gate for Track 3B (`LZ-Pre`):** Advance `LZ-Pre` to Phase 1B **only if** position savings reach **`≥ 8%` at 4k** (or `≥ 15%` at 32k) **and** single-token perturbation flip rate remains bounded locally (decays within `≤ 1` macro span, no global avalanche).

#### `P0.7` · Internal Latent-Compressor Zoo on Prelude 9B (Gates Option C `TC-S1`)
- **Target:** Frozen 4-token (and 8-token) mid-depth state chunks from Prelude 9B (depths from `P0.1/P0.2`, e.g., states `13`, `18`, `27`).
- **Protocol:** Train 5 lightweight bottlenecks at matched bitrates on dev documents and score on test:
  1. Mean-pool (continuous);
  2. Concat + linear projection (continuous);
  3. Concat + linear + **SIGReg + 2nd-order curvature `L_curv`** (NTT winning continuous recipe);
  4. **FSQ / Residual-FSQ** (discrete lattice);
  5. **`s`-sparse signed OMP** (`s ∈ {2, 4}`, `V = 2048`, `τ ≤ 0.60`, decoupled STE) vs. **1-NN EMA VQ** (SNCM recipe).
- **Four-axis evaluation (NTT + SNCM protocol):**
  1. Token reconstruction accuracy (report **code-only** and **code + prefix** separately; grow decoder until accuracy plateaus);
  2. **Latent noise flip-rate** under Gaussian perturbation `ε ∈ {0.05, 0.10, 0.20}·σ` (SNCM §4.3);
  3. **Input-to-latent RSA** + linear probe for next-chunk / move-code (catches Compressed-Sensing dissociation);
  4. **Downstream Prelude `Δbpb`** when substituted into `P0.4`’s held-middle band.
- **Go / Kill Gate for `TC-S1`:** Advance `TC-S1` to Phase 1B **only if** `s`-sparse signed OMP (or RFSQ) beats 1-NN VQ on downstream `Δbpb`, stays within `≤ 2×` of EMA/continuous flip-rate, maintains `0.0%` negative weights, and delivers `≥ 10×` state compression over dense vectors.

#### `P0.8 (NL-0)` · Non-Linear / Discontinuous Tokenizer MDL, Alignment & PBP Gate (CPU-Only, 0 GPU-h)
- **Target Corpora (5-Domain Typology Gradient, strict train/test doc-hash split):**
  1. **English (`EN`):** local `swe_llm/data/tok_sample_v2/fineweb_edu.parquet` + `UD_en_ewt` test treebank;
  2. **Swedish (`SV`):** local `swe_llm/data/tok_sample_v2/fineweb2hq_swe.parquet` + `UD_sv_talbanken` test treebank (anchored also against existing `swe_llm` `A_64k` / `Bm_64k`);
  3. **German (`DE`):** local `swe_llm/data/tok_sample_v2/fineweb2hq_deu.parquet` + `UD_de_gsd` test treebank;
  4. **Arabic (`AR`) & Hebrew (`HE`):** lightweight FineWeb-2 (`arb_Arab`, `heb_Hebr`) slices + `UD_ar_padt` / `UD_he_htb` test treebanks (non-concatenative morphology positive controls);
  5. **Code & Markup (`Code`):** Python + HTML/XML corpus (structural delimiter ground truth).
- **Controlled Ablation Matrix (all matched at exact `V_total ∈ {8k, 32k}`, plus `64k` check on `SV`/`DE`/`AR`; `W ∈ {3, 6, 12}`):**
  - `B0` (standard BPE), `B1-MW` (SuperBPE-style contiguous cross-whitespace control), `NL1-raw` (naive `</slot>`, no-fix), `NL1-fixed` (zero-delimiter `c ∈ {1, 2}` + optional variable fallback, Fix #1), `NL2a` (inline `<GAP=k>`, crossing, no-fix), `NL2b` (factored `(tok, k)` dual-head, crossing, Fix #2); plus **late-stage (`0.80·V`) vs. early-stage (`0.15·V`)** Skip-BPE comparison and **Unified MDL competition vs. fixed quota (`α ∈ {5%, 15%}`)**.
- **Six Mandatory CPU Metrics (strictly on held-out test split):**
  1. `100%` byte-exact lossless round-trip decode;
  2. True sequence compression (`bytes / LM step`, counting every `</slot>` and `<GAP=k>`);
  3. Held-out unigram `H_1` and smoothed bigram `H_2` cross-entropy in **bits/byte** (strictly adding conditional gap bits `−log_2 P(k | tok)` for `NL2b`);
  4. Vocabulary utilization & Rényi efficiency (`α = 2.5`);
  5. **Prompt-Boundary Split Rate (PBP):** fraction of 2,000 random prefix cuts that alter prior tokenization or land strictly inside an active discontinuous span;
  6. **Gold Discontinuous Alignment:** UD `compound:prt` (*partikelverb* / phrasal verbs / German separable verbs), Swedish double definiteness (`det` + `Definite=Def`), German *Satzklammer* (`aux`…verb), Semitic root-family sharing (`AR`/`HE`), and paired code delimiters.
- **Go / Kill Gate for Track 3C (`NL-Tok`):** Advance to Phase 1 Spark (`Tier C-NL` `110M`) and Phase 2 NAISS (`280M × 6B`) **only if** at least one variant (`NL1-fixed` or `NL2b`) passes `100%` lossless roundtrip, achieves strictly higher `bytes/LM-step` than `B0` AND lower held-out MDL/bigram `bpb` than **both** `B0` and `B1-MW` on `≥ 2` of `{SV, DE, AR, HE, Code}` without regressing `EN` by `> 1%`, and exhibits a bounded PBP open-frame rate controllable by derivation dropout. Preregistered in `docs/prereg/phase0_addendum_p08_nltok.md`.

---

### 5.4 Phase 1B: Focused Screening Arms & Exact Schedules

All 280M×6B arms use the **single-seed screening rule (`D-057`)** against the 3-seed `B1` (and `B0`) noise bands:
- **Candidate:** beats FLOP-matched `B1` by `> 2·SD` on at least one primary set (`val_fwe_clean`, `val_web_raw`) with no regression (`< +2·SD`) on the other; **OR** matches FLOP-matched `B1` (within `+1·SD`) while delivering `≥ 2×` KV-cache/inference-latency reduction *and* no copy-recall collapse vs. `B1`.
- **Negative / Kill:** worse than FLOP-matched `B1` by `≥ +2·SD` without a compensating ≥2× KV/speed win, or fails abort-watcher stability checks.

#### Track 1 · Soft Staging Schedules (~14–24 H100-h)
- **`S1` (Early Encoder Freeze, ~8–9 H100-h):** Start from `B1` seed-0 trunk; at `50%` of trunk tokens (`40%` of total steps), freeze blocks `0..L_E−1` (from `P0.3`). Run two readouts off the same run: (i) stop at equal tokens (lower FLOPs), and (ii) extend upper-stack steps to **equal total FLOPs** before the `20%` `1−√` WSD decay. *(Optional `25%` freeze point only if `50%` passes.)*
- **`S2` (Top-Only WSD Decay, ~2.5 H100-h):** Branch directly from `B1` seed 0’s `80%` pre-decay checkpoint; freeze blocks `0..L_E−1` during the `20%` `1−√` decay. Record K-3 decay fingerprint (`BW²` last-block step) and sink-head count.
- **`S3` (Shallow-to-Deep Residual Warmup, optional ~11 H100-h):** Linearly ramp residual multipliers `α_l: 0 → 1` shallow-to-deep over steps `0–15%` of trunk, then normal WSD.

#### Track 2 · Corrected Two-Clock Hybrid & Option C Schedules (~45–58 H100-h)
All arms share `K = 4` fixed chunks, strict causal shift `m(t) = ⌊(t−1)/4⌋ − 1`, normalized gated fusion `h_t + g · RMSNorm(U · z_{m(t)})`, μP LR scaling `1/w` for wider `R`, and full `5% / 75% / 20%` WSD schedule:
- **`TC-H1` (Primary Continuous Concat-Pool, ~11 H100-h):** `E` = Gated DeltaNet (`~38%` depth) → `concat(4) + linear proj` → `R` = chunk-4 global attention (`~25%` depth, widened to match `B1` training FLOPs) → `D` = Gated DeltaNet (`~37%` depth).
- **`TC-H2` (Mean-Pool Ablation, ~11 H100-h):** Identical to `TC-H1`, replacing `concat+linear` with mean-pooling. Isolates exact-copying cost (`H8`).
- **`TC-H3` (`P0.4`-Informed Variant, ~11 H100-h):** *If `P0.4` shows middle MLPs must stay per-token*, `R` runs chunk-4 global attention with per-token MLPs; *otherwise*, add 2 short sliding-window attention layers (`W = 128`) in `D` to test local-copy protection at `O(1)` memory.
- **`TC-C1` (Option C-i: Continuous + Geometry Regularization, ~11 H100-h):** `TC-H1` + `L_SIGReg` + `L_curv` on `z_m`:
  - `0–10%` tokens: pure CE warmup (`λ = 0`).
  - `10–15%` tokens: linear ramp to `D-062`-calibrated target dose (`2–5%` of backbone CE grad norm; 300-step controller check first).
  - `15–80%` tokens: dose-controlled plateau.
  - `80–100%` tokens: decay `λ → 0` (or hold `0.1×`) across `20%` `1−√` WSD decay so final head calibration is pure CE.
- **`TC-S1` (Option C-ii: Sparse Internal Bottleneck, ~13 H100-h — *gated on `P0.7`*):** `TC-H1` with `s = 4` signed OMP (`V = 2048`, `τ ≤ 0.60`, decoupled STE) at `E → R` (or `R` cache), plus optional NCP-style coupled micro-head predicting next-chunk sparse atoms:
  - `0–15%` tokens (**Continuous warm-start**): bypass sparse bottleneck (`c_m` continuous) so coordinates stabilize.
  - `15–20%` tokens (**Handoff**): k-means/SVD dictionary init on live `c_m`; enable decoupled-STE signed OMP + coherence cap `τ ≤ 0.60`; ramp optional micro-head via `D-062`.
  - `20–80%` tokens (**Joint plateau**): log codebook utilization (abort if `< 50%`), % negative weights (abort if `> 0.5%`), and noise flip-rate every 500 steps.
  - `80–100%` tokens (**Stationary WSD decay**): **freeze dictionary atoms** (or cut dictionary LR `10×`) during `20%` `1−√` decay so `D` and LM head converge on a fixed code space.

#### Track 3A · Learned Static Compression (INT) Schedules (~31 H100-h)
- **`INT-Swe` (Precursor on Existing `swe_llm` `A_128k`, ~15 H100-h):**
  - Load `swe_llm` `A_128k` (`0.5B`) + released `bminixhofer/implicit-neural-tokenizers` (`θ_0` frozen, `k = 64`).
  - Continue training ~1.5B–2B tokens on `swe-data-v1` (same document stream as `B3`) with hash-EPHN `f_φ` and xNES over `(μ, Σ)` using FLOP-calibrated `R_FLOP` (`λ = λ_eq` and/or `2·λ_eq` from `A_128k`’s equal-compute curve), updating tokenizer every `M = 10–25` steps, Integral controller `κ(t): 0.10 → 0.0`, freezing `e = μ` before the final 20% decay.
  - Compare directly against `A_128k`, `B_128k`, `Bm_128k`, and equal-compute `A_128k` on `val`, `val_sv`, `swe_blimp`, DaLAJ, and OCR/old-spelling robustness.
- **`INT-Pre` (Curriculum INT from Scratch, 280M×6B on `B1`, ~16 H100-h):**
  - `0–15%` tokens (**Fine-grained warmup**): fixed starting tokenizer `μ_0` (fine-grained point in INT space) so `E_LM` and `f_φ` stabilize before RL begins.
  - `15–70%` tokens (**Periodic evolution**): update `(μ, Σ)` via xNES every `M = 25–50` steps (amortizes baseline-pass overhead to `< 3%` extra FLOPs), Integral controller `κ(t): 0.10 → 0.0`, reward `R_FLOP` with empirical `λ_eq` from `B1`. Split LRs (INT Table 6): hash tables `F_i, P` at `1e-2`, `f_φ` MLP at `1e-3`, anchor `E_LM` + backbone at baseline LR.
  - `70–100%` tokens (**Lock-in + WSD decay**): freeze `e = μ`, materialize static vocabulary `V = F_{θ_0}(μ)` and static `E_final = f_φ(V)` (folding `f_φ` away), run `10%` plateau + `20%` `1−√` WSD decay. Zero inference overhead.

#### Track 3B · Causal Local-Dictionary Compression (`LZ-Pre`, ~14 H100-h — *gated on `P0.6`*)
- Built on `B1` (`280M × 6B` DeltaNet hybrid), compressing input contexts via causal per-document macro-tokens (`M = 256`, `c_min = 2`) embedded via INT-style hash+mean `f_φ`, predicting standard base tokens for exact bpb:
  - `0–10%` tokens: base tokens only (warms up `E_LM` and backbone).
  - `10–20%` tokens: linear ramp of local-merge probability `p_local: 0 → 1` (ensures robustness to unmerged text and prevents exposure-bias cliffs).
  - `20–80%` tokens: full plateau (`p_local = 0.9` or `1.0`, keeping `10%` unmerged dropout as regularizer).
  - `80–100%` tokens: `20%` `1−√` WSD decay.

#### Track 3C · Non-Linear / Discontinuous Tokenization (`NL-Tok`, ~30–45 H100-h — *gated on `P0.8`*)
- Built on the exact `B1` GDN-hybrid backbone (`110M × 2B` byte-matched Spark micro-screen first → `280M × 6B` NAISS scale-matched arms):
  - **Mandatory matched controls:** `B0` (standard BPE, `V = 32k` or `64k` bilingual `EN+SV+Code`) AND **`B1-MW` (SuperBPE-style contiguous cross-whitespace BPE)** on identical raw UTF-8 bytes.
  - **Candidate arms:** Top `P0.8` winner(s) (`NL1-fixed` zero-delimiter / hybrid and/or `NL2b` factored conditional `(tok_id, gap_k)` dual-head with relative open-slot decoding), plus a **no-fix vs. fix ablation** (`0%` vs. `15%` stochastic derivation dropout; and at `110M` Spark, `NL1-raw` vs. `NL1-fixed` if `P0.8` shows any ambiguity).
  - **Evaluation suite:** Exact canonical UTF-8 BPB (strictly summing `</slot>` or conditional `gap_k` NLL bits), free-sampling invalid-decode rate (`10k` samples), inference throughput (`bytes/sec` + mean emission buffer delay), **gap-length loss curve** (`d = 0, 1–2, 3–5, 6–10, >10`), **prompt-boundary mid-frame split probe**, and `MultiBLiMP` (`EN`, `SV`, `DE`, `AR`/`HE`) + custom long-filler Swedish *partikelverb* & double-definiteness minimal pairs.

### 5.5 Phase 2 & Phase 3 (Replication, Confirmation & NAISS Scale-Up)

- **Phase 2 (~60–80 H100-h):**
  1. Replicate top **1–2 candidates** from Phase 1B with **+2 additional seeds** at `280M × 6B` (`~22–44 H100-h`). Promotion requires 3-seed mean better than `B1` by `> T_hyb`, all 3 seeds on the winning side, and passing copy/lookup + no-regression checks.
  2. **0.48B × 10B confirmation** (`~35 H100-h`) on the #1 winner, scored directly against your existing TCELM `10B` baseline (`B3`).
- **Phase 3 (NAISS Multi-Node — ~150–300+ GPU-h once cluster access starts):**
  1. **1.0–1.3B × 20–26B tokens (`20 tpp`)** comparison of top winner(s) vs. matched `1B` dense & 3:1 hybrid baselines.
  2. **16k–32k long-context continuation** (where KV-cache savings of `TC-H1`/`TC-S1` and local-repetition savings of `LZ-Pre` compound dramatically).
  3. **Orthogonal composition test:** Only if ≥ 2 tracks win individually, compose them cleanly (e.g., `INT-Pre`/`LZ-Pre` boundary + `TC-H1` two-clock hybrid + `S1` early `E` freeze).
  4. **Adaptive bitrate without ragged batching:** Fixed `K = 4` chunks with **per-chunk adaptive sparsity `s_m ∈ {1, 2, 4}`** (if `TC-S1` succeeds).
  5. **Public-checkpoint foresight check (`T2.1`):** Zero-training `X-c` / `P9` probe on public `NCP-ArchPreview 8.9B` vs. its 7B baseline.

### 5.6 Complete Compute Budget Ledger

| Phase | Hardware | Contents | Est. H100-h (All Arms) | Est. H100-h (Gated Typical) |
|---|---|---|---:|---:|
| **Phase 0** | Local DGX Spark | `P0.1`–`P0.7b` (Prelude 9B, Olmo 7B, LZ-0, Latent Zoo) + **`P0.8` (CPU NL-Tok 5-domain gate)** | **0 h** | **0 h** |
| **Phase 1A** | H100 / NAISS | Baselines `B0` (3s), `B1` (3s + 4B/8B branches), `B2` (1s) | ~84 h | ~84 h |
| **Phase 1B** | H100 / NAISS | Track 1 (`S1, S2`, ~12h) + Track 2 (`TC-H1/H2/H3/C1/S1`, ~57h) + Track 3A (`INT-Swe`, `INT-Pre`, ~31h) + Track 3B (`LZ-Pre`, ~14h) + **Track 3C (`B1-MW` + `NL-Tok` winner, ~30–45h, gated on `P0.8`)** | ~159 h | ~105–140 h *(gated by `P0.6`/`P0.7`/`P0.8`)* |
| **Phase 2** | H100 / NAISS | +2 seeds on top 1–2 winners (~22–44h) + `0.48B × 10B` confirmation (~35h) | ~79 h | ~57–79 h |
| **Subtotal (Waves 0–2)** | | **Fits inside ~250–320 GPU-h NAISS allocation** | **~322 h** | **~246–303 h** |
| **Phase 3 (NAISS)** | NAISS Multi-Node | `1B × 20B` scale-up + `32k` long-context + composition (`TC-H3 + NL-Tok` / `INT` / `LZ-Pre`) | ~150–350 h | ~150–350 h |

---

## 6. Run-Invalidating Mistakes, Shortcuts to Avoid, and Pre-Launch Guards

Every item below comes directly from a failure that already occurred in `qwen_tcelm` / Prelude 9B / `swe_llm` or in the attached literature. **Violating any item marked `FATAL` invalidates the run.**

### 6.1 Accounting, Evaluation & Statistical Traps

| # | Severity | Mistake / Shortcut | Why It Invalidates the Run (Source) | Mandatory Guard |
|---|---|---|---|---|
| **M1** | **FATAL** | **Reporting only one budget** (e.g., equal documents only, or equal tokens only) | `swe_llm` `B_128k` beat `A_128k` by `−0.0031 bpb` at equal docs yet lost by `+0.0134 bpb` at equal compute. DLCM/NCP gains vanish or flip depending on param vs. FLOP matching. | Report **equal documents/bytes, equal total training FLOPs (`FE`), and inference FLOPs + KV bytes** side-by-side in every table. |
| **M2** | **FATAL** | **Unbounded LM reward in INT / learned compression** (omitting FLOP penalty `λ_eq`) | Without a compression penalty, RL cheats by shrinking tokens to buy 2–3× more FLOPs per string (INT Table 1 on CUTE: `3.7 → 1.2` bytes/tok). | Calibrate `λ_eq` from `B1`’s empirical `d(log bpb)/d(log FLOPs)` and score every learned-tokenizer arm at **equal FLOPs**. |
| **M3** | **FATAL** | **Skipping the final WSD decay or comparing across LR phases** | Decay delivered `5–9%` of Prelude’s total gain, grew the last-block `BW²` step `×6.8` (TCELM `×2.1–3.3`), and altered `μ_doc` share and look-ahead (`P6`, `P9b`, `D-074`). | Every pretraining arm gets its own `20%` `1−√` decay. Compare **stable-vs-stable** and **decayed-vs-decayed** only. |
| **M4** | **FATAL** | **Comparing raw `bpb` across tokenizers via `convert_tokens_to_string` or packed-sequence loss** | TCELM `D-085`: partial UTF-8 bytes turned into `U+FFFD` (3 bytes), shifting absolute bpb by `0.0006`. Cross-document packing leaks document boundaries. | Always compute **`docval` per-document bpb** with **`--exact-bytes`** on raw UTF-8 bytes. |
| **M5** | **FATAL** | **Gating on Stage-1 reconstruction, compression ratio, or teacher-forced MSE** | *Neural Data Tokenizers*: Compressed Sensing got `0.93` recon yet `0.00–0.03` linear probe `R²`. *SNCM*: naive OMP beat EMA on TF-MSE yet collapsed **3–4×** on free-running PPL. Prelude `G0` stopped Part C on a capped 128-bit proxy while the state oracle passed. | Gate solely on **downstream `docval` bpb + copy/lookup + free-running audit**; keep Stage-1 metrics diagnostic only. |
| **M6** | **FATAL** | **Evaluating average perplexity without copy/lookup decomposition** | Waleffe (2024) & Li (2026): pure recurrent 8B models look healthy on average loss while failing exact lookup past `~500` tokens (`0.10–0.20` nat gap on repeated 5-grams). | Every eval MUST break down **repeated n-gram (copy) vs. non-copy tokens** plus synthetic key-value lookup at 1k/4k/extrapolated lengths. |
| **M7** | **CONFOUND** | **Reading shrinking `bpb` gaps over training as "catching up"** | TCELM §4.2 (`H1`): trunk bpb gap halved (`+0.0071 → +0.0031`) while Token-Equivalent stayed flat at `TE = 0.96` because the baseline’s log-slope flattened. | Always report **TE and FE** interpolated against `B1`’s `4B / 6B / 8B` branches. |
| **M8** | **CONFOUND** | **Treating paired-document CIs as run-level significance, or reading single-layer exceedances** | TCELM §4.3: paired-doc CI is `±0.0001` while cross-seed spread is `0.0002–0.002` (10–20× wider). With 5 seeds, a new model falls outside `[min, max]` 1/3 of the time per layer by chance (`D-074`). | Judge arms against the **3-seed band (`T = 2·SD`)**; compare circuit placement against a seed band, never seed 0 alone (`D-076`). |
| **M9** | **CONFOUND** | **Ignoring auxiliary / staging overhead in total compute** | Auxiliary heads cost `11–13%` (SOLO) to `39–97%` (Moon 2026) extra FLOPs; INT baseline pass adds `33%` if run every step; independent-block staging (Sabry 2026) beat baselines only by spending more total FLOPs. | Charge **every** auxiliary head, hypernetwork, baseline pass, adapter, and stage to `FLOPs_total`. |

### 6.2 Causality, Leakage & Reproducibility Traps

| # | Severity | Mistake / Shortcut | Why It Invalidates the Run (Source) | Mandatory Guard |
|---|---|---|---|---|
| **M10** | **FATAL** | **Off-by-one chunk shift or future-token leakage in Two-Clock / LZ** | Letting token `t` read `z_m` computed from `t` or `t+1..t+K−1` produces an illusionary massive bpb win. Same if local LZ merges look ahead past `t`. | Mandatory **step-0 causality unit test**: perturb token `t+1`, assert `logits[≤t]` are bit-identical (`max |Δ| == 0`). |
| **M11** | **FATAL** | **Non-prefix-consistent pre-tokenization or lookahead rules in `LZ-Pre` / INT** | INT App. B.1: `\s+(?!\S)` lookahead caused `+6.1%` to `+25.5%` NLL spikes on Go/PHP/Gnuplot; Prompt Boundary Problem corrupts FIM. | Prove and unit-test **prefix consistency** (`T(p_k) = (τ_0, …, τ_{k−1})`) for any local-LZ merge rule before training. |
| **M12** | **FATAL** | **Unpinned model branches or mixing base & long-context checkpoints** | Prelude `P0`: HuggingFace `main` held the `θ=20M` long-context variant, not the 4k base model—which would have confounded every training-curve comparison. | Pin every model/checkpoint by **exact commit hash + sha256** in config metadata. |
| **M13** | **FATAL** | **Document leakage across dev/test or single-genre generalization** | Prelude `X-c` null control exposed tuning leakage before switching to document-hash splits; Prelude `P1` rested almost entirely on formulaic 2026 parliamentary speeches. | Split dev/test strictly by **document hash**; include **≥ 2 distinct genres** in Phase 0; never tune hyperparams/joins on test. |
| **M14** | **FATAL** | **Machine-bound SVD/basis states or unverified export round-trips** | Prelude `C0`: `X-d0` FuRA cores differed across GPU architectures, turning a trained model into garbage (`230,898` vs. `31,453` bits). | Save exact bases/dictionaries in `tcelm_extra.safetensors`; verify reload logit cosine **`≥ 0.99998`**; set `hf_complete: false` when custom modules exist (`D-058`). |

### 6.3 Architecture, Optimization & Stability Traps

| # | Severity | Mistake / Shortcut | Why It Invalidates the Run (Source) | Mandatory Guard |
|---|---|---|---|---|
| **M15** | **FATAL** | **Putting full global attention in `D` alongside chunk-rate `R`** | `D` bypasses `R` (TCELM H4 redundancy) and destroys the KV-cache win (~19% vs. ~16×). | Keep `E` and `D` strictly **Gated DeltaNet** (or local `W ≤ 128` SWA in `TC-H3`); reserve global attention exclusively for `R`. |
| **M16** | **CONFOUND** | **Holding full blocks `Δ_t` in `P0.4` without an attention-only variant** | Injects stale boundary-token MLP identity updates onto non-boundary tokens (`V-doc` −8% to −14% harm in Prelude `X-s`). | Run all 3 `P0.4` modes: full-block held, **attention-only held (MLPs per-token)**, and chunk-averaged. |
| **M17** | **CONFOUND** | **Masking position `0` in `P0.2` sliding-window scans** | Reads late-layer sink-head reliance (`258` sinks in blocks `20–34`) as genuine long-range attention need. | Always run `P0.2` with **3 masks** (pure window, window + pos `0–3`, window + pos `0–31`). |
| **M18** | **FATAL** | **Naive OMP / un-decoupled STE / missing coherence cap in `TC-S1`** | SNCM §4.3–4.6: unsigned `|⟨u,d⟩|` flips 2–6× more under noise; un-decoupled STE leaks codebook MSE into encoder norms (`79.2%` accuracy drop); unconstrained coherence (`τ > 0.60`) causes negative least-squares weights. | Enforce all 4 Stage-1 stabilizers together: **signed correlation**, **decoupled STE `u + (û − sg[u])`**, **coherence cap `τ ≤ 0.60`**, and **continuous warm-start**. |
| **M19** | **FATAL** | **Starting KL, quantization, or INT RL at full strength from step 0 (or `β = 1` vocab PG)** | Prelude C1 collapsed early (`β = 1`, no warmup); INT App. J showed direct `β = 1` vocabulary PG diverges over millions of trie edges. | Always warm-start fixed/continuous (`0–15%` tokens), use `β → 0` xNES over `e` for INT, and ramp aux weights linearly. |
| **M20** | **CONFOUND** | **Uncalibrated auxiliary loss doses or batch-size-mismatched dose ratios** | TCELM `D-053` / `D-062`: global-batch ÷ micro-batch gradient ratio shifts with batch size (`0.75` at 64 seqs vs. `1.57` at 256), causing `H3` to run at `26%` of intended dose. | Follow `D-062 Q6` verbatim: calibrate target’s **own `λ_ref`**, measure its **own `k_cal` at exact training batch size**, cap `λ ≤ 4·λ_ref`, and pass a **300-step controller check**. |
| **M21** | **CONFOUND** | **Step-0 sanity checks on tiny micro-batches, or missing `1/w` LR & fusion norm** | TCELM `S2`: 8-sequence step-0 check (`+7.2%` grad norm) had the *opposite sign* of the full 256-sequence batch (`−16%`). DLCM failed without `1/w` width-scaled LR and fusion normalization. | Run step-0 checks on the **full global batch**; apply `RMSNorm` + zero/small gate at `E/R/D` fusion and `1/w` LR scaling on wide `R`. |
| **M22** | **CONFOUND** | **Undertrained screens hiding late-emerging failures, or unrealistic training mixes** | TCELM `S-b` passed at `2.5B` (`0.07`) and failed at `10B` (`0.27`). Prelude `X-d0`’s `40%` oracle plan mix caused `5–10×` over-trust on realistic errors. SNCM’s `50%` conditioning corruption caused repetition collapse that *lowered* GPT-2 PPL! | Screen at **20 tpp** (`280M × 6B`); always check **unigram entropy + consecutive repetition** alongside PPL; train decoders on realistic/noisy states, never oracle-only. |
| **M23** | **FATAL (Ops)** | **Queue & cluster hygiene violations** | Relative `stop_after_steps` broke resumes (`D-052`); chained GPU tests got skipped (`H4`); dirty git syncs invalidated provenance (`D-072`). | Use absolute `train.stop_at_step`; run GPU tests as standalone jobs; sync only from clean git trees (`dirty: false`); guard every new module with `scripts/hs_abort_watch.py`; hold `~/.spark_gpu.lock` on Spark (`D-024`). |
| **M24** | **FATAL (Track 3C)** | **Ignoring the `−2 + 1 + 1 = 0` delimiter tax or omitting gap-head NLL in `NL-Tok` BPB** | Arity-1 `[a □ b]` + explicit `</slot>` (or inline `<GAP=k>`) saves **zero** LM tokens; omitting `</slot>` or `−log_2 P(k | h_t, tok_t)` from the NLL numerator artificially inflates BPB and compression claims. | Count every auxiliary token inside `V_total` and `bytes/LM-step`; sum conditional `gap_k` NLL into exact UTF-8 BPB; directly compare `NL1-raw` / `NL2a` (no-fix) against zero-delimiter `NL1-fixed` and factored `NL2b`. |
| **M25** | **FATAL (Track 3C)** | **Evaluating `NL-Tok` without a `B1-MW` cross-whitespace control or mid-frame Prompt Boundary (PBP) audit** | Without `B1-MW` (SuperBPE-style), multi-word gains masquerade as discontinuity. Because lookahead Skip-BPE is non-prefix-consistent, prompts ending mid-frame fail silently unless tested and regularized. | Always include matched-byte `B1-MW` alongside `B0`; quantify mid-frame PBP split rates in `P0.8`; ablate `0%` vs. `10–15%` stochastic derivation dropout and score mid-frame continuation slices. |
| **M26** | **CONFOUND (Track 3C)** | **Unchecked derivation ambiguity, minimal-pair tokenization asymmetry, or slot-collision decode failures** | Non-linear tokenizers admit many valid derivations of string `x`; canonical BPB is an upper bound (mass leaked to non-canonical derivations hurts canonical BPB, and asymmetric tokenization of good/bad minimal pairs can skew BLiMP). Absolute gap indices can collide during free sampling. | Use collision-free **relative open-slot indexing** for `NL2a/b`; report `10k`-sample invalid-decode rate, emission buffer lag (`bytes/sec`), canonicality mass, and prompt-continuation calibration alongside minimal pairs. |
| **M27** | **CONFOUND (Track 3C)** | **Enabling Skip-BPE only at late vocab saturation (`0.80·V`) on non-concatenative scripts (`AR`/`HE`)** | By `0.80·V`, contiguous BPE has already memorized frequent vowelized surface forms, starving intra-word root+template merges. | Explicitly compare **early-stage (`0.15·V`)** vs. **late-stage (`0.80·V`)** Skip-BPE in `P0.8` across both intra-word (`AR`/`HE`/`SV`) and inter-word (`EN`/`SV`/`DE`/`Code`) regimes. |

### 6.4 Mandatory Pre-Launch Gate Checklist (Per H100 / NAISS Arm)

- [ ] **Preregistration committed** in `docs/prereg/` with frozen predictions and kill criteria (changes as dated amendments only).
- [ ] **Reference & causality unit tests pass:** naive reference match, exact parameter & FLOP count logged, **future-token perturbation test bit-exact (`max |Δ| == 0`)**, prefix-consistency test (for Track 3).
- [ ] **100-step Spark smoke pass:** finite loss, throughput recorded, export reloads with logit cosine `≥ 0.99998`, new mechanism visibly active (weights/gates/codes moving, utilization `> 50%`, `0.0%` negative OMP weights).
- [ ] **Full-batch step-0 check** (256 sequences, never 8 sequences) + **300-step `D-062` dose-controller check** for any auxiliary loss (`TC-C1`, `TC-S1`).
- [ ] **Abort watcher configured** (`scripts/hs_abort_watch.py`) on loss spike, grad-norm explosion, codebook collapse (`< 50%`), negative OMP weights (`> 0.5%`), or INT `D_C` divergence.
- [ ] **Clean tree & absolute steps:** `dirty: false`, `train.stop_at_step` absolute, WSD decay branch queued, `--exact-bytes` `docval` + copy/lookup eval tagged.

---

## 7. Publication Backbone Outline

Whether written up as a formal paper (COLM / NeurIPS / ICLR) or a comprehensive technical report, the program maps directly onto a crisp 7-section structure:

1. **Title Candidate:** *Where Should Adaptive Compression Live in Language Models? Disentangling Boundary Tokenization, Two-Clock Hybrid Depth, and Soft Training Schedules*
2. **Abstract:** Frame around the two empirical laws (no multi-step foresight; Stage-1 compression dissociates from Stage-2 utility), the three orthogonal axes tested at matched tokens, FLOPs, and KV memory, and the headline trade-off frontier from Phase 0 → Phase 3.
3. **Section 1 · Introduction & Motivation:** Contrast Shannon entropy-whitening compression vs. predictability-preserving compression; decompose prior monolithic proposals into Roles, Clock, Boundary Compression, and Soft Staging; state the 4 core research questions.
4. **Section 2 · Empirical Motivation & Zero-Training Diagnostics (Phase 0):** Summarize Prelude 9B + TCELM + `swe_llm` empirical foundations + new causal ablations (`P0.1` attn/MLP skip, `P0.2` SWA with sink/opening masks, `P0.3` Procrustes checkpoint splices, `P0.4` full vs. attn-only held middle, `P0.5` Olmo Hybrid state probe, `P0.6` LZ headroom/flip audit, `P0.7` 5-way internal latent compressor zoo demonstrating Stage-1/Stage-2 dissociation on text states).
5. **Section 3 · Methods (Three Orthogonal Axes):** Exact equations & schedules for Track 1 (`S1/S2/S3`), Track 2 (`TC-H1/H2/H3/C1/S1`), Track 3A (`INT-Swe`, `INT-Pre` with `λ_eq`), and Track 3B (`LZ-Pre` with `f_φ`).
6. **Section 4 · Experimental Setup & Rigor Controls:** `280M × 6B` (20 tpp) multi-seed bench (`B0/B1/B2`), `0.48B × 10B` (`B3`) & `1B × 20B` NAISS scale-up, three-budget accounting (`FE/TE/KV`), copy-vs-non-copy & long-context lookup protocol, and the Section 6 invalidity guardrails.
7. **Section 5 · Main Results:**
   - *Table 1:* Main 3-budget comparison across all tracks vs. `B0`, `B1`, `B2` (equal-byte bpb, `FE`, KV bytes/tok, copy vs. non-copy bpb, lookup accuracy).
   - *Table 2:* `swe_llm` Swedish Pareto front (`A_128k` vs. `B_128k` vs. `INT-Swe`).
   - *Figure 1:* Prelude 9B 36-block causal depth map (`P0.1`–`P0.4`).
   - *Figure 2:* `P0.7` four-axis dissociation scatter (reconstruction vs. flip-rate vs. RSA vs. downstream bpb).
   - *Figure 3:* FLOPs-vs-bpb and KV-memory-vs-copy-recall Pareto frontiers (Phase 1B → Phase 3 `32k` context).
8. **Section 6 · Ablations, Failure Modes & Negative Results:** Report every null/negative arm honestly (following Prelude/TCELM norms): mean-pooling vs. concat-pooling (`TC-H2`), `λ_eq` miscalibration, flip-rate collapse diagnostics, and regime boundaries where plain 3:1 hybrid or BPE stays ahead.
9. **Section 7 · Limitations, Compute Statement & Reproducibility:** Exact GPU-hour ledger (including exploratory/failed runs, following *Neural Data Tokenizers* App. K), preregistration hashes, seed spreads, and code/checkpoint availability.

---

## 8. Glossary

- **Bits per byte (`bpb`):** Summed negative log-likelihood in bits divided by exact UTF-8 byte count (`--exact-bytes`, per-document `docval`). Tokenizer-independent; lower is better.
- **BW² step (K-3):** Bures–Wasserstein distance between Gaussian fits of adjacent layers’ RMS-normalized state distributions; quantifies how strongly a block reshapes activations as a whole.
- **Coherence cap (`τ ≤ 0.60`):** Upper bound on `max_{i ≠ j} |⟨d_i, d_j⟩|` across unit dictionary atoms; prevents near-duplicate atoms from producing negative least-squares OMP weights (SNCM).
- **Copy tokens / lookup test:** Repeated n-gram spans copied from earlier context and synthetic key-value retrieval tests; isolates the exact-recall failure mode of recurrent/pooled models.
- **Decoupled STE:** Running quantization/OMP on detached inputs `sg[u]` and applying one outer straight-through pass `u + (û − sg[u])`, preventing codebook MSE from shrinking encoder norms (SNCM).
- **Dose calibration (`D-062`):** Calibrating an auxiliary loss’s own `λ_ref` and global-vs-micro-batch ratio `k_cal` at exact training batch size so auxiliary gradient norm stays a fixed small share of CE gradient norm.
- **Embedding Prediction Hypernetwork (`f_φ`, EPHN):** Lightweight hash-embedding + per-piece SwiGLU residual network anchored on constituent mean embeddings that predicts embeddings for changing vocabularies (INT App. F).
- **Entropy-whitening trap:** Strong lossless compressors strip redundancy until output approximates uniform noise with avalanche sensitivity—harming neural learnability and causing exposure bias.
- **FLOP-Equivalent (`FE`) / Token-Equivalent (`TE`):** Baseline FLOPs (or tokens) required to reach an arm’s validation bpb, divided by the arm’s actual FLOPs (or tokens). `> 1` means ahead.
- **Gated DeltaNet (GDN):** Linear-recurrent sequence mixer whose fixed-size matrix state updates via data-dependent decay and delta-rule overwrite; memory span is empirically limited by overwriting, not decay.
- **Implicit Neural Tokenizer (INT):** Neural surrogate `(F_θ(e), G_θ(e))` mapping a continuous vector `e ∈ ℝ^k` to a prefix-trie vocabulary and Uni-context-gram segmentation function, optimizable by RL with zero inference overhead.
- **Look-ahead increment (`P9`):** Additional `R²` gained by `[z_t; m_t]` over running mean `m_t` alone when predicting future states `z_{t+k}` (`k ≥ 4`); empirically `0.000–0.002` across 135M–9B.
- **Prefix consistency:** Property that truncating a canonical tokenization `T(x)` at any token boundary returns the exact canonical tokenization of that prefix (`T(p_k) = (τ_0, …, τ_{k−1})`).
- **Representation myopia:** Tendency of gradient-isolated blocks under local next-token loss to discard features needed by deeper blocks (Moon, 2026).
- **SIGReg & Temporal Straightening (`L_curv`):** Isotropic Gaussian latent regularizer (sliced Epps–Pulley; LeJEPA) and 2nd-order difference penalty `‖z_{m+2} − 2z_{m+1} + z_m‖²` encouraging smooth, linearly predictable latent trajectories.
- **Signed OMP:** Greedy Orthogonal Matching Pursuit selecting atoms by signed correlation `⟨r, d_i⟩` rather than `|⟨r, d_i⟩|`, eliminating sign-flip instability under small noise (SNCM).
- **Stage-1 / Stage-2 dissociation:** Empirical failure of Stage-1 reconstruction fidelity or teacher-forced MSE to predict downstream probe utility or free-running generation quality (*Neural Data Tokenizers*; *SNCM*).
- **WSD (`1−√` decay):** Warmup–Stable–Decay LR schedule with a final `20%` `1−√(progress)` anneal to zero.

---

## 9. References

*Papers marked `[PDF read in full]` were read verbatim from attached manuscripts; arXiv identifiers verified against public records as of December 2026.*

### Depth Roles, Looped Transformers & Model Analysis
- **Chandradevan et al. (2026).** Two-hop reasoning failures in looped language models (Ouro / Huginn). `arXiv:2612.17704`.
- **Csordás, R., et al. (2025).** Do language models use their depth effectively? `arXiv:2505.13898`.
- **Ekbote et al. (2026).** *How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference.* `arXiv:2610.40325`.
- **Geiping, J., et al. (2025).** Scaling up test-time compute with latent reasoning: A recurrent depth approach. `arXiv:2502.05171`.
- **Huang, B., et al. (2026).** Looped transformer topology scaling (prelude–core–coda sandwich). `arXiv:2610.23036`.
- **Jolicoeur-Martineau, A. (2025).** Less is more: Recursive reasoning with tiny networks. `arXiv:2510.04871`.
- **Koishekenov et al. (2025).** Encode–think–decode post-pretraining role assignment. `arXiv:2510.07358`.
- **Lad, V., et al. (2024).** The remarkable robustness of LLMs: Stages of inference? `arXiv:2406.19384`.
- **Leng et al. (2026).** Looped causal encoder–decoder language models. `arXiv:2611.13378`.
- **Lu et al. (2025).** Probing recurrent-depth language models for stepwise latent reasoning. `arXiv:2507.02199`.
- **McLeish, S., et al. (2025).** Retrofitting recurrence into pretrained Transformers. `arXiv:2511.07384`.
- **Saunshi, N., et al. (2024).** Inductive bias of stacking / growing middle layers. `arXiv:2409.19044`.
- **Tao et al. (2026).** Block bypass ordering stability across training checkpoints. `arXiv:2610.01165`.
- **Wang, G., et al. (2025).** Hierarchical reasoning model. `arXiv:2506.21734`.
- **Zeng et al. (2026).** Weight sharing across depth passes as regularization at MoE scale. `arXiv:2612.13385`.

### Staged, Local & Depth-Ordered Training
- **Allen-Zhu, Z., & Li, Y. (2020).** Backward feature correction: How deep learning performs deep learning. `arXiv:2001.04413`.
- **Chen, T., et al. (2026).** Shallow-to-deep residual warm-up for language model pretraining. `arXiv:2603.05369`.
- **Laskin, M., et al. (2020).** Parallel training of deep networks with local updates. `arXiv:2012.03837`.
- **Mai et al. (2026).** Output-aligned model stitching. `arXiv:2603.12433`.
- **Moon et al. (2026).** *Greedy Local Learning for Language Model Pretraining: Gaps and Objective Design.* `arXiv:2610.04867`.
- **Sabry et al. (2026).** Mixture-of-training / independent block stacking inside frozen scaffolds. `arXiv:2608.13277`.
- **Wang, Y., et al. (2021).** Revisiting locally supervised learning: An alternative to end-to-end training. `arXiv:2101.10832`.
- **Yin, B., Wang, S., Pan, Y., & Li, G. (2026).** *SOLO: Pretraining Billion-Parameter Language Models with Shared-Output Local Learning.* `arXiv:2609.35440`.

### Chunk-Rate, Concept-Level & Latent Tokenization Language Models
- **Hwang, H., et al. (2025).** Sentence embedding prediction for latent reasoning. `arXiv:2505.22202`.
- **Hwang, S., Wang, B., & Gu, A. (2026).** Dynamic chunking for end-to-end hierarchical sequence modeling (H-Net). *ICLR 2026* (`arXiv:2507.07955`).
- **Intern-NCP Team (2026).** *NCP-ArchPreview Technical Report: Moving towards Latent Space Language Models through Next Concept Prediction.* `arXiv:2609.10715`.
- **LCM Team (2024).** Large Concept Models: Language modeling in a sentence representation space. `arXiv:2412.08821`.
- **Minixhofer, B., et al. (2026).** Retrofitting language models to operate over bytes (Bolmo). *Nature* 2026, `doi:10.1038/s41586-026-11111-4`.
- **Nawrot, P., et al. (2023).** Efficient Transformers with dynamic token pooling (DTP). *ACL 2023*.
- **Pagnoni, A., et al. (2025).** Byte Latent Transformer: Patches scale better than tokens (BLT). *ACL 2025* (`arXiv:2412.09871`).
- **Qu et al. (2025).** Dynamic Large Concept Models (DLCM). `arXiv:2512.24617`.
- **Shao, C., et al. (2025).** Continuous autoregressive language models (CALM). `arXiv:2510.27688`.

### State Space Models, Gated DeltaNet & Hybrid Layouts
- **Bae et al. (2025).** Hybrid SSM–Transformer layout sweeps across 100M–3B. `arXiv:2510.04800`.
- **Chattopadhyay et al. (2026).** *Priming: Hybrid State Space Models From Pre-trained Transformers.* `arXiv:2605.08301`.
- **Gu, A., & Dao, T. (2023).** Mamba: Linear-time sequence modeling with selective state spaces. `arXiv:2312.00752`.
- **Hoang et al. (2025).** Depth-wise representation rank across 21 recurrent and Transformer models. `arXiv:2510.06640`.
- **Jelassi, S., et al. (2024).** Repeat after me: Transformers are better than state space models at copying. `arXiv:2402.01032`.
- **Lahoti et al. (2026).** Mamba-3. `arXiv:2603.15569`.
- **Li et al. (2026).** *Comparing Transformers and Hybrid Models at the Token Level* (Olmo 3 vs. Olmo Hybrid). `arXiv:2606.20936`.
- **Sengupta et al. (2026).** Replicated small-model ablation study of Gated DeltaNet hybrids. `arXiv:2611.24540`.
- **Waleffe, R., et al. (2024).** An empirical study of Mamba-based language models (8B). `arXiv:2406.07887`.
- **Yang, S., et al. (2024).** Gated Delta Networks: Improving Mamba2 with delta rule. `arXiv:2412.06464`.

### End-to-End Learned Tokenization, Non-Linear Tokenization & Online Adaptive Compression
- **Dyer, C., et al. (2016).** Recurrent neural network grammars (RNNGs). *NAACL 2016*.
- **Gazit, B., et al. (2025).** SPLINTER: Non-concatenative morphological tokenization for Semitic languages. *ACL 2025 Findings*.
- **Gu, J., Liu, Q., & Cho, K. (2019).** Insertion-based decoding with automatically inferred generation order (IndIGO). *TACL 2019*.
- **Liu, A., et al. (2025).** SuperBPE: Space travel for language models (cross-whitespace multi-word BPE). `arXiv:2503.13423`.
- **Pannatier, A., Courdier, E., & Fleuret, F. (2024).** $\sigma$-GPTs: A new approach to autoregressive models (position-tagged arbitrary-order generation). *ECML-PKDD 2024*.
- **Sartran, L., et al. (2022).** Transformer grammars: Augmenting Transformer language models with syntactic inductive biases at scale. *TACL 2022*.
- **Schmidt, C. W., et al. (2025).** Boundless Byte Pair Encoding: Breaking the pre-tokenization barrier.
- **Stern, M., Chan, W., Kiros, J., & Uszkoreit, J. (2019).** Insertion Transformer: Flexible sequence generation via insertion operations. *ICML 2019*.
- **Vieira, T., et al. (2025b).** Language models over canonical byte-pair encodings. *ICML 2025*.
- **Zouhar, V., et al. (2023).** Tokenization and the noiseless channel (Rényi efficiency). *ACL 2023*.
- **Cheng, X., et al. (2026).** Conditional memory via scalable lookup (hash embeddings). *ACL 2026*.
- **Dauncey, S., & Wattenhofer, R. (2026).** You can learn tokenization end-to-end with reinforcement learning. *ICML 2026*.
- **Geng, S., et al. (2025).** zip2zip: Inference-time adaptive vocabularies for language models via token compression. *Tokenization Workshop 2025*.
- **Geng, S., et al. (2026).** zip2zip++: Towards inference-time token compression with minimal quality loss. `arXiv:2610.13605`.
- **Jiang, S., & Gong, R. (2026).** Incremental BPE tokenization (prefix consistency). `arXiv:2605.30813`.
- **Minixhofer, B., Ponti, E., & Vulić, I. (2024).** Zero-shot tokenizer transfer (ZeTT). *NeurIPS 2024*.
- **Minixhofer, B., Vulić, I., & Ponti, E. M. (2025).** Universal cross-tokenizer distillation via approximate likelihood matching (ALM). *NeurIPS 2025*.
- **Minixhofer, B., Meister, C., Goldman, O., Korhonen, A., & Ponti, E. M. (2026).** *Implicit Neural Tokenizers (INTs).* `arXiv:2612.26601`. `[PDF read in full]`

### Tokenizer Evaluation, Latent Geometry Regularization & Sparse Concept Coding
- **Anonymous (2026).** *SPACE: Shapley Projection Attribution for Concept Explanations.* Double-blind manuscript. `[PDF read in full]`
- **Balestriero, R., & LeCun, Y. (2025).** LeJEPA: Provable and scalable self-supervised learning without the heuristics (SIGReg).
- **Blau, Y., & Michaeli, T. (2019).** Rethinking lossy compression: The rate–distortion–perception tradeoff. *ICML 2019*.
- **D’Agostino, F., Gilbert, A., Keller, S., et al. (2026).** *Evaluating Neural Data Tokenizers: A Framework for Assessing Learned Representations of Spiking Activity.* *NeurIPS 2026* (`arXiv:2611.38540`). `[PDF read in full]`
- **Fifty, C., et al. (2025).** Restructuring vector quantization with the rotation trick. *ICLR 2025*.
- **Kumbong, H., et al. (2026).** Next-Concept Modeling: Fast, parallel coarse-to-fine text generation (NCM). `arXiv:2610.14162`.
- **Massimino, P. (2026).** *SNCM: Sparse Next-Concept Modeling with Coherence-Bounded Dictionaries for Fewer Generation Passes.* Dec 2026 (`github.com/skal65535/ncm/tree/sncm`). `[PDF read in full]`
- **Mentzer, F., et al. (2024).** Finite scalar quantization: VQ-VAE made simple (FSQ). *ICLR 2024*.
- **Pati, Y. C., Rezaiifar, R., & Krishnaprasad, P. S. (1993).** Orthogonal matching pursuit (OMP). *Asilomar Conf.*
- **Tang, B., et al. (2026).** StableVQ: Practical guidelines for stable vector-quantized tokenizer training. *NeurIPS 2026*.
- **Tropp, J. A. (2004).** Greed is good: Algorithmic results for sparse approximation. *IEEE Trans. Inf. Theory*, 50(10).
- **Wang, Y., Bounou, O., Zhou, G., Balestriero, R., Rudner, T. G., LeCun, Y., & Ren, M. (2026).** Temporal straightening for latent planning. `arXiv:2603.12231`.
- **Yu, L., et al. (2024).** Language model beats diffusion – tokenizer is key to visual generation (LFQ). *ICLR 2024*.

### Local Repository Primary Records
- `qwen_tcelm` Interim Results (`INTERIM_RESULTS.md`), TCELM Final Report (`reports/TCELM_results_2026-12.md`), Standing Rules & Agent Checklist (`docs/agent_checklist.md`), Decision Ledger (`DECISIONS.md`), and Prelude 9B Study Breakdown (15 Dec 2026).

---

## Addendum (2026-12-24): Phase 0 Empirical Outcomes & Locked Phase 1 Gates

All seven local Phase 0 experiments (`P0.1`–`P0.7`) were executed on `spark-e63b` (`0` H100/cloud hours spent) under the preregistered gates in `docs/prereg/phase0_adaptive_compression.md`. Full results, tables, and 7 publication figures are compiled in `reports/phase0/PHASE0_REPORT.md` and `reports/phase0/PHASE0_REPORT.html`.

| Phase 1 Gate / Parameter | Phase 0 Evidence | Locked Phase 1 Decision |
|---|---|---|
| **Long-Range Attention Band `[b_lo, b_hi]`** (`P0.1`, `P0.2`) | `b0–b14` locally confined (`<=128` tok); true long-range routing & induction concentrate in **`[15, 23]`** (`b18` peak `+3.80 mbpb`, `b21` induction `+20.8 mbpb` on `copy_long`); naive `W128_pure` exhibits a **27×–36× late sink artifact** at `b30–b32`; late MLPs (`b24–b35`) dominate attention `5.5×–34.1×`. | **LOCK relative slow/full-attention band `[0.42, 0.64]`** and retain **`>= 4` prefix sink slots** in all SWA/chunked masks. |
| **Two-Clock Architecture `TC-H3`** (`P0.4`) | On `[15, 23]` at `K=4`, holding attention-only while keeping per-token MLPs fast reduces `Δbpb` by **23.2× zero-shot** (`+0.0899` vs `+2.0811`) and **10.6× dev-recalibrated** (`+0.0901` vs `+0.9566`). | **LOCK `TC-H3 = chunk4_attn_plus_pertoken_mlps`** (never freeze middle MLPs). |
| **Recurrent Matrix-State Slow Clock `H9`** (`P0.5`) | Across 8 matched models (`0.48B–9B`) including exact-tokenizer 7B `Olmo-3` vs `Olmo-Hybrid` and pure SSM `Mamba2-2.7B`: causal EMA `m_t` beats BOTH `S_t` and `S_t q_t` on **45/45 `P64` pairs** (max `Δ = -0.0029` P64 / `+0.0106` R4), while `S_t` alone beats `z_t`. `Olmo-Hybrid-7B` beats `Olmo-3-7B` overall (`0.7532` vs `0.7681`) and ties `copy_long` (`0.3136` vs `0.3121`), whereas attention-free `Mamba2-2.7B` suffers a `copy_long` deficit (`0.3359`). | **`H9` FALSIFIED:** Keep `TC-H3` simple (chunk-pooled / EMA routing without complex GDN matrix-state readout); preserve full attention in `[0.42, 0.64]` for verbatim long-range copy. |
| **Internal Latent Bottleneck `TC-S1` vs `TC-C1`** (`P0.7`) | Continuous `C0_Cont` (`+0.368 bpb`) beats all frozen discrete bottlenecks **3.8×–6.4×**. `C4_OMP_Signed` validates SNCM physics (`0.00%` neg wt vs `57.84%` unsigned, `MaxCos=0.600`, `2.2×` lower flip than VQ, highest `Pop RSA=0.371`, best discrete `+1.390`) but fails frozen utilization (`0.21 < 0.50`). `H14` dissociation confirmed (`C2_RFSQ` beats `C3_VQ` on MSE yet loses `+0.45 bpb`). | **`KILL` frozen `TC-S1` (Option C-ii)** → **Promote Option C-i continuous `TC-C1`** with gentler `SIGReg ~ 1e-3` (since `0.05` over-regularized `C1_SIGReg_Curv`). |
| **Track 3B Causal Local Macros `LZ-Pre`** (`P0.6`) | `n4_c2_M512` passes all unit tests (`600/600` prefix-consistent, `75/75` causal/roundtrip) with `11.1%` Web, `17.0%` Swedish, `11.6%` PG-19 32k, `19.6%` Python savings and `0.0%` avalanche. | **`GO` — Unlock Track 3B (`LZ-Pre`)** with `n4_c2_M512` for matched-byte-budget pretraining. |
| **Soft Depth-Ordered Staging `L_E`** (`P0.3`) | Orthogonal Procrustes fails everywhere (`+0.360..+0.585`, prereg `L_E = None`), proving anisotropic linear drift (SPACE Prop. 4); Ridge Linear collapses `pre→post k=8` 5.7× to `+0.0324` (`< +0.0375` native decay gap) and `2.6T→post k=18` 70× to `+0.0571`. | **Track 1 staging viable at `L_E ≈ 22%`** ONLY with an unconstrained linear adapter / slow-LR schedule (no hard freezing without rescaling). |

---

## Addendum (2026-12-27): Track 3C (`NL-Tok` Non-Linear Tokenization) & Phase 0 Extension (`P0.8`)

To test whether breaking the contiguous free-monoid assumption of standard subword tokenization improves compression, morphosyntactic generalization, and compute efficiency across both small local screens and full NAISS-scale models, we extend the program cleanly without disturbing already-frozen Phase 0 (`P0.1`–`P0.7b`) or Phase 1 Spark (`phase1_local_spark.md`) runs:

1. **Reopened Phase 0 CPU Gate (`P0.8`, `docs/prereg/phase0_addendum_p08_nltok.md`):** Zero-GPU-hour 5-domain (`EN`, `SV`, `DE`, `AR`/`HE`, `Code`) benchmark comparing `B0`, `B1-MW` (SuperBPE-style control), `NL1-raw` (no-fix `</slot>`), `NL1-fixed` (Fix #1 zero-delimiter fixed-gap + hybrid), `NL2a` (no-fix inline `<GAP=k>`), and `NL2b` (Fix #2 factored conditional dual-head using collision-free relative open-slot indexing), including early- vs. late-stage Skip-BPE, held-out bigram MDL bits/byte, UD/structural capture, and mid-frame PBP split rates.
2. **Phase 1 Spark Addendum (`Tier C-NL`, `110M × 2B` matched bytes):** Gated strictly on `P0.8`; tests `B0`, `B1-MW`, and the winning `NL-Tok` arm(s) (including `0%` vs. `15%` derivation-dropout no-fix vs. fix ablation) on our `110M` `B1` backbone over byte-matched `EN + SV + Code` (`swe-data-v1`).
3. **Phase 2 & 3 NAISS Scale-Up (`280M × 6B` → `0.5B–1B`):** Promotes the winning Track 3C configuration into the identical `280M × 6B` NAISS matrix alongside Track 1 (`S2`), Track 2 (`TC-H3`/`TC-C1`), Track 3A (`INT-Pre`), and Track 3B (`LZ-Pre`), followed by `0.5B–1B` scaling and Track 2 × Track 3C composition (`TC-H3 + NL-Tok`).

### `P0.8` & `P0.8b` Execution Outcome (2026-12-27 — `reports/phase0/p08_nltok_audit.md` & `reports/phase0/p08b_nltok_scale_audit.md`)

All **169** `P0.8` v1 runs (`8 MB`, `V <= 64k`, `2h 22m`) plus **116** `P0.8b` large-vocab & confound-audit runs (`93` primary + `23` round/onset-matched confound checks, `48–80 MB`, `V ∈ {32k, 128k, 256k, 512k}`, `3h 49m`) completed strictly on CPU (`0` GPU-hours) with **`285 / 285` (`100.0%`) byte-exact lossless round-trip** (`tests/test_nltok.py`, `18/18` PASS).

- **Final Track 3C Gate Verdict: `STRICT PASS — PROMOTE TO SPARK 110M (Tier C-NL) & NAISS 280M+`.**
- **Why `P0.8b` Reversed `P0.8` v1's Unconstrained Negative:** While `P0.8` v1 (`8 MB`, `V <= 64k`, unconstrained document scope) confirmed `M24` (the `-2+1+1=0` delimiter tax on `NL1-raw`/`NL2a`) and `M25` (`B1-MW` SuperBPE isolation) and won on `Code 32k` (`NL1-fixed` `-0.0071..-0.0114` bpb vs `B1-MW`), unconstrained cross-sentence merges (`['.' □ ' har']`, `[',' □ ',']`) and low-PMI stopwords (`[' the' □ ' of']`) hurt natural-language `H_2`. Adding deterministic **clause scope walls** (`punct_clause`, guaranteeing **`0.0%` clause-crossing open frames**), **PMI gating** (`min_pmi = 3.5`), **balanced-delimiter protection**, `10×` larger corpora (`48–80 MB`), and exact Kneser-Ney / Witten-Bell bigram scoring flipped every prose language into a **strict, confound-free win**.
- **Confound-Verified 5/5 Head-to-Head Sweep (`onset='late'`, `stage2_rounds=20`, vs. `B1-MW` `r=20` & `r=40`):**
  - **`SV 128k` (`80 MB`):** `NL1-fixed` = **`5.989 B/st`**, **`H1 2.1443`**, **`H2_WB 1.8235`**, **`H2_KN 1.7987`** vs `B1-MW (late, r=20)` `5.920 / 2.1526 / 1.8247 / 1.8003` (`-0.0016 KN`), `B1-MW (r=40)` `1.8017` (`-0.0030 KN`), and `B0` `1.8047` (`-0.0060 KN`). Top frames: `[' mellan' □_1 ' och']`, `[' både' □_1 ' och']`, `[' (' □_2 ')']`, `[' kommer' □_1 ' att']` (`4.7–5.8%` UD alignment).
  - **`SV 256k` (`80 MB`):** `NL1-fixed` = **`6.243 B/st`**, **`H1 2.0838`**, **`H2_WB 1.8277`**, **`H2_KN 1.7989`** vs `B1-MW (late, r=20)` `6.146 / 2.0966 / 1.8301 / 1.8013` (**`+0.097 B/st`, `-0.0024 KN`**, `-0.0068` vs `B0` — margin widens **1.5×** from `128k` to `256k`!).
  - **`EN 128k` (`80 MB`):** `NL1-fixed` = **`6.008 B/st`**, **`H1 2.0688`**, **`H2_WB 1.7847`**, **`H2_KN 1.7620`** vs `B1-MW (late, r=20)` `5.926 / 2.0816 / 1.7869 / 1.7646` (**`-0.0026 KN`**), `B1-MW (r=40)` `1.7662`, and `B0` `1.7734` (`-0.0114 KN`). Top frames: `[' (' □_1..3 ')']`, `[' “' □_2 '”']`, `[' both' □_1 ' and']`, `[' as' □_1 ' as']`.
  - **`EN 256k` (`80 MB`):** `NL1-fixed` = **`6.167 B/st`**, **`H1 2.0326`**, **`H2_WB 1.7938`**, **`H2_KN 1.7664`** vs `B1-MW (late, r=20)` `6.059 / 2.0492 / 1.7967 / 1.7696` (**`+0.108 B/st`, `-0.0032 KN`**, `-0.0097` vs `B0`).
  - **`DE 128k` (`48 MB`):** `NL1-fixed` = **`5.932 B/st`**, **`H1 2.2069`**, **`H2_WB 1.9276`**, **`H2_KN 1.8980`** vs `B1-MW (late, r=20)` `5.868 / 2.2145 / 1.9284 / 1.8993` (**`-0.0013 KN`**), `B1-MW (r=40)` `1.9010`, and `B0` `1.8991`.
  - **Confound-Free Proof:** `quota=0.05` (`leftover=0`, zero `extra_contig` rounds) reproduces `unified` to 4 decimals (`SV 128k: 1.7987`, `EN 128k: 1.7620`), and all 5 winning cells achieve **`Clause_open = 0.0%`** and **`PBP_open = 3.7%–5.7%`** (`<= 25%` cap).
- **Promoted Neural Lineup (Spark `110M` `Tier C-NL` + NAISS `280M+` Scale-Up Kit):** Alongside matched **`B0`** and **`B1-MW (onset='late', r=20)`** controls, we carry **two complementary `NL-Tok` mechanisms** forward so larger neural Transformers and downstream syntactic/code benchmarks can uncover effects invisible to 2-gram proxies:
  1. **`NL1-fixed` (`onset='late'`, `punct_clause`, `min_pmi=3.5`, `ban_punct=True`, `fixed_gaps=(1,2,3,4)`, `r=20`):** Zero-architecture-change drop-in for standard causal Transformers (intrinsic champion across `SV`, `EN`, `DE`, and `Code 32k`).
  2. **`NL2b` (`onset='late'`, `punct_clause`, `min_pmi=2.5`, `ban_punct=True`, `W=4`, `max_gap_entropy=1.25`, `r=20`):** Factored dual-head `(token_id, gap_k)` crossing-span paradigm with lowest PBP open-frame rate (`0.3%–4.5%`), testing whether neural attention + crossing spans unlock gains on long-range syntax (`SV` *partikelverb*/double definiteness, `DE` *Satzklammer*, `MultiBLiMP`, code AST validity).

