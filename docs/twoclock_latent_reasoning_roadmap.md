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
