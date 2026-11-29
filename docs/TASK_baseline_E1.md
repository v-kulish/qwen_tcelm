# TASK: Baseline pretraining (E0) and geometry audit (E1) for the TCELM program

**Audience:** a Claude coding agent working in this repository.
**Owner:** the user (the "owner" below). Questions and stop-reports go to the owner.
**Scope of this task:** build the training stack, prepare the data, train the baseline model, run the E1 geometry audit, and leave clean extension points for E2 (future-state prediction) and later experiments. **Do not implement E2 or anything beyond it.** Section 10 lists the hooks to leave.

Background reading, if present in the repo: `docs/TCELM_Research_Blueprint.pdf`, chapters 5, 7, 9, 12, 13. This task covers blueprint experiments **E0** (baseline reproduction) and **E1** (geometry audit), and decision gates **G0** and **G1**.

---

## 0. Ground rules for the agent

1. **Correctness before speed.** Every component in section 9 has an acceptance test. A component isn't done until its test passes and the result is logged.
2. **One variable at a time.** Change nothing in the architecture, optimizer, schedule or data once the main runs start. If something must change, stop and report (section 12).
3. **Everything is config-driven and recorded.** Each run writes its fully resolved config, git commit hash, container image digest, hardware description and data manifest hash into its run directory.
4. **Portable by design.** The same code and container must run on the DGX Spark (aarch64, GB10, sm_121, 128 GB unified memory) and on cloud x86_64 NVIDIA GPUs (e.g. 4–8× RTX 5090 or H100). A run started on one machine must be resumable on another (section 7).
5. **No Python code in the training data.** Source code is excluded from this study's data (section 3). This doesn't apply to the repository, which is Python.
6. **Decision log.** Keep `DECISIONS.md` and append an entry for every non-trivial choice the spec leaves to you: what you chose, why, and what you tried first.
7. **Spending money.** You may not rent cloud resources yourself. Prepare everything so the owner can launch cloud runs with one command (section 7.3).

---

## 1. Deliverables (definition of done)

| # | Deliverable | Location |
|---|---|---|
| D1 | Training stack: model, data loader, trainer, checkpointing, eval, export, with passing tests | `src/`, `tests/` |
| D2 | Prepared data: tokenized train stream (10.5B tokens), validation sets, data manifest, unigram counts | `data/` (large files not in git; manifest in git) |
| D3 | Kernel and throughput report for the DGX Spark (and cloud, if run) | `reports/systems.md` |
| D4 | LR sweep results and the chosen peak LR | `reports/lr_sweep.md` |
| D5 | Baseline runs: seed 0 complete, with decay branches; seeds 1–2 complete or launch-ready | `runs/` |
| D6 | **Baseline report (gate G0)** | `reports/E0_baseline.md` |
| D7 | **Geometry audit report (gate G1)**, with a recommendation for E2's target layer and dimension | `reports/E1_geometry.md` |
| D8 | Extension hooks for E2+ (section 10), each with a unit test, disabled by default | `src/` |
| D9 | `DECISIONS.md` and an up-to-date `README.md` (how to prepare data, train, resume, evaluate, export) | repo root |

---

## 2. Tokenizer

- Use the **SmolLM2 tokenizer** (`HuggingFaceTB/SmolLM2-360M`, vocabulary 49,152). It was trained on the same corpus family. Don't train a new tokenizer.
- Check before building the data:
  - vocabulary size is exactly 49,152 (record the special-token IDs: EOS / `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`)
  - how numbers are split (single digits or multi-digit chunks). Record it in `DECISIONS.md`. **Don't change it.**
  - round-trip: decode(encode(x)) == x on 1,000 random documents
  - bytes per token on each validation set (fertility)
- Every document is followed by one EOS token. No BOS token.
- Token IDs fit in **uint16** (49,152 < 65,536). Store all token data as uint16.

---

## 3. Data

### 3.1 Sources and mix

Source: `HuggingFaceTB/smollm-corpus` (license ODC-By).

| Subset | Share of training tokens | Tokens (of 10.5B prepared) |
|---|---|---|
| `fineweb-edu-dedup` | **85%** | ~8.93B |
| `cosmopedia-v2` | **15%** | ~1.58B |
| `python-edu` | **0% (excluded)** | — |

The mix ratio is a single config value (`data.mix: {fineweb_edu: 0.85, cosmopedia_v2: 0.15}`). Record it in the manifest.

### 3.2 Sampling

- **Don't just take the first N files** (file order can correlate with crawl date or topic). Using a fixed `data_seed`, pick parquet files at random until each subset has ~110% of its required tokens, then shuffle documents within each subset.
- Download only what's needed (roughly 40–50 GB of parquet). Log every downloaded file and its checksum in the manifest.

### 3.3 Held-out validation sets (carve out first, before building the train stream)

| Name | Source | Size | Purpose |
|---|---|---|---|
| `val_fwe` | fineweb-edu-dedup documents not used for training | 25M tokens | In-distribution loss |
| `val_cosmo` | cosmopedia-v2 documents not used for training | 25M tokens | In-distribution loss |
| `val_web_raw` | A sample of raw, unfiltered FineWeb (`HuggingFaceFW/fineweb`, a single crawl dump) | 25M tokens | Out-of-distribution loss |
| `val_long` | Long public-domain books, e.g. PG-19 (check license and availability; choose an alternative if needed and log it) | ≥ 200 documents of ≥ 16k tokens each | Future long-context experiments; per-position loss |
| `probe_docs` | 2,000 documents of ≥ 512 tokens from `val_fwe` and `val_cosmo` (50/50) | — | E1 audit |

- Remove from all validation sets any document whose normalized-text hash matches a training document. Also check 13-gram overlap on a 1% sample and report the rate.
- Fix a 10M-token subset of each validation set for frequent evaluation (`*_small`).

### 3.4 Tokenized training stream

- Tokenize each document, append EOS, then **interleave the two subsets at document level** with `data_seed` so the token share matches the target mix in every window of ~100M tokens (not just on average).
- Write one global stream: `data/train/shard_XXXXX.bin` (uint16, ~100M tokens per shard), plus `doc_index.npy` with document start offsets.
- **Total:** 10.5B tokens (10B for the main run, plus margin for decay branches and resume overlap).
- **Global sequence order is fixed by the data, not the hardware.** Sequence `i` is tokens `[i·4096, (i+1)·4096)` of the stream, and the training step that consumes it depends only on `i` and the global batch size. Changing world size or micro-batch size must not change which tokens are seen at which step.
- Sequences keep their document boundaries: a sequence's `cu_seqlens` (cumulative document lengths) come from `doc_index`. A document cut at a sequence boundary continues in the next sequence as a new segment.

### 3.5 Unigram counts (prerequisite for E5, compute now)

Count token frequencies over the final training stream, overall and per subset. Save to `data/unigram_counts.npz` with arrays `all`, `fineweb_edu`, `cosmopedia_v2` (int64, length 49,152). Cheap now, needed later.

### 3.6 Manifest

`data/manifest.json`: source files and checksums, seeds, mix, token counts per subset and split, tokenizer name and revision, dedup statistics, and a hash of the final stream. Training runs record this hash.

---

## 4. Model

A dense hybrid decoder in the Qwen3.5/3.6 style. Pattern: `[DeltaNet, DeltaNet, DeltaNet, Attention] × 7`.

| Parameter | Value |
|---|---|
| Vocabulary | 49,152 (tied input/output embeddings) |
| d_model | 1,024 |
| Layers | 28 = 21 Gated DeltaNet + 7 gated attention (every 4th layer, including the last) |
| Gated attention | 8 query heads, 2 KV heads, head_dim 256, sigmoid output gate per head, QK-Norm (RMSNorm on q and k) |
| RoPE | attention layers only, applied to 25% of head dims (64 of 256), θ = 10,000,000 |
| Gated DeltaNet | 8 key heads, 8 value heads, head_dim 128, short causal conv (kernel 4) on q, k, v, SiLU, L2-normalized q and k, per-head decay (α) and write strength (β), gated RMSNorm on output |
| FFN | SwiGLU, inner width 3,072, no biases anywhere |
| Norms | RMSNorm, pre-norm, ε = 1e-6 |
| Context | 4,096 |
| Parameters | **476.72M** (embedding 50.33M + body 426.39M). Attention layer 16.780M; DeltaNet layer 14.711M |

### 4.1 Implementation requirements

- **Match the Hugging Face `qwen3_5_text` reference implementation** in `transformers` (read its source: parameter names, gate layouts, norm parameterization, conv details, partial RoPE). Our weights must load into `Qwen3_5ForCausalLM` through a converter, with logits matching to tolerance (test T7). If our design differs from the reference anywhere (e.g. head counts the reference doesn't support), log it in `DECISIONS.md`.
- Write our own training-time model module (don't train through the HF class). It needs varlen document masking, hidden-state hooks and fused kernels.
- **Document masking is mandatory:**
  - Attention: no attention across documents within a packed sequence.
  - DeltaNet: the recurrent state **resets** at each document boundary (pass `cu_seqlens` to the kernel).
- **Kernels:**
  - DeltaNet: `flash-linear-attention` (`fla`) chunked gated delta rule, varlen.
  - Attention, in order of preference: (1) FlashAttention varlen, if it installs and passes T3 on the target GPU; (2) PyTorch `flex_attention` with a document block mask; (3) SDPA with an explicit mask (correctness fallback only, record the throughput cost).
  - Fused or chunked cross-entropy. Never materialize full `[tokens, 49152]` logits for the whole micro-batch at once in FP32.
- **Initialization:** all matrices normal(0, 0.02); output projections (attention O, DeltaNet out, FFN down) scaled by 1/√(2·28); norm weights at their identity value; DeltaNet decay parameters following the `fla` / reference defaults (log your choice).

### 4.2 MTP head

Implement a 1-layer multi-token-prediction head (predicts token t+2) behind `model.mtp.enabled`, **disabled for the baseline**. It's needed later as a control in E2. It must have its own test (T10) but no effect on baseline runs.

---

## 5. Training recipe (baseline)

| Setting | Value |
|---|---|
| Objective | Next-token cross-entropy + z-loss (coefficient 1e-4) |
| Optimizer | AdamW, β₁ 0.9, β₂ 0.95, ε 1e-8 |
| Weight decay | 0.1 on 2D weight matrices; 0 on norms and embeddings |
| Gradient clipping | global norm 1.0 |
| Peak LR | from the sweep (section 6); default 2e-3 if the sweep can't run |
| Schedule | **WSD:** linear warmup 500 steps → constant → decay over the final 20% of the run with a 1−sqrt shape to 0 |
| Global batch | 2²⁰ = 1,048,576 tokens = 256 sequences × 4,096 |
| Steps | 9,537 (≈ 10.0B tokens) |
| Precision | BF16 matmuls; FP32 master weights, optimizer states, loss, DeltaNet state |
| Seeds | `init_seed` ∈ {0, 1, 2}; `data_seed` fixed for all runs (same data, same order) |

### 5.1 Checkpoints and decay branches

- **Full checkpoints** (model + optimizer + scheduler + RNG + data position): every 250 steps (rolling, keep last 3), plus permanent milestones at steps **1,907 (2.0B), 3,815 (4.0B), 7,629 (8.0B)**, plus the final step.
- **Decay branches** (mandatory for seed 0, optional for seeds 1–2): from the 2.0B checkpoint, decay over 477 steps → a decayed **2.5B** model. From the 4.0B checkpoint, decay over 954 steps → a decayed **5.0B** model. The main run's own decay gives the **10B** model. Branches continue the same data stream from their starting point, so all three use the same "final 20% decay" rule.
- Weights-only exports (BF16, HF format) of the three decayed models, plus stable-phase weights every 1B tokens (seed 0), for E1.

### 5.2 Logging

Write metrics to local JSONL always (`runs/<run>/metrics.jsonl`). W&B is optional (offline mode must work).

- **Every step:** loss (CE and z-loss separately), gradient norm (before clipping), LR, tokens/s, step time, MFU estimate, GPU memory, and on the Spark also GPU temperature, power and SM clock (to detect thermal throttling).
- **Every 100 steps:** per-layer RMS of residual-stream activations, max attention logit per attention layer, DeltaNet state norm and α/β statistics per layer, output-gate mean activation, per-parameter-group update/weight ratio.
- **Every 250 steps:** loss on each `val_*_small` set.

---

## 6. Phases and compute plan

Throughput assumptions (verify in Phase 1): DGX Spark ≈ 15k tokens/s → **~7.4 days per 10B run**. 4× RTX 5090 ≈ 100k+ tokens/s → **~26 hours per 10B run**.

| Phase | Work | Where | Exit criterion |
|---|---|---|---|
| **P0 Setup** | Container, dependencies, repo skeleton, tokenizer checks | Spark | Tokenizer checks logged |
| **P1 Kernels & throughput** | Tests T1–T4 on the Spark; profile one training step (Nsight Systems or `torch.profiler`); tune micro-batch size | Spark | `reports/systems.md` with tokens/s, MFU, memory, step-time breakdown. If the optimizer step or cross-entropy is > 20% of step time, fuse it before going on |
| **P2 Data** | Section 3 in full | Spark (CPU-bound, can overlap with P1) | Manifest complete, tests T5–T6 pass |
| **P3 Smoke run** | 300M tokens, full pipeline: train → checkpoint → resume → val → decay → export → HF load → eval harness | Spark | Every stage works end to end; resume test passes on real data |
| **P4 LR sweep** | Peak LR ∈ {1e-3, 2e-3, 4e-3}, 1B tokens each (WSD with 20% decay), seed 0 | Spark (~2.5 days total) or cloud (~4 h total) | `reports/lr_sweep.md`: pick the lowest final `val_fwe` loss; if the best is at the edge of the range, add one more point beyond it |
| **P5 Baseline seed 0** | Full 10B run + decay branches | Spark (~8.5 days) or cloud | Complete, no unresolved instability |
| **P6 Seeds 1–2** | Same, different `init_seed` | **Cloud recommended** (in parallel), Spark otherwise | Complete |
| **P7 E0 report** | Section 8 | Any | G0 assessed |
| **P8 E1 audit** | Section 11 | Spark | G1 assessed, E2 recommendation written |

P8 can start on seed-0 checkpoints while P6 runs. Cross-seed metrics are added when seeds 1–2 finish.

---

## 7. Portability: Spark ⇄ cloud

### 7.1 Environment

- Base: an **NVIDIA NGC PyTorch container** with arm64 support for DGX Spark (check NVIDIA's DGX Spark documentation for the right tag) and the matching x86_64 tag for cloud. Pin exact versions of PyTorch, Triton, `fla`, `transformers`, `flash-attn` (if used) and `lm-eval` in a lockfile. Build our image as a multi-arch image (`linux/arm64`, `linux/amd64`).
- On the Spark: 128 GB is **unified** memory, shared with the CPU. Keep data-loader workers lean (memory-map shards, no in-RAM copies of the dataset).
- Record `nvidia-smi -q`, `torch.cuda.get_device_capability()` and library versions in each run directory.

### 7.2 Resuming across hardware

- The global batch (tokens per step) is fixed. Micro-batch size and gradient accumulation are derived from world size and memory: `accum = global_batch / (world_size × micro_batch)`.
- The checkpoint stores the global step and global sequence offset. Resuming on different hardware continues from the same token.
- Distributed setup: plain DDP (model fits on one GPU); the gradient all-reduce overlaps with backward. No FSDP/ZeRO needed. `torchrun` launcher on both platforms; single process on the Spark.
- **Test T8** proves this works.

### 7.3 Cloud launch kit (prepare, don't execute)

- `scripts/sync_data.sh`: upload/download the tokenized stream, validation sets and manifest to/from object storage (rclone; remote set via an environment variable). Verify the stream hash after download.
- `scripts/sync_ckpt.sh`: same for checkpoints (~7.6 GB per full checkpoint).
- `scripts/cloud_preflight.sh`: run on a newly rented machine. Prints `nvidia-smi topo -m`, runs `nccl-tests` all_reduce_perf, checks PCIe link widths, CPU cores per GPU, disk throughput, then runs T1–T4 and a 50-step throughput test. Fails loudly if all-reduce bandwidth or tokens/s are under thresholds (set the thresholds from P1 numbers).
- `scripts/launch.sh <config> [--resume <ckpt>]`: one command, the same on both platforms.
- Expected cloud scaling for this model on PCIe-only GPUs (no NVLink) is ~93% at 8 GPUs, because gradient communication (~1 GB BF16 per step) is small relative to compute. If preflight shows much worse, report before training.

---

## 8. Evaluation and the E0 report (gate G0)

### 8.1 Evaluations

- **Loss:** each validation set, full size, on all decayed models (2.5B, 5B, 10B) and every stable-phase 1B checkpoint. Report nats/token **and bits per byte**.
- **Loss by frequency bucket:** split `val_fwe` tokens into 10 deciles by training-set frequency (from `unigram_counts.npz`). Report loss per decile. This is the E5 baseline.
- **Calibration:** expected calibration error (ECE, 15 bins) of next-token probability on `val_fwe_small`.
- **Long documents:** loss on `val_long` vs. position within the 4,096-token window. The baseline is trained at 4k, so report it at 4k only. This is a baseline for future context work.
- **Benchmarks** via `lm-evaluation-harness` on the HF export: HellaSwag, ARC-Easy, ARC-Challenge, PIQA, WinoGrande, OpenBookQA, LAMBADA (OpenAI version), SciQ. Zero-shot, normalized accuracy where available. Run on decayed models only (stable-phase scores are distorted by the high LR).
- **Reference check for the eval pipeline:** run the same validation loss and benchmark suite on the public `HuggingFaceTB/SmolLM2-135M` and `SmolLM2-360M` checkpoints. They share our tokenizer, so bits per byte and per-token loss are directly comparable. They're trained on far more tokens, so they should score better than our 10B baseline. This only validates that our evaluation numbers are sane.

### 8.2 Report contents (`reports/E0_baseline.md`)

1. Setup summary and links to configs, manifest hash, container digest.
2. Training curves (loss, gradient norm, LR, throughput) for all seeds.
3. Table: final validation losses and benchmarks for each seed × {2.5B, 5B, 10B}, with mean ± standard deviation across seeds.
4. **The noise floor:** standard deviation across seeds of the final `val_fwe` loss, bits per byte and each benchmark. Future experiments need effects of more than ~2× this to count.
5. Frequency-bucket loss, ECE, long-document per-position loss.
6. Instabilities encountered and how they were handled.
7. Compute accounting: GPU-hours per platform, measured tokens/s, MFU.
8. **G0 verdict:** pass if (a) all seeds completed without unresolved instability, (b) loss decreases monotonically across 2.5B → 5B → 10B decayed models for every seed, (c) the seed spread of final `val_fwe` loss is small relative to the 5B → 10B improvement, (d) the SmolLM2 reference numbers look plausible. Otherwise: what failed and the proposed fix.

---

## 9. Acceptance tests

All in `tests/`, runnable with one command, and run in the preflight on new hardware.

| ID | Test | Pass condition |
|---|---|---|
| T1 | DeltaNet kernel parity | `fla` chunked varlen output and gradients match a naive step-by-step reference implementation (written in plain PyTorch, FP32) on random inputs, within tolerance (relative error < 1e-2 in BF16, < 1e-4 in FP32) |
| T2 | DeltaNet state reset | For a packed sequence [doc A, doc B], doc B's outputs are identical to running doc B alone |
| T3 | Attention document mask | For packed [doc A, doc B]: (a) doc B's outputs match running it alone, (b) gradients of doc B's loss with respect to doc A's embeddings are exactly zero |
| T4 | Parameter count | The module's parameter count exactly equals an analytic formula written in the test from the config, and lands at 476.72M ± 0.5M (the planning estimate is 476,720,592: embedding 50,331,648, attention layer 16,779,776, DeltaNet layer 14,710,928; small per-head tensors may differ slightly in the reference layout, so log the exact final figure) |
| T5 | Data loader determinism | The same step yields byte-identical batches across two loader instances, and across world size 1 vs 4 (simulated) |
| T6 | Data mix | In every 100M-token window, the subset shares are within ±1 percentage point of the target |
| T7 | HF export parity | Exported model loads in `transformers` `Qwen3_5ForCausalLM`; logits match our model to within BF16 tolerance on 10 random documents |
| T8 | Resume equivalence | Run A: 100 steps uninterrupted. Run B: 50 steps, save, resume (with a different micro-batch / accumulation split), 50 steps. Losses agree within 1e-3 at every step in deterministic mode (document any nondeterministic kernel and its effect) |
| T9 | Loss sanity | At initialization, loss ≈ ln(49152) ≈ 10.8 (± 0.3). 200 steps on a tiny repeated batch overfit to < 0.5 |
| T10 | MTP head (disabled path) | With `mtp.enabled=false`, outputs, parameter count and loss are identical to a build without the MTP code. With `true`, it trains on a toy batch |
| T11 | Hidden-state hooks | `return_hidden_layers=[...]` returns residual-stream states with the correct shapes and no effect on outputs or gradients |

---

## 10. Extension hooks for E2+ (build, test, keep disabled)

The next experiments add auxiliary objectives on top of this baseline. Prepare these interfaces so E2 is only new modules and configs, not a refactor:

1. **Hidden-state access:** `model(input, cu_seqlens, return_hidden_layers=[...])` returns the pre-norm residual stream at the requested layers (T11).
2. **Auxiliary loss registry:** the trainer sums `CE + Σ λ_i(step) · L_i` over registered modules from config. Each has its own coefficient schedule (warmup from 0, cap) and its own logged loss value and gradient-norm contribution. The baseline has an empty registry.
3. **Document-boundary masks:** a helper giving, for each position t and offset k, whether t and t+k are in the same document (`same_doc(k)`). E2 needs it to avoid predicting across packed documents.
4. **Target provider interface:** `TargetProvider.get(hidden_states, step)` with two stubs: `SelfTarget` (stop-gradient of the same forward pass) and `EMATarget` (keeps an EMA copy of selected modules, updated after the optimizer step, excluded from optimizer and weight decay). Implement the EMA update mechanics and its checkpointing now, with a unit test, unused.
5. **Parameter and FLOP accounting:** per-run report of total parameters, auxiliary parameters, and estimated training FLOPs per token, including auxiliary heads and any teacher forward passes. E2 comparisons must be parameter- and FLOP-matched.
6. **Per-loss gradient dashboard:** the logging in item 2, plus the ratio of each auxiliary loss's gradient norm to CE's gradient norm at the shared parameters (computed every 100 steps).
7. **Logit-prior hook (for E5):** an optional additive term on output logits, `β(c) · log p0(w)`, where `p0` comes from `unigram_counts.npz`. Implemented and tested, disabled.

---

## 11. E1: geometry audit (gate G1)

### 11.1 Question

Can a stable, non-degenerate trajectory space be defined on this baseline's hidden states, and which layers and projections retain information while suppressing obvious artifacts? The outcome sets E2's design: target layer, projection type and dimension.

### 11.2 Inputs

- **Models:** decayed 2.5B, 5B, 10B for each seed, and stable-phase 1B–10B checkpoints for seed 0.
- **Data:** `probe_docs` (2,000 documents, first 512 tokens each). For the formatting test: 200 documents with harmless variants (extra newlines, different quote characters, double spaces, a trailing space at line ends).
- **Layers:** the embedding output and all 28 layer outputs (pre-final-norm residual stream).

### 11.3 State representations to compare (all training-free)

1. Raw states
2. Mean-centered
3. PCA to 128, 256 and 512 dimensions (fitted on half the documents, evaluated on the other half)
4. Whitened (ZCA, fitted the same way, with ε regularization)
5. Random Gaussian projection to 256 dimensions (control)
6. **Same-encoder context-free baseline** `b_ℓ(w)`: the layer-ℓ state of token w when the model runs on just `[w]` (no BOS exists, so use the single token, or the token after an EOS; log the choice). Compute for all 49,152 tokens. This is also E4's Option B.

Learned projections are not part of E1. They come with E2's objective.

### 11.4 Measurements (per layer × representation × checkpoint)

**Degeneracy**
- Per-dimension variance distribution; number of "massive activation" outlier dimensions (variance > 100× the median)
- Singular-value spectrum; **effective rank** (exponential of the entropy of normalized singular values) and participation ratio
- **Anisotropy:** average cosine similarity between states of random tokens from different documents (Ethayarajh 2019)
- State-norm distribution vs. position in sequence

**Contextuality**
- **Self-similarity:** average cosine similarity of the same token type across different contexts (frequent tokens: 500 types × 20 occurrences)
- Intra-document vs. across-document similarity
- For representation 6: displacement `δ = s_t − b(x_t)`. Report the distribution of its norm and its relation to token frequency (preparation for E4, report only)

**Stability**
- **Across seeds:** orthogonal Procrustes alignment between the same layer of different seeds (after centering and normalizing), reported as residual error; **linear CKA** as a complementary rotation-invariant measure; overlap of 10-nearest-neighbor sets
- **Across checkpoints (seed 0):** the same measures between consecutive stable checkpoints and from each checkpoint to the final model

**Velocity artifacts** (velocity `v_t = s_t − s_{t−1}`, within documents only)
- Correlation of ‖v_t‖ with: punctuation, log training frequency of x_t (from `unigram_counts.npz`), position in sequence, word start vs. continuation subword, newline tokens, distance to sentence boundary
- A linear regression of ‖v_t‖ on all of those features together: report R². High R² means "velocity" is mostly token-level artifacts
- Angle between consecutive velocities (curvature) at sentence boundaries vs. inside sentences
- Whether centering or whitening changes the above (blueprint §3.2.4)

**Formatting robustness**
- For the 200 perturbed document pairs: align tokens at the word level, then compare trajectories (distance between aligned states, and between their velocity sequences). Small differences mean the space ignores formatting noise.

**Predictive content (to choose E2's target layer)**
- Linear probes from the state at t to the **bag of words in tokens t+1…t+16** (multi-label logistic regression over the 2,000 most frequent tokens, trained on 70% of `probe_docs` positions, evaluated on 30%), per layer. Report the best layer, and how the probe score changes with layer depth.
- The same probe on the 3 representations most promising from the measurements above.

### 11.5 Outputs

- `reports/E1_geometry.md`: method, plots (per-layer curves for each metric, seed-alignment heatmaps, spectrum plots), findings and verdict.
- `reports/E1_metrics.json`: every number behind the plots.
- **G1 verdict:** pass if at least one (layer, representation) combination has (a) effective rank above 25% of its dimension, (b) cross-seed CKA > 0.7 or Procrustes residual stable across checkpoints in the final 50% of training, (c) velocity-artifact R² < 0.5, (d) clearly above-control future-content probe performance. These thresholds are starting points: if results suggest better ones, say so and justify them.
- **E2 recommendation:** target layer(s), projection type and dimension (from 128 / 256 / 512), normalization, and any artifact controls E2 needs (e.g. masking punctuation positions or residualizing frequency). State clearly where E1's evidence is weak.

---

## 12. When to stop and report to the owner

Stop work on the affected phase (other phases may continue) and write a short report with logs and your proposed options if:

1. **Kernels:** T1, T2 or T3 can't be made to pass on the Spark with the provided kernels and the fallbacks in section 4.1, or the only passing path is more than 3× slower than expected.
2. **Throughput:** sustained Spark throughput is below 8k tokens/s after profiling and reasonable fixes (a 10B run would then take more than ~15 days).
3. **Instability:** a loss spike that doesn't recover within 200 steps, twice in the same run, after the standard fix (roll back ~500 steps, skip the batches involved).
4. **Data:** a source is unavailable, a license is unclear (e.g. for `val_long`), or the downloaded data can't provide the required token counts.
5. **Spec conflict:** the HF reference implementation can't represent a design choice in section 4.
6. **Any change to the frozen recipe** (sections 4–5) after P5 starts.
7. **Cloud needed:** before any step that needs rented hardware, report what to launch, the expected hours and the commands.

Don't silently work around any of these.

---

## 13. Out of scope

E2 (future-state prediction) and every later experiment; SFT or any post-training; long-context (32k) training; FP8 training; tokenizer changes; data-mix experiments; Python code data; architecture changes beyond the extension hooks in section 10.
