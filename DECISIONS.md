# Decision log

Every non-trivial choice the task spec (`docs/TASK_baseline_E1.md`) leaves open: what was chosen, why,
and what was tried first. Numbers come from `reports/test_results.jsonl`, `reports/*.json` and run logs.

---

## Environment

### D-001 Software environment: venv on the Spark; NGC container prepared but not yet built
- **Chosen:** Python 3.12 venv (`.venv`) with pip `torch==2.14.0+cu130` (aarch64 wheel, runs natively on
  GB10 / sm_121), `flash-linear-attention==0.6.0`, `transformers==5.23.0`, `lm_eval==0.4.13`; exact pins in
  `requirements.lock`. `docker/Dockerfile` builds the multi-arch image on `nvcr.io/nvidia/pytorch:26.11-py3`
  (pinned by index digest `sha256:0d31ce7e…`; it ships PyTorch 2.15.0a0, CUDA 13.5).
- **Why:** the agent's user cannot reach the Docker daemon (`/var/run/docker.sock`: permission denied), so the
  container could not be built or tested here. Every acceptance test and benchmark in this repo ran in the venv.
- **Tried first:** `docker images` / `docker ps` (permission denied). Other venvs on the machine
  confirmed that pip torch cu130 wheels work on this GB10.
- **Owner action:** either add the user to the `docker` group and build/run the image (then run
  `scripts/cloud_preflight.sh` inside it, which re-runs T1–T4/T7 and a throughput test), or keep the venv on the
  Spark and use the image only in the cloud. Checkpoints are plain `state_dict`s, so they resume across both.
  `env_step*.json` in each run records the libraries actually used; `TCELM_IMAGE_DIGEST` is `none (venv)`.

### D-002 FlashAttention: PyTorch's bundled varlen FlashAttention (preference 1)
- **Chosen:** `torch.nn.attention.varlen.varlen_attn` (FlashAttention-2 varlen kernels compiled into PyTorch
  2.14, GQA via `enable_gqa`, causal via `window_size=(-1, 0)`), head_dim 256, bf16. It passes T3 on the GB10.
- **Why:** it is FlashAttention varlen (spec preference 1) without building the `flash-attn` package from source
  for aarch64/sm_121. `flex_attention` (preference 2) and per-segment SDPA (preference 3) are implemented
  and also pass T3; `sdpa_math` is a deterministic reference used by bitwise tests (D-010).
- **Tried first:** nothing else was needed; the standalone `flash-attn` package was not attempted.

### D-003 TF32 in Triton FP32 dots
- Triton compiles fp32 `tl.dot` as TF32 by default. fla's FP32 gated-delta-rule then has rel. error 1.5e-3 vs the
  FP32 reference (fails T1's 1e-4). With `TRITON_F32_DEFAULT=ieee` the error is 2.2e-5 (passes). Training feeds
  BF16 to the kernels (T1-BF16: 4–5e-3 < 1e-2), so this only affects FP32 testing. `tests/conftest.py` sets IEEE
  mode for the test session.

## Tokenizer and data

### D-004 Tokenizer facts (`HuggingFaceTB/SmolLM2-360M` @ `f8027fd0`)
- 49,152 tokens; `<|endoftext|>`=0 (used as EOS), `<|im_start|>`=1, `<|im_end|>`=2; no BOS is added.
- **Numbers are split into single digits** ("2024" → 2|0|2|4, "3.14159" → 3|.|1|4|1|5|9). Unchanged.
- Round trip `decode(encode(x)) == x`: see `reports/tokenizer_checks.json` (0 failures).
- Every document is followed by exactly one EOS (id 0); stored as uint16.

### D-005 Sources for the out-of-distribution / long validation sets
- `val_web_raw`: `HuggingFaceFW/fineweb` @ `9bb295dd`, dump **CC-MAIN-2025-26** (newest dump; it postdates the
  smollm-corpus crawls, so overlap with training is minimal). One parquet file chosen with `data_seed`; docs
  sampled in seeded order after hash-dedup against training.
- `val_long`: `deepmind/pg19` is script-only on the Hub (data comes from a GCS bucket), so the parquet mirror
  `emozilla/pg19` @ `d2f3c93e` is used. Its Apache-2.0 license tag matches the original, and the texts are US public domain
  (Project Gutenberg, pre-1919). PG-19 test + validation together give 150 books, fewer than the required 200, so books from one seeded
  PG-19 *train* parquet file top it up to 250 books (all ≥ 16,384 tokens).

### D-006 File-selection estimate recalibrated (deterministic extension)
- **Chosen:** select parquet files in a `data_seed` permutation until the *estimated* tokens reach 110% of need.
  The estimate first used the dataset card's 220B tokens for fineweb-edu-dedup; the measured SmolLM2-token rate
  is 0.3535 tokens/parquet-byte (194.4B total), so 11 files gave only ~8.86B (< 8.95B needed).
- **Fix:** config updated to the measured 194.4B. Re-planning walks the same permutation, so the first 11 files are
  unchanged and one more is appended (12 files, est. 9.95B = 111%). Cosmopedia-v2's card value
  (28B) matched the measured rate (0.2304 tok/byte); 7 files, est. 1.88B = 117%.

### D-007 Document boundaries, packing and targets
- A sequence is `T=4096` inputs plus 1 extra token for the last target. Document starts strictly inside a
  sequence open new segments (`cu_seqlens`); positions restart at 0 in every segment, including the
  continuation of a document cut at a sequence boundary.
- Every position has a target, including **EOS → first token of the next document**. The EOS position only
  sees its own document (masking), so it learns the document-start distribution. The first token of each
  document is otherwise unconditioned (no BOS exists).

### D-008 Interleaving and the mix guarantee (T6)
- Documents are shuffled within each subset with `data_seed`. The interleaver draws the next subset at random with
  the target probabilities, but forces the lagging subset whenever its deficit exceeds 200k tokens
  (`mix_max_deficit_tokens`). That bounds the drift to ≪ 1 pp per 100M-token window.
- Validation docs are carved first: the head of each subset's shuffled order, with a 6% margin that is used for
  dedup removals. The last training document is truncated to land exactly on 10.5B tokens.

### D-009 Contamination checks
- **Hash dedup:** xxh64 of NFKC-normalized, lowercased, whitespace-collapsed text; any validation doc whose
  hash equals a *used* training doc's hash is removed (counts in the manifest).
- **13-gram overlap:** token 13-grams of a seeded 1% sample of each validation set's documents (5% for the 250-book
  `val_long`) are checked against *all* 13-grams of the full 10.5B-token training stream (rolling 64-bit hash).
  Reported per set as n-gram hit rate and the fraction of sampled docs with any hit. Token-level 13-grams were
  chosen because the tokenizer is fixed and lossless.

## Model

### D-010 Matching `transformers` `qwen3_5_text`
- Parameter names equal HF's (minus the `model.` prefix), so the export is a prefix copy: zero-centered
  RMSNorm (`(1+w)`, init 0), `q_proj` with per-head `[query | gate]` (elementwise sigmoid gate of width
  head_dim, as in HF), QK-norm on head_dim, partial rotate-half RoPE on the first 64 of 256 dims (θ=1e7),
  DeltaNet `in_proj_qkv|z|b|a`, depthwise `conv1d` (k=4, SiLU), `A_log`, `dt_bias`, gated RMSNorm
  (standard parameterization, init 1). **No design differences from the reference were needed**: all head counts
  are expressible.
- **Parameter count: 476,720,592 exactly** (embedding 50,331,648; attention layer 16,779,776; DeltaNet
  layer 14,710,928). This equals the spec's planning figure.
- T7: the BF16 export loads in `Qwen3_5ForCausalLM`. FP32 logits match at 1.3–1.5e-5 relative; BF16 inference
  matches with mean KL 4.7e-4 nats/token (random-init model).

### D-011 Initialization
- All `nn.Linear` and the DeltaNet `conv1d` weights ~ N(0, 0.02). Output projections (`o_proj`, `out_proj`,
  `down_proj`) use 0.02/√(2·28). Embedding (tied output head) ~ N(0, 0.02). Norm weights take their identity values
  (0 for zero-centered RMSNorm, 1 for gated RMSNorm). fla and HF both init the conv with N(0, 0.02).
- **DeltaNet decay:** `A_log = log U(0.01, 16)` (fla's U(0,16) with HF's 0.01 floor, which avoids log 0),
  `dt_bias = softplus⁻¹(dt)`, `dt ~ logU(0.001, 0.1)` clamped ≥ 1e-4 (fla/Mamba2 default). HF's `dt_bias=1` is
  only a placeholder for loading pretrained weights and gives very fast decay (softplus(1)·A up to ~21).
- Init draws come from a CPU `torch.Generator(init_seed)` in fixed parameter order, so they are identical on any
  device. Optional modules (MTP) draw from a separate stream, so enabling them never changes base init (T10).

### D-012 Precision and fusion choices (decided in P1, before any main run)
- **BF16 residual stream and activations** under autocast (Megatron/HF default). Norms, softmax, gates, the loss
  and the DeltaNet state are computed in FP32; master weights and AdamW states are FP32.
  *Tried first:* autocast's FP32 residual stream. It doubled the residual/elementwise traffic on a device with
  ~170 GB/s achievable bandwidth (P1 profile).
- **FP32 weight-gradient accumulation:** the wgrad GEMM takes BF16 inputs but writes FP32 directly
  (`torch.mm(..., out_dtype=float32)`, same speed), split back per parameter.
  *Tried first:* plain autocast, where each micro-batch's weight gradient is rounded to BF16 (~2⁻⁹) before
  accumulating. That made the accumulated gradient depend on the micro-batch split (found while diagnosing T8).
- **Fused projections** (q|k|v; z|b|a; gate|up) as one GEMM on concatenated weights. SwiGLU runs on the
  unsplit gate|up output inside a compiled function, so its backward writes d[gate|up] directly. The DeltaNet
  qkv projection stays its own GEMM, giving the conv a contiguous input. *Tried first:* qkv|z|b|a fused and
  `torch.split` of gate|up. Autograd's split backward then concatenated gradients (8.3% of GPU time, now 3.4%). BF16 copies of all
  weights are cached once per optimizer step, not cast per micro-batch. Residual adds are fused into the next
  RMSNorm (`add_rmsnorm_f`). The elementwise pieces are `torch.compile`d as pure functions shared by all layers.
- **Cross-entropy:** chunked linear+CE+z-loss (8,192-token chunks; never full logits), plus a Triton kernel that
  computes logsumexp and writes dlogits in one pass over the FP32 chunk logits. Gradients are formed in the
  forward pass.
- Effect (GB10, micro-batch 4×4096): 7.6k → 9.3k tok/s (see `reports/systems.md`).

### D-013 Nondeterminism
- FlashAttention's backward accumulates `dq` with atomics (run-to-run differences ~1e-6 relative at the
  attention layer). Through the BF16 backward chain these become ~1e-4..1e-3 relative in lower layers' gradients.
  fla's gated-delta-rule, conv and gated-norm kernels, the CE kernel and the GEMMs were each checked to be
  deterministic in isolation.
- Bitwise tests (T11, T8 acceptance) use `attn_backend=sdpa_math` (deterministic). Measured effect of the production
  kernel on T8: max per-step loss difference 5.9e-4 (< 1e-3).

### D-014 MTP head (disabled; E2 control)
- Qwen3.5/DeepSeek-V3 style: `fc([norm(h_t); norm(emb(x_{t+1}))])` → one full-attention decoder layer → norm →
  the shared (tied) output head, predicting x_{t+2}. Targets are masked where t and t+1 are in different segments.
  Loss weight 0.3 when enabled. Parameter names follow HF's `mtp.*` (ignored by HF on load).

## Training

### D-015 Optimizer groups and schedule details
- AdamW (fused). Weight decay 0.1 on 2-D matrices except the embedding (= tied output head). No decay on norms,
  embedding, `A_log`, `dt_bias`, conv kernels (3-D) or a logit-prior scalar.
- WSD: `lr(k)` for the k-th update (1-based). Linear warmup over k=1..500; constant to `decay_start` =
  total − round(0.2·total) (main run: 7,630); then `peak·(1−√((k−decay_start)/(total−decay_start)))`, reaching
  exactly 0 at the final update. A branch from stable checkpoint S over D steps uses `decay_start=S`,
  `total=S+D` (2.5B: 1,907+477; 5.0B: 3,815+954). Both are the same final-20% rule.
- The logged `loss` = CE + 1e-4·z-loss; `ce` and `z_loss` are logged separately.

### D-016 Checkpoints and data position
- A full checkpoint holds the FP32 model, AdamW state, step, RNG states and the data position. The data position is
  the global step: step s consumes logical sequences [256s, 256s+256), optionally remapped around
  `data.skip_ranges` for instability handling. It is therefore independent of world size and micro-batch.
  Checkpoints are written to `*.tmp` and renamed (atomic) with a `COMPLETE` marker. Resume refuses a checkpoint
  whose data-stream hash differs from the data on disk.
- Resuming with the same micro-batch split is **bitwise identical** to the uninterrupted run (verified over 100
  steps).

### D-017 T8 setup
- **Chosen:** reduced-width model (d=256, 4 layers), synthetic Markov-chain token stream (learnable), global batch
  32×512, LR 1e-3, A: micro 8 for 100 steps; B: micro 8 for 50 steps → resume with micro 4 (accum 8) for 50 steps.
  Result: max per-step loss difference 5.6e-5 (`sdpa_math`, deterministic) and 5.9e-4 (production varlen FA).
- **Tried first:** Zipf-noise tokens, global batch 8×512, LR 3e-3. The loss sat at the unigram entropy with
  noise-driven dynamics, and FP summation-order differences from the split (2e-5 at step 2) grew to 2e-2 by
  step 51. Resuming with the same split stayed bitwise exact, so the issue was the toy's chaotic dynamics, not
  the resume. A real-data variant on the full model is run separately (see `reports/systems.md`).

### D-018 Micro-batch size on the Spark
- After the final P1 optimizations, micro 4 / 8 sequences gave 9.30k / 9.04k tok/s with 29 / 52 GB peak memory
  (unified 128 GB shared with the OS and page cache). Before them, micro 2/4/8 were within ±2% of each other.
  The Spark default is **micro 4 (accum 64)** (`auto_micro_batch`); other GPUs: 8 if > 70 GB, else 4/2.

### D-019 LR sweep settings
- 1B tokens = 954 steps, WSD with 20% decay (`decay_start` 763) and the **same 500-step warmup** as the main run
  ("one variable at a time"). Points 1e-3, 2e-3, 4e-3. Configs for 5e-4 and 8e-3 exist for the edge rule.

## Evaluation

### D-020 Evaluation protocols (`tcelm.eval.run`)
- **packed** (our checkpoints; default for training-time val): identical to training packing and masking. Every
  token except the first of the stream is a target once. bits/byte = ΣNLL/ln2 / UTF-8 bytes of the documents.
- **doc** (any model, used for the SmolLM2 reference check): each document from its first token, in 4096-token
  windows. Targets are tokens 2..L (incl. the final EOS); bytes are those of the predicted tokens.
- **Frequency deciles:** equal-mass deciles of `val_fwe` target tokens by training frequency (`unigram_counts`
  `all`), decile 0 = rarest. **ECE:** 15 equal-width bins of the top-1 next-token probability on `val_fwe_small`.
  **val_long:** non-overlapping 4096-token windows per book; mean NLL per position, in 64-token bins.

## Cloud

### D-021 Preemptible (spot) VMs on Nebius
- **Chosen:** spot-safe training by construction instead of a provider-specific checkpoint service.
  - **Trainer:** SIGTERM/SIGUSR1 → abandon the in-flight step (parameters only change at `optimizer.step()`,
    so the post-update state is exact) → checkpoint it → exit 75. Validation is abandoned too, since the stop
    checkpoint has priority. Ranks agree once per step under DDP, and per micro-batch on a single GPU.
    Optional time-based rolling checkpoints (`train.ckpt_every_minutes`); a `DONE` marker at the final step.
  - **Launcher:** `launch.sh` execs the trainer directly and logs through a `tee` that ignores SIGTERM. Before
    this fix, systemd's SIGTERM to the whole job killed the logging pipeline, and the trainer's next print
    raised BrokenPipeError (found by the local lifecycle simulation).
  - **Nebius layout:** repo + venv + data + runs on one shared filesystem (virtiofs; survives preemption, can
    be attached to many VMs). One systemd job per VM, idempotent across boots (fresh / resume / done). A
    watchdog on the owner's machine restarts STOPPED VMs, since Nebius preemptible VMs only support
    recovery policy FAIL.
  - **Data:** rebuilt deterministically on a CPU VM and checked against the Spark's stream hash, rather than
    uploading 22 GB over the home link (upload remains a fallback).
- **Tested:** preemption + bitwise-exact resume (`tests/test_preempt.py`); the VM job lifecycle with a
  process-group SIGTERM (exit 75 after 3.9 s, stop checkpoint 0.9 s, auto-resume, DONE no-op); cloud-init
  rendering. **Not tested:** the `nebius` CLI calls (no account access); they follow the docs as of 2026-11-29.

### D-022 First Nebius VM (1× H100, preemptible): setup and preflight, 2026-11-29
- **Setup actually used:** VM `tcelm-a` created in the console (1gpu-16vcpu-200gb, preemptible, recovery FAIL,
  pricing policy "Costsave", max $3/GPU-hour) with the rendered `cloud-init-train.yaml`; 200 GiB boot disk; 256 GiB
  shared filesystem `tcelm-fs` (console: 3.7 GiB/s read and 1.9 GiB/s write at any size). The `nebius` CLI calls
  used afterwards (get-by-name, stop) worked as written.
- **Data: uploaded, not rebuilt.** The home uplink measured 7.8 MiB/s (rsync with zstd: 30 min for 20.5 GiB),
  comparable to a rebuild on 16 vCPUs, and byte-identical by construction. `tcelm.data.verify` on the VM: 105 shards,
  10.5B tokens, stream hash `ff66050c…e163a`, equal to the Spark's.
- **Kit fixes found on the VM:** the training template lacked `python3-dev`/`build-essential` (Triton compiles its
  launcher at runtime), `/scratch`, and ownership of the filesystem root; `prep.sh` offered to delete VMs it had
  not created.
- **FP32 test cases use `tf32x3` dots in the cloud preflight.** With IEEE fp32 `tl.dot` (the tests' default),
  `ptxas` ran > 19 min on a single fla autotune config for sm_90a. `tf32x3` gives the same accuracy (H100 T1 FP32
  rel. err 2.2–2.5e-5; GB10 IEEE: 2.2e-5). Training is BF16 and unaffected.
- **Preflight (1× H100 80GB HBM3, driver 580.196.07):** T1–T4 + T7 pass (11 tests); checkpoint-size write to the
  shared filesystem 11.5 s; **102.5k tokens/s, MFU 0.34** (989 TFLOPS peak) at micro 8 × accum 32. Step-1 loss
  11.0059 equals the Spark smoke run's (same init and data). Projections: 1B-token LR-sweep point ≈ 2.7 h on one
  H100; 10B run ≈ 27 h on one H100, ≈ 3.6 h on 8 if scaling reaches ~93% (to be measured by an 8-GPU preflight).
  Report: `reports/cloud/preflight_tcelm-a_h100/`.

### D-023 T8 on real data: noise-floor control
- **Design:** full 477M model, real data, global batch 32 × 4096, production attention (varlen FlashAttention).
  A: 100 steps at micro 8, checkpoint at step 50. B: resume A@50 with micro 4 / accum 8. C: resume A@50 with
  A's own split (micro 8): the run-to-run noise floor of the nondeterministic kernel.
- **Tried first:** comparing A with an independent B run from step 0. Two identically configured runs already
  diverged before step 50 (max 0.975 at a spike), so the test could not separate resume errors from kernel noise.
- **Result (2026-11-29):** step 51 |B−A| 2.4e-6 (C: 0); steps 51–55 max |B−A| 1.5e-4 vs |C−A| 5.8e-5 (< 1e-3: pass);
  steps 51–100 mean |B−A| 0.037 vs |C−A| 0.035. A different micro-batch split adds no more drift than the
  kernel's own noise. Strict 1e-3 at every step is not reachable with this kernel (C exceeds it from step 59);
  TASK requires it in deterministic mode, which T8 (D-017) meets. At batch 32 the run is near the edge of
  stability (one batch spikes the loss to 9.6–10.2 in all three runs), which amplifies the noise after step 58.
- **Offset after step 70 is noise:** B and C agreed with each other after step 70 (mean 3.8e-3) but both ended
  0.034 above A (step 100: 6.204 / 6.238 / 6.238). A second control C2, identical to C, ended at 6.207, next to
  A: two identical runs end 0.032 apart, so the B/C agreement was coincidence. C2's steps 51–55 max |C2−A| is
  1.2e-4, so B's 1.5e-4 lies within the spread of two noise-floor runs. Also checked: the data (the loader is a
  pure function of the step), code (no numerics changes between A and B/C), optimizer and schedule state (in
  the checkpoint).

### D-024 GPU memory cap on the Spark (unified memory)
- **Incident (2026-11-29 21:28–21:37):** smoke stage E's `hfval` on the HF export filled the Spark's memory and the
  machine froze (desktop included) until a hard reset. The kernel logged NVRM out-of-memory errors from 21:28,
  journald memory pressure from 21:34 and hung GPU tasks at 21:37. No OOM kill: GPU allocations on GB10 come
  from the same pinned system memory, which the kernel cannot reclaim.
- **Cause:** `hfval` bounded each batch by the sum of unpadded window lengths (16k tokens) and then padded every
  row to the longest window, so up to 25 short documents joined one 4096-token window: 25 × 4096 padded tokens.
  It then made FP32 logits and log-softmax of the whole batch: ~19 GiB each plus 9 GiB of BF16 logits, on top of
  the transformers reference implementations' activations.
- **Fixes:** (1) `hfval` bounds batches by padded tokens (rows × longest ≤ `--batch-tokens`, longest first) and
  computes FP32 log-probs one row at a time; peak GPU memory ~5 GB, results unchanged (val_fwe_small 3.96996
  vs 3.96997 before). (2) `tcelm.utils.limit_gpu_memory()`, called by the trainer and `tcelm.eval.run`, caps
  PyTorch's allocator at 75% of device memory on GB10 (≈ 91 GiB; `TCELM_GPU_MEM_FRACTION` overrides, 0 disables),
  so an overshoot raises `OutOfMemoryError` instead of freezing the machine. Training peaks at 34 GB (micro 4) /
  56 GB (micro 8). (3) `scripts/memguard.sh` kills a wrapped command when MemAvailable drops below 12 GB (covers
  non-PyTorch memory); smoke stage E uses it and skips evals whose output exists.

### D-025 LR sweep run (P4), 2026-11-29/30
- **Where:** one preemptible H100 (`tcelm-a`, owner-authorized), the three points back to back from a job queue
  (`run_job.sh` queue mode, `configs/queues/lr_sweep.queue`); 2.84–2.85 h per point at 103.8–103.9k tokens/s,
  8.5 GPU-hours, no preemptions. Results: `reports/lr_sweep.md`. Final val_fwe 3.108 / 3.052 / 3.025 for
  1e-3 / 2e-3 / 4e-3; 4e-3 was best and at the edge, so 8e-3 was added (3.021, see D-026).
- **Watchdog incident (03:04):** one failed `nebius ... get-by-name` ended the watchdog (errexit in a command
  substitution). Fixed: no errexit in its loop, 3 retries, UNKNOWN means no action, NOT_FOUND only from a
  successful listing, 45 s timeouts. The check that the watchdog is alive now tests the process and the
  log age; testing only the tmux session missed the exit.
- **CLI login expiry (~04:50):** the `nebius` CLI's federated login expired and waits for a browser sign-in,
  so no state reads, starts or stops were possible. Training was unaffected. `vm_ip` caches the last IP so
  monitoring continues over SSH. The VM could not be stopped after the queue finished (07:27) until the owner
  signed in again. Nebius treats a guest-OS shutdown as a failure and may keep billing (docs), so there is no
  guest-side fallback. **Owner action for long unattended runs:** a CLI auth that does not expire overnight
  (e.g. a service account with an authorized key), or an earlier sign-in.

### D-026 Peak LR for P5: 4e-3 (deviation from the strict sweep rule)
- **Sweep result:** final val_fwe 3.108 / 3.052 / 3.025 / 3.021 for 1e-3 / 2e-3 / 4e-3 / 8e-3 (`reports/lr_sweep.md`).
  8e-3 is lowest by 0.004 and again at the edge; the improvement per doubling went 0.056 → 0.027 → 0.004.
- **Chosen:** 4e-3 (`configs/train/baseline.yaml`; seeds 1–2 and the decay branches inherit it). The 0.004 margin
  is within plausible run-to-run noise (seed spread not measured). The 10B horizon is 10× longer, and the best LR
  at a fixed batch tends to fall with longer horizons while the instability risk rises with the LR. The owner
  agreed to 4e-3 when 8e-3 was behind (step 500).
- **Not done:** a 1.6e-2 point (the edge rule applied literally a second time) and a seed replicate at 4e-3/8e-3
  to measure the noise. **The owner confirmed 4e-3 on 2026-11-30 (~12:20)** after seeing the 8e-3 result.
- **Launch:** `configs/queues/s0_10B.queue` on `tcelm-a` (1× H100): `baseline_s0` (9,537 steps), then the
  2.5B and 5.0B decay branches from the 1907 and 3815 milestones. Started 2026-11-30 12:12; ETA about 33 h.

### D-027 First real preemption, handled end to end (2026-11-30 23:31)
- `tcelm-a` was preempted during `baseline_s0` at step 3736. The trainer caught SIGTERM and wrote a stop
  checkpoint (`step_003736`, 13.2 s, within the 60 s notice), and run_job reported exit 75. The VM went to STOPPED.
  The watchdog (CLI signed in) started it at 23:32:49 on the first attempt; RUNNING by 23:34. On boot, the queue
  skipped the finished `sweep_lr8e-3` and resumed `baseline_s0` from `step_003736` (`--resume auto`).
- No completed steps were lost; downtime was ~5 min plus recompilation. This is the first live test of the D-021
  path on Nebius (preemption notice, stop checkpoint, `nebius compute instance start`, self-resuming job).

### D-028 Seed-0 10B main run complete (2026-12-01 17:08)
- `baseline_s0`: 9,537 steps, 10.0003B tokens, peak LR 4e-3, 28h51m on one preemptible H100 (one preemption,
  D-027), ~104k tokens/s. No unresolved instability: no loss spike with an elevated gradient norm or
  persistent excess. One clipped gradient-norm event (step 592, 1.99, recovered within 8 steps) and a few
  single-step hard batches with normal gradient norm.
- Final validation (in-training, packed protocol): val_fwe 2.579, val_cosmo 1.593, val_web_raw 2.779. Exports
  every 1B tokens; `10B_decayed_step009537` copied to the Spark for evaluation. Records:
  `reports/baseline_s0/run/`.
- The 2.5B branch started from `step_001907`; its step-1908 loss equals the main run's exactly (2.8035526).

### D-029 Seed 0 complete with both decay branches (2026-12-01 21:37); VM stopped
- `baseline_s0_d5B` finished at step 4769 (5.0007B tokens; started from `step_003815`, first step identical to the
  main run). Final validation (in-training, packed protocol), loss and val_fwe bits per byte:

  | Model | val_fwe | val_cosmo | val_web_raw | val_fwe bpb |
  |---|---|---|---|---|
  | 2.5B (decayed branch) | 2.7921 | 1.8746 | 2.9854 | 0.8792 |
  | 5.0B (decayed branch) | 2.6713 | 1.7161 | 2.8680 | 0.8412 |
  | 10B (main run) | 2.5793 | 1.5932 | 2.7789 | 0.8122 |

  The loss decreases monotonically from 2.5B to 5B to 10B on every set (G0 criterion b, seed 0).
- The watchdog's `--before-stop` hook downloaded the 5.0B branch (records and HF export) and stopped `tcelm-a` at
  21:37. The Spark has all three decayed exports (`runs/baseline_s0*/exports/`). Checkpoints, intermediate exports
  and the sweep runs remain on the shared filesystem (`tcelm-fs`, billed while it exists).
- Seed 0 trained on one preemptible H100 for ~33 h of queue time. Per-document evals, benchmarks and the SmolLM2
  135M/360M reference are not run yet; they are needed for the E0 report (P7).

## Phase 2: P6 seeds 1–4, final E0, E1 (`docs/TASK_P6_E1.md`)

### D-030 P6 mechanics: `stop_at_step`, stop probe, resume and data checks, queue entries
- **`train.stop_at_step=N`** stops a trunk cleanly after update N: a permanent (milestone) checkpoint and a
  `STOPPED_AT_<N>.json` marker. The LR schedule still comes from `total_steps` / `decay_start`, so the trunk runs
  exactly the 10B recipe up to N. Pre-launch check: the LR of every P6 trunk and branch at the checked steps equals
  seed 0's logged values exactly (`reports/p6/pre_checks.json`).
- **Stop probe:** after the stop checkpoint, the trunk computes the loss of update N+1 with the stopped weights,
  using the same forward, micro-batches and reduction as training, but no backward pass and no optimizer step. The
  branch-resume exactness check (TASK §3.3) then has a reference for every branch. For seeds 3–4 and the d5B
  branches the trunk never trains step N+1, so seed 0's check (against the main run's step) would not be
  available otherwise. `tests/test_stop_at_step.py` (tiny model, deterministic attention): probe == uninterrupted
  run == branch's first step == trunk resume's first step, exactly. With the production kernels the forward pass is
  deterministic (D-013), so the same exact equality is expected on the H100.
- **Resume check:** every checkpoint's `state.json` stores an optimizer-state fingerprint. It is an exact integer
  checksum of the bits of every state tensor (plain and position-weighted int64 sums, then sha256), which is fast
  on the GPU and device-independent. After loading, it is recomputed, and a mismatch stops the run. The step, LR
  (checkpoint vs schedule) and data position are logged as a `resume_check` event.
- **Data and init checks:** each run's env record holds the sha256 of the step-0 global batch (tokens and document
  boundaries in logical order) and the fingerprint of the step-0 parameters. Seed 0's batch hash and the expected
  init fingerprints of seeds 0–4 were computed on the Spark. Init draws come from a CPU generator (D-011), so each
  seed's trunk must log exactly its precomputed value.
- **Queue:** `@cmd <name> <command>` entries run exports and evaluations, with per-entry markers. A trunk entry
  with `train.stop_at_step` finishes on its marker, so the same run can appear twice (stop at 1,907; later resume to
  3,815). The whole layout was simulated end to end locally with `run_job.sh` (tiny model, synthetic data).
- **H100 evaluation** (`scripts/eval_h100.sh`): outputs go to `runs/_eval_h100/s<k>/` on the VM, because
  `prep.sh sync-code` rsyncs the repo with `--delete` and would remove anything under `reports/`. They are copied
  to `reports/eval/s<k>/h100/` on the Spark. Benchmarks use batch size 16, as on the Spark, for the cross-platform
  check.
- **Job 0(a)** is a verification only: the 1B-interval exports land on round(k·10⁹/2²⁰), which is exactly 1,907 (2B),
  3,815 (4B) and 7,629 (8B).

### D-031 `val_fwe_clean` from a full 13-gram scan
- The manifest audit and `reports/ngram_overlap.json` covered a seeded 1% sample (245 val_fwe documents), which is
  not enough to filter documents. `tcelm.data.overlap_full` uses the same definition (token 13-grams without EOS,
  polynomial 64-bit hash, hit = occurs anywhere in the 10.5B-token training stream). It scanned every document of
  val_fwe, val_cosmo and val_web_raw (73.3M distinct 13-grams, 821 s on the Spark's CPU). It reproduces the 1%
  sample's numbers exactly.
- **Full-set overlap:**

  | Set | 13-gram hit rate | Documents > 50% overlap |
  |---|---|---|
  | val_fwe | 9.5% | 5.6% (1,384 docs) |
  | val_cosmo | 4.3% | 0.9% |
  | val_web_raw | 1.4% | 0.4% |

  The sample had estimated 6.9% and 4.1% for val_fwe. `data/val/overlap_full.npz` holds the per-document
  fractions, which E1 uses for its probe-set filter.
- **`val_fwe_clean`:** val_fwe minus the 1,384 documents above 50%. That leaves 23,148 documents and 23.6M tokens,
  sha256 `7ec8e894…`. It is stored as `data/val/val_fwe_clean.{bin,idx.npz}`, the same layout as the other sets,
  so `ValStream` reads it unchanged. The TASK named a directory; this is the reason for the difference. The
  manifest entry `val.val_fwe_clean` lists the removed document ids and the threshold. It is evaluation-only: the
  in-training validation sets are unchanged, and the training stream hash is untouched.

### D-032 Environment freeze and provenance
- `scripts/env_freeze.py` writes `env/requirements.lock.<arch>` and `env/env.<arch>.json`:
  - the lock file is a pip freeze, or the VCS URL and commit for direct installs;
  - the JSON holds the Python, CUDA, cuDNN and driver versions, the PyTorch build with its git hash, Triton, the fla
    source, and a sha256 of every installed distribution's RECORD file.

  pip has no archive hashes for packages that are already installed. RECORD lists the hash of every installed file,
  so its digest fingerprints the installed content. aarch64 (Spark) is written. x86_64 comes from the VM's venv.
- Frozen from now until E2 is finished. Pure-Python analysis packages for E1 may be added to the Spark venv only,
  and get their own entry here.
- Every `tcelm.eval.run` output now carries `provenance`: git commit and dirty flag, library versions, driver,
  hostname, argv. The seed-0 Spark outputs written before this change (parity, benchmarks, docval 10B and 5B) were
  produced by the code at tag `e0-seed0-complete` (`21b4567`).

### D-033 Git backups until a private remote exists
- `scripts/git_backup.sh` writes a verified `git bundle --all` to `~/tcelm_backup/` (plus a dated copy) and, with
  `--vm`, to `/mnt/tcelm/backup/` on the shared filesystem. The Spark has a single NVMe disk, so the local copy
  does not protect against a disk failure. The filesystem copy and a remote do.

### D-034 Shared-filesystem cleanup before P6 (owner-confirmed, 2026-12-02 ~01:45)
- **Before:** `tcelm-fs` had 45 GB free of 256 GiB. P6 needs ~95 GB at its peak, even with each finished run's
  rolling checkpoints pruned inside the queue (`scripts/p6_prune.sh`).
- **Checked first:** every sweep run's `metrics.jsonl`, `config.resolved.yaml` and `DONE` on the filesystem is
  byte-identical (sha256) to `reports/lr_sweep/runs/`.
- **Deleted** (25 full checkpoints, ~133 GB):
  - all 16 LR-sweep checkpoints;
  - the rolling copies of `baseline_s0` (steps 9,369, 9,488, 9,500), `baseline_s0_d2p5B` (2,238, 2,250, 2,369) and
    `baseline_s0_d5B` (4,619, 4,738, 4,750).
- **Kept:**
  - seed 0's permanent checkpoints at steps 1,907, 3,815, 7,629 and 9,537;
  - the branch finals at 2,384 and 4,769;
  - all HF exports, including each sweep point's final model;
  - all run records.
- **After:** 178 GB free.

### D-035 Initialization is bit-reproducible per CPU architecture only (correction to D-011)
- **Found at the P6 launch:** seed 1's trunk logged an init fingerprint different from the one precomputed on the
  Spark. The fingerprint itself is device-independent (CPU = GPU on the same host).
- **Cause:** PyTorch's CPU normal sampling gives the same uniform draws on both machines, but its vectorized
  transform rounds the last bit differently on x86_64 (AVX-512) and aarch64 (NEON/SLEEF). Example: the same weight
  is −0.0321896970 on the Spark and −0.0321896933 on the VM. D-011's "identical on any device" holds across devices
  of one CPU architecture, not across architectures.
- **Consequences:**
  - The P6 runs are unaffected: every seed is initialized on the x86_64 VM, where it is deterministic. Recomputing
    seed 1 there reproduces its logged fingerprint `3747876f…` exactly.
  - The expected fingerprints in `reports/p6/pre_checks.json` are now the x86_64 ones (`scripts/init_x86.py`); the
    aarch64 values are kept for reference.
  - E1's `s0_init` must be bit-identical to seed 0's real step-0 parameters (seed 0 trained on x86_64), so it is
    built on the VM and exported to BF16 like every other model (`runs/_e1/s0_init_export`). Its FP32 fingerprint
    `cb0f6b3e…` equals the x86_64 expectation, which the E1 loader checks.
- The same-data check (step-0 batch hash) and the LR checks are architecture-independent and pass for seed 1.

### D-036 F2 context gain recomputed in FP32 (a precision bug, caught before any report)
- **Bug:** the F2 probe's test scores were kept in FP16 for the context-gain computation (mAP of layer l minus mAP of
  layer 0, with a CI over documents). At the logit magnitudes involved, FP16 creates many ties within a label's
  50k scores, and average precision with arbitrary tie order is unstable. For `s0_10B_d` the gain at layers 8, 14
  and 24 came out negative, although those layers' own FP32 test mAP was about twice layer 0's.
- **Fix:** the gain is computed inside the layer loop, from FP32 scores on the GPU against layer 0's FP32 scores. The
  F2 weights are saved (`probes_f2_weights.pt`), so it can be recomputed without retraining. The stage
  `run_stage probes_f2 <model>` recomputes F2 only, keeps F1/F3, and marks `f2_recomputed`. It ran for
  `s0_2.5B_d` and `s0_10B_d`, the two models probed before the fix. The test mAPs, F1 and F3 were not affected.

### D-037 E1 implementation choices (TASK_P6_E1 §7-8 leaves these open)
- **Streaming, not stored states** (§8.2): per model, the fit half gives means, covariances and transforms. The eval
  half accumulates second moments of states, velocities, displacements, per-type and per-pair sums (for η²) and
  per-position scalars. Cached: the 50k anchor sample, 20k OOD anchors, the self-similarity sample, R6 (decayed
  models and `s0_init`) and per-document sums. Every representation is affine, so spectra in R1–R5 come from T^T C T.
- **Second moments** use a split-BF16 tensor-core product (hi/lo parts, FP32 accumulation, FP64 across batches):
  relative error ~1e-4 against an FP64 reference on BF16 data, versus 4e-3 for a plain BF16 product.
- **R0's spectrum** uses the uncentered second moment (raw states); R1–R5 use centered covariances. **erank**
  follows the TASK (singular values of the centered matrix, p_i = σ_i / Σσ_j). It is generous (0.6–0.95 of the
  dimensions even where the participation ratio is 1–20%), and whitened representations (R3, R4) have erank ≈ dim
  by construction, so G1(a) cannot discriminate them. The report shows PR next to erank.
- **Formatting:** a document's words before its first edit are identical by causality, so they are excluded (measured
  from the first edit on). Documents a variant does not change are skipped. probe_fmt comes from the probe_id eval
  half.
- **Velocity features:** log1p of the distances to sentence boundaries. Sentence boundary = a token with '.', '?' or
  '!' followed by whitespace, inside the token or at its end before a whitespace-initial token. GBT
  (HistGradientBoosting) on 60k/60k positions of the held-out document split (speed); OLS on all positions.
- **Probes:** standardized features (probe-train statistics). F1/F2 by full-batch L-BFGS (100 iterations, warm start
  from strong to weak L2), TF32 matmuls. L2 = λ‖W‖² added to the mean loss; ridge λ_abs = λ · mean eigenvalue of
  XᵀX (= nλ). CIs: percentile bootstrap over documents for per-position means (F3 gain, anisotropy, similarities);
  half-sampling without replacement for mAP-based statistics, where resampling with replacement duplicates
  positions and biases the statistic.
- **Spectral metrics** (erank, PR) are reported without CIs; the gate uses them as point thresholds.
- **G1(b) alternative:** read as cross-seed Procrustes ≤ 0.5 plus checkpoint-to-checkpoint residuals
  `s0_4.0B_s`→`s0_8.0B_s` and `s0_8.0B_s`→`s0_10B_d` ≤ 0.1 (only seed 0 has stable checkpoints). Measured
  4B→8B residuals are 0.29–0.36, so (b) rests on cross-seed CKA.

### D-038 P6 queue reordered by the owner: seeds 1–2 to 5B before seeds 3–4 at 2.5B (2026-12-02 19:17)
- **Why:** the owner may need to tighten the budget. The 5B models of seeds 1–2 are needed for G0(c) and the 5B
  noise floor; seeds 3–4 (2.5B only) are the ones that could be cancelled. Nothing is cancelled.
- **How:**
  1. The queue file was reordered by blocks. Finished entries are skipped through their markers.
  2. The code was synced (training code unchanged since `e8eb317`; the VM tree is clean at `a5524c0`).
  3. `gpu_vm.sh set-queue` restarted the job service. Seed 3's trunk received SIGTERM at step 343 and wrote its stop
     checkpoint (`step_000343`); it resumes from there when its turn comes.
- **Checks:** seed 1's trunk resumed from `step_001907` with a passing resume check (LR, data position, optimizer
  fingerprint). Its step-1,908 loss (2.8028522228240966) equals the stop probe and the 2.5B branch's first step
  exactly.
- **New schedule (estimates):** seed 1 at 5B ~Thu 04:10, seed 2 at 5B ~Thu 12:40 (the 3-seed 5B milestone), seed 3
  at 2.5B ~Thu 19:30, seed 4 at 2.5B ~Fri 03:00. VM time ≈ 35 h at the 5B milestone and ≈ 50 h for the whole queue.
- **Near-miss during the sync:** `prep.sh sync-code` did not exclude the local `analysis_cache/` (E1 caches,
  ~120 GB, created after the kit was written). It started uploading them; stopped after ~4 MB, and the partial copy
  was removed. `sync-code` now excludes `analysis_cache/`, `exports/`, `*.pt` and `*.npy`.

### D-039 Non-expiring CLI auth for the watchdog: service account `cl-tcelm-a` (2026-12-03 01:15)
- The owner created the service account `cl-tcelm-a` (id redacted, tenant group
  **editors**). That is the smallest default group that can start and stop VMs; it is tenant-wide, which is acceptable
  for a key that stays on the Spark.
- **Key and profile:** an authorized key generated on the Spark (`~/.nebius/tcelm-sa-key.json`, mode 600; the private
  key never left the machine) and a CLI profile `tcelm-sa`. The owner's personal federated profile stays the default.
- The P6 watchdog (with its final-fetch hook) and the progress view run with `NEB_PROFILE=tcelm-sa` (`lib.sh` adds
  `--profile`). The ~12 h browser-login expiry no longer affects preemption restarts. Verified: the profile reads
  `tcelm-a` as RUNNING. Start/stop rights come from the editors group and are not exercised until a preemption.
- **Learned on the way:** a fresh `nebius iam whoami` while the browser still has a Nebius web session reuses that
  session, so the new token expires with the old session, not 12 h later.

### D-040 E1 add-ons X1–X5: choices the add-ons TASK leaves open (2026-12-03)
- **Spark queue:** add-on GPU jobs run from `configs/queues/spark.queue` through `scripts/spark_queue.sh`.
  - One job at a time, each under `scripts/memguard.sh`.
  - Markers in `runs/_spark_queue/`.
  - The file is re-read after every job, so entries can be appended while it runs.
  - Order: S4 (F3 for `s2_2.5B_d`), S1 (X1–X3), S4 (X3 for `s1_2.5B_d`), S2 (X4), S3 (X5), the X3 redo, S5 (E2 smoke
    tests).
- **Memory guard:** on the owner's request (2026-12-03), `memguard.sh` keeps **20 GiB** of unified memory free
  (`MIN_AVAIL_GB=20`, was 12).
- **X1/X2 coordinates:** X2's causal running mean is taken in R4 (whitened PCA-256), not in the full 1,024-d state.
  - Its weights sum to 1, so it commutes with the affine R4 map, and the F3 targets follow from R4 exactly.
  - Limitation: the running-mean baseline sees only the top 256 PCA directions. Information outside them is not
    available to it (nor to the F3 targets).
  - The γ grid is {0.5, 0.8, 0.9, 0.95, 0.98, 0.99}. The best γ is chosen on probe-val, per horizon and layer.
- **X3:**
  - ridge λ by validation R² on probe-val, from a relative grid (λ · mean eigenvalue of XᵀX)
  - no intercept (centered coordinates)
  - CIs for ρ and the other operator statistics by **half-sampling over documents** (50% without replacement), like
    the F2 mAP CIs of D-037. With resampling with replacement, duplicated documents inflate the symmetric part of A₁.
    The bootstrap CI for ρ then excluded its own point estimate.
  - Slow-context share is reported as undefined (`None`) when A₁ has no persistent mode (|λ| > 0.9). The projection
    on an empty subspace is zero, and the earlier code turned that into a spurious negative share.
  - Supplementary ρ(A₁) next to ρ(A₁ − I). Reason: the shuffled null sits at ρ ≈ 0.03 because J ≈ −I when A₁ ≈ 0, so a
    low ρ(J) can come from weak predictability alone. The interpretation rule for that case is pre-registered in
    `docs/prereg/EJ_conservative_dynamics.md` §5.
  - `s0_2.5B_d` and `s0_10B_d` were fitted before this fix. Their caches are kept, and only the fits rerun (queue
    entries `s1_x3redo_*`).
- **X4 gate formulas:** the exact inputs of each GatedDeltaNet kernel call are captured by wrapping the layer's `gdr`
  call, so no formula is re-derived:
  - g = −exp(A_log) · softplus(a + dt_bias), α = exp(g), β = sigmoid(b)
  - keys L2-normalized in the kernel (fla 0.6.0 `use_qk_l2norm_in_kernel`)
  - transition M_t = α_t (I − β_t k_t k_tᵀ)
  - half-life censored at the 512-token document window
  - test J3 checks the naive recurrence driven by the captured gates against the kernel output
- **X5:**
  - Influence curves: Hutchinson estimator with R = 8 Rademacher probes, all in one batch (document copies), BF16
    autocast, checked against an FP32 reference on a few documents (the TASK's 5% rule).
  - FP32 reference: model cast to float32, `sdpa_math` attention, fla with `TRITON_F32_DEFAULT=ieee`.
  - Depth Jacobian by **central differences** (ε = 1e-3 · |h|) through one layer on the sequence truncated at t. The
    fla and FlashAttention kernels have no forward-mode AD. It runs in FP32 like the reference.

### D-041 E2 preparation: components, monitor, configs and smoke tests (2026-12-03)
- **Components:** all behind flags and off by default; the baseline path with them off is bit-identical (T10
  extension in `tests/test_e2.py`).
  - `FutureStateLoss` (`src/tcelm/e2/future_state.py`)
  - `ExtraMLP` (`model.extra_mlp_params`)
  - `train.init_from`
  - aux state in checkpoints
- **Predictor heads:** 2-layer MLP d → 1,024 → k with SiLU, one per horizon. The width is set by config. The TASK's
  default is d → d → k, and with d = 1,024 these are the same.
- **EMA teacher:**
  - an FP32 deep copy of the backbone truncated to the source layer, plus the projection
  - plain attributes, outside the optimizer
  - updated after each optimizer step
  - stored in the checkpoint's `_extra.aux`
  - its forward pass is counted in FLOPs per token (`bind_accounting` measures the per-layer matmul parameters)
- **Parameter-matched control:** `ExtraMLP` with exactly the largest E2 variant's added parameters (6,822,144 at k
  256, five heads). Its output layer starts at zero, so it starts as the identity.
- **Monitor:**
  - Fixed batch: the first 64 packed 4,096-token sequences of `val_fwe_small`, the same in every run.
  - Learned field: the ridge from P(h^src_t) to head₁'s ŝ_{t+1}, in coordinates whitened by an EMA (0.9) of the
    monitor covariance.
  - Smoothness: spectral norm on 512 random positions, 10-step power iteration with `torch.func` JVP/VJP.
  - Logged with its own wall time (`e2_monitor/seconds`) to check the ≤ 1% budget.
  - Per-horizon mask shares (`aux/future_state/mask_frac_h*`) show that the masks are active.
- **Screen configs:** `scripts/e2_screen_configs.py` writes runs 1–5 (run 6 with `--alt-dim`) and
  `configs/queues/e2_screen.queue`.
  - Placeholders: source layer −1, which `FutureStateLoss` refuses, and a queue guard that fails on it.
  - Fixed values: λ 0.1, warmup 500, EMA 0.999, VICReg 0.04/0.04, monitor every 250 steps.
  - Not launched.
- **Smoke tests (S5, Spark):**
  - 150 steps at global batch 64 × 4,096, production model, init from the x86 `s0_init` export, real data
  - baseline / multi-horizon self / multi-horizon EMA
  - aux warmup 50, monitor every 50, source layer 22: a stand-in, **not** the E2 choice
  - no checkpoints or exports
  - Engineering numbers only, in `reports/e2_prep.md`.
- **Pre-registrations:** `docs/prereg/E2_screen.md` and `docs/prereg/EJ_conservative_dynamics.md`, committed before
  any E2 run.
  - Strict reading of "beats both controls": the margin over each control must exceed the same threshold T as the
    improvement over the baseline. The lenient reading (point estimate) is reported alongside.
  - Iso-FLOP baseline for an EMA winner: M × tokens, M = max(1.33, the measured FLOP ratio). It resumes the seed-0
    trunk from `step_001907` to 0.8 · M · 2,384 steps, followed by the decay branch.

### D-042 Watchdog progress line for hard-stop trunk entries (2026-12-03 05:52)
- **Problem:** for P6 queue entries of the form `<run>@<stop_step>` (trunks to a hard stop), the watchdog read
  `runs/<run>@<stop>/metrics.jsonl`, which does not exist. It logged no progress for those entries, and its
  "no new metrics for > 30 min" warning could not fire. Training itself was unaffected: s2's trunk was at step 2,302,
  102k tokens/s.
- **Fix:** strip the `@<stop>` suffix (`${cur%@*}`).
  - The new file was swapped in with `mv` (new inode), so the running copy was never edited in place.
  - The `tcelm-watchdog` tmux session was then restarted.
  - The first poll after the restart shows the step and `stale_s` again.
- **Gap and lesson:** about 1 min without the watchdog (05:51–05:52). Killing the only tmux session stops the tmux
  server, and the `new-session` sent right after it failed ("server exited unexpectedly"). Restart it under a new
  session name first, then kill the old one.

### D-043 Compiled aux runs: donated buffers off (2026-12-03 10:45)
- **Failure:** the S5 smoke runs `mh_self` and `mh_ema` failed at step 1.
  - The aux gradient dashboard (diagnostic steps) calls `autograd.grad(..., retain_graph=True)` through the
    `torch.compile`d backward. PyTorch refuses that for backward functions compiled with donated buffers.
  - The 4-step pre-check ran with `train.compile=false`, so it missed this.
  - The H100 E2 screen (compile on, diagnostics every 50 steps) would have failed the same way.
- **Fix:** with compile on, at least one aux loss, and `diag_every > 0`, the trainer sets
  `torch._functorch.config.donated_buffer = False`. Donated buffers only reuse memory and have no numerical effect.
  Runs without aux losses (the baseline, the MLP control and MTP) are unchanged.
- **Check:** a compiled 3-step EMA run passed: dashboard at step 1, monitor at step 2, peak 35.9 GB. The two smoke
  runs were then retried. Their failed logs are kept as `runs/_spark_queue/s5_smoke_mh_*.failed1.log`.

### D-044 E2 pre-launch calibrations: alarms, λ, VICReg scale (2026-12-03 afternoon, owner's go)
- **Alarm references:** collapse-alarm references on the baselines, measured with the monitor's own code
  (`collapse_metrics`, factored out of `E2Monitor`). The uncentered anisotropy of trained states is 0.6–0.84, so E1
  recommendation item 7 now reads: erank/k < 0.5, PR < 10, anisotropy > 0.95.
- **λ calibration:** P and the heads trained on frozen baselines; gradients at the backbone.
  - As specified, VICReg on the raw h^src dominates by 3–4 orders of magnitude.
  - The prediction gradient is 0.03–0.4% of CE's at λ = 0.1.
  - With source normalization, VICReg is tame, and the prediction gradient is r ≈ 0.03–0.04 · λ.
- **Options added** to `FutureStateLoss`, all off by default (baseline bit-identity holds), with tests:
  - `source_norm`
  - `vicreg_backbone_grad`
  - `proj_trainable`

  The monitor applies the same source normalization.
- **Proposed prereg amendment, not adopted** (`reports/e2_prep.md` §6.3): `source_norm` on, VICReg off the
  backbone, λ cap 2.0. It needs the owner's decision.
- **Process slip:** the 20-s bit-identity test ran while a Spark calibration job was on the GPU. That breaks the
  one-GPU-job rule; the test model is tiny, so memory was never at risk. Tests now go through the queue.

### D-045 E1 cache limit raised to 400 GB (owner, 2026-12-03 21:50)
- **Trigger:** the E1 cache guard (TASK_P6_E1 §8.2 / §12.5) stopped S6 F3 and X3 for `s3_2.5B_d`. The cache was at
  288 GB, the jobs needed about 25 GB more, and the limit was 300 GB.
- **What fills it:** about 140 GB is the X1–X3 feature caches (`dyn/`) of 8 models, kept as the add-ons TASK asks
  until the E1 report is final. The rest is the E1 core caches. The disk had 2.1 TB free.
- **Options put to the owner:**
  - delete the 5B seed models' X3 feature caches (28 GB; re-extractable in ~10 min each)
  - raise the limit
- **Owner's decision:** raise the limit to 400 GB (`configs/e1.yaml: cache_limit_gb`).
- The 50%-of-free-disk cap in §8.2 still applies (~1 TB now). Nothing was deleted.
- The two jobs were re-queued; their stopped logs are kept as `*.cachestop.log`.

### D-046 E2 screen redesign adopted; dose calibration; gates (2026-12-03 late evening)
- **Decisions:** the planning agent's (`docs/E2_design_decisions_2026-12-03.md`), owner-approved (run order,
  conditions, 55 GPU-h cap, ~1 GPU-h pilot). Recorded as a dated amendment in `docs/prereg/E2_screen.md`.
- **Target space:** RMSNorm of the layer-24 output, then running-mean centering (once per step, global-batch mean,
  EMA 0.99, bias-corrected, in checkpoints), then a fixed orthonormal P (seed 20261203). Plus L2 normalization, no
  VICReg, horizon weights {1, 1, 1, 1, 0.5}, unnormalized weighted sum.
- **Controls:** a shuffled-target control (next sequence of the micro-batch) replaces the parameter-matched MLP; MTP
  is dose-matched.
- **Dose calibration** (frozen baselines, 400 head steps, median per-micro-batch gradient ratio):
  - r_FS = 0.534 / 0.736 / 1.271 and r_MTP = 2.195 / 2.935 / 4.397 at 1.0B / 2.0B / 2.5B_d.
  - So **λ_ref = 0.0952** and the **MTP weight = 0.0239**, both for a dose of 0.07 at `s0_2.0B_s`.
- **Notes on the calibration:**
  - With centering, r is ~20× larger than with source normalization alone: the targets lose the trivial mean
    direction, and the loss is the unnormalized sum.
  - r drifts upward over training, ×2.4 from 1.0B to 2.5B_d, because CE's gradient shrinks in the decay. The planner's
    premise ("r much more stable with normalization") held for the srcnorm-only design but not for the final one.
    Fixed λ is kept as decided; the drift is documented.
  - Future-state and MTP drift together, so the matching holds.
- **Gates:** `scripts/e2_gate.py` evaluates the pre-registered conditions for runs 4 and 7 from the H100 evals,
  logs each decision with its numbers, and marks skipped runs for `run_job`. Tests: `tests/test_e2_gate.py`.
- Configs and queues regenerated (`scripts/e2_screen_configs.py --lambda-ref 0.0952 --mtp-weight 0.0239`).
  Order: 3, 1, 5, 2, gate, 4, 6, gate, 7. Plus a pilot config and queue.

### D-047 E4 and E7 datasets: downloads, licenses, split choices (owner-approved 2026-12-03 23:30)
- **Downloads** (`scripts/download_e4_e7.sh`, pinned revisions; URL, revision, size and sha256 per file in
  `data/external/download_log.jsonl`):

  | Use | Files | Source | License |
  |---|---|---|---|
  | E4 word sense | WiC | `aps/super_glue` @3de24cf8 | CC BY-NC 4.0 (non-commercial; research use) |
  | E4 syntax | UD English-EWT conllu + LICENSE | GitHub @491be069 | CC BY-SA 4.0 |
  | E4 coreference | GAP | GitHub @83135f26 | Apache-2.0 |
  | E4 discourse | Discovery validation + test parquet | `sileod/discovery` @a2812b4a | Apache-2.0 |
  | E7 fresh pool | `fineweb-edu-dedup/train-00000-of-00234.parquet`, `cosmopedia-v2/train-00000-of-00104.parquet` | smollm-corpus @3ba9d605 | ODC-By |

  - The E7 pool files were checked absent from `data/manifest.json` (downloaded and validation source files) before
    download. All 19 on-disk smollm files feed the training stream.
- **Split choices (owner):**
  - **WiC:** SuperGLUE test labels are hidden, so WiC train → probe train/val, WiC validation → test.
  - **Discovery:** validation → probe train/val, test → test. The 244 MB train split is not downloaded.
  - **UD EWT:** train / dev / test as published.
  - **GAP:** development → train, validation → val, test → test.
- **E7 pool:** contexts are sampled in the training mix (85% FineWeb-Edu, 15% Cosmopedia), then the 13-gram filter
  against the training stream drops documents with > 10% overlap (TASK §4.2).

### D-048 Night of 2026-12-03/04: N1 dose logging, N2 MTP re-match, E7 pool, R1 workspace, E4 data
- **N1, realized-dose logging** (trainer).
  - **How:** on monitor steps the auxiliary term's gradient at the backbone (λ · aux, or the weighted MTP term) is
    taken with `autograd.grad` for logging only. The step itself runs the normal full backward. The ratio uses the
    global-batch mean gradients: |aux| / |total − aux|, overall and per group (embedding, layers 1–28, other).
  - **Two bugs caught by the test and fixed:**
    - subtracting the aux term in the backward left rounding noise that Adam amplified;
    - the predictor heads got no gradient on dose steps.
  - **Final test:** an identical training trajectory with and without logging. Donated buffers are now also off for
    compiled MTP runs.
- **N2:** MTP's gradient is dominated by the tied embedding (ratio 4.4–7.7). On layers 1–28 it is 1.37 vs the
  future-state 0.98. The factor 2.85 > 1.5, so the MTP weight is **0.0682** (was 0.0239).
  - The MTP measurement was stopped twice by memguard (17–19 GB available). The value rests on 4 of 16
    micro-batches; a memory-lean full rerun is queued to confirm before run 1.
- **E7 fresh pool:**
  - FineWeb-Edu 34,214 kept and 6,161 (15%) dropped by the 13-gram filter (> 10% overlap); Cosmopedia 6,277 kept and
    848 (12%) dropped.
  - Splits filled in the training mix (train 30,000, val 3,000, test 5,000); OOD 2,000 from `val_web_raw`.
  - The first build was stopped because `np.isin` re-sorted ~2M hashes per document. It now uses sorted-array
    lookup and a SHA-256-keyed cache of the scan.
  - **Sampling:** 9 min per 1,000 contexts × 8 samples (transformers' reference conv path; `causal_conv1d` not
    installed). 8 of 24,000 val samples equal the gold; they are dropped and counted.
- **R1:**
  - Ground truth sealed (manifest hash `acfd8ada…`). Attention probabilities rebuilt from q/k reproduce the kernel
    output (test). Class counts: 10B 12 induction / 2 inactive / 42 other; 2.5B 9 / 0 / 47; init 0 / 0 / 56.
  - Reader workspace with a weights-only toolkit and a 50-call forward tool; the forward tool runs on CUDA, because
    the DeltaNet kernels need it. Scan passes (14 files, 414 forbidden hashes). Static-decay baseline computed.
- **E4 data:** WiC 4,885 / 543 / 638; UD 20,000 / 5,000 / 10,000; GAP 4,000 / 908 / 4,000; Discovery top-20
  9,598 / 1,134 / 5,000; out-of-context 7,176 / 1,788 / 3,036 (train / val / test).
  - Probes standardize their inputs, so D = s − b is used without the R1 centering, which cancels in D.

### D-049 Spark queue waits for memory before starting a job (2026-12-04 02:45)
- **What happened:** other projects' processes on the Spark (`swellm` tokenizer and data-mix builds, ~46 GB
  resident) cut available memory to 12–16 GB. memguard (20 GB floor, owner's setting) then killed 10 queued jobs
  within a minute of starting each:
  - the MTP confirmation;
  - E7 test/OOD sampling;
  - E4 features and the probes that depend on them.
- **Change:** the runner now starts a job only when MemAvailable ≥ `MIN_START_GB` (default 45 since 03:05, was 40;
  the 20 GB floor plus job headroom) for `MIN_START_CHECKS` consecutive minutes (default 3). Earlier wording: (default 40 = the 20 GB floor +
  ~20 GB job headroom). Otherwise it waits and re-checks every 60 s.
  - The new runner was swapped in with a STOP and restart; the running script was not edited in place.
  - The killed jobs were requeued; their logs are kept as `*.memfail.log`.
- The other processes are not touched.
- **Addendum 2026-12-04 04:58:** memguard kills kept coming as the other project's memory use swings:
  - 12 kills by then, the latest during E1's s4 core stage and the N10 smoke test.
  - Each one needed a manual requeue.
  - The runner now requeues a job by itself when memguard stopped it (exit 137 with the memguard line in its log).
    It keeps the log as `<name>.memfail<k>.log` and retries at most 6 times; any other failure still gets a
    FAILED marker.
  - Swapped in with a STOP and restart while no job was running.

### D-050 N10 cross-model replication: models, versions, document handling (2026-12-04 04:20)
- **Models (all Apache-2.0; downloads approved in TASK_roadmap_2026-12-04; pinned in `scripts/download_n10.py`):**
  - SmolLM2-135M `93efa2f0…`, SmolLM2-360M `f8027fd0…` (the revision of our tokenizer), SmolLM2-1.7B `effd688a…`.
    Pure attention, our tokenizer.
  - Qwen3.5-0.8B-Base `dc7cdfe2…` (smallest dense hybrid) and Qwen3.5-2B-Base `b1485b2f…` (next size up; 4.6 GB, well
    under the memory cap). These are multimodal checkpoints: they are loaded whole and only the text tower is used
    (`model.language_model`, tied `lm_head`).
  - Two of ours, `s0_10B_d` and `s0_2.5B_d`, through the same HF path. Our exports are `Qwen3_5ForCausalLM`
    checkpoints, so the numbers are comparable. The `check` stage compares the HF path with our model code.
- **Layers:** relative depths 0, 0.25, 0.5, 0.6, 0.75, 0.86, 1.0 → index round(r · n). Layer outputs come from forward
  hooks before the final norm, as in E1; HF's `hidden_states` tuple ends after the final norm, so it is not used.
- **Documents:**
  - SmolLM2 and ours use E1's 512 tokens exactly.
  - Qwen3.5 re-tokenizes each full document (decoded from `data/val`) and keeps the first 512 tokens. Kept
    1,969 / 2,000 probe_id and 971 / 1,000 probe_ood documents; the shorter ones are dropped.
  - probe_ood gets a seeded 60/15/25 document split (`n10/ood_split`); probe_id keeps E1's probe split. probe_ood is
    primary for cross-model claims.
  - X5, N8 and X4 draw documents with E1's tags (`x5/docs`, `n8/docs`, `x4/docs`), so models with our tokenizer get
    E1's documents.
- **X5 detail:** Hutchinson probes are drawn per target position (8 per call instead of 3 × 8 at once) to bound memory
  on the 2B models. The estimator is the same.
- **X4 gates in Qwen3.5 (HF implementation, checked against our X4):** g = −exp(A_log)·softplus(a + dt_bias),
  β = sigmoid(b), q/k L2-normalized in the kernel (eps 1e-6), k heads repeat-interleaved to the v heads. This is the
  same parameterization as ours. The stage also runs a J3-type check: the naive FP32 recurrence driven by the
  captured inputs reproduces the kernel output.
- **SmolLM2 intermediate checkpoints (X1):** they are published, Apache-2.0:
  - `HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints`: 8 branches, step-240000 … step-1920000;
  - `HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints`: 16 branches.
  X1 on them needs F3 in the HF path, so it waits for the N10 core results. It is planned for the 135M series
  first (8 × 0.27 GB) and is not queued yet.
- **Code:** N7's per-layer computation became `two_timescale.layer_metrics`. This is pure code motion: on random
  data it gives output identical to the previous inline code. `x2_raw` adds the X2-type lookahead on the raw target.

### D-051 N7 and N8 choices left open by the roadmap (2026-12-04 04:30)
- **N7 (two-timescale test), `tcelm.analysis.two_timescale`:**
  - Documents and coordinates: all 2,000 probe_id documents, all 512 positions, in E1's whitened PCA-256 (R4)
    coordinates. The document split is E1's probe split (train 1,200 / val 300 / test 500).
  - Layers: the attention layers 4, 8, …, 28.
  - The oracle context is the mean over the document's 512 positions; it is non-causal and used for analysis only.
  - Eigenvalue split threshold: |Im λ| ≤ 0.05 counts as "real slow", above as "complex".
  - Ridge λ is chosen by validation R² over {1e-4, 1e-3, 1e-2, 1e-1} × mean eigenvalue, as X3.
  - Lookahead uses positions t ≥ 32. The running-mean γ is chosen on val from X2's grid {0.5, 0.8, 0.9, 0.95, 0.98, 0.99}.
- **N8 (opening anchoring), `tcelm.analysis.anchoring`:**
  - Documents: 500 probe_id eval-half documents and 300 probe_ood documents, drawn with seed tag `n8/docs`.
  - Donor: for document i, the document (i + 1 + U{0, …, n − 2}) mod n of the same set, drawn from the same
    generator. It is never the document itself.
  - Perturbation: the tokens at positions 0–15 / 0–31 (opening), or 200–215 / 200–231 (equal-length control in the
    middle), are replaced by the donor's tokens at the same positions. The rest of the document is unchanged.
  - Measures at positions 300–511 against the unperturbed run:
    - cosine distance at layers 20 / 24 / 28;
    - relative change of the layer-24 R4 running mean m₅₁₁ (γ = 0.95);
    - change and absolute change of the per-token NLL.
  - Attention mass from positions 300–511 onto 0–31 is measured on the unperturbed run, per attention layer and head.
  - The opening carries both "document start" and topic information. The equal-length middle control separates
    the two only partly; the report says so.
- In N10 the same N8 runs at relative depths 0.75 / 0.86 / 1.0, with m₅₁₁ at depth 0.86.

### D-052 Spark out-of-memory crash and an unintended pilot re-run (2026-12-04, recorded 10:50)
- **05:07 CET, global OOM on the Spark:** ~112 GB was resident in other processes (multi-worker Python jobs; our
  queue runner was only waiting for memory).
  - The kernel killed the Claude desktop app first, then the rest of the desktop session. The E2 watchdog (tmux)
    and the Spark queue runner went with it.
  - The machine itself did not reboot.
- **Pilot:**
  - The pilot finished its 300 steps at ≈ 05:30. `train.stop_after_steps` counts from each process start and the
    queue entry had no stop marker, so the job runner resumed the run and trained steps 301–546.
  - A preemption stopped the VM at ≈ 06:24.
  - At 10:30 the restarted watchdog brought the VM back and the run resumed again; it was stopped at step 551. The
    pilot was then marked done by hand (`runs/e2_pilot/DONE`, `runs/_queues/e2_pilot.DONE`).
  - The pilot report uses steps ≤ 300. Cost ≈ 2.2 GPU-h instead of ≈ 1, charged to the 55 GPU-h cap.
- **Screen:** not affected. Its entries use the absolute `train.stop_at_step` with `STOPPED_AT_*` markers (as P6), and
  its branches finish with DONE.
- **Rule from now on:** short runs on the H100 use `train.stop_at_step=N` in the queue entry (or a full run to DONE),
  never `stop_after_steps`.
- **Restored at 10:30:** watchdog and queue runner restarted.
  - Memory risk on the Spark stays with the other processes. Our side is bounded by memguard and the start gate
    (D-049).

### D-053 E2 screen order deviation: run 4 unconditional before run 5 (2026-12-04 16:55; planning agent + owner)
- **Logged before run 3's decayed per-document eval exists.** Run 3 is still in its trunk at step ≈ 1,800 of 1,907;
  its decay has not started. The decision rests on the N1 dose logs only (`TASK_decisions_2026-12-04_pm.md` §1).
- **Rationale (planning agent): the manipulation check failed.**
  - λ_ref was meant to give a realized dose of 0.07. Run 3 logs a layers-group ratio of 0.23 at step 1,500 (3.3×).
  - Under the pre-registered ladder {¼, 1, 4} × λ_ref, run 5 would spend 7.8 GPU-h far above the intended dose,
    leaving 4.5 GPU-h under the cap.
  - The change does not depend on run 3's outcome. If run 3 promotes, run 4 is still the adjacent-dose check that
    the promotion rule needs.
- **Dose convention check (requested in the same decisions, §2.3), done before acting:**
  - **Group:** the 0.07 target is defined on **all backbone parameters**: λ_ref = 0.07 / 0.7355, the median per
    micro-batch of 4 sequences at `s0_2.0B_s`. The layers-group ratio at calibration was 0.9819, a layers-group
    dose of 0.0935, not 0.07.
  - **Batch:** the trainer's N1 dose uses global-batch mean gradients (256 sequences); the calibration used
    per-micro-batch ratios (4 sequences).
  - **Recomputed in the target's group:** run 3's backbone dose is 0.066 / 0.074 / 0.106 / 0.129 / 0.140 / 0.139 at
    steps 500–1,750, i.e. **2.0× the target at the end of the trunk** (not 3.3×). The layers group (0.20–0.23 at
    the end) is 2.2–2.5× its calibrated 0.0935.
  - The batch convention is still unaligned. From run 1 on the monitor also logs the per-micro-batch median ratio
    (8-sequence micro-batches, see D-055).
  - **Effect on the rationale:** the realized backbone doses of the ladder are ≈ {0.035, 0.14, 0.56}, if the ratio
    scales with λ. The intended 0.07 sits between run 4 and run 3, a factor of 2 from each; run 5 would be ≈ 8× the
    intended dose. The qualitative case for the change holds, and it is adopted as decided.
- **New order: 3 → 1 → 4 → 2 → 6 → [conditional slot].**
  - λ values, metrics, thresholds (T = 0.00110 / 0.00130), and the promotion and kill rules are unchanged.
  - Run 4 is unconditional; it replaces the gate "run 5 worse than run 3".
  - **Runs 6 and 7** use the λ of whichever of run 3 and run 4 has the lower decayed per-document `val_fwe_clean`
    bpb. If the two are within T (0.00110) of each other, they use λ_ref, as pre-registered. Run 6 is compared
    pairwise with the arm whose λ it uses.
  - **Conditional slot:** 12.3 GPU-h remain after the unconditional path (42.7 incl. the pilot), room for one run.
    The first matching rule applies:
    - (a) the better arm is run 4 and meets promotion rule 3(a): a shuffled-target control at λ_ref / 4;
    - (b) the better arm meets rules 3(a)–(b): run 7 (k = 1) at that arm's λ;
    - (c) otherwise: no run; the hours stay unspent.
  - Run 5 runs only on the owner's request. Anything beyond the cap needs approval.
  - **Analysis:** the pre-registered comparisons stay primary. One exploratory table is added: each arm's mean
    realized dose over the trunk (layers and backbone groups) beside its Δ bpb vs the baseline. Run 1's (MTP)
    realized dose is compared with both arms.

### D-054 Round-2 dose rule: realized-dose controller (2026-12-04 16:55; planning agent + owner)
- **Why:** a fixed λ does not hold its dose under co-training. Run 3's layers-group ratio drifted from 0.11 to 0.23
  over 1,000 steps (backbone group: 0.066 to 0.140).
- **Rule:** round 2 controls the realized dose directly. Details are in the dated amendment to
  `docs/prereg/E2_round2.md` (2026-12-04 16:55).
- **Logged before run 3's decayed eval exists**, together with D-053.
- **Amendment 1 to D-053 (2026-12-04 16:50; planning agent, `TASK_amendment_D053_2026-12-04.md`).** Logged before
  run 3's decayed eval exists: run 3 is at step ≈ 1,810 of its trunk.
  - **Correction:** the 3.3× compared the wrong quantities: the layers group instead of the target's backbone
    group, and global-batch gradients instead of the calibration's 4-sequence micro-batches.
    - On the backbone group with global-batch gradients, run 3 is at 2.0× the target; in the calibration's own batch
      convention the number is unknown.
    - If the dose scales with λ, the arms' global-batch backbone doses are ≈ 0.035 (run 4, 0.5×), 0.14 (run 3, 2×)
      and ≈ 0.56 (run 5, 8×). The target sits halfway between runs 3 and 4 in log terms. **The rationale "the intended
      dose sits at the ¼ arm" does not hold as written.**
  - **Resolution rule:** measure on the backbone group, λ included, one global batch split into 64 micro-batches of
    4 sequences:
    - (i) the global-batch ratio, and (ii) the median per-micro-batch ratio, at run 3's step-1,907 checkpoint with
      its co-trained heads;
    - (iii) both at `s0_2.0B_s` with calibration heads, giving k_cal = global ratio / median micro-batch ratio.
    - Where: on the Spark if it fits the memory rule, else on the H100 between run 3's eval and run 1's start (only if
      that delays run 1 by ≤ 15 min). It must be done before run 1 finishes (≈ 03:00 Sat).
    - **If run 3's dose from (ii) is > 0.14:** the deviation is kept, with the measured numbers as its rationale.
    - **If it is ≤ 0.14, or not measured in time:** the deviation is withdrawn and the pre-registered order returns
      (3, 1, 5, 2, [gate] 4, 6, [gate] 7; λ_ref for runs 6 and 7). The run 6 / 7 λ rule and the slot rules lapse
      with it.
    - The outcome is logged as Amendment 2 with numbers (i)–(iii).
  - **Reporting:**
    - the realized-dose table has the backbone group in both batch conventions as its main column, and the layers
      group as secondary;
    - MTP: run 1's and run 3's realized doses are compared on the layers group (the group of the MTP match), in the
      same batch convention, flagged if > 1.5× apart;
    - **standing rule:** every dose number names its parameter group, its batch convention (per micro-batch of n
      sequences, or global batch) and whether λ is included.
  - **Round-2 controller (D-054):**
    - backbone group, global-batch measurement;
    - target D* = 0.07 × k_cal;
    - the median per-micro-batch ratio logged alongside;
    - in-run flag band [0.7 D*, 1.4 D*].

### D-055 Monitor additions from run 1 on (2026-12-04 17:00; decisions 2026-12-04 pm §2)
- On dose steps (every monitor step, every 250 in the screen), all on global-batch mean gradients, λ included, per
  group (embedding, layers, other, backbone), logged next to the existing ratio:
  - |∇aux| and |∇CE| separately;
  - cos(∇aux, ∇CE).
- **Per-micro-batch convention:** the median per-micro-batch ratio, from the trainer's own 8-sequence micro-batches.
  For each micro-batch, `.grad` is saved before its backward, and aux = that micro-batch's `autograd.grad`. This is
  close to, but not the same as, the calibration's 4 sequences, so the exact conventions come from the D-053 Amendment
  1 measurement.
- **All read-only:** `.grad` is never modified. The bit-identity / identical-trajectory test is extended to the new
  keys.
- **Cost:** on dose steps only, one extra FP32 copy of the gradients (≈ 1.9 GB) and ≈ 0.5 s.
- Run 3's trunk ran without these keys. Its decay branch and every later run log them once the code is synced.

### D-056 Watchdog, Spark queue and stop alert as systemd user services (2026-12-04 16:50; decisions 2026-12-04 pm §6)
- **Services** (`~/.config/systemd/user/`, copies in `cloud/systemd/`; lingering enabled with `loginctl enable-linger`,
  so they survive the desktop session):
  - `tcelm-watchdog-e2`: the H100 watchdog; replaces the tmux session.
  - `tcelm-spark-queue`: the Spark queue runner; replaces the nohup process. It was swapped with a STOP between jobs.
  - `tcelm-vm-alert`: writes `cloud/nebius/state/alerts.log` plus a desktop notification when the H100 VM has been
    STOPPED for > 15 min with its queue unfinished. The agent session watches that log and notifies the owner.
- **OOM scores:**
  - `OOMScoreAdjust=-900` is not possible without root. The user manager runs at +100, and an unprivileged process
    can only raise its score. So the services run at +100, the floor, and the runner starts analysis jobs at +300
    (`choom`). The kernel then kills analysis jobs before the services.
  - With +100, a small service can still be chosen before a large process at 0. -900 needs the owner to add a root
    drop-in for `user@1000.service` (`[Service] OOMScoreAdjust=-900`); the runner already raises its jobs to +300.
- **Amendment 2 to D-053 (2026-12-04 17:23): measured, deviation WITHDRAWN.** Logged before run 3's decayed eval
  exists: its decay branch is at step ≈ 2,030 of 2,384.
  - **Measurements:** backbone group, λ included, one global batch split into 64 micro-batches of 4 sequences
    (`scripts/e2_lambda_calibration.py`; files `reports/e2_lambda_calibration/*_dose64.json`, `*_kcal64.json`):

    | Measurement | Checkpoint, data | Global batch (256) | Median per 4-seq micro-batch | Global ÷ median |
    |---|---|---|---|---|
    | (i), (ii) run 3 | step 1,907 with its co-trained heads and μ; the batch of step 1,908 | **0.152** | **0.054** (10–90%: 0.050–0.066) | 2.79 |
    | (iii) calibration point | `s0_2.0B_s` with calibration heads (400 steps), λ = λ_ref | 0.116 | 0.074 | **k_cal = 1.57** |

    - Layers group: run 3 at 0.216 (global) / 0.069 (median per micro-batch).
    - Run 3's global value agrees with the trainer's N1 log (0.139 at step 1,750, global, backbone, λ included).
  - **Decision (the Amendment 1 rule):** run 3's dose in the calibration's convention (ii) is 0.054 ≤ 0.14.
    - The deviation is withdrawn and the **pre-registered order stands**: 3, 1, 5, 2, [gate] 4, 6, [gate] 7, with
      λ_ref for runs 6 and 7. The run 6 / 7 λ rule and the conditional-slot rules lapse.
    - The H100 queue never left the pre-registered order (`configs/queues/e2_screen.queue`), so nothing changes on
      the VM. `configs/queues/e2_screen_d053.queue` stays in the repo as the record of the withdrawn order.
  - **Reading:**
    - In the calibration's convention, run 3's dose is 0.78× the target, not above it.
    - The high global-batch number is a batch-convention effect: global ÷ median is 2.79 in run 3 vs 1.57 at the
      calibration point. Over the global batch the CE gradient's noise averages out while the aux gradient stays
      coherent, so the global ratio grows as CE's per-micro-batch noise dominates. The within-run drift of the
      global dose (D-054) reflects this.
  - **Gradient conflict (decisions §2.5, optional item, done here):** cos(∇aux, ∇CE) on the global batch is
    **−0.24** for run 3 at step 1,907, vs −0.07 at the calibration point. The aux gradient points partly against CE.
  - **Round 2:** D* = 0.07 × k_cal = **0.110** (global batch, backbone, λ included); flag band [0.077, 0.154].

### D-057 Single-seed screening policy and the H-run plan (2026-12-04 17:55; owner + planning agent, master plan v2)
- **Owner decision (17:33):**
  - Arms are screened with one d2.5B run each (seed 0) against the 5-seed baseline mean (T = 0.00110 / 0.00130).
  - Verdicts: candidate / negative / neutral (/ efficiency candidate for A-3).
  - Seeds 1–2 and controls run only for candidates; promotion needs the 3-seed rule.
  - Full text: the owner deviation of 17:55 in `docs/prereg/E2_screen.md`; `TASK_master_plan_2026-12-04_v2.md`.
- **Logged before run 3's decayed eval exists**, as the plan requires. Run 1 is not launched.
- **H100 plan:**
  - committed: H1 (run 3), H2 (run 4, or run 3's replication first if H1 is a candidate), H3 (R2-A), H4 (A-1
    context register), H5 (A-3 conv mixer in layers 1–3, iso-parameter), H6 (A-2 protected slow DeltaNet heads);
  - conditional: H7 (replication, ≤ 31 GPU-h), H8 (10B confirmation), H9 (E2-PC), H10 (E5), H11 / H12.
- **Approvals (settled by the planning agent on the owner's delegation):**
  - H2 and H3 inside the E2 cap.
  - H4–H6 (≈ 24 GPU-h); `docs/prereg/A_track.md` must be committed before H4 launches.
  - H7 pre-approved for the first candidate in any track (notify the owner at launch).
  - H8 pre-approved for the first promoted arm (notify the owner before launch).
  - H9 and H10 not yet approved.
  - R1 reader: A 2 h, B 3 h plus 50 forward passes.
  - Round-2 controller: the ratio-smoothing variant is adopted.
  - OOM setup kept as is.
- **Budget:** ≈ 39 GPU-h committed, up to ≈ 97 GPU-h with one replication and one 10B confirmation.
  - If nothing runs when an H run ends, the VM stops rather than idling.

### D-058 Exports of modules outside the HF layout, and a benchmark path through our model code (2026-12-04 19:40)
- **Found while preparing H4:**
  - The HF export loaded our state dict strictly into `Qwen3_5ForCausalLM`. A model with the A-1 register would fail
    to export at the end of training.
  - MTP-head weights were filtered out and never saved. Our loader then rejected an MTP export (missing `mtp.*`), so
    the MTP control's (run 1) eval would have failed had it run.
  - The benchmarks load the export with lm-eval's HF class, which would silently drop any module HF does not know.
- **Fix:**
  - Modules outside the Qwen3.5 layout (`mtp.*`, `ctx_register.*`) are saved to `tcelm_extra.safetensors` next to
    the HF weights, and `tcelm.eval.run.load_model` restores them (round-trip test).
  - `tcelm_export.json` records `hf_complete`: false when such a module changes the next-token forward (the register;
    later the H5 / H6 changes).
  - For those exports `scripts/eval_h100.sh` runs the same 8 lm-eval tasks through `bench-internal`: lm-eval's HFLM
    handles requests, encoding, batching and scoring, and only the forward pass is our model code.
- **Validation (queued on the Spark):** HF vs internal on baseline seed 0's 2.5B export, 200 items per task. Pass if
  every task agrees within 3 items (0.015).
- Exports made before this change have no `hf_complete` key and keep the HF path. Run 4's export comes from the VM's
  17:51 code.

### D-059 H5 (A-3 conv mixer) dropped (2026-12-04 evening; owner)
- **Pre-check S-b failed at 10B:** the layers 1–3 memory ablation costs 0.27× the control, against a limit of 0.2. It
  passed at 2.5B (0.07×).
- **Owner's decision:** keep H5 dropped, as the pre-registered rule says. Its ≈ 7.8 GPU-h are not spent.
- **The finding stands as a result:** early-layer memory use grows with training, ×3.6 from 2.5B to 10B tokens.
- **Validation result (2026-12-04 20:10):** the internal path did not meet the pre-set tolerance.
  - With BF16 logits (as the HF path; lm-eval's log_softmax runs in the logits' dtype), on the first 200 items per
    task of baseline seed 0's 2.5B export: 6 of 8 tasks agree within 1 item, LAMBADA within 2, and WinoGrande
    differs by +4 (0.020; a near-tie task).
  - With FP32 logits it was +5.
  - The remaining difference is kernel numerics (our model code vs HF's Qwen3.5), not a request-handling difference.
- **Consequence:** the tolerance is not relaxed after the fact. A-track arms' benchmarks (internal path) are compared
  with the **five baseline seeds' benchmarks recomputed on the same internal path** (queued on the Spark, full task
  sets), never with the HF-path numbers.

### D-060 Service-account profile is the kit's default CLI profile (owner, 2026-12-04 23:25)
- **Trigger:** the owner's federated login (their personal profile, the CLI default) expired at ≈ 21:50, and ad-hoc kit calls from
  the agent session (`prep.sh sync-code`, `gpu_vm.sh set-queue`) hung in `wait_ssh` on the VM state query.
- The E2 watchdog and the VM-stop alert were not affected: both already export `NEB_PROFILE=tcelm-sa` (D-039).
- **Decision (owner):** `cloud/nebius/config.env` (not in git) now sets `NEB_PROFILE="${NEB_PROFILE:-tcelm-sa}"`, so
  every kit call uses the service account `cl-tcelm-a` (non-expiring key; tenant editors group) unless a call sets
  `NEB_PROFILE=<personal profile>`.
- **Verified:** `vm_state` and `gpu_vm.sh status` read `tcelm-a` as RUNNING through the default config.
- **Same evening:**
  - The code sync ran over SSH with the cached IP.
  - H4 was added to the H100 queue (`set-queue` with the service account).
  - Run 4 stopped at step 1,383 and resumed there (resume check: LR, data position and optimizer match).

### D-058 follow-up: baseline benchmarks on the internal path (2026-12-05 03:50)
- **Data:** all five baseline seeds at d2.5B, full task sets, internal path (`reports/eval/s<k>/internal/bench_2p5B.json`).
- **Agreement with the HF path:**
  - per-task 5-seed mean differences are −0.0012 … +0.0021 (WinoGrande +0.0021, OpenBookQA and SciQ −0.0012);
  - the 8-task mean is 0.4624 ± 0.0040 internal vs 0.4626 ± 0.0038 HF.
- **Reading:** on full sets the two paths agree within a fraction of one seed SD. The 200-item validation's +4
  WinoGrande items were mostly near-tie flips on a small subset.
- **Use:** A-track arms are compared with these internal-path numbers, as D-058 says.

### D-061 A1 report (N7–N10): choices the roadmap leaves open (2026-12-05)
The report, its metrics and figures were drafted by a subagent from the stage outputs and checked by the agent
(`reports/A1_two_timescale.md`, `reports/A1_metrics.json`, `scripts/a1_report.py`).

- **Figures:** `reports/figures/A1_*.png`, as for E4.
- **R1 isolation:** per-head N8 attention masses and per-head X4 half-lives are not in the committed JSON, only
  per-layer summaries. They are close to the R1 reader's ground truth (attention sinks, DeltaNet heads).
- **N7(e):** measured as ridge R² (an X2-type comparison), not F3's cosine.
- **N7 models:** `s4_2.5B_d` added to the roadmap's list.
- **Decorrelation length:** the first lag at which the residual autocorrelation falls below 1/e or 0.1,
  interpolated in log₂(lag).
- **N9 additions:**
  - probe_ood summaries;
  - the far uptick split by grid point (k = 128 vs k = 256; source position = target − k).
- **N8 uncertainty:** no per-document values were stored, so no paired CIs.
  - A rough unpaired SE is used: (p97.5 − p2.5) / 3.92 / √n.
  - Future anchoring runs should store per-document values.
- **N10:** layer 0 is skipped in the N7 and X5 stages, although the roadmap lists depth 0.
- **`reports/A1_x5_summary.json`:** kept unchanged; `A1_metrics.json` supersedes it.
- **Open, for the planning agent:**
  - queue X1 on the SmolLM2 intermediate checkpoints (conditional on N10, owner decisions of 2026-12-04), or drop it;
  - N10 outputs record `dirty: true` because of an untracked calibration JSON at run time; no source under
    `src/tcelm` changed (commit 3a764bc).

### D-062 Owner answers to the 2026-12-05 handout (2026-12-05 13:15)
Source: the planning agent's answers of 2026-12-05 (owner decisions).
- **Q1, round 2:** closed (E2_round2 note of 13:15). The R2-A k_cal job was dropped before it started.
- **Q2, E2:** stopped; H9 not approved.
  - Write `reports/E2_final.md`.
  - Write EJ's baseline-dynamics verdict from the existing E1 and A1 numbers. EJ's learned-field half is dropped. CPU
    only.
- **Q3, H100:** the VM stops after H6. The only exceptions are a triggered H7 (a candidate) or a triggered
  late-bloomer extension.
- **Q4, X1:** reduced, on the Spark after E7 phase B, priority 4.
  - Model: SmolLM2-360M intermediate checkpoints.
  - Measures: last-layer μ_doc share, lookahead at k = 1, last-layer mean influence distance.
  - Question: do lookahead and influence distance grow with training tokens, or only with model size?
- **Q5, H6:** proceed after H4. The X4 "protection held" check stays required before H6's verdict is read as a test of
  the idea.
- **Q6, standing rule for any dose-controlled auxiliary target:**
  1. Calibrate the target's own λ_ref (frozen-baseline method, median per 4-sequence micro-batch, all backbone
     parameters, dose 0.07).
  2. Measure its own k_cal (256-sequence global ÷ median) at the calibration checkpoint.
  3. Set D* = 0.07 × that k_cal.
  4. Cap λ at 4 × its own λ_ref, never another target's.
  5. Run a 300-step controller check before the main run.
- **Q7, R1 reader:** waiting for the owner to start it.
- **Q8, TE shape descriptors:** frozen (A-track amendment of 12:59), descriptive. The 4-seed baseline at step 1,907
  stays.
- **Q9, benchmark no-regression flag** for later arms. It is a flag, not a gate.
  - Flag if the 8-task mean has z < −2 against the baseline seeds, or z < −1.5 with at least 7 of 8 tasks below the
    baseline mean.
  - H3 is flagged retroactively (z −1.65, 7 of 8); its verdict stays neutral. The per-task rule is kept.
- **Q10:** store per-document values in N8-type runs; parallel streams for the pre-stop fetch.
- **Late-bloomer extension for H4 and H6:** A-track amendment of 12:59. One extension is pre-approved from the H7
  reserve, with the owner notified at launch.
- **Spark sharing with the Prelude 9B study (another agent session):**
  - one GPU job at a time across both projects;
  - Prelude jobs go through this queue runner, or take its lock file;
  - start only after ≥ 45 GB has been free for 3 minutes, at OOM score +300;
  - priority: (1) H100-gating jobs, (2) E7 phase B, (3) Prelude, (4) X1-SmolLM2;
  - Prelude keeps at most 3 checkpoints on disk.

### D-063 EJ baseline verdict: choices the prereg leaves open (2026-12-05)
`reports/EJ_baseline_verdict.md` (drafted by a subagent from the existing X3 / N7 / N10 numbers; agent-checked against
`analysis_cache/e1/<model>/dynamics.json`). **Verdict: CONSERVATIVE**: 99 of 99 layer × checkpoint cells are
gradient-like, and every CI excludes the shuffled control.
- **Decision layers:** 24 (E2's layer, E1's primary) and 26 (E1's alternate). All 11 X3 layers are reported.
- **Learned-field half dropped (D-062):** §5's fallback applies, so the decision rests on the baseline object alone.
  The prereg lists that fallback for "no h = 1 head" or "screen not run"; it is applied here to the owner's drop.
- **Rule mechanics:** bands are read from the CI bounds; the interpretation rule uses the point value of ρ(A₁). No
  cell changes either way.
- **Scope:**
  - `s0_init` is reported as "mixed", by the literal rule (ρ(A₁) 0.67–0.68 with A₁ ≈ 0).
  - Seeds beyond the prereg's list are robustness checks. N10 counts as replication without band calls (no CI, no
    shuffled control).
  - D = ‖A₁‖/‖J‖ was derived as ρ(J)/ρ(A₁), which is exact; it has no CI.
- **Not computed** (would need Spark time; not queued): eigenvalue-split ranges and the N7 residual decomposition at
  layers 14, 18, 22, 26; N7 for `s1_5B_d`, `s2_5B_d`; CIs for the secondary operator statistics.

### D-064 X1 (reduced) on SmolLM2-360M intermediate checkpoints: setup and caveats (2026-12-05)
Implements D-062 Q4 (code prepared by a subagent, agent-reviewed; nothing run on the GPU yet).
- **Checkpoints:** `HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints`, Apache-2.0. Branches pinned by commit, with
  tokens = step × 1,572,864:

  | Branch | Tokens |
  |---|---|
  | step-160000 (the earliest that exists) | 0.25T |
  | step-320000 | 0.50T |
  | step-640000 | 1.01T |
  | step-1280000 | 2.01T |
  | step-1920000 | 3.02T |
  | step-2560000 (the last branch) | 4.03T |

  - `@final` is N10's final model, run through the reduced path as a consistency check.
  - ≈ 0.73 GB each, 4.4 GB in total; step-160000 is already downloaded.
- **Measures:** last layer only, on probe_ood: the μ_doc share, the k = 1 residual lookahead and the X5 mean influence
  distance, with the same documents and probes as N10. Per-document values are stored.
  - All X1 behavior is gated by `is_x1()`. N10's code path only gained device and layer substitutions that equal the
    old behavior.
  - CPU tests reproduce N10's 360M numbers: the μ_doc share is bit-identical, and the k = 1 gain agrees to 1e-7.
- **Caveats for the reading:**
  1. **The released finals are not the end of this trajectory.** Every intermediate branch uses RoPE θ 1e4 and 2,048
     positions; the finals use θ 1e5 and 8,192 positions, after a long-context stage. Trends within the checkpoints
     are clean; comparisons with the finals (and the 135M / 1.7B size references) include that stage.
  2. **X5 resolves only changes of a few tokens** with N10's 96 documents. The 360M final's mean distance is 10.8
     [7.0, 15.9] on probe_ood. The k = 1 gain is much tighter: 0.0187 [0.0180, 0.0195].
  3. That step-1920000 is the last checkpoint before the WSD decay is inferred from the paper's 20% decay, not
     published.
- **Queue:** 30 lines in the priority-4 section of `configs/queues/spark.queue`: download, then 4 stages per id, then
  the report. About 1.5 h wall clock, about 25 min of compute; each job < 10 GB.

### D-065 A-track arm measures: tooling and the H6 protection-check reading (2026-12-05, before any H6 measure)
Code: `tcelm.analysis.a_track` (stages weights, fit, attn, gate, x4) and `scripts/a_track_report.py`; drafted by a
subagent and reviewed by the agent.
- **Review:**
  - The 19 CPU tests pass.
  - W_out group norms match an independent recomputation from `tcelm_extra.safetensors`.
  - Far-mass and sink statistics match an independent naive loop to 1e-6.
  - The protection-check logic was confirmed on synthetic cases.
  - `fit` equals `core.run`'s pass 1, and the X4 stage reproduces `retention.run`'s documents, batching and pooling.
  - A crash in `scripts/e1_tables.py` on non-E1 ids in the cache was fixed.
- **H6 protection check (prereg §5), fixed now, before H6's export exists:**
  - **Primary:** each constrained head (6, 7) in each of the 21 Gated DeltaNet layers must have X4's key-side median
    half-life ≥ 64 tokens. The median is X4's own statistic: pooled over the writes at t0 ∈ {16, 64, 128}, on
    probe_id (200 documents, X4's draw). "Protection held" if all 42 heads pass; otherwise "protection failed", with
    the failing heads listed.
  - **Reported alongside:** the strict reading (the median at each t0 ≥ 64), the median of the 42 heads' medians,
    and probe_ood. If the primary and strict readings disagree, the report says so for the owner.
  - Censoring cannot flip the check: a censored write is > 383 tokens.
- **H4 measures and their comparators:**
  - X2 at layers 20–28 via N7's lookahead on residual targets, against the 5 seeds' existing `two_timescale.json`.
    The literal E1 X2 is reported against `s0_2.5B_d` only.
  - X5 (per-target influence) against `s0_2.5B_d`'s summary.
  - Attention mass at distance ≥ 128, per attention layer and including the sink key (also shown without it):
    queries t ≥ 128, the 5 seeds as comparators.
  - Gate statistics on probe documents, plus the first 2,000 documents (≤ 4,096 tokens) of `val_fwe_clean` and
    `val_web_raw` for the [512, end) bin.
  - W_out norms per half-life group (weights only).
- **R1 isolation:** committed outputs hold per-layer summaries. The exception is H6's constrained heads, which the
  protection check needs.

### D-066 Owner answers to the 2026-12-05 evening handout (20:51)
Source: the planning agent's answers (owner decisions).
- **Q1, H4:** no direct follow-up. Reading for the record:
  - the register is used but redundant;
  - the early-position gain is within noise (no bin beyond 2 SD); the gate-vs-gain pattern is unexplained, inside
    noise;
  - LAMBADA z −3.45 ≈ t −3.15 on 4 df (one-sided p ≈ 0.017). Across about 32 task × arm comparisons so far, a value
    this extreme appears by chance about 43% of the time. It is flagged, not acted on.
  - **Method change:** per-task benchmarks are reported as t on 4 df (z / √1.2) beside z, with the number of
    comparisons stated.
- **Q2, H6 protection check:** the primary reading is confirmed (A-track amendment of 20:51).
- **Q3, next H100 round:** the agent lists options after H6, with H100 cost, implementation effort and readiness:
  - (a) a triggered H7 or late-bloomer extension;
  - (b) head-start screens at ≈ 1B tokens (trunk to step 1,000 against the seed band 0.990–1.019 on
    `val_fwe_small`; above the band's upper edge earns a 2.5B confirmation): HS-2, HS-12, HS-13;
  - (c) E5 (H10), after S-e;
  - (d) a soft version of the better A-track idea (HS-14 or HS-12);
  - (e) stop.
- **New Spark/CPU jobs,** after H6's post-run jobs and before the rest of E7 phase B:
  - the HS-12 pre-check: per layer and head, the initial and final decay half-life and write-strength bias, for the 5
    seeds and Qwen3.5 if readable;
  - S-e, the E5 pre-checks (loss by frequency decile, ECE, mean final state through the unembedding vs log unigram
    frequency, rare-token embedding geometry).
- **Capacity checks C-1 and C-2:** after H4's remaining measures, ahead of E7 phase B, without delaying H6's post-run
  jobs. Rules in the A-track amendment of 20:51.
- **Q4, EJ:** the verdict stands. One line is added: conservative in whitened coordinates; layer 28 is "mixed" in raw
  coordinates. The ≈ 20 min of secondary measures run only if the Spark is idle (priority 6).
- **Q5, X1:** SmolLM2-135M's intermediate series is added at priority 4, after the 360M series, with the same
  measures and checks.
- **Q6:**
  - The R1 reader is parked if it has not started by Monday.
  - Prelude full runs are approved at priority 3, after E7 phase B; anything that gates H100 time goes first.
  - Prelude disk: keep all 15 checkpoints (273 GB), replacing the 3-checkpoint rule, on condition that ≥ 500 GB of
    disk stays free. After P6, P9 and P11, delete all but `post-anneal` and the checkpoints the report names.
- **H5:** stays dropped (D-059).
- **Budget:** H1–H4 + H6 ≈ 40 GPU-h of the ≈ 39 committed. Nothing more is committed until the next-round plan.

### D-067 Capacity checks C-1/C-2: implementation review, and a numerical note on linear_scan (2026-12-05)
- **Code:** `tcelm.analysis.capacity` and `scripts/capacity_report.py`, drafted by a subagent and reviewed by the
  agent against the A-track amendment of 2026-12-05 evening.
  - **Ablation and substitution:** the mean ablation replaces the `o_proj` input; the substitution replaces the
    attention output before the gate.
  - **GQA:** query head h uses KV head h // 4. With q = 0, the attention kernel reproduces the uniform substitution
    exactly.
  - **Speed:** a prefix cache, bitwise-equal to the full forward on CPU, with the register recomputed for conditions
    below layer 15.
  - **Readout:** the rules are implemented as written.
  - **Tests:** 20 CPU tests pass. The GPU BF16 prefix-cache test runs as its own queue job, and every C-1/C-2 job
    requires it to pass.
  - **Budget cut** (within the amendment): head-level conditions use 200 documents per set. That gives ≈ 111 min in
    total, against ≈ 158 min at 500.
  - **Extra diagnostic:** an identity condition (the unmodified suffix, stacked) measures the numerical noise floor.
  - Per-head values stay in `analysis_cache`; the committed report holds per-layer summaries (R1 isolation).
- **Numerical note (no design change):** `tcelm.e2.residual_target.linear_scan` computes the decay products in
  float32, but under autocast its `bmm` and output run in BF16.
  - So H4's register EMAs (and H3's R2-A running mean) carry ≈ 0.2–0.4% relative rounding, identically in training
    and inference.
  - The half-lives are not distorted: γ is never rounded.
  - The C-2 averages turn autocast off.

### D-068 X1 extended to SmolLM2-135M intermediate checkpoints (D-066 Q5; 2026-12-05)
Code drafted by a subagent and reviewed by the agent: additions only in `cross_model.py`; the 360M default is
unchanged; 12 CPU tests pass.
- **Repo:** `HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints`, Apache-2.0 (repository card), 8 branches, with
  tokens = step × 1,048,576.
- **Grid** (pinned by commit; 0.27 GB each, 1.35 GB in total):

  | Branch | Tokens | Matches |
  |---|---|---|
  | step-240000 | 0.25T | equals 360M step-160000 |
  | step-480000 | 0.50T | |
  | step-960000 | 1.01T | |
  | step-1440000 | 1.51T | last before the inferred decay |
  | step-1920000 | 2.01T | |
  | `@final` | released model | consistency check |

- **Regime:** every 135M branch has RoPE θ 1e4 and 2,048 positions, as the 360M branches do, with the same tokenizer.
  So the 135M vs 360M comparison at equal tokens is same-regime.
  - The clean points are 0.25T, 0.5T and 1T.
  - At 2.01T the 135M is past its (inferred) decay while the 360M is mid-stable. Both decay placements are inferred.
- **Queue:** 26 lines at priority 4, after the 360M series, with the stages gated on the 135M download. About 15 min of
  compute.

### D-069 S-e (E5 pre-checks) result (2026-12-05)
`reports/E5_precheck_Se.md` / `.json`, from `scripts/e5_precheck_se.py`. CPU only; drafted by a subagent.
Agent-checked: check 1 against the eval file (decile 0 = 4.590 nats, deciles 0–2 = 45.1% of the loss, ECE 0.0086);
check 3 recomputed from the weights (rarest decile: norm 4.58, cosine to the vocabulary mean 0.48; most frequent:
4.49 / 0.26; 85 never-seen types).
- **Where the loss is:** the rarest 30% of target mass carries 45% of the loss at 2.5B, a share unchanged at 10B.
  ECE is 0.0086 and falls to 0.0066 at 10B.
- **A unigram prior is already present:** the mean final state through the LM head correlates with E5's log p0 at
  Pearson 0.84, slope 1.11 (5 seeds, range 1.08–1.15). The slope rises to 1.18 at 10B; the untrained model gives
  0.007. A fixed β · log p0 with β ≈ 1 would add a prior the model already has.
- **Rare embeddings:** they align more with the vocabulary mean and cluster with each other. The 85 never-seen types
  are not at init: they carry a shared shift against the mean state.
- **Implication for the next round (option c, E5/H10):** a frequency prior could still change the early trajectory,
  or free the share of the final state (≈ 0.77 of its norm) the model spends on the prior. E5 should be read per
  frequency decile and by whether that share and slope drop. It is not expected to add a missing prior.

### D-070 H100 shared filesystem full at H6's eval; the queued prune run early (2026-12-06 02:10)
- **What happened:**
  - At 02:09 the VM's shared filesystem (`tcelm`, 256 GB) reached 100%. The job service failed as it started
    `eval_a2_slow_heads` ("No space left on device").
  - H6's training had finished, and its export had already been written and fetched (sha256-verified).
- **Fix** (the agent; the owner was not reachable at 02:10, and the VM sat idle):
  - The queue's own next deletion, `prune_a2_slow_heads` (`scripts/p6_prune.sh a2_slow_heads a2_slow_heads_d2p5B`),
    was run a few minutes ahead of its slot.
  - It deleted only H6's 6 rolling, non-milestone checkpoints (trunk 1738 / 1750 / 1869; decay 2239 / 2250 / 2370),
    exactly what the queue would have deleted right after the eval.
  - The milestones are kept: trunk 1907 (for a possible late-bloomer extension) and the final 2384.
  - No other data was touched. Free space is now 32 GB; the job service was restarted at 02:12 and the eval is running.
- **For the owner:** the shared filesystem is near capacity (225 of 256 GB used). The largest items are:
  - `baseline_s0` 31 GB;
  - `e2_pilot` 17 GB (never pruned: its rolling checkpoints 512 / 546 / 551);
  - the baseline seeds' trunks and branches, 6–11 GB each;
  - the arms' kept milestones, ≈ 6 GB each.

  Any further H100 run needs either a cleanup decision (e.g. the pilot's checkpoints) or a larger filesystem.

### D-071 Owner answers to the post-H6 handout (2026-12-06 02:53)
Source: the planning agent's answers of 2026-12-06 (owner decisions).
- **D1: next H100 round,** two head-start screens, one at a time:
  - **S1 (HS-2):** a trainable output bias initialized to log p0, add-one smoothed and mean-centred;
  - **S2 (HS-13):** mimetic attention initialization in the 7 attention layers.
  - **Protocol:** seed 0, trunk to step 1,000, no decay, keeping the step-1,000 checkpoint. A screen qualifies if its
    TE on `val_fwe_small` at step 1,000 is > 1.019 (the seed band's upper edge).
  - The first qualifying screen continues from step 1,000 to d2.5B (≈ 5 GPU-h; pre-approved; the owner is notified at
    launch).
  - **Budget:** ≈ 6.1 GPU-h committed, ≤ 11 with the continuation. Nothing else is approved for the H100.
- **D2: disk.** Delete `e2_pilot`'s 3 rolling checkpoints (17 GB), after confirming by sha256 that the Spark holds a
  copy of every export and that no run log refers to the files. Keep every milestone of the seeds and the arms.
- **D3: A-1 (context register) closed at this scale.** The register is used but redundant; C-1 mixed (a shift, not
  freed capacity); C-2 found no averaging layer. Backlog: long context, capacity-starved regimes.
- **D4: A-2 (protected slow heads) closed at this scale, with no redesign.** It was not validly tested (protection
  failed in 16 of 42 heads). Two findings stand:
  - (i) overwriting, not decay, limits DeltaNet memory;
  - (ii) partial protection cost bpb (+0.0023, TE ≈ 0.958), and β hit its cap.
  - Backlog: long context (32k).
- **D5: R1.** The Monday rule stands. If the owner wants R1 earlier, the Spark queue pauses for 3 h at a named time and
  the reader takes the shared GPU lock.
- **D6:** test the service account's VM start before S1. If it fails, report it; the owner can start the VM.
- **D7:** after the E7 phase B report, write the consolidated `reports/TCELM_results_2026-12.md` (CPU, low priority).
- **HS-12 parked** (both forms): at 2.5B the decay timescales are mostly set by initialization; recorded in the
  head-start list. HS-14 is dropped; E5's full screen is not in this round.

### D-072 Head-start round started: VM start test, export check, S1 launched (2026-12-06 03:29)
- **D6, VM start through the service account:** passed. `gpu_vm.sh start tcelm-a` with profile tcelm-sa returned
  RUNNING in 32 s (03:08). Its stop rights were already verified (02:41).
- **D2, export check** (`scripts/vm_export_check.sh`; `reports/ops/vm_export_check_2026-12-06_0309.txt`):
  - 139 of 163 export files on the VM were identical on the Spark. The 4 LR-sweep exports were missing here; they were
    fetched and verified (03:36), so all 163 now match.
  - The pilot's 3 checkpoints (512, 546, 551; rolling, 5.5 GB each) are named only in the pilot's own two logs (its
    saves, stops and its own resume). Nothing else refers to them.
  - Deletion held for the owner's word on that reading. Not blocking: S1's peak (≈ 23 GB) fits in the 32 GB free.
- **S1 smoke** (Spark, 100 steps): pass.
  - Finite losses, 7.85 → 6.53. The first loss sits at the unigram level, against ≈ 10.8 for a uniform output.
  - The bias moved by 3.8 in L2 from its init (L2 355; correlation with the init 0.99997).
  - The export reloads with cosine 0.99999.
- **S1 launched** at 03:28:57 (queue `headstart_s1`, commit 65c3bac, clean tree, ≈ 100k tok/s). Step 1,000 is due
  ≈ 06:25. The watchdog fetches the run (`e2_fetch.sh --final`, which now covers `runs/hs_*` and computes the TE
  decision) and then stops the VM.
- **Sync incident, fixed before launch:** the first code sync carried the S2 work in progress (uncommitted edits to
  `config.py` / `model.py` and new S2 files). Fixed by restoring the committed versions of both files on the VM and
  removing the S2 files; the VM's `git status` was then clean at 65c3bac, and the run records `dirty: false`.
  - Rule from now on: sync only from a clean tree. While a background agent is editing, restore or exclude its files.

### D-073 S1 (HS-2) screen: does not qualify; S2 waits for the owner's choice of variant (2026-12-06 06:55)
- **S1 verdict:** TE on `val_fwe_small` at step 1,000 is 0.979, against the rule's > 1.019; the seeds' band is
  [0.990, 1.019]. **Does not qualify;** nothing follows, and the pre-approved continuation is unused. Details in
  `reports/headstart/notes.md`.
  - The head start lasts ≈ 75 steps. A bump during warmup peaks at step ≈ 105; from step 750 on, S1 is slightly behind
    every seed.
  - **Fingerprint:** the bias keeps the prior, and the state drops it (state slope 0.02 against 1.02). The
    mean-direction share is 0.571 against 0.661.
- **H100 use:** the VM ran 03:08–06:40 (≈ 3.5 GPU-h, of ≈ 6.1 committed). It is stopped.
- **S2:** the construction as specified fails the 2% step-0 check on the GPU (gradient norm +7.2%). Passing variants:
  - QK only: −1.6%;
  - the full structure at up to 41% of the baseline's attention output size: +1.4%.
  - Not launched until the owner chooses (recommendation: D at o_scale 0.27).
- **Pilot checkpoints:** still held for the owner's word (D-072).

### D-074 Owner answers to the 13:15 handout (2026-12-06 13:45)
Source: the planning agent's answers of 2026-12-06 pm (owner decisions).
- **Q1 S2 variant:** **A**, the construction as specified, with the 2% gradient-norm rule waived for the VO half, plus
  an abort rule. B is the fallback if the owner keeps the rule as written. Not D, which confounds scale with
  structure. Recorded as an owner amendment in `docs/prereg/headstart_screens.md` (13:50).
- **Q2:** the extra ≈ 0.6 GPU-h for S2 is approved. The round's cap of ≈ 11 is unchanged.
- **Q3 disk:** (a) delete the pilot's 3 rolling checkpoints now. Use (b), `ckpt_keep 2`, only if S2 qualifies and
  continues.
- **Q4:** no 2.5B test of S1's cost.
- **Q5:** E7 is closed, and its guidance goes to E8. E8 stays parked, because its trigger (G6 passes) was not met.
  Wording: the energy head is a good detector of model-generated text (own samples 0.65 against log p's 0.43; the
  held-out generator 0.71 against 0.58), not a consistency checker (swaps 0.78 against 0.94), with no reranking gain.
- **Q6:** leave the Spark free. Run H6's paired X5 only if the Spark is idle for a long time.
- **Q7:** R1 parks on Monday unless the owner starts it before then (condition A from the desktop app; the reader
  takes the shared GPU lock, and the S2 smoke waits for it or goes first).
- **Q8:** the planner reviews the D7 draft when the owner forwards it. Until then the draft stays as it is, except the
  two additions requested in the same answers (the machine-text-detector wording, and the C-1 caution).
- **Q9:** S1's attention fingerprint stays descriptive.
- **Standing rules added:**
  - compare checkpoints within the same LR phase (X1);
  - with 5 seeds, a sixth model falls outside their [min, max] about one time in three per layer by chance, so treat
    single-layer exceedances as weak evidence.
- **After S2's verdict:** a short handout. If S2 does not qualify, the TCELM intervention program at this scale is
  complete, and the handout lists, without costing them, the backlog directions (long context, capacity-starved
  regimes, initialization timescales).

### D-075 S2 launched (option A), pilot checkpoints deleted (2026-12-06 13:38)
- **S2 smoke** (Spark, 100 steps, option A): pass. Finite losses 11.01 → 6.71; the export reloads with cosine 0.99999
  (`hf_complete: true`: the mimetic init adds no module).
- **VM started** through the service account at 13:36 (≈ 60 s).
- **Pilot checkpoints deleted** (D-074 Q3a): `runs/e2_pilot/checkpoints/step_000512`, `step_000546` and
  `step_000551`, all rolling and 5.5 GB each, re-checked just before deletion. The shared filesystem went from 25 GB to
  42 GB free.
- **Code synced from a clean tree.** The VM's `git status` is clean at af63fd2.
- **S2 launched** at 13:38 (queue `headstart_s2`); the run records `dirty: false`. Step 1 loss 11.011, ≈ 104k tok/s;
  step 1,000 is due ≈ 16:30.
- **Watching the run:** the watchdog (fetch, then stop) and the abort watcher (`tcelm-hs-abort-s2` user unit, log
  `runs/_logs/hs_abort_s2.log`).

### D-076 S2 (HS-13) screen: does not qualify; head-start round complete (2026-12-06 16:55)
- **S2 verdict:** TE on `val_fwe_small` at step 1,000 is 1.003, against the rule's > 1.019 (band [0.990, 1.019]); the
  shape is "inside the band, flat". **Does not qualify;** nothing follows. No abort: the largest excess over the seeds'
  maximum was +0.047 nats. Details in `reports/headstart/notes.md`.
- **The step-0 gradient excess left no trace.** On the full batch, S2's gradient norm was *below* seed 0's for the first
  ≈ 100 steps (step 1: 4.16 against 4.93), and the update ratios by group stayed close to the seeds' range (small exceedances both ways). The
  8-sequence step-0 check (+7.2%) did not predict the full-batch sign.
- **Fingerprint:** S2's induction heads are at layers 16, 20 and 24, against seed 0's 12 and 16. Both screens lost seed
  0's layer-12 head, so its placement is fragile (descriptive).
- **H100:** the VM ran 13:36–16:42 (≈ 3.1 GPU-h). The round totals ≈ 6.6 of ≈ 6.7 approved. The VM is stopped.
- **The head-start round is complete:** S1 does not qualify (a small cost); S2 does not qualify (neutral). No
  continuation was used.
- **Per the planner's answers (§4),** the TCELM intervention program at this scale is complete:
  - E2: three arms;
  - A-track: H4 and H6 (H5 not run);
  - head starts: S1 and S2.

  A short closing handout lists the backlog directions without costing them.

### D-077 swe_llm integration starts; owner: DiVA and SAG allowed, results only on GitHub; backward compatibility (2026-12-07)
- **Brief:** the planner's `TASK_tcelm_swe_integration.md` and its addendum of 2026-12-07 (the release `swe-data-v1` is
  out). The owner decision of 2026-12-06 stands: the swe_llm models are trained, evaluated and analysed in this
  repository, from branch `swe`.
- **Owner (2026-12-07):**
  - DiVA and SAG may be used, as long as only results are published on GitHub, never data or weights. This confirms
    D-047 in swe_llm (SAG on the private cloud filesystem).
  - Every patch must stay backward compatible with the TCELM experiments done so far.
- **How compatibility is enforced:**
  - every swe option is off by default;
  - `scripts/compat_check.py` runs every TCELM experiment line's own config with the old code (d33a87e) and the new
    code for 4 deterministic steps and compares every logged value, then re-exports real exports and compares the
    packed, docval and both benchmark paths (`reports/swe/compat_*.json`).
- **`TASK_answers_2026-12-06_eve.md` was not received.** The wrap-up items the addendum names (the storage report and
  `docs/methods_for_swe_llm.md`) were written from their titles.

### D-078 Storage inventory and upload throughput; storage recommendation (2026-12-07 10:15–10:37; owner approved the VM start)
- **VM:** `tcelm-a` up 10:15–10:37 (≈ 0.37 h) for the read-only inventory and the upload test; stopped afterwards.
- **Inventory** (`reports/ops/vm_storage_2026-12-07_1016.txt`):
  - `tcelm-fs` has 35 GiB free of 256. 160 GiB of it is 30 checkpoints: 12 from closed arms (≈ 65 GiB) and 18
    baseline milestones (≈ 96 GiB).
  - The VM's boot disk is 200 GiB, not 100 as `config.env` says, with 172 GiB free.
- **Upload Spark → VM:** 11.07 MB/s with 1 ssh stream and 11.07 MB/s with 4 streams, so the link is saturated. A
  10B stream takes ≈ 1.1 h and the bundle 0.74 h. The shared filesystem writes at 546 MB/s.
- **Recommendation to the owner** (`reports/ops/storage_report_2026-12-07.md`):
  - swe training data on the boot disk;
  - delete the closed arms' 12 checkpoints (needs approval) so the runs fit on `tcelm-fs`;
  - no filesystem growth for Stages 1–2;
  - upload packed streams instead of packing in the cloud, so no CPU VM is needed.

### D-079 Storage plan approved; 12 closed-arm checkpoints deleted; upload started (2026-12-07 10:46–; owner: "Approve all")
- **Owner approved the storage report's plan:**
  - the swe data goes on the VM's boot disk (`/home/tcelm/swe_llm`, read as `data/swe`);
  - the closed arms' 12 checkpoints are deleted;
  - no filesystem growth;
  - packed streams are uploaded, not packed in the cloud.
- **Export check before deleting** (`reports/ops/vm_export_check_2026-12-07_1047.txt`):
  - All 176 VM exports are byte-identical on the Spark.
  - Each checkpoint is referenced only historically: its own arm's run logs, its decay branch's resolved config (the
    resume lineage), finished queue files, and two finished Spark jobs that read the Spark's own copy of run 3's
    trunk (kept).
- **Deleted** (`reports/ops/vm_delete_closed_arms_2026-12-07.txt`, 65 GiB in total):
  - H4 `a1_ctx_register` and H6 `a2_slow_heads`: steps 1,907 and 2,384;
  - H3 `e2_h3_r2a_ctrl`, H1 `e2_r3_main_lref` and H2 `e2_r4_main_low`: steps 1,907 and 2,384;
  - S1 `hs_s1_output_bias` and S2 `hs_s2_mimetic`: step 1,000.
  - `tcelm-fs` went from 35 to 100 GiB free.
- **Kept:** the baseline seeds' 18 milestones, all exports, and `runs/_preflight`.
- **Upload started** 10:47: the swe_llm repo at `swe-data-v1` (commit bf4ba53), B's lexicons (sha256 OK), eval sets
  A_128k / B_128k, then stream A_128k/10B; `sha256sum -c` before use.

### D-080 swe Stage 1 launched (2026-12-07 12:34; pre-approved by the owner, addendum §3)
- **Conditions met:**
  - integration §1's regression: training identical on 20 TCELM configs; exports byte-identical; the GPU tests pass,
    T8 after the test fix;
  - the smokes pass: 4 Spark smokes, and the H100 throughput runs on A;
  - the regression's TCELM eval-path comparisons rerun on the Spark in parallel (`swe_compat_final`).
- **Queue `swe_stage1`** (`docs/prereg/swe_stage1.md`): A s0 → throughput on B128 / B64 → B s0 → A s1 → A s2. Each
  run is a trunk to 0.8 × s25, then a decay branch to s25, then eval, then prune.
- **Run conditions:**
  - code b388e12 / 7384391, synced from a clean tree; the run records `dirty: false`;
  - streams on the boot disk, sha256-verified (A); B uploading;
  - the watchdog runs: final fetch, then stop when the queue is done.
- **Measured** 0.5B @ 128k: 91,150 tokens/s. Stage 1 ≈ 33 GPU-h, ending ≈ 2026-12-08 21:30
  (`reports/swe/stage_plan_costed.md`).

### D-081 Planner's answers to the swe handout (2026-12-07 15:40; owner, `TASK_answers_2026-12-07_swe.md`)
- **Q1 threshold** (prereg amendment 1, committed before any decayed Stage-1 eval):
  - T_S = max(2 × SD of A's 3 seeds, 0.0011 bpb) per primary metric; the floored verdict decides;
  - A's SD and the unfloored verdict are reported.
  - **Correction of the handout and the methods note:** max(2 × SD, range) equals 2 × SD for n = 3, because the range
    is at most 2 × SD (ddof 1), so the TCELM rule was not stricter.
- **Q2 benchmarks:** the HF path with float32 sums is the swe default; comparisons stay within that path. TCELM is
  unchanged.
- **Q3:** HS-1 per language, HS-8 and HS-9 stay ideas until after Stage 2.
- **Q4:** Stage 3 storage is decided with Stage 3: prune the losing Stage-2 trunks first.
- **New, approved within Stage 1:** the equal-compute control.
  - A s0's trunk continued to step 2,099, then decayed to 2,624, ≈ 2.3 GPU-h, appended to `swe_stage1`; Stage 1 ≈ 35
    GPU-h.
  - Applied with one `set-queue`, which restarts the job service; the running trunk resumes from its stop checkpoint.
- **TCELM wrap-up** (§6): the results report, a reports index, the checklist rules, and the tag
  `tcelm-interventions-2026-12` on `e0-baseline`.

### D-082 H100 disk: the throughput checkpoints move to the Spark, and the Stage-1 trunks are pruned early (2026-12-08 11:45; owner)
- **Found (11:32):** `tcelm-fs` had 18 GiB free of 256.
  - A s1's decay branch needed ≈ 33 GiB more: the trunk milestone, up to 4 rolling decay checkpoints at the 20-min
    cadence, and the final checkpoint with its export.
  - The queue deletes the trunk's 3 rolling checkpoints only after the eval.
  - Without action the branch would have failed with a full disk around 12:45, and A s2 and the control the same way.
- **Owner, for the four throughput runs' step-50 checkpoints** (`swe_tput_{a128_0p5b,a128_1b,b128_0p5b,b64_0p5b}`,
  31 GiB): "download to spark and delete from VM".
  - Each file is fetched with sha256 verification into `runs/<run>/checkpoints/step_000050/` on the Spark.
  - A run's checkpoint is deleted on the VM only when all its files match.
- **Early trunk prune** (proposed with the fix):
  - `scripts/p6_prune.sh` runs on each Stage-1 trunk (A s1, A s2, the control) as soon as its stop marker exists,
    instead of after the eval.
  - It is the same deletion of rolling checkpoints; milestones are kept.
  - It runs from a watcher on the VM (`/home/tcelm/early_prune.sh`), with no queue change and no restart.
- **Expected:** ≈ 54 GiB free before A s2, ≈ 27 GiB at the end of Stage 1.
- **Stage 2** (≈ 80 GiB) needs a storage decision: `reports/planner_report_2026-12-08.md` §C item 5.
- **Outcome (12:25):**
  - All four checkpoints are on the Spark, every file matching by sha256, and are deleted on the VM.
  - A s1's trunk was pruned at 12:10, keeping step 1,891.
  - `tcelm-fs` has 66 GiB free during A s1's decay branch, against a peak need of ≈ 26 GiB.
  - The watcher waits for A s2's trunk next.

### D-083 Planner's answers to the 12:00 report (2026-12-08 12:45; owner, `TASK_answers_2026-12-08_noon.md`)
- **Kernel line closed** (≈ 6.8 Spark-hours).
  - K-1′'s record takes two added sentences: 13 of 14 trained model-layers are within "shallow" at matched γ, and the
    cross-γ comparison came from the planner's design.
  - Two checklist clauses: a ratio bound needs a reference ≥ 0.001 and ≥ 4 × its seed SD; families with separately
    chosen hyperparameters are compared at matched values.
  - 4a falsifies the "final step = unigram prior" hypothesis at 1B.
  - Two follow-ups, descriptive, Spark idle time only:
    - F1: the final step before and after the decay, on checkpoints or exports already on the Spark;
    - F2: a provenance check on the shared 17 → 23 dip, then `k3m` on up to two E2-arm exports.
- **Stage 1:** the protocol is unchanged. Prereg amendment 2 (06392d4) was committed before any A s1 benchmark output.
  - Label-word tasks (argumentation, DaLAJ, ScaLA, SweNLI, SweRec, SweWiC) are gated at k = 5 only.
  - The no-regression rule is replaced by the pooled-noise rule (z < −3, 34 cells), with its false-alarm rate simulated
    from A's spread after A s2.
  - Per-item benchmark outputs from A s1 on.
  - swe_blimp: descriptive in Stage 1, gated from Stage 2.
- **The control runs as queued.**
  - The planner's "A-replay" (same documents, same steps) needs a restart of the VM's job service to change the
    control's queue lines. That breaks the planner's "without touching the running queue" condition.
  - It is reported as the proxy for "how much of B's gain is extra updates".
- **[owner] Stage 3 selection:** on the registered verdict at equal documents. GPU cost is reported, never decides.
  - If the control matches B within T, the report flags it and the owner decides whether B goes on.
  - Stage 3's runs are defined in documents.
- **[owner] Storage:** (a) and (b) are approved: final decayed checkpoints, and the trunks Stage 3 will not continue,
  move to the Spark with sha256 verification before deletion on the VM.
  - The order: A s0's and B s0's finals now; A s1's final and trunk after its eval; then A s2's; the control's trunk
    after Stage 1.
  - **Standing approval for Stage 2:** those two kinds of file move after eval without file-by-file approval, each with
    a `DECISIONS.md` line. Anything else still needs the owner.
  - (c), growing `tcelm-fs`: not now.
- **[owner] Stage 2:**
  - The order is as in the costed plan, with no per-arm equal-compute controls (B64 included).
  - Conditional pre-approval: Stage 2 (≈ 35 GPU-h) may start right after the control's docval eval, if B is a
    candidate or neutral at equal documents and storage has room.
  - Otherwise stop the instance (keep the disk) and wait for review. That applies if B is negative, or any Stage-1
    check fails (export reload, tokenizer checks, the control's data parity).
- **Moves under D-083's storage approval** (each file sha256-verified on the Spark before the VM copy was deleted):
  - 12:45: `runs/swe_A128_s0_d25/checkpoints/step_002364` (final decayed, 6.7 GB) → Spark;
  - 12:55: `runs/swe_B128_s0_d25/checkpoints/step_002624` (final decayed, 6.7 GB) → Spark;
  - `tcelm-fs` has 60 GiB free, with A s1's decay branch writing.
  - 14:13: `runs/swe_A128_s1_d25/checkpoints/step_002364` (final decayed) → Spark;
  - 14:23: `runs/swe_A128_s1/checkpoints/step_001891` (trunk milestone; Stage 3 does not continue A s1) → Spark;
  - `tcelm-fs` has 78 GiB free, with A s2's trunk writing.

### D-084 Planner's answers to the 17:45 report (2026-12-08 18:10; owner, `TASK_answers_2026-12-08_eve.md`)
- **Accepted by the planner:** the kernel close-out, F1, F2, the verdict arithmetic, the proxy control, amendment 2,
  the per-item outputs, the minimal-pair work, the paired documents and the undertrained-token analysis.
  - Records added: F1's line in `TCELM_results` §5.1; H1's split final step in F2's note; "the registered swe_blimp
    scoring was the planner's specification" under the prereg's post-hoc note.
- **A s0's resume at step 309 (§2):** checked from records before the control.
  - Data and continuity pass. The commit changes (7384391 → f587e35), but the training path is identical.
  - The control runs as queued (`reports/swe/stage1_A_s0_resume_check.md`).
- **Prereg amendment 3 (2b1b4b6, 18:03), before any A s2 benchmark or minimal-pair output:**
  - two noise pools in the benchmark rule (label-word tasks apart). Stage 1 reports both rules; Stage 2 uses two pools.
  - Stage 2's gated minimal-pair scoring: the context "Här är en mening.", "." only where neither sentence has final
    punctuation, then the end token.
- **Optional items:** the calibrated k = 0 label-word score, yes (Spark idle time, descriptive); ScaLA pairs, not now.
- **[owner] B s1 (≈ 8.4 GPU-h, pre-approved by the planner's answers): on hold.** The owner has not decided; it is
  not queued.
- **[owner] Stage 2 waits** for the verdict report (and B s1, if it runs). The owner decides its design.
  - Prepared now, with no change on the VM: Stage 2's screen configs and queue lines, and the partial-stream loader
    test.
- **[owner] Storage, option 2:** TCELM's baseline checkpoints (≈ 105 GiB, 18 checkpoint directories, no copy on the
  Spark) move to the Spark, each sha256-verified before deletion on the VM, as D-083. Started 18:05. The moves are
  listed below as they finish.
  - The A-cap / B-cap screen regions are uploaded only once Stage 2's design is approved and the partial-stream test
    passes.
- **Seed-noise diagnostics** from the logs (CPU), reported with the verdict.
- **External code audit (§5), owner's instruction:**
  - fix and smoke-test the bugs, with new behaviour behind flags that are off for every existing config;
  - re-run nothing earlier;
  - the compatibility check against d33a87e must stay identical;
  - nothing is synced to the VM until Stage 1 (and B s1, if it runs) is done.
  - One DECISIONS entry follows the fix series.
- **[owner] Spark GPU:** another project is using the Spark GPU. Every GPU job of this project on the Spark waits for
  the owner's go-ahead, including A s2's and the control's benchmarks, the minimal-pair re-scores, the calibrated
  score and the two smokes.
- **Storage option 2, moves done (18:14–21:00):** all 18 TCELM baseline checkpoint directories are on the Spark. For
  each, every file's sha256 matched the VM's and the file lists were equal before the directory was deleted on the
  VM.
  - Decayed finals:
    - `baseline_s{0,1,2,3,4}_d2p5B/step_002384`;
    - `baseline_s{0,1,2}_d5B/step_004769`.
  - Trunk milestones:
    - `baseline_s{0,1,2,3,4}/step_001907`;
    - `baseline_s{0,1,2}/step_003815`;
    - `baseline_s0/step_007629` and `step_009537`.
  - About 5.4 GiB each, 96 GiB in total on the Spark (639 GiB free on its disk afterwards). `tcelm-fs` went from
    71 GiB free to 155 GiB.

### D-085 External code audit: the fix series (2026-12-08 18:05–18:28; owner's instruction via the planner's answers §5)
- **Rule:** fix and smoke-test, re-run nothing earlier (R1 included). New behaviour sits behind flags that are off for
  every existing config. Each bug was confirmed before its fix (a0082a1).
- **The eight items:**
  1. MFU accounting.
     - (a) Confirmed: "NVIDIA H100 PCIe" matched the SXM key. Fixed with a longest-prefix match. Every device the runs
       used (GB10, H100 80GB HBM3) resolves as before.
     - (b) Confirmed: attention FLOPs assumed unmasked context. `train.log_doc_masked_flops` adds
       `flops_per_token_doc_masked` and `mfu_doc_masked` from the stream's document-masked mean context (16 steps'
       sequences). The old fields are unchanged.
  2. Confirmed: auxiliary heads were trained but neither clipped nor counted in `grad_norm`.
     - `train.clip_aux` clips them with the backbone.
     - `grad_norm_aux` is logged whenever auxiliary heads exist. `scripts/compat_check.py` lists it as a documented added
       field; every field the old code logs must still be identical, and any other new field fails the check.
  3. Confirmed: R2-A's `linear_scan` bmm ran in BF16 under the outer autocast. The R2-A kwarg `fp32_scan` turns
     autocast off for the scan (≤ 1e-6 of float64; off = bit-identical).
  4. Confirmed: H6's masked `in_proj_a` rows get no gradient but AdamW's decay. `model.slow_heads.no_decay_masked`
     restores them after each step (bit-identical).
  5. Minimal pairs: `--prefix` and `--end pair`, Stage 2's gated scoring (prereg amendment 3).
     - The defaults build the registered token ids for all 27,924 strings under A_128k and B_128k.
     - The GPU reproduction of the Stage-1 numbers is pending the owner's go-ahead.
  6. R1 reader toolkit (the tracked source is `scripts/r1_build_reader.py`; `r1_reader/toolkit.py` is gitignored and was
     refreshed from it).
     - The missing final norm before the unembedding is confirmed: top-1 tokens agreed with the model's 83% of the time,
       100% after the fix.
     - The norm-order part does not change q / k: scale-then-RMS differs from RMS-then-scale by a per-row scalar, which
       q_norm / k_norm cancel. It does change the scale of v. The code now follows the model's order.
     - Tested on a TCELM baseline export; q / k / v / logits match the forward to ≤ 1e-4. `r1_truth/` was not opened.
  7. Confirmed: TCELM docval counted 327 partial-UTF-8 tokens as U+FFFD.
     - `--exact-bytes` for docval and `doc_bpb`. Its totals equal `doc_nbytes` on `val_fwe_clean`.
     - A footnote in `TCELM_results` §1.2: bytes +0.064%, absolute bpb ≈ 0.0006 low, deltas and TE unaffected.
  8. A launch guard in the trainer.
     - It refuses tracked changes, or untracked files under `src/` or `configs/train/`, unless `--allow-dirty` (or
       `TCELM_ALLOW_DIRTY=1`, which the tests set).
     - When allowed, it writes `git_diff.patch` and `untracked.txt` into the run directory.
- **Records only:**
  - H3's realized trunk dose is already in `E2_final.md` §2.2: 0.029, 26% of D*, the logged `ctrl/d_hat` mean over
    steps 500–1,900. The audit's 0.031 (≈ 28%) does not reproduce from the logs, so no change.
  - The micro-batch against global-batch dose is D-053.
- **CPU tests:** 184 pass with the GPU hidden. The one failure, `test_a5_probe_pipeline`, requests a CUDA generator
  without the gpu marker, so it fails whenever the GPU is hidden; it is not related to this series.
- **Pending the owner's Spark-GPU go-ahead (another project is using the GPU):**
  - the full compatibility check against d33a87e (20 training configs, exports and evals; 32 comparisons);
  - the two 20-step GPU smokes (an E2 auxiliary-loss config with `clip_aux` and `fp32_scan` on; the swe 0.5B config);
  - the minimal-pair default reproduction.
- **Nothing is synced to the VM** until Stage 1 (and B s1, if it runs) is done.
- **Stage 2 prepared, not launched (D-084):**
  - configs for A-cap, B-cap, B64 and C (C: metadata zeroed after step 2,362, the screen's final 10%), with
    `log_doc_masked_flops` on;
  - a draft queue, `configs/queues/swe_stage2.queue.draft`;
  - `tests/test_partial_stream.py`: the first 27 / 30 shards of A-cap / B-cap reproduce the full streams' batches at
    the screen's first step, milestone and last step, and a run needing more fails at start.

### D-086 swe benchmarks on the H100 while the Spark GPU is busy (2026-12-08 20:30–20:50; owner)
- **Owner, 20:30:** "you can maybe run those jobs on H100 after A s2 eval". The Spark GPU is in use by another project
  until tonight (D-084).
- **Where the code runs:** a separate eval checkout on the VM, `/mnt/tcelm/evalcode`, at this branch's commits.
  - The training tree `/mnt/tcelm/repo` stays at f587e35 with a clean `git status`, so the control trains on Stage 1's
    code, as D-085 requires.
  - The benchmark data (`data/swe_bench`, the DaLAJ test parquet) is copied into the checkout's gitignored `data/`; it
    stays on our own machines.
  - Job script: `scripts/swe_bench_h100.sh`. Its commands and settings are the Spark's: batch 16, float32 log-softmax,
    per-item output.
- **Queue:** Stage 1's queue with extra `@cmd` entries, at `runs/_queues/swe_stage1.queue` (gitignored, so the tree
  stays clean; same queue name, so every finished marker carries over). Loaded with `set-queue` during A s2's eval,
  which is resumable, so no training run is interrupted.
  - After A s2's prune, before the control:
    - A s2: k = 0 and k = 5 benchmarks; minimal pairs under the registered, end-token and gated scorings; the
      calibrated k = 0 score.
    - A s1's export re-run on the H100 (k = 0, k = 5, minimal pairs) as a device check against its Spark results.
  - After the control's prune:
    - the control's job set;
    - the gated scoring and the calibrated score for A s0, A s1 and B s0.
  - A failure is recorded in `runs/_swe_bench/h100/FAILED_<name>` and does not stop the queue.
- **Device rule:** A s0, A s1 and B s0 were scored on the Spark (GB10).
  - A s2's H100 numbers enter the verdict only if the A s1 device check matches its Spark result item for item, or
    within differences that change no gated cell.
  - Otherwise A s2 (and the control) are re-scored on the Spark when its GPU is free, and those numbers are used.
- **Cost:** about 30 min of H100 time before the control starts; the control and its eval move back by as much.
- **Stays on the Spark:** the compatibility check against d33a87e (its reference records are the Spark's), the two
  D-085 smokes, and the minimal-pair default reproduction.
- **The first H100 entries, 22:09–22:26.** The queue was switched at 21:48 during A s2's eval; its loader check was
  kept and docval reran.
  - Run: A s2's job set, and A s1's export again for the device check.
  - Timing: k = 0 in 4–5 min and k = 5 in about 7 min, against 4 and 22 min on the Spark.
  - All outputs are at commit 417f56b with a clean tree. The control started at 22:26.
- **Device check, A s1's export on the H100 against the Spark** (`reports/swe/device_check_A_s1.json`): not identical
  item for item.
  - Per-choice log-likelihoods differ by up to 0.56 nats. These are BF16 kernels on two GPUs.
  - Items that flip correctness:
    - 40 of 21,796 at k = 0 and 89 at k = 5;
    - 1 of 2,600 swe_blimp pairs and 1 of 2,054 DaLAJ pairs.
  - Task metrics move by at most 0.45 binomial SE (k = 5 DaLAJ GED, −0.005).
- **Criterion (above): changes no gated cell. Met.** Swapping A s1's Spark numbers for its H100 numbers:
  - leaves every cell's outcome the same under both rules;
  - moves B's per-cell z by ≤ 0.07;
  - moves the core-mean z by ≤ 0.015.
- **Consequences:**
  - A s2's H100 numbers enter the benchmark rule as the third seed.
  - The control's will run on the H100 too.
  - Blocks 2 and 3 of the Spark's pending queue are dropped. Its gated-scoring and calibration lines moved to the H100
    queue, so the Spark keeps only the D-085 checks.
- **Storage (D-083 standing approval):** A s2's final decayed checkpoint `swe_A128_s2_d25/step_002364` (22:21) and
  its trunk `swe_A128_s2/step_001891` (22:32) are on the Spark.
  - Every file's sha256 matched before deletion on the VM.
  - `tcelm-fs` has 179 GiB free.
  - A s2's export stays on the VM.

### D-087 Stage 2 arm B64, seed 0, on the H100 overnight (2026-12-08 23:10; owner)
- **Owner:** "i will be back around 10am, so we might as well run on h100 the whole night, so keep it busy, you can
  queue B64".
- **Runs after Stage 1's queue on the H100:** B64 s0's trunk to step 2,179 (0.8 × screen_25), its decay branch to
  2,724 (screen_25), the eval, the prune, then the benchmark job set (D-086).
- **On Stage 1's code, with no sync:**
  - The VM's training tree stays at f587e35 with a clean `git status`. B64's configs are not on the VM.
  - So the queue lines use B128's committed configs with B64's model, stream and schedule as overrides:
    `model.vocab_size=64000`, the B_64k stream, val and manifest paths, the `swe:B_64k` tokenizer, and the step
    counts.
  - Resolved with f587e35's loader, they equal `configs/train/swe/B64.yaml` and `screen_d25_B64.yaml` (resolved at
    HEAD) in all 114 fields.
  - The only difference: the three D-085 fields, which f587e35 does not have.
    - `clip_aux` and `no_decay_masked` are off in both.
    - `log_doc_masked_flops` (logging only) is off here.
  - B64 therefore trains on exactly the code A and B trained on, and does not wait for the D-085 compatibility check.
- **Data:** the B_64k 10B stream is complete on the VM: 123 shards, 23 GB, the same as the Spark's copy.
- **Queue:**
  - The new lines go into the gitignored queue file, staged as a new file and renamed; the running loop keeps the
    old file.
  - They are loaded with `set-queue` at the first restartable entry after the control's training: its eval or the
    benchmark entries.
  - If Stage 1's queue has already finished, its DONE marker is renamed first.
- **Timing:** the control's training started ≈ 22:50, after a ≈ 25 min start-up.
  - The control, its eval and the benchmark entries end ≈ 02:30.
  - B64 trains at ≈ 11 s / step (the throughput run: 10.65 s): trunk ≈ 7 h, decay ≈ 1.7 h.
  - B64's eval and benchmarks should end around noon.
- **Not a Stage 2 launch:** the design (arms, seeds, gate) is still the owner's, after the verdict report. B s1 stays
  on hold.

### D-088 swe Stage 1 complete: the verdict and the control (2026-12-09 01:31; registered rule, amendment 1)
- **Stage 1's H100 queue finished at 01:31,** with no FAILED marker:
  - the control (A s0's trunk continued 1,891 → 2,099, decayed to 2,624, B's schedule), its eval and its benchmark
    job set;
  - the gated scoring and the calibrated score for A s0, A s1 and B s0 (D-086).
  B64 s0 (D-087) started at 01:24 on f587e35, clean.
- **Verdict (docval, floored rule; the unfloored one is the same): B is a candidate.**
  - `val`: Δ = B − mean(A) = −0.00309, T = 0.00275.
  - `val_sv`: Δ = −0.00286, T = 0.00312.
  - B is below all three A seeds on both sets.
  - Descriptive: t = −1.94 / −1.59 on 2 df (B as a fourth draw from A).
- **The control (the queued proxy; descriptive):**
  - `val_small` 0.99114, `val` 0.98818, `val_sv` 0.96332.
  - B − control = +0.0107 / +0.0104 / +0.0112. The planner's prediction was +0.003 to +0.010 on `val_small`.
  - At equal compute A is ahead. Stage 3 selects at equal documents, so the verdict stands.
  - Byte-equivalent TE at the decayed endpoints, with the control as A's 1.11 × bytes point: 1.02 (1.01–1.03 by A
    seed).
- **Benchmarks:** no regression for B under either rule (the lowest two-pool z is −1.08; 9265cde's message gave −1.10,
  the value with A s1's H100 numbers swapped in).
  - The control under the same rule: no regression; core means within ±0.008 of A.
- **The gated minimal-pair scoring (amendment 3), all five exports on the H100:**
  - swe_blimp read set: A 0.848 / 0.855 / 0.833, control 0.851, B 0.859;
  - DaLAJ pairs: A 0.902 / 0.902 / 0.901, control 0.905, B 0.912.
- **Storage (D-083 standing approval):** the control's final decayed checkpoint `swe_A128_s0_ec_d/step_002624` (01:45)
  and its trunk `swe_A128_s0_ec/step_002099` (01:56) are on the Spark.
  - Every file's sha256 matched, and the file lists were equal, before deletion on the VM.
  - `tcelm-fs` has 172 GiB free.
  - Kept on the VM: A s0's trunk (step 1,891) and B s0's trunk (step 2,099), which Stage 3 continues, and every export.
- **Report:** `reports/planner_report_2026-12-09_stage1_verdict.md`.
- **[owner] B s1, asked after the report (02:00): "Not now".** It stays on hold and is not queued; the H100 runs
  only B64 s0's queue entries.

### D-089 Stage 2 arm B64 s0: results (2026-12-09 10:11; descriptive, owner's design pending)
- **The run (D-087):** f587e35, clean, vocabulary 64,000 (`B_64k`).
  - Same documents as A and B128, in 2,724 steps: 3.8 % more tokens per document.
  - Trunk 01:24 → 08:03 (step 2,179), decay → 09:43, eval and benchmarks done 10:11. No preemptions.
  - The watchdog fetched the export and records, then stopped the VM (10:15).
  - Loader check 2.5e-6; tokenizer checks 200/200.
- **Held-out bpb (docval):**
  - `val` 1.00029 (B64 − mean A −0.00133; B64 − B128 +0.00176);
  - `val_sv` 0.97517 (−0.00217; +0.00069).
  - So B64 lies between A and B128. With Stage 1's T (0.00275 / 0.00312) it would not be a candidate (orientation
    only; Stage 2's rule is the owner's).
- **Byte TE at the decayed endpoint (the verdict report's method):** 1.004 / 1.009 / 1.015 (`val_small` / `val` /
  `val_sv`), against B128's 1.020 / 1.022 / 1.019.
  - Training time 8.07 h, against A 7.57 h (× 1.066) and B128 8.43 h (× 1.113).
  - Steps take 10.67 s against 11.53–11.57 s.
- **Benchmarks:** no regression under either rule (lowest z −1.61, Winogrande-sv k = 0). Core means against A:
  −0.0037 at k = 0 (z −0.58), +0.0055 at k = 5 (z +0.65 / +0.59).
- **Gated minimal pairs:** swe_blimp 0.865 (the highest of the six exports), DaLAJ 0.905. Calibrated k = 0 mean
  0.443.
- **Stability:** 48 spikes in 1,679 trunk steps, 7 clips, grad-norm p99 0.62. That is A/B128's range at about half
  their embedding size. So vocabulary size alone does not explain the swe runs' extra noise compared with TCELM.
- **The H100:** I restarted it 10:50–11:01 to fetch `runs/_swe_bench/h100`, which the watchdog's final fetch does
  not include (123 files, sha256-matched), and for the checkpoint move. It is stopped, and nothing is queued.
- **Storage (D-083 standing approval):** the final decayed checkpoint `swe_B64_s0_d25/step_002724` (11:00) is on the
  Spark.
  - Every file's sha256 matched, and the file lists were equal, before deletion on the VM. `tcelm-fs`: 171 GiB free.
  - B64's trunk `swe_B64_s0/step_002179` stays on the VM until the owner decides whether Stage 3 continues it.
- **Report:** `reports/planner_report_2026-12-09_B64_s0.md`.

### D-090 The planner's evening task: the D-085 checks and the Bm screen on the H100 (2026-12-09 18:20; owner)
- **Source:** `TASK_tcelm_swe_2026-12-09_eve.md` (the planner), with the data agent's `BM_TOKENIZER_REPORT.md`; the
  owner approves it by forwarding.
  - **Approved:** the H100 queue (§2) up to 12 GPU-h; the CPU work in §3, §5 and §6.
  - **Not approved:** uploading or training Bm_64k; B s1, Bm s1, A-cap, B-cap, C; any deletion; the Prelude scorecard.
  - **Every GPU job runs on the H100.** The Spark GPU stays reserved: the D-085 checks moved from
    `configs/queues/spark_gpu_pending.queue` to the H100 (job 1). Nothing of ours goes into `spark.queue`.
  - Standing (§7.6–7): B64's trunk stays on the VM; no D-083 moves to the Spark while the VM has ≥ 60 GiB free.
- **Job 1, the D-085 checks (H100, 18:27 – 19:19 CET; 0.87 GPU-h):** from a separate checkout, `/mnt/tcelm/code_d085` at 9745874
  (`scripts/d085_h100.sh`); the training tree stayed at f587e35. Both sides of every comparison on the H100.
  - The minimal-pair default reproduction on A s0's export: Stage 1's code (efce81e, which scored A s0 on the Spark)
    and this code give identical results item for item (2,600 pairs). Against the Spark's numbers: the same tokens,
    0 changed outcomes, max |Δ log-probability| 0.15 (D-086's device rule).
  - The two 20-step smokes pass: E2 H3 with `clip_aux` and `fp32_scan` (`grad_norm_aux` logged every step); swe 0.5B on
    A_128k with `log_doc_masked_flops` (`mfu_doc_masked` logged, mean document-masked context 1,092 tokens).
  - The compatibility check against d33a87e: **32 / 32 pass** (20 training configs: identical per-step records and initial fingerprints, the baseline deterministic on repeat; 5 re-exports byte-identical; 7 evaluations identical). `grad_norm_aux` is the only added field, as documented. Records: `reports/swe/d085_h100/`.
- **Bm integration (§3; CPU, the Spark):**
  - The hand-off: 314 / 314 sha256 OK on the Spark; Bm_128k's 156 lines (tokenizer, eval sets, stream, addendum)
    re-verified on the VM after the copy. `~/swe_llm` read only.
  - swellm 0.2.0 pinned: a copy of swe_llm's `src/` and `configs/` at 561d6b4 (`data/swellm_src/561d6b4` on the Spark,
    used through `SWELLM_SRC`; the VM's swe_llm copy now carries it, the old `src` kept as `src.swe-data-v1`).
  - Adapters (additive; A's and B's paths unchanged): `tcelm.tokenizer` recognizes `tokbm_state.json` (kind Bm) and
    asserts the encoder's class for the B family wherever one is loaded (`assert_encoder`: TokB / TokBm, never the
    directory's tokenizer.json): docval and `load_tokenizer` (with or without a loader), benchmarks, minimal pairs, the
    calibration. Training loads no encoder; the trainer now refuses a stream whose `stream_meta.json` names another
    tokenizer than `data.tokenizer`. A Bm export carries its tokenizer directory (`tokenizer_swe/`, with the lexicon)
    and records the files' sha256. Before this, `load_tokenizer` would have silently encoded a Bm directory with its
    tokenizer.json.
  - Checks (`reports/swe/bm/`): Bm_128k and Bm_64k streams: documents equal A's (all 2,249,903 ids and metadata),
    screen_25 at byte 11,327,726,317 in both, ids below the vocabulary, EOS 2,249,904, the loader accepts the trunk and
    the branch and refuses a run past step 2,461 (Bm_64k: 2,619). Eval sets: ids, byte counts and hashes equal A's
    in all 20 val sets; tokenizer check 200 / 200 on `val` and `val_sv` (docval and lm-eval paths); full `val`
    re-encodes bit-identical (Bm_128k, Bm_64k on the Spark; A_128k, B_128k and B_64k on the VM under 0.2.0). swe_blimp prefix pairs
    reproduce the data agent's counts: A 6 / 99 (read set 6 / 3), B128 123 / 241 (123 / 145), Bm_128k 50 / 156
    (50 / 60), Bm_64k 80 / 197 (80 / 101).
  - Steps: the manifest's (floor of tokens to screen_25 / 2^20), which gave A 2,364, B 2,624, B64 2,724: Bm_128k 2,390
    (rounding: 2,391), trunk end 1,912; Bm_64k 2,544 / 2,035.
  - Configs `Bm128.yaml` / `screen_d25_Bm128.yaml` resolve to A128's but for the name, tokenizer, stream and step fields;
    `Bm64.yaml` / `screen_d25_Bm64.yaml` resolve to the B64 run as trained (D-087) but for those and the queue-line
    fields; prepared, not queued.
- **Registered before launch:** `docs/prereg/swe_Bm.md` (this commit; code 3d959f4): Stage 1's verdict rule unchanged; the two-pool
  benchmark rule at z < −3.65 (simulated false alarms 0.099 per arm, against 0.166 at −3).
- **The VM's training tree** moved from f587e35 to this entry's commit (clean) after job 1 passed; the eval checkout too.
- **Job 2–3 queue** (`runs/_queues/swe_bm.queue`, loaded right after this commit): the Bm smoke, Bm_128k s0 (trunk to
  1,912, decay to 2,390), the evaluation and the benchmarks, then a dispatcher for the optional jobs 4, 5 and 7
  (`runs/_queues/swe_post.list`, filled while Bm trains). No prune entries: rolling checkpoints stay until the owner
  decides.
- **The planner's addendum** (`TASK_tcelm_addendum_2026-12-09_eve.md`, forwarded by the owner, 19:20): approves the
  CPU work in its §1–§3 (a weight-spectrum audit with WeightWatcher in a separate environment, a tokenizer robustness
  test, the metric-validation analysis after Bm s0) and the optional H100 job 7 (≤ 1 GPU-h); the GPU cap becomes 13 h.

### D-091 Bm_128k s0 launched; the WeightWatcher wrapper tagged; the post-Bm jobs staged (2026-12-09 19:21–19:37)
- **The VM:** the training tree and the eval checkout fast-forwarded from f587e35 / be14499's parent to be14499
  (clean, D-090's commit). The pinned swellm 0.2.0 sits in the VM's swe_llm copy (`src`; the old one kept as
  `src.swe-data-v1`, SWELLM_COMMIT 561d6b4). Bm_128k's `val` and `val_small` re-encode bit-identically on the VM
  with the registered code (TokBm). The queue `runs/_queues/swe_bm.queue` loaded 19:21; the watchdog runs on the Spark
  (preemption restart; before-stop fetch).
- **The smoke (job 2)**, criteria from `docs/prereg/swe_Bm.md` §5:
  - A's config on be14499: the step-0 and step-309 batch hashes and the initial-parameter fingerprint equal A s0's;
    step-1 loss bit-identical (11.92296776); max |Δloss| 3.1e-4 and max relative Δ grad norm 0.16% over 20 steps.
  - Bm_128k, 20 steps: finite; step-1 loss 11.92630 (A s0 11.92297, +0.0033); median step time 11.438 s against the A
    smoke's 11.426 s (×1.001); the LR of every step equal to A's.
  - The export carries `tokenizer_swe/` with the hand-off's sha256 (lexicon included); reloaded, docval on 50
    `val_small` documents passes the tokenizer check 50 / 50; the embedded directory loads as TokBm and encodes the 50
    documents as packed.
  - The scoring path: the first attempt failed on setup, not code: the training tree had no `data/swe_bench` link (the
    benchmark data lives in the eval checkout). I added `data/swe_bench` and `data/raw_decontam` links (gitignored;
    the tree stays clean); the job service restarted on its own a minute later and reran only that part: gated minimal pairs on 50 swe_blimp pairs through `swe:Bm_128k` (TokBm) and `swe_swesat_synonyms` at k = 5 (50 items) complete with finite scores. The script's own k = 5 finiteness test read the wrong key and passed vacuously; the result file, read directly, is finite (acc_norm 0.12 after 20 steps). All four parts passed; training started 19:34:41 (11.56 s per step).
- **The WeightWatcher wrapper** (addendum §1.1): `tcelm.analysis.weight_spectra`, tag `weight-spectra-v1` (9082edf),
  environment `~/envs/tcelm_ww` (weightwatcher 0.7.7, no torch; separate from the shared venv). It agrees with
  WeightWatcher's own `analyze()` on swe A s0's export to 1.7e-13 in α (175 matrices). The Prelude agent pinned the
  tag (P9b). The compatibility check is unaffected: nothing imports the module.
- **The any-model harness** (§6.3): `--doc-start` for `tcelm.eval.run bench` and `tcelm.eval.minimal_pairs` (off by
  default), `tcelm.eval.swe_harness` (2ab0c2b). Its reproduction test on B64's export runs as job 5; the tag waits for
  it.
- **Post-Bm H100 jobs** (`runs/_queues/swe_post.list`, from `/mnt/tcelm/code_post` at 2ab0c2b; ≤ 2 GPU-h, cap 13):
  job 5 (export logit equivalence for the four X-c exports; the harness reproduction), job 7 (robustness in bits),
  job 4 (per-token losses on 12 shared spike batches and their neighbours). TCELM s0's 10B decayed export copied to
  the VM for job 5 (sha256 equal).
- **The spike investigation (§5; CPU):** `reports/swe/spike_sources.md`. The spikes come from the text: B128's and
  B64's spike batches carry 45% and 41% of their tokens from A's spike-batch documents (null ≈ 1%). One source drives
  them, `swedish_pd` (public-domain Swedish books, median 461 kB): no shared A spike in a batch with ≤ 10% of it,
  5.9–14.9% above; 29 of A's 34 shared spikes, 35 of B128's 44 and 39 of B64's 48 spikes sit in batches with > 10%.
  Not one bad book (29 and 40 different books, alike in text features) and not long documents as such. Candidate rule
  (not applied; the owner's decision, later stages only): split `swedish_pd` into ≤ 32 kB pieces and interleave them
  (nothing removed; ≈ 12,300 pieces in the screen region). The filter alternative removes 852 documents, 379 MB (3.35%).

### D-092 Spark disk relief: optimizer states stripped (2026-12-09 ~20:30; owner)
- **Owner (chat):** "Yes, all (≈ 177 GiB) if we dont need them anymore and wont need again", after the dry run in
  `reports/swe/prelude_support.md` §6.1 (the planner's task 2026-12-09 eve §6.1, recommendation 8).
- **Checked first:** only the trainer's resume path reads `optim.pt` (`tcelm/train/checkpoint.py`); every analysis
  script loads weights only. No plan resumes from these checkpoints: the TCELM programme is closed; Stage 3 would
  continue A s0, B128 or B64, whose trunks are on the VM; D-083 already classed A s1, A s2 and the control as trunks
  nothing continues.
- **Done:** `optim.pt` removed from 46 checkpoints in `~/qwen_tcelm/runs` (TCELM trunks, decay branches and smokes;
  swe finals, the A s1 / A s2 / control trunks, smokes and throughput runs): 176.6 GiB. Kept: `model.pt`,
  `state.json`, `rng.pt`, `extra.pt` and every export; TCELM seed 0's latest trunk milestone
  `baseline_s0/step_009537` whole. Each stripped checkpoint carries `OPTIM_STRIPPED.json` (it can no longer resume).
  List with sizes: `reports/swe/spark_optim_strip.tsv`.
- **Spark free disk (`df -BG`):** 557 GiB before, 734 GiB after.

### D-093 X-d0 (Prelude) queued on the H100 behind Bm; shared filesystem 412 GiB (2026-12-10 ~03:45; owner)
- **Owner (chat):** grew the shared filesystem `tcelm-fs` from 256 to 412 GiB (live; `df` on the VM 412G), then "you
  can schedule prelude run h100 when it is ready", and "the budget should likely increase to 30h". The yes covers
  the 18 GB model download onto the VM and ≈ 85 GB of VM disk, as asked. Peer relays were not taken as approvals.
- **What:** X-d0 of the Prelude 9B study (planner's amendment 2: FuRA fine-tune of `openeurollm/prelude-base`
  post-anneal, arms A, C, B, LR pilot, evaluations), run for the Prelude session from its pinned bundle (git 2f5a5d1
  plus data; SHA256SUMS checked on the Spark and on the VM; scripts read before running) in
  `/mnt/tcelm/prelude9b_tests`. Model at revision 87fcd6ea1c131b38ae795661d49126f910ea5ff8 in `/mnt/tcelm/cache/hf`;
  weights checked against the hub's sha256 (4 files, 18,189,261,728 bytes). Their estimate: ≈ 21 GPU-h, cap 30.
- **How:** 17 `@cmd xd0_*` entries appended to `runs/_queues/swe_bm.queue` after Bm's post jobs. Appended in place
  (`>>`, same inode, nothing above changed): the running loop reads the open file, so a staged replacement would
  only take effect after a preemption, and with none the queue would end after Bm. Runner `runs/_queues/xd0_step.sh`
  (gitignored, as the other queue scripts): the step, then the bundle's expected-output check; a preemption exits 75
  and the step resumes; a step that fails twice writes `swe_bm.HALTED` and `swe_bm.DONE`, so the watchdog stops the
  VM instead of retrying on the GPU. Pass, retry, halt and preemption paths tested on a scratch copy.
- **Accounting:** Bm's jobs stay on the swe cap (13 GPU-h); X-d0's GPU-h are counted from its first step
  (`runs/_queues/xd0.log`). Results go back to the Prelude session without `merged/` and `ckpt.pt`; merged weights and
  checkpoints stay on the VM (deleting them needs the owner).
- **Preemptions tonight:** 14 by 03:30 (21:40–03:05), every resume check passing (LR, data position, optimizer).

### D-094 Bm_128k s0: results (neutral); job 5 passes; harness tagged; X-d0 halted at its arm-C check (2026-12-10 06:30)
- **The run (D-090/D-091, be14499):** trunk 19:35 → 03:21 (step 1,912), decay → 05:14 (2,390), evaluation 05:26,
  benchmarks 05:40. 16 training preemptions (21 VM stop episodes); every resume check passed. Loader check 1.6e-5;
  tokenizer checks 200/200 (50/50 on the subsets).
- **Verdict (registered rule): neutral.** Bm − mean A = +0.00022 (`val`), +0.00008 (`val_sv`); T 0.00275 / 0.00312.
- **Benchmarks:** no regression at the registered z < −3.65 (two pools) nor at −3; lowest z −1.61 (DaLAJ (L), k = 5).
  Core means +0.0050 (k = 0, z 0.79) and +0.0023 (k = 5, z 0.25).
- **Descriptive:** Bokmål −0.0063 (B128 −0.0110), German −0.0036, English +0.0037, Old Swedish +0.0065. Byte TE at the
  decayed endpoint 0.996 / 0.998 / 1.000; on the trunk inside A's leave-one-out band throughout. Gated swe_blimp
  0.849, DaLAJ gated 0.908. Spikes 37 in 1,412 steps, 31 in batches with > 10% `swedish_pd`. Bm − B128 +0.0033 /
  +0.0029.
- **Addendum §3:** the morphological-alignment metrics (rare-stem visibility, boundary precision) order B128 > B64 >
  Bm as Δbpb does; token overhead does not (`reports/swe/tokenizer_metric_validation.md`). Weight audit: Bm like the
  other swe models.
- **Job 5: pass.** Export logits against our forward: cosine ≥ 0.99998 on four exports. The harness reproduces B64's
  scores item for item. Tag `swe-harness-v1` at 2ab0c2b (pushed); the Prelude session told.
- **Jobs 4 and 7: out of GPU memory** (a 16-window float32 log-softmax at 128k = 31 GiB). Fixed (one window at a time,
  4 per forward). They rerun with the undertrained bpb (≈ 0.5 GPU-h) at the next H100 session.
- **X-d0 (D-093)** started at 05:48 after Bm's post jobs. Its arm-C check failed twice (`loss_rel_diff 1.46e-03`;
  the Prelude session's check), so the runner halted the queue and the watchdog stopped the VM (05:54). Results and
  logs went to the Prelude session; their diagnosis is that check_c measured the wrong sample, and a fixed bundle
  follows. ≈ 0.1 GPU-h.
- **The H100 after the halt:** I started it twice (06:00–06:19; one start was preempted) to read the step logs, copy
  X-d0's outputs and export Bm's trunk on the CPU for the weight audit (sha256 checked). Stopped; it stays stopped
  until the Prelude bundle arrives and the owner agrees to restart.
- **GPU-h, swe:** ≈ 10.6 of 13 (job 1 0.87, job 2 0.26, job 3 ≈ 9.0, post jobs 0.13, restarts ≈ 0.3).
- **Disk:** `tcelm-fs` 220 GiB free of 412; Spark 727 GiB free. Bm's six rolling checkpoints (≈ 37 GiB) stay on the
  VM until the owner decides.
- **Report:** `reports/planner_report_2026-12-10_Bm_s0.md`.

### D-095 H100 restart: jobs 4 and 7 and Bm's undertrained bpb done; X-d0 resumed with Prelude's fix (2026-12-10 11:30; owner)
- **Owner's yes** in the tcelm chat ("Yes, restart then"). Started 11:03.
- **Prelude fix:** bundle 2f5a5d1..5d137d7 checked (sha256 2ccc0b28…f1f2f1) and checked out in
  /mnt/tcelm/prelude9b_tests.
- **Code:** /mnt/tcelm/code_post moved to 0488af5 from a bundle of committed refs.
- **Queue:** the file was replaced while the service was stopped (staged .new + mv). Three swe @cmd entries run before
  `xd0_check_c`; a failure in one leaves `swe_bm.FAILED_<name>` and the queue goes on.
- **Markers:** the halt markers and the first check_c attempt were renamed `*.halt1_20261210`, not deleted.
- **Watchdog:** restarted; it now runs `xd0_fetch.sh` after the final fetch, before stopping the VM.
- **Job 7** (bits under perturbation, 12 min). Old spelling costs every B-family arm 0.006–0.009 more bits per byte
  than A, Bm included (A's SD 0.0006). Under OCR 3%, B128 and Bm pay about +0.011 extra; B64 pays nothing extra.
  Split compounds cost the B family less than A. The CPU damage metric does not predict the bit cost
  (`reports/swe/tok_robustness.md` §4).
- **Job 4** (per-token losses, 10 min). In 10 of A's 12 shared spike batches, one `swedish_pd` piece of 141k–230k
  tokens, at a mean NLL of 4.6 nats against 2.94 in the controls, holds 19–35% of the batch's loss. The excess is
  spread over the piece, not in a few tokens (`reports/swe/spike_sources.md` §6).
- **Bm's undertrained bpb** (2.5 min). Tokens seen fewer than 1,000 times carry under 1% of the bytes, and the B
  family models them better than A. Bm's gap to B128 comes from the ≥ 1,000 band (planner report §4.7).
- **GPU-h, swe:** ≈ 11.0 of 13 (+0.45 at this restart).
- **X-d0:** resumed at check_c at 11:29.

### D-096 After X-d0 the H100 goes to Prelude's Part C first; X-d0 updates 2–4 applied (2026-12-11 ~01:00 CET; owner)
- **Owner's answer** in the tcelm chat: "Part C first". After X-d0, the H100 runs Prelude's Part C, Stage 1 (latent
  plans), before swe_llm's Stage 2.
  - Cap: 30 H100-h, as the Prelude planner's task (TASK_prelude_2026-12-11_latent_plans_and_turns) states it.
  - Scope: engineering smokes (≤ 2 GPU-h) first, then C1 and a C2 pilot.
  - Code: verified bundles only, smoke-tested on the Spark first, as for X-d0.
  - If the bundle is not ready when X-d0 ends, the watchdog stops the VM as usual. It starts again when Part C is
    queued.
- **X-d0 updates from the Prelude session** (each bundle's sha256 checked, its diff read, applied between or during
  steps that the change does not touch):
  - **2d7de5f:** arm C's split depth is 27, not 18, by their preregistered rule (X-c's probes came in before arm C
    trained). check_c reran at d = 27 before armC: passed, params C/A 1.25.
  - **f6512eb:** evaluate writes, flushes and fsyncs every record, and a resume cuts a partial last line. evalA had
    lost 17 min of sampling to a preemption.
  - **2be60d4:** a larger merge check, run before armB (mcl_A, mcl_C) and before evalB (mcl_B). By the Prelude
    session's request, its failure is logged and does not stop the queue.
- **X-d0 so far:** checks, pilots (lr 2e-4), armA, mergeA, evalA, eval_base, check_c d = 27, armC, mergeC all passed.
  armC's dev loss is 1.869 against armA's 1.871; mergeC's loss_rel_diff is 8.3e-4, which passes but is close to 1e-3.
  - Preemptions: two (13:15 and 16:21 UTC).
  - GPU-h: ≈ 14 of 30 by evalC.
- **Copies to the Spark for the Prelude session:** armA and armC ckpt.pt (inert there, since the SVD basis is
  machine-bound) and armA and armC merged models (≈ 38 GB, sha256 compared). armB's merged model follows.

### D-097 X-d0 complete; Part C setup passed; the H100 is stopped until the owner decides Part C's data size (2026-12-11 09:00 CET)
- **X-d0 complete** (06:51 UTC):
  - armB (dev loss 1.872, against A 1.871 and C 1.869), mergeB, mcl_B and evalB all passed.
  - Merge checks on the larger sample (mcl_A / C / B): bits_rel_diff 1.9e-04 / 2.1e-05 / 2.3e-04. mergeC's 8.3e-4 on 4 examples was sample noise.
  - Three preemptions. The third (evalB) lost no work, thanks to Prelude's flush and resume fix (f6512eb).
  - ≈ 20.5 of 30 GPU-h.
  - Final return in the Prelude session's results/xd0_h100.
  - The three merged models were copied to the Spark, sha256-checked: ≈ 55 GB, Spark 615 GB free.
  - Merged models and ckpt.pt stay on tcelm-fs. Deleting them needs the owners.
- **Part C setup** (Prelude bundle e088248; runner runs/_queues/lp_step.sh, the same rules as X-d0):
  - lp_cores passed: 13.2 GiB of saved cores.
  - lp_tests passed: C0 tests 0–5.
  - lp_state passed: the C1 state oracle at the full C1N, 25,000 per language.
  - ≈ 0.7 H100-h, its own count under the 30 h cap.
- **Open, the owner's call:** Part C's data size. The registered sizes project to ≈ 36 H100-h, over the cap; halved (C1N 12,500, C2N 5,000) to ≈ 20 h. No c1_* / c2_* step is queued until then.
- **The final fetch did not cover Part C's logs.** I started the VM for a few minutes to read lp_state's result and copy the small files back, then stopped it. Next time, the before-stop hook should also fetch results/lp without the cores.

### D-098 Part C runs at the registered sizes; its cap is raised to 40 H100-h; C1 is queued (2026-12-11 17:30 CET; owner)
- **Owner's answer** in the tcelm chat: "Raise cap to 40". Part C Stage 1 keeps the registered sizes (lp_h100.sh
  defaults, C1N 25,000 and C2N 10,000; ≈ 36 H100-h by the Prelude session's estimate), cap 40 H100-h. 0.7 h is used by
  the setup.
- **Queued** (appended to swe_bm.queue, with the service stopped): c1_e5, c1_state, c1_R32, c1_R8, c1_R128, then
  ev_c1_* for each. The VM was started at 16:24 UTC, and c1_e5 started at 16:29 UTC.
- **Held:** the C2 pilot (c2_gauss, c2_mix, c2_mix_w0, c2_gauss_w0 and their ev_) waits for FB2. The Prelude session
  sets it from C1's evaluations (prereg §2: the rate where C1's gain per bit is best). The queue ends after ev_c1_*, so the VM
  stops and C1's results are fetched while FB2 and gate G0 are read.
- **Before-stop hook** now fetches results/lp (runs/_queues/lp_fetch.sh, gitignored). It skips cores/ and ckpt.pt and lists
  anything above 1 GiB instead of copying it. The cores (13.2 GiB) are copied once, sha256-checked, during c1_e5.
- **Reporting:** the Prelude session gets c1_e5's s/step after its first 100 steps. If the reprojected total exceeds
  40 h, it reports to the owner before the next run.

### D-099 Part C, C1 complete; gate G0 fails, so by the prereg Part C stops (no C2); the H100 is stopped (2026-12-12 20:50 CET)
- **C1 training** (registered sizes, 3125 steps each; Prelude bundle e088248): all five runs passed.
  - c1_e5: 3.1 h, nll_q 2.096.
  - c1_state: nll_q 2.062.
  - c1_R32: kl 34.2 bits for a 32-bit target.
  - c1_R8: kl 7.8 bits for an 8-bit target.
  - c1_R128: kl 144 bits for a 128-bit target.
  - Each posterior run took ≈ 6.4–7.1 h at ≈ 7.4 s/step (≈ 2.1× an oracle run).
  - In all three rate runs the KL collapsed early, while beta started at 1 with no warm-up. It recovered as the rate Lagrangian lowered beta.
  - Training nll_q on the same batches: R8, R32 and R128 stayed within ±0.005 of e5. c1_state led by ≈ 0.03–0.04 nats per token.
- **C1 evaluations** (relative gain in bits per test boundary over the no-plan writer; sv n = 1196, en n = 1209):

  | run | sv gain | en gain | rate (bits, sv / en) | eval time |
  |---|---|---|---|---|
  | e5 oracle | 1.76% | 1.07% | – | 5.8 min |
  | state oracle | 6.05% | 4.26% | – | 5.75 min |
  | R8 | 0.29% | 0.12% | 7.9 / 6.8 | ≈ 15 min |
  | R32 | 1.70% | 1.14% | 29.2 / 32.4 | 14.9 min |
  | R128 | 3.22% | 2.14% | 130 / 136 | 14.8 min |

  The IWAE bounds with the standard prior are below no-plan for R32 (−5.6% sv / −3.7% en at k = 64).
- **Gate G0** (Prelude's reading; prereg: the best learned posterior at ≤ 128 bits must gain ≥ 6% sv or ≥ 3% en) **fails**. The best is R128 at 3.22% / 2.14%. By the prereg, Part C stops after C1: no FB2, no C2 pilot, unless the owner decides otherwise in this chat.
- **Preemptions:** five, at 22:03, 23:49, 00:03, 01:16 and 01:39 UTC. All resumed from the last 100-step checkpoint, ≈ 4 min down each.
- **GPU-h:** Part C ≈ 27.9 H100-h of the 40 cap (0.7 setup + 27.2 h VM time, 2026-12-11 16:21 → 2026-12-12 19:48 UTC).
- **Copies on the Spark** (the Prelude session's results/lp_h100): the cores (sha256 49d459db…), c1_e5's ckpt.pt (sha256 38847ddc…), and every run's log, meta, eval records and eval_report.json.
  - On tcelm-fs: the cores, the five runs' ckpt.pt (≈ 0.9 GB each) and the state files. Deleting them needs the owner.
- **VM:** the queue ended after ev_c1_R128. The before-stop hook fetched results/lp, and the watchdog stopped the VM at 19:48 UTC and exited.
- **Next:** swe Stage 2 on the H100 still needs the owner's word. These owner decisions also stay open:
  - Bm s1 or a write-up;
  - Bm's rolling checkpoints;
  - X-d0's and Part C's files on tcelm-fs.

### D-100 Part C ended; the repository cleaned for publication; interim results (2026-12-15; owner)
- **Owner, in the tcelm chat:** "end part c". This confirms D-099: Part C stops after C1, with no FB2 and no C2. The
  H100 is stopped and nothing is queued. Part C's files on `tcelm-fs` stay until the owner decides on deletion.
- **Repository cleanup** (owner: gitignore what is too large for GitHub, and anything with local paths or other
  sensitive information):
  - **Size:** no tracked file is larger than 14 MB, and all tracked files together are 86 MB, so nothing large had to
    come out. `.gitignore` adds checkpoint, archive and columnar-data patterns as a guard.
  - **Local paths:** 113 tracked files named the Spark's home directory or its hostname, mostly provenance fields in
    result JSONs (`input`, `tokenizer`, `swellm_src`, `hostname`). They were rewritten: the home directory became `~`,
    the hostname became `spark`, and in the systemd units the home directory became `%h`. No result value changed,
    every JSON still parses, and no tracked file records the sha256 of a rewritten file. The installed units in
    `~/.config/systemd/user/` are copies and were not touched.
  - **Identifiers:** this log's service-account id and the owner's personal CLI profile name are redacted (D-039,
    D-060). No secrets were found: no keys, tokens, passwords or e-mail addresses. Every commit's author is
    `tcelm <tcelm@localhost>`.
  - **Untracked:**
    - `configs/queues/spark.queue` (Spark queue lines with local paths) is now gitignored. The file itself was not
      changed, and the Spark queue service still reads it.
    - `gemini_report.md` (the external audit behind D-085) stays local and is gitignored.
  - **Added:** the throughput-probe records `reports/swe/runs/swe_tput_b{64,128}_0p5b/`, like the A probes already in
    git.
  - **History:** the commits already on GitHub still contain the old strings. Removing them would mean rewriting
    history and force-pushing every branch and tag. That would change every commit hash this log cites and that the VM
    and the Prelude bundles were checked against, so it is the owner's call.
- **Interim results:** `INTERIM_RESULTS.md` (new) collects the TCELM, swe_llm and Prelude-hosted results, with sources.
  `README.md` now opens with a short summary of the analyses and results and an updated status.
