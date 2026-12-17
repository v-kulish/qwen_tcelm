# qwen_tcelm: the TCELM program and the swe_llm tokenizer screens

This repository holds the training, evaluation and analysis stack for two lines of small language model research. It
ran on one preemptible H100 (Nebius) and a DGX Spark.

- **TCELM** (`docs/TCELM_Research_Blueprint.pdf`):
  - a 476.7M-parameter hybrid decoder, `[Gated DeltaNet × 3, gated attention] × 7` in the Qwen3.5 layout (weights load
    into `transformers`' `Qwen3_5ForCausalLM`);
  - trained from scratch on 10.5B tokens of FineWeb-Edu-dedup and Cosmopedia-v2 with the SmolLM2 tokenizer;
  - a five-seed baseline, descriptive analyses of its internal states, and screens of training interventions.
  - The program is closed at this scale (tag `tcelm-interventions-2026-12`).
- **swe_llm** (branch `swe`): does a morphology-aware tokenizer give a better Swedish model than byte-level BPE at
  equal documents? 0.5B models on the `swe-data-v1` release, on the same stack.
- **Prelude 9B** (a separate project): the H100 queue also ran two of its steps, X-d0 and Part C Stage 1. Their
  results are summarized here; the project's own repository has the details.

Only results are published here. Training data, model weights and per-item benchmark outputs stay local.

## Results so far

The detailed breakdown is in **[`INTERIM_RESULTS.md`](INTERIM_RESULTS.md)**. The final TCELM report is
[`reports/TCELM_results_2026-12.md`](reports/TCELM_results_2026-12.md), and [`reports/README.md`](reports/README.md)
indexes every report. Every decision, deviation and incident is logged in [`DECISIONS.md`](DECISIONS.md).

- **TCELM baseline.**
  - Seeds: 5 to 2.5B tokens, 3 to 5B, 1 to 10B.
  - Per-document bpb on `val_fwe_clean`: 0.878, 0.841 and 0.813 at 2.5B, 5B and 10B.
  - The seed SD at 2.5B is 0.00055 bpb, so the noise floor is T = 0.0011.
- **TCELM interventions: none helped at 2.5B tokens.**
  - Three future-state auxiliary losses (E2): one negative, two neutral.
  - A context register: neutral.
  - Protected slow DeltaNet heads: negative, and not a valid test.
  - Two initialization head starts: neither qualified.
  - Two analysis gates failed: contextual displacement (E4) and energy reranking (E7).
- **TCELM descriptive findings,** replicated in 7 models across two external families:
  - the late-layer state has a slow document component, but it is a minority of the variance;
  - lookahead beyond a running mean is one token deep;
  - Gated DeltaNet memory is limited by overwriting, not by decay.
- **swe_llm Stage 1.** The morphology-aware tokenizer B_128k is a *candidate* under the registered rule:
  - −0.0031 bpb (`val`) and −0.0029 (`val_sv`) against three byte-level-BPE A_128k seeds, with thresholds of
    0.0028 / 0.0031;
  - one B seed only;
  - at equal compute A is ahead, because B needs 11% more steps for the same documents.
- **swe_llm extra screens.** B_64k lies between A and B_128k, and Bm_128k is neutral. Benchmarks show no regression
  for any arm.
- **Prelude Part C (latent plans).** Stage 1 (C1) failed its gate G0: the best learned posterior gained 3.2% (sv) and
  2.1% (en), against the required 6% / 3%. Part C stopped there, as preregistered.

Acceptance-test results are appended to `reports/test_results.jsonl`.

## Layout

```
configs/        data/ model/ train/ (baseline, seeds, sweep/, branches/, e2/, a_track/, headstart/, swe/, smoke)
src/tcelm/      model/  (model.py, kernels.py, loss.py)      data/ (download, prepare, loader, verify, tokenizer_checks)
                train/  (trainer, optim, checkpoint, bench)   eval/ (run.py, export_hf.py, minimal_pairs.py)
                hooks/  (aux.py, targets.py, flops.py: E2 extension points, off by default)
                analysis/ e2/ e4/ e7/ (analyses and experiment code), tokenizer.py (swe tokenizers)
scripts/        launch.sh, smoke.sh, t8_real_data.sh, cloud_preflight.sh, sync_data.sh, sync_ckpt.sh, memguard.sh,
                compat_check.py (old vs new code on every TCELM config), swe_*.py (swe analyses)
cloud/          nebius/ (preemptible-VM kit, watchdog), systemd/ (user units)
docs/           blueprint, task briefs, prereg/ (preregistrations and dated amendments)
tests/          T1–T11 + hooks + DDP + analysis + swe
reports/        results and run records (metrics, evals, figures); index in reports/README.md, swe in reports/swe/
data/           (not in git) raw/ work/ train/ val/ + manifest.json, unigram_counts.npz
runs/           (not in git) one directory per run: config.resolved.yaml, env_*.json, metrics.jsonl,
                checkpoints/, exports/
```

## Environment

DGX Spark (aarch64, GB10) — what this repo was validated with:

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.0
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install -e .
```

Container (multi-arch, NGC PyTorch base; see DECISIONS D-001):

```bash
docker buildx build --platform linux/arm64,linux/amd64 -f docker/Dockerfile -t <registry>/tcelm:0.1 --push .
```

## 1. Prepare data (≈ 37 GB download, ≈ 1 h tokenize/build on 20 cores)

```bash
.venv/bin/python -m tcelm.data.download --config configs/data/smollm_10b.yaml    # seeded file selection + sha256
.venv/bin/python -m tcelm.data.prepare tokenize --workers 4                      # per-file token bins
.venv/bin/python -m tcelm.data.prepare build --workers 8                         # val carve-out, interleave, shards,
                                                                                  # dedup, unigram counts, manifest
.venv/bin/python -m tcelm.data.verify                                             # sha256 vs data/manifest.json
.venv/bin/python -m tcelm.data.tokenizer_checks                                   # reports/tokenizer_checks.json
```

Outputs: `data/train/shard_*.bin` (uint16, 100M tokens each) + `doc_index.npy` + `doc_meta.npz`;
`data/val/{val_fwe,val_cosmo,val_web_raw,val_long}{,_small}.{bin,idx.npz,texts.parquet}`, `probe_docs.npz`;
`data/unigram_counts.npz`; `data/manifest.json` (sources and checksums, seeds, mix, counts, dedup and 13-gram
statistics, stream hash).

## 2. Tests

```bash
.venv/bin/python -m pytest tests -q                 # everything (T8 + DDP take ~5 min)
.venv/bin/python -m pytest tests -q -m "not slow"   # fast subset (~2 min)
scripts/t8_real_data.sh                             # T8 on real data, full model (~50 min on the Spark)
```

## 3. Train

One command on every platform (single process on the Spark, `torchrun` + DDP when several GPUs are visible):

```bash
scripts/launch.sh configs/train/baseline.yaml                          # seed 0, 9,537 steps
scripts/launch.sh configs/train/baseline.yaml --resume auto            # resume the latest checkpoint of that run
scripts/launch.sh configs/train/baseline_s1.yaml                       # seed 1 (seed 2 likewise)
scripts/launch.sh configs/train/sweep/lr_4e-3.yaml                     # LR sweep point (1B tokens)
# decay branches (seed 0 shown; for other seeds add run.name=baseline_sN_d2p5B)
scripts/launch.sh configs/train/branches/decay_2p5B.yaml --resume runs/baseline_s0/checkpoints/step_001907
scripts/launch.sh configs/train/branches/decay_5B.yaml   --resume runs/baseline_s0/checkpoints/step_003815
```

Any config value can be overridden on the command line (`train.peak_lr=3e-3`, `data.micro_batch_seqs=4`, ...);
the resolved config is written to `runs/<name>/config.resolved.yaml`. Micro-batch and accumulation are derived
from world size and memory (`accum = 256 / (world × micro)`); they never change which tokens a step sees.

Each run directory records the resolved config, git commit, container digest (or `none (venv)`), library
versions, `nvidia-smi -q`, device capability, data-manifest hash, parameter/FLOP accounting and the
checkpoint lineage (`env_step*.json`). Metrics go to `metrics.jsonl` every step: CE, z-loss, grad norm, LR,
tokens/s, MFU, memory, and GPU temperature, power and SM clock. Every 100 steps: per-layer residual RMS,
attention max logit, DeltaNet α/β and state norm, output-gate mean, update/weight ratios. Every 250 steps:
`val_*_small` loss and bits/byte.

**Checkpoints:** full checkpoints every 250 steps (last 3 kept), permanent at steps 1,907 / 3,815 / 7,629
and the final step; weights-only HF exports every 1B tokens (seed 0) and of every final model
(`runs/<run>/exports/`).

**Resume on other hardware:** copy the checkpoint (`scripts/sync_ckpt.sh`), then `--resume <ckpt>`. The data
position is the global step; T8 shows resumes with a different micro-batch split match the uninterrupted run.

## 4. Evaluate and export

```bash
.venv/bin/python -m tcelm.eval.export_hf --ckpt runs/baseline_s0/checkpoints/step_009537 --out exports/s0_10B
.venv/bin/python -m tcelm.eval.run internal --ckpt <ckpt> --out reports/eval/<name>.json       # val loss/bpb, deciles, ECE, val_long
.venv/bin/python -m tcelm.eval.run docval   --ckpt <ckpt> --out ...                            # per-document protocol
.venv/bin/python -m tcelm.eval.run hfval    --model HuggingFaceTB/SmolLM2-360M --out ...       # same protocol, HF model
.venv/bin/python -m tcelm.eval.run bench    --model exports/s0_10B --out ...                   # lm-eval (8 tasks, 0-shot)
```

## 5. Cloud (Nebius, used for P4–P6)

**Nebius preemptible (spot) VMs:** see [`cloud/nebius/README.md`](cloud/nebius/README.md): shared-filesystem setup,
hash-verified data rebuild, self-resuming jobs (SIGTERM → stop checkpoint → resume on next boot), a watchdog that
restarts preempted VMs, and teardown. Generic object-storage flow for any provider:

```bash
TCELM_REMOTE=s3:bucket/tcelm scripts/sync_data.sh up        # from the Spark
# on the rented machine (inside the container):
TCELM_REMOTE=s3:bucket/tcelm scripts/sync_data.sh down      # verifies every shard's sha256
scripts/cloud_preflight.sh                                   # topology, NCCL, PCIe, disk, T1–T4/T7, 50-step throughput
scripts/launch.sh configs/train/baseline_s1.yaml
TCELM_REMOTE=s3:bucket/tcelm scripts/sync_ckpt.sh up-run runs/baseline_s1
```

## Status (2026-12-15)

- **TCELM:** final. The baseline, the analyses (E1, A1, EJ, X1, E4, E7) and the intervention screens (E2, A-track,
  head starts) are done. The R1 blind study is parked.
- **swe_llm:** Stage 1 and the B64 and Bm screens are done. Stage 2, B s1 and Bm s1 (or a closing write-up) wait for
  the owner.
- **Prelude:** X-d0 is complete. Part C ended after C1 (G0 failed).
- **The H100** is stopped, and nothing is queued.

**Compute:** about 248 H100 GPU-hours in all (`INTERIM_RESULTS.md` §4). The Spark runs evaluations and analyses. Its
smoke run averaged 9.7k tokens/s, about 10.5–12 days per 10B-token run. Run GPU jobs that are not the trainer or
`tcelm.eval.run` under `scripts/memguard.sh` (D-024).
