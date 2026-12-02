# TCELM — E0 baseline and E1 geometry audit

Training stack for the TCELM research program (`docs/TCELM_Research_Blueprint.pdf`). The current task is
`docs/TASK_baseline_E1.md`: experiments **E0** (baseline pretraining, gate G0) and **E1** (geometry audit,
gate G1). E2 and later experiments are out of scope; their extension hooks are in place and disabled.

- Model: 476,720,592-parameter dense hybrid decoder, `[GatedDeltaNet ×3, GatedAttention] × 7`, Qwen3.5 layout
  (weights load into `transformers`' `Qwen3_5ForCausalLM`).
- Data: SmolLM2 tokenizer; 10.5B tokens of fineweb-edu-dedup (85%) + cosmopedia-v2 (15%); no code.
- Recipe: AdamW, WSD schedule, 2^20-token batches, 9,537 steps (≈10.0B tokens), decay branches at 2.5B/5B.

Every non-obvious choice is in [`DECISIONS.md`](DECISIONS.md). Acceptance-test results are appended to
`reports/test_results.jsonl`.

## Layout

```
configs/        data/ model/ train/ (baseline, seeds, sweep/, branches/, smoke)
src/tcelm/      model/  (model.py, kernels.py, loss.py)      data/ (download, prepare, loader, verify, tokenizer_checks)
                train/  (trainer, optim, checkpoint, bench)   eval/ (run.py, export_hf.py)
                hooks/  (aux.py, targets.py, flops.py: E2+ extension points, disabled)
scripts/        launch.sh, smoke.sh, t8_real_data.sh, cloud_preflight.sh, sync_data.sh, sync_ckpt.sh, memguard.sh
tests/          T1–T11 + hooks + DDP
reports/        systems.md, test_results.jsonl, tokenizer_checks.json, smoke/, bench_*.json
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

## Status (2026-12-02)

- **P0–P5 done.** Stack and tests (T1–T11, hooks, DDP, preemption, `stop_at_step`) pass; data built (10.5B tokens,
  stream hash `ff66050c…`); LR sweep done, peak LR 4e-3 (`reports/lr_sweep.md`, D-026). Seed 0 is complete: the
  10B main run and the 2.5B / 5B decay branches, on one preemptible Nebius H100 (~104k tok/s, MFU 0.35). Final
  in-training val_fwe 2.792 / 2.671 / 2.579 (D-028, D-029). Records: `reports/baseline_s0/`.
- **Seed-0 evaluation (Spark):** benchmarks for 2.5B / 5B / 10B and the SmolLM2-135M/360M references; per-document
  and packed full-size validation (`reports/eval/`, `scripts/eval_e0.sh`). Status report:
  `reports/status_2026-12-02.md`.
- **Phase 2** (`docs/TASK_P6_E1.md`):
  - P6 option C: seeds 1–4 to 2.5B, seeds 1–2 also to 5B, as one queue on `tcelm-a` (`configs/queues/p6.queue`),
    with H100 evaluation inside the queue (`scripts/eval_h100.sh`).
  - Then the final E0 report with the noise floor, and the E1 geometry audit on the Spark.
- **New evaluation set:** `val_fwe_clean` (D-031). Environment frozen in `env/` (D-032).

On the DGX Spark the smoke run averaged 9.7k tokens/s (11.0–11.6k with an idle desktop), i.e. ~10.5–12 days per
10B-token run. Run GPU jobs that are not the trainer or `tcelm.eval.run` under `scripts/memguard.sh` (D-024).
