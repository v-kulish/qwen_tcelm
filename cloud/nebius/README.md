# Training on Nebius preemptible (spot) GPU VMs

How to run the TCELM jobs (LR sweep, seeds 1–2, decay branches, or the whole seed 0) on Nebius AI Cloud
**preemptible** GPU VMs, so that preemptions cost minutes, not runs. Everything here is prepared; nothing has
been launched on your account. Docs were read on 2026-11-29 (sources at the end).

**Status of this kit:** the job lifecycle (preempt → stop checkpoint → automatic resume → DONE → no-op) and the
cloud-init templates were tested on the DGX Spark. The `nebius` CLI calls follow the documentation but were
**not executed**: there was no account access. Run each script with `DRY_RUN=1` first; it prints every cloud
command instead of executing it.

---

## 1. How preemption works on Nebius, and how this kit handles it

| Nebius behaviour (docs) | What this kit does |
|---|---|
| A preemptible VM can be stopped at any time: when capacity is needed for regular VMs, or when the spot price exceeds your cap | Every job runs as a systemd service that starts on every boot and resumes with `--resume auto` |
| **SIGTERM 60 s before the stop**, then SIGKILL | The trainer catches SIGTERM and abandons the in-flight step (weights only change at `optimizer.step()`). It checkpoints the last completed step to the shared filesystem and exits 75. Local test: stop checkpoint in 0.9 s, process gone 3.9 s after the signal; the resumed run is bitwise identical to an uninterrupted one |
| The VM is **STOPPED, not deleted**; disks and filesystems are kept; a dynamic public IP is released | Repo, venv, data and all runs live on a **shared filesystem**, so nothing is lost. Scripts look up the IP every time |
| Nothing restarts the VM automatically (recovery policy must be `FAIL`) | `watchdog.sh` (on your machine) restarts STOPPED VMs, retrying until capacity returns, and stops or deletes them once their job writes `DONE` |
| Price: follow the spot price, or cap it with a pricing policy (max $/GPU-hour) | `SPOT_PRICING=follow` (default) or `policy` + `SPOT_POLICY_ID` |
| Shutting a VM down from inside (`sudo shutdown`) counts as a failure: it reboots and keeps billing | Never do that. Use `gpu_vm.sh stop <vm>` |

Hard failures without the 60 s notice lose at most ~20 minutes: rolling checkpoints every 20 minutes
(`JOB_DEFAULT_ARGS="train.ckpt_every_minutes=20"`), on top of the regular 250-step checkpoints and the milestones.

```
your machine (Spark)                      Nebius project, region eu-north1
  cloud/nebius/*.sh ── nebius CLI ──▶  preemptible GPU VM(s) ──virtiofs──▶ shared filesystem /mnt/tcelm
  watchdog.sh  (start/stop VMs)           tcelm-job.service (every boot)      repo/  venv/  repo/data/  repo/runs/
  fetch.sh     (rsync results) ◀── ssh ──
```

## 2. One-time setup

1. **Install the CLI and log in** (on your machine; docs: CLI quickstart):
   ```bash
   curl -sSL https://artifacts.nebius.cloud/cli/install.sh | bash && exec -l $SHELL
   nebius profile create        # interactive: endpoint api.nebius.cloud, federation auth.nebius.com, your project ID
   sudo apt-get install -y jq rsync
   ```
   Project and tenant IDs: `nebius iam v2 project list --parent-id <tenant_ID>` (or copy them in the web console).
2. **SSH key** (if you have none): `ssh-keygen -t ed25519`.
3. **Configure:** `cp cloud/nebius/config.env.example cloud/nebius/config.env` and fill in `PROJECT_ID`,
   `TENANT_ID`, and optionally `SUBNET_ID` / `REGION` / GPU type. `config.env` is git-ignored.
4. **Check capacity, quota and price; create the shared filesystem:**
   ```bash
   DRY_RUN=1 cloud/nebius/setup.sh     # prints what it would do
   cloud/nebius/setup.sh               # shows preemptible platforms, capacity advisor, quotas, spot price/hour;
                                       # asks before creating the 256 GiB filesystem (~$20/month)
   ```
   Defaults per the docs: 8 preemptible VMs per region (`compute.instance.preemptible.count`), 8 H100 or H200
   GPUs in eu-north1. H100 exists only in **eu-north1**; H200 in eu-north1, eu-west1, us-central1, eu-north2.
5. **Prepare the filesystem** (repo + venv + data) with a temporary CPU VM:
   ```bash
   cloud/nebius/prep.sh
   ```
   - Copies this checkout, including `.git`, so runs record the commit; commit before you sync.
   - Builds the venv from `requirements.lock`: the same pinned versions as the Spark, as x86_64 wheels.
   - `DATA_MODE=rebuild` (default) rebuilds the 10.5B-token dataset from the Hub, at pinned revisions with the
     same `data_seed`. It then requires the stream hash to equal the Spark's
     (`ff66050c…63b`, in `data/manifest.json`). This avoids uploading ~22 GB over your home connection.
     On a mismatch it stops; then use `DATA_MODE=upload`, which rsyncs `data/` from your machine.
   - Asks before deleting the prep VM. The filesystem stays.

   To push newer code later: `cloud/nebius/prep.sh sync-code`. It needs a running VM that mounts the
   filesystem; re-create the prep VM or set `PREP_VM` to a GPU VM.

## 3. Running jobs

One VM = one job (config + run name), stored in `/etc/tcelm/job.env` on the VM.

```bash
# 0) Preflight a fresh 8-GPU VM (NCCL bandwidth, PCIe, disk, tests T1-T4/T7, 50-step throughput):
cloud/nebius/gpu_vm.sh create tcelm-a 8 configs/train/baseline_s1.yaml baseline_s1 --preflight
cloud/nebius/watchdog.sh tcelm-a          # stops the VM when the preflight is done; then read the report:
cloud/nebius/gpu_vm.sh start tcelm-a && cloud/nebius/gpu_vm.sh ssh tcelm-a   # runs/_preflight/<host>_*/summary.txt

# 1) Reuse the same VM for a real job (no re-create needed):
cloud/nebius/gpu_vm.sh set-job tcelm-a configs/train/baseline_s1.yaml baseline_s1

# 2) LR sweep: three 1-GPU spot VMs in parallel (preset 1gpu-16vcpu-200gb)
for lr in 1e-3 2e-3 4e-3; do cloud/nebius/gpu_vm.sh create tcelm-sw-$lr 1 configs/train/sweep/lr_$lr.yaml sweep_lr$lr; done

# 3) Decay branches start from a parent milestone checkpoint on the filesystem:
cloud/nebius/gpu_vm.sh create tcelm-b1 8 configs/train/branches/decay_2p5B.yaml baseline_s1_d2p5B \
    --resume-from runs/baseline_s1/checkpoints/step_001907 -- train.init_seed=1 run.branch_of=baseline_s1@1907

# 4) Keep them alive until done (run in tmux/screen on an always-on machine, e.g. the Spark):
cloud/nebius/watchdog.sh tcelm-a tcelm-sw-1e-3 tcelm-sw-2e-3 tcelm-sw-4e-3          # add --delete-when-done to delete

# 5) Or several jobs one after another on ONE VM (a queue file in the repo; sync it to the filesystem first):
PREP_VM=tcelm-a cloud/nebius/prep.sh sync-code
cloud/nebius/gpu_vm.sh set-queue tcelm-a configs/queues/lr_sweep.queue    # 3 sweep points back to back, ~8.4 h
cloud/nebius/watchdog.sh tcelm-a                                          # stops the VM when the whole queue is done

# 6) Progress in the terminal (read-only; a line every 120 steps ≈ 20 min on 1 H100, events immediately):
cloud/nebius/progress.sh tcelm-a                  # --every STEPS, --poll SECONDS, --for MINUTES
```

**Queues** (`JOB_KIND=queue`, `run_job.sh`): each line of the queue file is `<config> <run> [overrides...]`. Every
boot skips finished runs (`runs/<run>/DONE`), resumes the first unfinished one from its latest checkpoint, and
continues down the list. `runs/_queues/<queue>.current` names the run in progress; `runs/_queues/<queue>.DONE`
marks the end. Tested locally with a process-group SIGTERM in the middle of the first job: stop checkpoint 0.5 s,
exit 75, the next boot resumed it and ran the second job, a third boot was a no-op.

Useful while running: `gpu_vm.sh status|logs|ssh <vm>`, and on the VM
`tail -f /mnt/tcelm/repo/runs/<run>/metrics.jsonl`. `watchdog.sh` prints step, loss, tokens/s, MFU and the age of the
last metrics line every 2 minutes, warns after 30 minutes without progress, and logs to `cloud/nebius/state/watchdog.log`.

**Batch and data order are identical to the Spark runs.** The global batch stays 256 × 4096. 8 GPUs → micro 8 ×
accum 4; 1 GPU → micro 8 × accum 32. A run can move between the Spark and Nebius at any checkpoint
(`fetch.sh <vm> <run> --checkpoints`, or upload a checkpoint with `rsync` through a VM).

## 4. Results, costs, teardown

- **Fetch results:** `cloud/nebius/fetch.sh <vm> <run>` copies metrics, configs, env records, logs and HF exports
  (small). `--checkpoints` also copies the full checkpoints (~5.7 GB each).
- **What costs money:** running GPU VMs at the spot price (query: `setup.sh`). Boot disks of stopped VMs
  (100 GiB ≈ $7/month each) and the shared filesystem ($0.08 per GiB-month) cost even when idle. A STOPPED VM has
  no GPU charge. Same-region egress to Object Storage is free; egress to the internet is charged.
- **Cap spending:** create a pricing policy
  (`nebius billing pricing-policy create --parent-id <project> --name tcelmcap --compute-instance-spec-v1-platform gpu-h100-sxm --pricing-max-price-v1-max-price <USD/GPU-h>`),
  then set `SPOT_PRICING=policy` and `SPOT_POLICY_ID`. When the spot price exceeds the cap, VMs are preempted
  and cannot start; the watchdog keeps retrying.
- **Teardown:** `cloud/nebius/teardown.sh <vm>...` (VMs + boot disks).
  `cloud/nebius/teardown.sh --filesystem` deletes the filesystem with **all** runs and data (asks twice).

## 5. Measured throughput and wall-clock

Preflight on `tcelm-a` (1× H100 80GB HBM3, 2026-11-29): **102.5k tokens/s, MFU 0.34**; tests T1–T4 + T7 pass;
a full checkpoint writes to the shared filesystem in 11.5 s. Report: `reports/cloud/preflight_tcelm-a_h100/`.

| Job | 1× H100 (measured rate) | 8× H100 (est., ~93% scaling; run an 8-GPU preflight first) |
|---|---|---|
| LR sweep point (1B tokens) | ~2.7 h | ~22 min |
| Full run (10B) | ~27 h | ~3.6 h |
| Full run + both decay branches (+1.43B) | ~31 h | ~4.2 h |

At the "Costsave" cap ($3 per GPU-hour), a sweep point costs at most ~$8 and a 10B run at most ~$81 of GPU time
(the spot price is usually lower). `cloud_preflight.sh` fails loudly if MFU < 0.20, all-reduce bandwidth is too
low, or a checkpoint takes > 40 s to write. Report to the owner before training in that case (TASK 7.3).

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `start` keeps failing in the watchdog log | No spot capacity, or the spot price is above your policy cap. It keeps retrying. Check `setup.sh` (capacity advisor) or switch `GPU_PLATFORM` to `gpu-h200-sxm` / another region (the filesystem is regional: create one there and re-run `prep.sh`) |
| VM RUNNING but no progress | `gpu_vm.sh logs <vm>`. systemd gives up after 4 crashes per hour (`StartLimitBurst`); fix, then `gpu_vm.sh set-job ...` to restart |
| VM in ERROR | Delete it and create a new one with the same job; checkpoints are on the filesystem, so it resumes |
| `prep.sh` stream hash mismatch | The rebuilt data differs from the Spark's; use `DATA_MODE=upload` |
| Need to stop a job by hand | `gpu_vm.sh stop <vm>` (the job checkpoints and exits gracefully), later `gpu_vm.sh start <vm>` |

## Sources (Nebius docs, read 2026-11-29)
- [Preemptible virtual machines](https://docs.nebius.com/compute/virtual-machines/preemptible)
- [Create a VM](https://docs.nebius.com/compute/virtual-machines/manage) · [`nebius compute instance create`](https://docs.nebius.com/cli/reference/compute/instance/create) · [VM lifecycle](https://docs.nebius.com/compute/virtual-machines/lifecycle) · [Stop and start](https://docs.nebius.com/compute/virtual-machines/stop-start)
- [Compute quickstart](https://docs.nebius.com/compute/quickstart) · [CLI quickstart](https://docs.nebius.com/cli/quickstart) · [Connect to a VM](https://docs.nebius.com/compute/virtual-machines/connect)
- [VM types / GPU platforms](https://docs.nebius.com/compute/virtual-machines/types) · [Boot disk images](https://docs.nebius.com/compute/storage/boot-disk-images) · [Capacity advisor](https://docs.nebius.com/compute/virtual-machines/capacity-advisor)
- [Storage types](https://docs.nebius.com/compute/storage/types) · [Using shared filesystems](https://docs.nebius.com/compute/storage/use) · [Quotas](https://docs.nebius.com/compute/resources/quotas-limits) · [Pricing policies](https://docs.nebius.com/signup-billing/manage-pricing-policy)
- [Object Storage quickstart](https://docs.nebius.com/object-storage/quickstart) · [Object Storage pricing](https://docs.nebius.com/object-storage/resources/pricing)
