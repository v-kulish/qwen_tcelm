# NAISS Day-1 Launch Kit (`280M × 6B`, ~20 tpp)

Ready-to-submit SLURM + `torchrun` DDP kit for NAISS GPU clusters (Berzelius / Alvis / Dardel) implementing the Phase 1B screening matrix from [`docs/Adaptive_Compression_TwoClock_Blueprint.md`](../../docs/Adaptive_Compression_TwoClock_Blueprint.md).

## 1. Pre-Flight Checklist (Before First Submission)
1. Sync `data/train`, `data/val`, `data/manifest.json` (and `data/unigram_counts.npz`) to fast node-local or project scratch storage and verify `SHA256` against `data/manifest.json`.
2. Verify environment & kernels on 1 GPU:
   ```bash
   .venv/bin/python scripts/phase1/verify_tier_a.py --mode budget \
     --configs configs/train/phase1/naiss_280m_*.yaml
   .venv/bin/python scripts/compat_check.py --old 8893be4 --parts train export --configs configs/train/baseline.yaml
   ```
3. Confirm clean git state (`git status --short` empty) so `launch_guard` records `dirty: false` (`M23`).

## 2. Wave 1 Submission Order (~10–12 H100-h per 6B run; ~1.5h wall-clock on 8×H100)

```bash
ACCT=NAISS2026-X-XXX   # replace with your NAISS allocation ID

# 1. Primary 3:1 Hybrid Baseline B1 (3 seeds for noise floor T_hyb = 2*SD)
sbatch --account=$ACCT --gpus-per-node=8 --time=03:00:00 scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_6b_b1.yaml
sbatch --account=$ACCT --gpus-per-node=8 --time=03:00:00 scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_6b_b1.yaml run.name=naiss_280m_6b_b1_s1 train.init_seed=1
sbatch --account=$ACCT --gpus-per-node=8 --time=03:00:00 scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_6b_b1.yaml run.name=naiss_280m_6b_b1_s2 train.init_seed=2

# 2. Dense B0 ceiling & Pure-GDN B2 copy floor
sbatch --account=$ACCT --gpus-per-node=8 --time=03:00:00 scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_6b_b0.yaml
sbatch --account=$ACCT --gpus-per-node=8 --time=03:00:00 scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_6b_b2.yaml

# 3. Empirical TE/FE curve & S2 branch off B1 seed-0 milestones (after b1_s0 completes)
sbatch --account=$ACCT --gpus-per-node=8 --time=01:00:00 scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_b1_d4B.yaml --resume runs/naiss_280m_6b_b1_s0/checkpoints/step_003052
sbatch --account=$ACCT --gpus-per-node=8 --time=01:00:00 scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_s2_freeze_lin.yaml --resume runs/naiss_280m_6b_b1_s0/checkpoints/step_004578

# 4. Track 2 (Two-Clock) & Track 3B (LZ-Pre) screening arms
sbatch --account=$ACCT --gpus-per-node=8 --time=03:00:00 scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_6b_tc_h3.yaml
sbatch --account=$ACCT --gpus-per-node=8 --time=03:00:00 scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_6b_tc_h3_gdn_ed.yaml
sbatch --account=$ACCT --gpus-per-node=8 --time=03:00:00 scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_6b_tc_c1.yaml
sbatch --account=$ACCT --gpus-per-node=8 --time=03:00:00 scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_6b_lz_pre.yaml
```

## 3. Built-In Safeguards
- **Preemption-safe (`#SBATCH --signal=B:TERM@180` + `--requeue`):** `tcelm.train.trainer` traps `SIGTERM`, writes a clean stop checkpoint, and exits with code `75`; the script automatically calls `scontrol requeue` and resumes via `--resume auto`.
- **Automated 3-Budget & Copy Eval:** Every completed run automatically runs `verify_tier_a.py --mode reload` (`M14`), `docval --exact-bytes` (`M4`), and `copy_lookup --kv-prompts 64 --bench-latency` (`M6`).
