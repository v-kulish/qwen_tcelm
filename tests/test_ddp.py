"""DDP path (cloud readiness): 2 ranks (gloo, sharing one GPU) must reproduce the single-process
run (same global batch -> same tokens per step; gradients averaged across ranks).

Criteria: step 1 identical (same data, same gradient, same update); steps 2-10 within 1e-4 (only
floating-point summation order differs); afterwards those differences are amplified by the steep
early loss descent (~0.3 nats/step here), so later steps are only checked loosely (< 5e-3)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import record

pytestmark = [pytest.mark.gpu, pytest.mark.slow]
ROOT = Path(__file__).resolve().parents[1]
ARGS = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=4", "model.n_heads=4", "model.n_kv_heads=2",
        "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
        "model.dn_head_v_dim=64", "model.attn_backend=sdpa_math", "data.seq_len=512", "data.global_batch_seqs=32",
        "data.synthetic=true", "train.total_steps=30", "train.warmup_steps=5", "train.peak_lr=1e-3",
        "train.compile=false", "train.deterministic=true", "train.val_every=0", "train.ckpt_every=0",
        "train.ckpt_milestones=[]", "train.diag_every=0", "train.log_every=10", "train.export_final=false"]


def _run(tmp, name, world, micro):
    env = {**os.environ, "TCELM_DIST_BACKEND": "gloo", "TCELM_SHARE_DEVICE": "1", "PYTHONPATH": str(ROOT / "src")}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}", "-m",
           "tcelm.train.trainer", "--config", str(ROOT / "configs/train/baseline.yaml"), *ARGS,
           f"run.out_dir={tmp}", f"run.name={name}", f"data.micro_batch_seqs={micro}"]
    if world == 1:
        cmd = [sys.executable, "-m", "tcelm.train.trainer", "--config", str(ROOT / "configs/train/baseline.yaml"), *ARGS,
               f"run.out_dir={tmp}", f"run.name={name}", f"data.micro_batch_seqs={micro}"]
    subprocess.run(cmd, check=True, env=env, cwd=ROOT, timeout=1800)
    return {json.loads(l)["step"]: json.loads(l)["loss"] for l in (Path(tmp) / name / "metrics.jsonl").read_text().splitlines()}


def test_ddp_matches_single_process(tmp_path):
    a = _run(tmp_path, "w1", 1, 8)
    b = _run(tmp_path, "w2", 2, 8)
    worst = max(abs(a[s] - b[s]) for s in a)
    record("DDP", world_sizes=[1, 2], backend="gloo(shared GPU)", worst_abs_loss_diff=worst, steps=len(a),
           diff_step1=abs(a[1] - b[1]), max_diff_steps_2_10=max(abs(a[s] - b[s]) for s in range(2, 11)))
    assert sorted(a) == sorted(b) == list(range(1, 31))
    assert a[1] == b[1]
    assert max(abs(a[s] - b[s]) for s in range(2, 11)) < 1e-4
    assert worst < 5e-3, worst
