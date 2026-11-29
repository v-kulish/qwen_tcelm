"""Graceful preemption: SIGTERM mid-run -> the trainer abandons the in-flight step, checkpoints the state
after the last completed update, exits with code 75; `--resume auto` then reproduces the uninterrupted
run bitwise (same micro-batch split, deterministic attention). Also checks the DONE marker."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import record

pytestmark = [pytest.mark.gpu, pytest.mark.slow]
ROOT = Path(__file__).resolve().parents[1]
ARGS = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=4", "model.n_heads=4", "model.n_kv_heads=2",
        "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
        "model.dn_head_v_dim=64", "model.attn_backend=sdpa_math", "data.seq_len=512", "data.global_batch_seqs=32",
        "data.micro_batch_seqs=4", "data.synthetic=true", "train.total_steps=40", "train.warmup_steps=5",
        "train.peak_lr=1e-3", "train.compile=false", "train.deterministic=true", "train.val_every=0",
        "train.ckpt_every=0", "train.ckpt_milestones=[]", "train.diag_every=0", "train.log_every=1",
        "train.export_final=false"]


def _cmd(tmp, name, extra=()):
    return [sys.executable, "-m", "tcelm.train.trainer", "--config", str(ROOT / "configs/train/baseline.yaml"), *ARGS,
            f"run.out_dir={tmp}", f"run.name={name}", *extra]


def _losses(p):
    return {r["step"]: r["loss"] for r in map(json.loads, Path(p).read_text().splitlines()) if "loss" in r}


def test_sigterm_checkpoint_and_resume(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run(_cmd(tmp_path, "ref"), check=True, env=env, cwd=ROOT, timeout=1800)
    proc = subprocess.Popen(_cmd(tmp_path, "pre"), env=env, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    for line in proc.stdout:
        if line.startswith("step     15"):
            proc.send_signal(signal.SIGTERM)
            t_sig = time.time()
            break
    out = proc.communicate(timeout=600)[0]
    rc, stop_s = proc.returncode, time.time() - t_sig
    assert rc == 75, (rc, out[-2000:])
    ckpts = sorted((tmp_path / "pre" / "checkpoints").glob("step_*"))
    assert ckpts and (ckpts[-1] / "COMPLETE").exists()
    st = json.loads((ckpts[-1] / "state.json").read_text())
    assert st.get("preempted") and st["step"] >= 15
    assert not (tmp_path / "pre" / "DONE").exists()
    subprocess.run(_cmd(tmp_path, "pre", ["run.resume=auto"]), check=True, env=env, cwd=ROOT, timeout=1800)
    a, b = _losses(tmp_path / "ref" / "metrics.jsonl"), _losses(tmp_path / "pre" / "metrics.jsonl")
    assert sorted(b) == list(range(1, 41))
    assert all(a[s] == b[s] for s in a), {s: (a[s], b[s]) for s in a if a[s] != b[s]}
    assert (tmp_path / "pre" / "DONE").exists()
    record("preempt", stopped_at_step=st["step"], stop_seconds=round(stop_s, 2), exit_code=rc,
           bitwise_equal_after_resume=True)
