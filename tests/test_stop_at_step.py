"""stop_at_step (TASK_P6_E1 §3.1, §3.3) on a tiny model with synthetic data and deterministic attention:
- the trunk stops after update S with a permanent checkpoint and a STOPPED_AT marker; its LR and losses up to S
  equal an uninterrupted run's (the schedule is unchanged);
- the stop probe's loss for update S+1 equals (exactly) both the uninterrupted run's loss at S+1, the first loss
  of a decay branch resumed from the stop checkpoint, and the first loss of the trunk resumed to a later stop;
- the trunk resume logs a passing resume check (step, LR, data position, optimizer-state fingerprint);
- the env record carries the step-0 batch hash and the init-parameter fingerprint (different for another seed)."""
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
        "data.micro_batch_seqs=4", "data.synthetic=true", "train.total_steps=30", "train.warmup_steps=5",
        "train.peak_lr=1e-3", "train.compile=false", "train.deterministic=true", "train.val_every=0",
        "train.ckpt_every=0", "train.ckpt_milestones=[]", "train.diag_every=0", "train.log_every=1",
        "train.export_final=false", "train.decay_start=24"]


def _run(tmp, name, extra=(), env=None):
    cmd = [sys.executable, "-m", "tcelm.train.trainer", "--config", str(ROOT / "configs/train/baseline.yaml"), *ARGS,
           f"run.out_dir={tmp}", f"run.name={name}", *extra]
    subprocess.run(cmd, check=True, env=env, cwd=ROOT, timeout=1800)


def _recs(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()]


def test_stop_at_step_probe_and_resumes(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    _run(tmp_path, "ref", env=env)                                                 # uninterrupted, 30 updates
    _run(tmp_path, "trunk", ["train.stop_at_step=10"], env=env)                    # stops after update 10
    _run(tmp_path, "trunk", ["train.stop_at_step=20", "run.resume=auto"], env=env)  # trunk resume 10 -> 20
    _run(tmp_path, "branch", ["train.total_steps=13", "train.decay_start=10",       # decay branch from step 10
                              f"run.resume={tmp_path}/trunk/checkpoints/step_000010"], env=env)
    _run(tmp_path, "seed1", ["train.stop_at_step=2", "train.init_seed=1"], env=env)

    ref = {r["step"]: r for r in _recs(tmp_path / "ref/metrics.jsonl") if "loss" in r and "event" not in r}
    trunk = _recs(tmp_path / "trunk/metrics.jsonl")
    tr = {}
    for r in trunk:
        if "loss" in r and "event" not in r:
            tr.setdefault(r["step"], r)
    probe = next(r for r in trunk if r.get("event") == "stop_probe")
    check = next(r for r in trunk if r.get("event") == "resume_check")
    branch = {r["step"]: r for r in _recs(tmp_path / "branch/metrics.jsonl") if "loss" in r and "event" not in r}

    # trunk: same LR and losses as the uninterrupted run up to the stop and after the resume
    assert sorted(tr) == list(range(1, 21))
    assert all(tr[s]["lr"] == ref[s]["lr"] and tr[s]["loss"] == ref[s]["loss"] for s in tr), \
        {s: (tr[s]["loss"], ref[s]["loss"]) for s in tr if tr[s]["loss"] != ref[s]["loss"]}
    m10 = json.loads((tmp_path / "trunk/STOPPED_AT_000010.json").read_text())
    assert m10["step"] == 10 and m10["stop_probe"]["step"] == 11
    assert (tmp_path / "trunk/STOPPED_AT_000020.json").exists() and not (tmp_path / "trunk/DONE").exists()
    st10 = json.loads((tmp_path / "trunk/checkpoints/step_000010/state.json").read_text())
    assert st10["milestone"] is True and st10["optim_fingerprint"]
    # stop probe == uninterrupted step 11 == branch's first step == trunk-resume's step 11 (exact)
    assert probe["step"] == 11
    assert probe["loss"] == ref[11]["loss"] == branch[11]["loss"] == tr[11]["loss"], \
        (probe["loss"], ref[11]["loss"], branch[11]["loss"], tr[11]["loss"])
    assert branch[11]["lr"] != ref[11]["lr"]  # the branch decays from step 10 (its schedule differs)
    # resume check on the trunk resume
    assert check["step"] == 10 and check["lr_match"] and check["data_position_match"] and check["optim_match"]
    # env records: same step-0 batch, different init for another seed
    e0 = json.loads((tmp_path / "trunk/env_step000000.json").read_text())
    e1 = json.loads((tmp_path / "seed1/env_step000000.json").read_text())
    assert e0["data_check"]["step0_batch_sha256"] == e1["data_check"]["step0_batch_sha256"]
    assert e0["init_param_fingerprint"] and e0["init_param_fingerprint"] != e1["init_param_fingerprint"]
    record("stop_at_step", probe_loss=probe["loss"], ref_step11=ref[11]["loss"], branch_step11=branch[11]["loss"],
           trunk_resume_step11=tr[11]["loss"], resume_check=check)
