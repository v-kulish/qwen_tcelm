"""E2 screen gates (scripts/e2_gate.py): the pre-registered conditional rules for runs 4 and 7, on fake H100 eval outputs."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = [(0.8775, 0.9188), (0.8767, 0.9177), (0.8776, 0.9189), (0.8782, 0.9194), (0.8770, 0.9182)]  # 5 seeds


def _write(tmp, seed, tag, fwe, web):
    d = tmp / "runs/_eval_h100" / f"s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"docval_{tag}.json").write_text(json.dumps({"sets": {"val_fwe_clean": {"bpb": fwe}, "val_web_raw": {"bpb": web}}}))


def _setup(tmp, runs):
    for k, (f, w) in enumerate(BASE):
        _write(tmp, k, "2p5B", f, w)
    for n, (f, w) in runs.items():
        _write(tmp, 0, f"e2r{n}", f, w)
    (tmp / "runs/_queues").mkdir(parents=True, exist_ok=True)


def _gate(tmp, which):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/e2_gate.py"), which], cwd=tmp, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return [json.loads(x) for x in (tmp / "reports/e2_screen/decisions.jsonl").read_text().splitlines()][-1]


def test_run4_skipped_when_high_dose_not_worse(tmp_path):
    _setup(tmp_path, {3: (0.8760, 0.9170), 5: (0.8761, 0.9171)})
    e = _gate(tmp_path, "run4")
    assert e["decision"] == "skip"
    assert (tmp_path / "runs/e2_r4_main_low/DONE").exists() and (tmp_path / "runs/e2_r4_main_low_d2p5B/DONE").exists()
    assert (tmp_path / "runs/_queues/e2_screen.eval_e2_r4_main_low.DONE").exists()


def test_run4_runs_when_high_dose_worse(tmp_path):
    _setup(tmp_path, {3: (0.8760, 0.9170), 5: (0.8800, 0.9171)})  # +0.004 on val_fwe_clean >> 2 SD
    e = _gate(tmp_path, "run4")
    assert e["decision"] == "run" and not (tmp_path / "runs/e2_r4_main_low/DONE").exists()


def test_run7_only_if_main_beats_baseline_and_both_controls(tmp_path):
    # run 3 beats the baseline mean by ~0.005 (> 2 SD) and both controls by > threshold
    _setup(tmp_path, {3: (0.8720, 0.9130), 5: (0.8760, 0.9180), 1: (0.8770, 0.9185), 2: (0.8772, 0.9184)})
    e = _gate(tmp_path, "run7")
    assert e["decision"] == "run" and e["passing_doses"] == [3]
    assert not (tmp_path / "runs/e2_r7_next_state_k1/DONE").exists()


def test_run7_skipped_when_controls_match(tmp_path):
    _setup(tmp_path, {3: (0.8720, 0.9130), 5: (0.8760, 0.9180), 1: (0.8722, 0.9131), 2: (0.8772, 0.9184)})
    e = _gate(tmp_path, "run7")
    assert e["decision"] == "skip" and (tmp_path / "runs/e2_r7_next_state_k1/DONE").exists()


def test_run7_asks_owner_when_run4_ran(tmp_path):
    _setup(tmp_path, {3: (0.8720, 0.9130), 5: (0.8800, 0.9180), 4: (0.8740, 0.9150), 1: (0.8770, 0.9185),
                      2: (0.8772, 0.9184)})
    e = _gate(tmp_path, "run7")
    assert e["decision"] == "ask_owner" and (tmp_path / "runs/e2_r7_next_state_k1/DONE").exists()


def test_gate_refuses_to_guess_without_evals(tmp_path):
    _setup(tmp_path, {3: (0.8760, 0.9170)})
    r = subprocess.run([sys.executable, str(ROOT / "scripts/e2_gate.py"), "run4"], cwd=tmp_path, capture_output=True,
                       text=True)
    assert r.returncode != 0
