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


# D-053 (2026-12-04): run 6's lambda from the better of runs 3 / 4, and the conditional slot
def test_select6_tie_keeps_lambda_ref(tmp_path):
    _setup(tmp_path, {3: (0.8780, 0.9190), 4: (0.8785, 0.9192)})  # 0.0005 apart < T
    e = _gate(tmp_path, "select6")
    assert e["within_T"] and e["decision"] == "run 6"
    assert (tmp_path / "runs/e2_r6q_ema_teacher_lq/DONE").exists() and not (tmp_path / "runs/e2_r6_ema_teacher/DONE").exists()


def test_select6_run4_better_takes_quarter_lambda(tmp_path):
    _setup(tmp_path, {3: (0.8790, 0.9195), 4: (0.8770, 0.9180)})  # run 4 lower by 0.002 > T
    e = _gate(tmp_path, "select6")
    assert e["better_arm"] == 4 and e["decision"] == "run 6q"
    assert (tmp_path / "runs/e2_r6_ema_teacher/DONE").exists() and not (tmp_path / "runs/e2_r6q_ema_teacher_lq/DONE").exists()


def test_slot_a_shuffled_control_at_quarter_lambda(tmp_path):
    _setup(tmp_path, {3: (0.8780, 0.9190), 4: (0.8755, 0.9165), 1: (0.8775, 0.9188), 2: (0.8775, 0.9188)})
    e = _gate(tmp_path, "slot")
    assert e["decision"] == "run 2q"
    for n in ("e2_r7_next_state_k1", "e2_r7q_next_state_k1_lq"):
        assert (tmp_path / f"runs/{n}/DONE").exists()
    assert not (tmp_path / "runs/e2_r2q_shuffled_target_lq/DONE").exists()


def test_slot_b_run7_at_run3_lambda(tmp_path):
    _setup(tmp_path, {3: (0.8755, 0.9165), 4: (0.8778, 0.9190), 1: (0.8775, 0.9188), 2: (0.8775, 0.9188)})
    e = _gate(tmp_path, "slot")
    assert e["decision"] == "run 7" and e["better_arm_rules"] == {"3a": True, "3b": True}
    assert (tmp_path / "runs/e2_r2q_shuffled_target_lq/DONE").exists() and (tmp_path / "runs/e2_r7q_next_state_k1_lq/DONE").exists()


def test_slot_c_no_run(tmp_path):
    _setup(tmp_path, {3: (0.8780, 0.9190), 4: (0.8779, 0.9189), 1: (0.8775, 0.9188), 2: (0.8775, 0.9188)})
    e = _gate(tmp_path, "slot")
    assert e["decision"] == "no run"
    for n in ("e2_r2q_shuffled_target_lq", "e2_r7_next_state_k1", "e2_r7q_next_state_k1_lq"):
        assert (tmp_path / f"runs/{n}/DONE").exists() and (tmp_path / f"runs/{n}_d2p5B/DONE").exists()
    assert (tmp_path / "runs/_queues/e2_screen.eval_e2_r7_next_state_k1.DONE").exists()


# D-057 (2026-12-04): run 3's single-seed verdict
BMEAN = (sum(b[0] for b in BASE) / 5, sum(b[1] for b in BASE) / 5)


def _rep_skipped(tmp):
    return all((tmp / f"runs/{n}/DONE").exists() for n in ("e2_r3s1_main_lref", "e2_r3s2_main_lref",
                                                           "e2_r1_mtp_matched", "e2_r2_shuffled_target"))


def test_h1_candidate_keeps_replication(tmp_path):
    _setup(tmp_path, {3: (BMEAN[0] - 0.0015, BMEAN[1] + 0.0005)})  # beyond -T on fwe_clean, < +T on web_raw
    e = _gate(tmp_path, "h1")
    assert e["verdict"] == "candidate" and not _rep_skipped(tmp_path)


def test_h1_negative_skips_replication(tmp_path):
    _setup(tmp_path, {3: (BMEAN[0] + 0.0030, BMEAN[1] + 0.0035)})
    e = _gate(tmp_path, "h1")
    assert e["verdict"] == "negative" and _rep_skipped(tmp_path)
    assert (tmp_path / "runs/_queues/e2_screen.eval_e2_r3s1_main_lref.DONE").exists()


def test_h1_neutral_skips_replication(tmp_path):
    _setup(tmp_path, {3: (BMEAN[0] - 0.0005, BMEAN[1] + 0.0005)})
    e = _gate(tmp_path, "h1")
    assert e["verdict"] == "neutral" and _rep_skipped(tmp_path)


def test_h1_mixed_is_not_a_candidate(tmp_path):
    _setup(tmp_path, {3: (BMEAN[0] - 0.0015, BMEAN[1] + 0.0020)})  # better on one, worse beyond +T on the other
    assert _gate(tmp_path, "h1")["verdict"] == "negative"


def test_generic_verdict_by_tag(tmp_path):
    _setup(tmp_path, {})
    _write(tmp_path, 0, "e2h3", BMEAN[0] - 0.0020, BMEAN[1] - 0.0001)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/e2_gate.py"), "verdict", "e2h3"], cwd=tmp_path,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    e = [json.loads(x) for x in (tmp_path / "reports/e2_screen/decisions.jsonl").read_text().splitlines()][-1]
    assert e["tag"] == "e2h3" and e["verdict"] == "candidate"
