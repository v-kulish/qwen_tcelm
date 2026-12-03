"""Conditional-run gates of the E2 screen (docs/prereg/E2_screen.md, amendment of 2026-12-03; planning-agent decisions
§5, owner-approved). Runs on the VM as a queue `@cmd` before a conditional run, once its predecessors' H100 evals are in:

  python scripts/e2_gate.py run4   # run 4 (lambda_ref / 4) only if run 5 (4 lambda_ref) is worse than run 3 (lambda_ref)
                                   # by more than 2 x SD (baseline seeds) on either primary metric
  python scripts/e2_gate.py run7   # run 7 (k = 1) only if the main variant meets promotion rule 3(a)-(b) at some dose,
                                   # and only within the 55 GPU-h cap (not if run 4 also ran: then the owner decides)

Primary metrics: per-document bpb on val_fwe_clean and val_web_raw (H100 eval suite). Baseline: the seeds' d2.5B evals
(runs/_eval_h100/s<k>/docval_2p5B.json); SD = sample SD; threshold T = 2 SD (n = 5) or max(2 SD, range) (n = 3).
The decision and its numbers go to reports/e2_screen/decisions.jsonl (and are mirrored into DECISIONS.md). On "skip" the
run's queue entries get markers ({"skipped_by_gate": ...}) so run_job passes over them. Exit 0 either way; a missing
input exits 1 (the queue stops: a gate must never guess).
"""
import json
import statistics as st
import sys
import time
from pathlib import Path

E = Path("runs/_eval_h100")
SETS = ["val_fwe_clean", "val_web_raw"]
QUEUE = "e2_screen"
RUNS = {3: "e2_r3_main_lref", 1: "e2_r1_mtp_matched", 5: "e2_r5_main_high", 2: "e2_r2_shuffled_target",
        4: "e2_r4_main_low", 6: "e2_r6_ema_teacher", 7: "e2_r7_next_state_k1"}


def bpb(path: Path) -> dict:
    d = json.loads(path.read_text())
    return {s: d["sets"][s]["bpb"] for s in SETS}


def baseline():
    vals = [bpb(p) for p in sorted(E.glob("s[0-9]/docval_2p5B.json"))]
    if len(vals) < 3:
        raise SystemExit(f"gate: only {len(vals)} baseline seeds with evals")
    out = {}
    for s in SETS:
        xs = [v[s] for v in vals]
        sd = st.stdev(xs)
        T = 2 * sd if len(xs) >= 5 else max(2 * sd, max(xs) - min(xs))
        out[s] = {"n": len(xs), "mean": st.mean(xs), "sd": sd, "threshold": T}
    return out


def run_bpb(n: int):
    p = E / "s0" / f"docval_e2r{n}.json"
    return bpb(p) if p.exists() else None


def skip(n: int, why: dict) -> None:
    name = RUNS[n]
    for run in (name, f"{name}_d2p5B"):
        Path(f"runs/{run}").mkdir(parents=True, exist_ok=True)
        Path(f"runs/{run}/DONE").write_text(json.dumps({"skipped_by_gate": why}))
    for cmd in (f"eval_{name}", f"prune_{name}"):
        Path(f"runs/_queues/{QUEUE}.{cmd}.DONE").write_text(json.dumps({"skipped_by_gate": why}))


def record(entry: dict) -> None:
    out = Path("reports/e2_screen")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "decisions.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry, indent=1))


def main():
    which = sys.argv[1]
    base = baseline()
    t = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if which == "run4":
        r3, r5 = run_bpb(3), run_bpb(5)
        if r3 is None or r5 is None:
            raise SystemExit("gate run4: run 3 or run 5 eval missing")
        worse = {s: r5[s] - r3[s] for s in SETS}
        run_it = any(worse[s] > 2 * base[s]["sd"] for s in SETS)
        entry = {"time": t, "gate": "run4", "rule": "run 5 worse than run 3 by > 2 SD on either primary metric",
                 "run3": r3, "run5": r5, "run5_minus_run3": worse, "baseline": base,
                 "decision": "run" if run_it else "skip"}
        record(entry)
        if not run_it:
            skip(4, {"gate": "run4", "time": t})
    elif which == "run7":
        doses = {n: run_bpb(n) for n in (3, 5, 4)}
        ctrl = {n: run_bpb(n) for n in (1, 2)}
        if doses[3] is None or doses[5] is None or ctrl[1] is None or ctrl[2] is None:
            raise SystemExit("gate run7: an eval of runs 3, 5, 1 or 2 is missing")
        ran4 = doses[4] is not None
        passing = []
        for n, v in doses.items():
            if v is None:
                continue
            a = all(base[s]["mean"] - v[s] > base[s]["threshold"] for s in SETS)  # rule 3(a): beats the baseline
            b = all(c[s] - v[s] > base[s]["threshold"] for c in ctrl.values() for s in SETS)  # 3(b): both controls
            if a and b:
                passing.append(n)
        works = bool(passing)
        within_cap = not ran4  # 41.5 + 7.6 = 49.1 GPU-h fits the 55 GPU-h cap; with run 4 (57) the owner decides
        decision = "run" if (works and within_cap) else ("ask_owner" if works else "skip")
        entry = {"time": t, "gate": "run7", "rule": "main variant meets promotion rule 3(a)-(b) at some dose; within cap",
                 "doses": doses, "controls": ctrl, "baseline": base, "passing_doses": passing, "run4_ran": ran4,
                 "decision": decision}
        record(entry)
        if decision != "run":
            skip(7, {"gate": "run7", "time": t, "decision": decision})
    else:
        raise SystemExit(f"unknown gate {which}")


if __name__ == "__main__":
    main()
