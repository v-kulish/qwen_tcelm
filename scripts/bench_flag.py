"""Benchmark no-regression check for an arm (D-062 Q9; a flag, not a gate) plus the per-task rule.

  .venv/bin/python scripts/bench_flag.py <arm bench json> [--internal]

- Baseline: the 5 seeds' d2.5B benchmarks, from reports/eval/s<k>/h100/bench_2p5B.json (HF path) or, with
  --internal, from reports/eval/s<k>/internal/bench_2p5B.json (exports that HF cannot reproduce, D-058).
- Per-task rule (kept): a task with z < -2 against the seeds is a regression.
- Mean-based flag (D-062): flag if the 8-task mean has z < -2, or z < -1.5 with at least 7 of 8 tasks below the
  baseline mean.
- Per task also t on 4 df = z / sqrt(1.2) (a new observation against a 5-seed mean and SD) and its one-sided p
  (D-066); the report states the number of task x arm comparisons made so far.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t


def check(arm_path: str, internal: bool = False) -> dict:
    sub = "internal" if internal else "h100"
    arm = json.loads(Path(arm_path).read_text())["tasks"]
    base = [json.loads(Path(f"reports/eval/s{k}/{sub}/bench_2p5B.json").read_text())["tasks"] for k in range(5)]
    tasks = sorted(arm)
    per = {}
    for t in tasks:
        v = np.array([b[t]["value"] for b in base])
        z = float((arm[t]["value"] - v.mean()) / v.std(ddof=1))
        tt = z / np.sqrt(1.0 + 1.0 / len(v))
        per[t] = {"arm": arm[t]["value"], "base_mean": float(v.mean()), "base_sd": float(v.std(ddof=1)), "z": z,
                  "t_df4": float(tt), "p_one_sided": float(student_t.cdf(-abs(tt), len(v) - 1))}
    means = np.array([np.mean([b[t]["value"] for t in tasks]) for b in base])
    am = float(np.mean([arm[t]["value"] for t in tasks]))
    z = float((am - means.mean()) / means.std(ddof=1))
    below = sum(per[t]["arm"] < per[t]["base_mean"] for t in tasks)
    regress = [t for t in tasks if per[t]["z"] < -2]
    flag = z < -2 or (z < -1.5 and below >= 7)
    return {"path": "internal" if internal else "hf", "tasks": per, "mean": am, "base_mean": float(means.mean()),
            "base_sd": float(means.std(ddof=1)), "mean_z": z, "tasks_below_mean": int(below), "n_tasks": len(tasks),
            "per_task_regressions": regress, "mean_flag": bool(flag)}


if __name__ == "__main__":
    r = check(sys.argv[1], "--internal" in sys.argv[2:])
    print(json.dumps({k: v for k, v in r.items() if k != "tasks"}, indent=1))
