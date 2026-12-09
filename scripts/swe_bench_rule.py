"""swe Stage 1 prereg amendment 2 §4: the pooled-noise no-regression rule for the Swedish benchmarks, and its simulated
false-alarm rate from A's own spread.

  .venv/bin/python scripts/swe_bench_rule.py --ref-k0 A_s0_k0.json A_s1_k0.json A_s2_k0.json \
      --ref-k5 A_s0_k5.json A_s1_k5.json A_s2_k5.json --arm-k0 B_k0.json --arm-k5 B_k5.json [--sims 20000] [--out OUT.json]

Rule (per k): gated tasks = every task at k = 5; the non-label tasks at k = 0 (label-word tasks: every item has the
same fixed choice list; LABEL_TASKS below, from amendment 2).
- p̄_t, s²_t = mean and sample variance (ddof 1) of A's seeds on task t's primary metric; n_t = items;
- φ_k = max(1, mean over k's gated tasks of s²_t / [p̄_t (1 − p̄_t) / n_t]);
- SE_t = sqrt(φ_k p̄_t (1 − p̄_t) / n_t (1 + 1/m)), m = number of A seeds; z = (arm − p̄_t) / SE_t; regress: z < −3.
- Descriptive: core-18 mean at k = 5, and at k = 0 without the label-word tasks, with SE
  sqrt(φ_k (1 + 1/m) Σ p̄(1 − p̄)/n) / M.
Simulation (an arm identical to A): per task, excess seed variance τ²_t = max(0, s²_t − p̄(1 − p̄)/n); each of the m
A-seeds and the arm draws a true accuracy p ~ N(p̄, τ²) (clipped to [0.001, 0.999]) and then Binomial(n, p) / n; the
rule is applied to the draw; P(any gated cell flags) over all cells and per k.
Two pools (prereg amendment 3; the planner's answers 2026-12-08 eve §3b): φ is estimated separately for the label-word
tasks and for the other tasks, each floored at 1 (at k = 0 only the other pool is gated); each cell's SE uses its own
pool's φ, and the core-18 mean's SE sums φ_pool(t) p̄(1 − p̄)/n over its tasks. Everything else as amendment 2. Stage 1
reports both rules, each with its simulation; from Stage 2 the two-pool rule is the rule.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tcelm.eval.swe_bench import TASKS  # noqa: E402

LABEL_TASKS = ("swe_argumentation", "swe_dalaj_ged", "swe_scala", "swe_swenli", "swe_swerec", "swe_swewic")
Z_FLAG = -3.0


def primary(path: str) -> dict:
    t = json.loads(Path(path).read_text())["tasks"]
    return {k: (t[k]["all"][TASKS[k]["primary"] + ",none"], int(t[k]["all"]["sample_len"])) for k in TASKS if k in t}


def gated(k: int) -> list[str]:
    return [t for t in TASKS if k == 5 or t not in LABEL_TASKS]


def pool_of(t: str, pools: str) -> str:
    return "label" if (pools == "two" and t in LABEL_TASKS) else "all"


def rule(ref: list[dict], arm: dict, k: int, pools: str = "single", z_flag: float = Z_FLAG) -> dict:
    """pools: "single" (amendment 2, registered for Stage 1) or "two" (amendment 3)."""
    m = len(ref)
    tasks = gated(k)
    pbar = {t: float(np.mean([r[t][0] for r in ref])) for t in tasks}
    s2 = {t: float(np.var([r[t][0] for r in ref], ddof=1)) for t in tasks}
    n = {t: ref[0][t][1] for t in tasks}
    bvar = {t: max(pbar[t] * (1 - pbar[t]), 1e-12) / n[t] for t in tasks}
    ratio = {t: s2[t] / bvar[t] for t in tasks}
    phis = {g: max(1.0, float(np.mean([ratio[t] for t in tasks if pool_of(t, pools) == g])))
            for g in sorted({pool_of(t, pools) for t in tasks})}
    phi_t = {t: phis[pool_of(t, pools)] for t in tasks}
    phi = phis["all"] if pools == "single" else phis
    cells = {}
    for t in tasks:
        se = math.sqrt(phi_t[t] * bvar[t] * (1 + 1 / m))
        z = (arm[t][0] - pbar[t]) / se
        cells[t] = {"arm": arm[t][0], "ref_mean": pbar[t], "ref_sd": math.sqrt(s2[t]), "n": n[t], "se": se, "z": z,
                    "regress": bool(z < z_flag), "seed_to_binomial_var": ratio[t], "pool": pool_of(t, pools)}
    core = [t for t in tasks if TASKS[t]["group"] == "core"]
    M = len(core)
    mean_arm = float(np.mean([arm[t][0] for t in core]))
    mean_ref = float(np.mean([pbar[t] for t in core]))
    se_mean = math.sqrt((1 + 1 / m) * sum(phi_t[t] * bvar[t] for t in core)) / M
    return {"k": k, "pools": pools, "phi": phi, "gated_tasks": len(tasks), "cells": cells,
            "regressions": [t for t in tasks if cells[t]["regress"]],
            "core_mean": {"tasks": M, "arm": mean_arm, "ref": mean_ref, "diff": mean_arm - mean_ref, "se": se_mean,
                          "z": (mean_arm - mean_ref) / se_mean}}


def simulate(ref_by_k: dict, sims: int = 20000, seed: int = 0, pools: str = "single", z_flag: float = Z_FLAG) -> dict:
    rng = np.random.default_rng(seed)
    any_all = np.zeros(sims, dtype=bool)
    per_k = {}
    for k, ref in ref_by_k.items():
        m = len(ref)
        tasks = gated(k)
        pbar = np.array([np.mean([r[t][0] for r in ref]) for t in tasks])
        n = np.array([ref[0][t][1] for t in tasks])
        s2 = np.array([np.var([r[t][0] for r in ref], ddof=1) for t in tasks])
        tau = np.sqrt(np.maximum(0.0, s2 - pbar * (1 - pbar) / n))
        p = np.clip(rng.normal(pbar, tau, (sims, m + 1, len(tasks))), 0.001, 0.999)
        acc = rng.binomial(n, p) / n  # [sims, m + 1, tasks]; the last draw is the arm
        A, X = acc[:, :m], acc[:, m]
        pb = A.mean(1)
        bv = np.maximum(pb * (1 - pb), 1e-12) / n
        ratio = A.var(1, ddof=1) / bv
        lab = np.array([pool_of(t, pools) == "label" for t in tasks])
        phi = np.ones_like(ratio)
        for sel in (lab, ~lab):
            if sel.any():
                phi[:, sel] = np.maximum(1.0, ratio[:, sel].mean(1))[:, None]
        z = (X - pb) / np.sqrt(phi * bv * (1 + 1 / m))
        flag = (z < z_flag).any(1)
        per_k[k] = {"p_any_flag": float(flag.mean()), "mean_flags": float((z < z_flag).sum(1).mean()),
                    "cells": len(tasks)}
        any_all |= flag
    return {"sims": sims, "pools": pools, "z_flag": z_flag, "p_any_flag_all_cells": float(any_all.mean()), "per_k": per_k,
            "cells": sum(v["cells"] for v in per_k.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-k0", nargs="+", required=True)
    ap.add_argument("--ref-k5", nargs="+", required=True)
    ap.add_argument("--arm-k0", default="")
    ap.add_argument("--arm-k5", default="")
    ap.add_argument("--sims", type=int, default=20000)
    ap.add_argument("--out", default="")
    ap.add_argument("--z-flag", type=float, default=Z_FLAG, help="flag threshold (default -3, Stage 1's)")
    ap.add_argument("--calibrate-fa", type=float, default=0.0,
                    help="no arm: the least strict threshold, on a 0.05 grid from -3, whose simulated two-pool "
                         "false-alarm rate (any gated cell, both k) is at most this (planner's task 2026-12-09 eve §4.2)")
    a = ap.parse_args()
    ref = {0: [primary(p) for p in a.ref_k0], 5: [primary(p) for p in a.ref_k5]}
    if a.calibrate_fa:
        grid = []
        z = Z_FLAG
        while True:
            row = {p: simulate(ref, a.sims, pools=p, z_flag=round(z, 2))["p_any_flag_all_cells"] for p in ("single", "two")}
            grid.append({"z_flag": round(z, 2), **row})
            print(json.dumps(grid[-1]))
            if row["two"] <= a.calibrate_fa or z < -6:
                break
            z -= 0.05
        res = {"target_two_pool_fa": a.calibrate_fa, "sims": a.sims, "seed": 0, "z_flag": grid[-1]["z_flag"],
               "two_pool_fa": grid[-1]["two"], "single_pool_fa": grid[-1]["single"], "stage1_z_flag": Z_FLAG,
               "stage1_fa": grid[0], "grid": grid, "ref_k0": a.ref_k0, "ref_k5": a.ref_k5}
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))
        return
    arm = {0: primary(a.arm_k0), 5: primary(a.arm_k5)}
    res = {"label_tasks": LABEL_TASKS, "z_flag": a.z_flag}
    for pools in ("single", "two"):  # single: amendment 2 (registered for Stage 1); two: amendment 3
        r = {f"k{k}": rule(ref[k], arm[k], k, pools, a.z_flag) for k in (0, 5)}
        r["simulation"] = simulate(ref, a.sims, pools=pools, z_flag=a.z_flag)
        r["regressions"] = [f"{t}@k{k}" for k in (0, 5) for t in r[f"k{k}"]["regressions"]]
        res[pools] = r
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({p: {"regressions": res[p]["regressions"], "phi": {k: res[p][f"k{k}"]["phi"] for k in (0, 5)},
                          "core_mean": {k: res[p][f"k{k}"]["core_mean"] for k in (0, 5)},
                          "false_alarm": res[p]["simulation"]} for p in ("single", "two")}, indent=1))


if __name__ == "__main__":
    main()
