"""Swedish benchmark comparison of an arm against reference seeds (swe_bench; same statistics as scripts/bench_flag.py).

  .venv/bin/python scripts/swe_bench_compare.py --arm ARM.json [ARM_s1.json ...] --ref REF_s0.json REF_s1.json ... \
      [--metric primary|value|acc|acc_norm] [--tasks swe_arc ...] [--alpha 0.05] [--out-md OUT.md] [--out-json OUT.json]

Inputs: `python -m tcelm.eval.run bench` / `bench-internal` output JSONs ({"tasks": {task: {"metric", "value",
"stderr", "all"}}}); compare like with like (same path, --limit and --num-fewshot).

Per task (tasks present in every file; the lm-eval group rows swe_bench / swe_bench_extra are left out):
- arm = the arm's value (mean over the arm files if several), ref mean and SD (ddof=1) over the n reference seeds;
- diff = arm - ref mean, z = diff / SD(ref);
- t = diff / (SD(ref) * sqrt(1/m + 1/n)) on n - 1 df, m = number of arm files. With one arm file this is bench_flag's
  t = z / sqrt(1 + 1/n) (a new observation against an n-seed mean and SD); p is two-sided;
- metric: "primary" (default) = the task's primary metric in src/tcelm/eval/swe_bench/__init__.py (acc for label-word
  classification and partial-scoring tasks, acc_norm for option texts), read from the result's "all" dict; "value" =
  the result's value (run.py picks acc_norm when present); or acc / acc_norm explicitly.
- flags: z < -2 (bench_flag's per-task rule) and Holm-adjusted p < alpha.
Mean row: the unweighted mean over the compared tasks for the arm and per reference seed, with the same statistics
(not counted as a comparison). The number of comparisons K = the number of tasks compared (tasks whose reference SD
is 0 have no test and are listed apart); the report gives Holm-adjusted p values and the Bonferroni threshold
alpha / K. Item counts and chance levels come from data/swe_bench/MANIFEST.json when it exists.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcelm.eval.swe_bench import GROUPS, TASKS, data_dir  # noqa: E402


def task_value(res: dict, task: str, metric: str) -> float | None:
    r = res["tasks"].get(task)
    if r is None:
        return None
    if metric == "value":
        return r.get("value")
    m = TASKS.get(task, {}).get("primary") if metric == "primary" else metric
    if m is None:   # not a swe_bench task: fall back to run.py's value
        return r.get("value")
    return (r.get("all") or {}).get(f"{m},none")


def metric_name(task: str, metric: str, res: dict) -> str:
    if metric == "primary":
        return TASKS.get(task, {}).get("primary") or res["tasks"][task].get("metric") or "value"
    if metric == "value":
        return res["tasks"][task].get("metric") or "value"
    return metric


def stats(arm_vals: list[float], ref_vals: list[float]) -> dict:
    a, r = np.asarray(arm_vals, float), np.asarray(ref_vals, float)
    m, n = len(a), len(r)
    mean, sd = float(r.mean()), float(r.std(ddof=1))
    diff = float(a.mean() - mean)
    out = {"arm": float(a.mean()), "arm_values": a.tolist(), "ref_mean": mean, "ref_sd": sd, "ref_values": r.tolist(),
           "diff": diff, "z": None, "t": None, "df": n - 1, "p_two_sided": None}
    if sd > 0:
        z = diff / sd
        t = diff / (sd * math.sqrt(1.0 / m + 1.0 / n))
        out.update(z=z, t=t, p_two_sided=float(2 * student_t.sf(abs(t), n - 1)))
    return out


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted(((v, k) for k, v in p.items() if v is not None))
    k_tot, out, running = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        running = max(running, min(1.0, (k_tot - i) * v))
        out[k] = running
    return out


def load_manifest() -> dict:
    p = data_dir() / "MANIFEST.json"
    return json.loads(p.read_text())["tasks"] if p.exists() else {}


def compare(arm_paths: list[str], ref_paths: list[str], metric: str = "primary", tasks: list[str] | None = None,
            alpha: float = 0.05) -> dict:
    arms = [json.loads(Path(p).read_text()) for p in arm_paths]
    refs = [json.loads(Path(p).read_text()) for p in ref_paths]
    if len(refs) < 2:
        raise SystemExit("need at least 2 reference seeds for an SD")
    groups = set(GROUPS)
    every = arms + refs
    names = sorted(set.intersection(*[set(x["tasks"]) for x in every]) - groups)
    if tasks:
        names = [t for t in names if t in set(tasks)]
    union = set.union(*[set(x["tasks"]) for x in every]) - groups
    missing = sorted((set(tasks) if tasks else union) - set(names))
    man = load_manifest()
    limits = {x.get("limit") for x in every}
    per, skipped = {}, {}
    for t in names:
        av = [task_value(x, t, metric) for x in arms]
        rv = [task_value(x, t, metric) for x in refs]
        if any(v is None for v in av + rv):
            skipped[t] = "metric missing in some file"
            continue
        s = stats(av, rv)
        s["metric"] = metric_name(t, metric, arms[0])
        s["arm_stderr"] = ((arms[0]["tasks"][t].get("all") or {}).get(f"{s['metric']}_stderr,none")
                           if len(arms) == 1 else None)   # binomial SE of the arm's own estimate (lm-eval)
        if t in man:
            n_test = man[t]["counts"]["test"]
            lim = next(iter(limits)) if len(limits) == 1 else None
            s["n_items"] = min(n_test, lim) if lim else n_test
            s["chance"] = man[t]["chance"]
        per[t] = s
    k = sum(s["p_two_sided"] is not None for s in per.values())   # tasks with a test (SD(ref) > 0)
    adj = holm({t: s["p_two_sided"] for t, s in per.items()})
    for t, s in per.items():
        s["p_holm"] = adj.get(t)
        s["flag_z_below_-2"] = s["z"] is not None and s["z"] < -2
        s["flag_holm"] = s["p_holm"] is not None and s["p_holm"] < alpha
    mean = None
    if per:
        arm_means = [float(np.mean([task_value(x, t, metric) for t in per])) for x in arms]
        ref_means = [float(np.mean([task_value(x, t, metric) for t in per])) for x in refs]
        mean = stats(arm_means, ref_means)
        below = sum(per[t]["arm"] < per[t]["ref_mean"] for t in per)
        mean["tasks_below_ref_mean"] = int(below)
    return {"arm": arm_paths, "ref": ref_paths, "metric": metric, "n_arm": len(arms), "n_ref": len(refs),
            "df": len(refs) - 1, "limit": sorted(limits, key=str), "n_comparisons": k, "alpha": alpha,
            "bonferroni_alpha": alpha / k if k else None, "tasks": per, "mean": mean, "missing": missing,
            "skipped": skipped, "no_test_sd_zero": [t for t, s in per.items() if s["p_two_sided"] is None],
            "regressions_z_below_-2": [t for t, s in per.items() if s["flag_z_below_-2"]],
            "significant_holm": [t for t, s in per.items() if s["flag_holm"]]}


def _f(x, nd=4, sign=False):
    if x is None:
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def markdown(r: dict) -> str:
    lines = [f"# swe_bench comparison ({r['metric']} metric)", "",
             f"- arm: {', '.join(r['arm'])}", f"- reference seeds (n = {r['n_ref']}): {', '.join(r['ref'])}",
             f"- limit: {r['limit']}; t on {r['df']} df, t = diff / (SD_ref * sqrt(1/{r['n_arm']} + 1/{r['n_ref']})), "
             f"p two-sided",
             f"- comparisons: K = {r['n_comparisons']} tasks with a test; Holm-adjusted p shown; Bonferroni threshold "
             f"{r['alpha']}/{r['n_comparisons']} = {_f(r['bonferroni_alpha'], 4)}", ""]
    lines += ["| task | metric | n | chance | arm | ref mean | ref SD | diff | z | t | p | p Holm | flags |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, s in r["tasks"].items():
        flags = ", ".join(x for x, on in (("z<-2", s["flag_z_below_-2"]), ("Holm", s["flag_holm"])) if on)
        lines.append(f"| {t} | {s['metric']} | {s.get('n_items', '-')} | {_f(s.get('chance'), 3)} | {_f(s['arm'])} | "
                     f"{_f(s['ref_mean'])} | {_f(s['ref_sd'])} | {_f(s['diff'], 4, True)} | {_f(s['z'], 2, True)} | "
                     f"{_f(s['t'], 2, True)} | {_f(s['p_two_sided'], 4)} | {_f(s['p_holm'], 4)} | {flags} |")
    m = r["mean"]
    if m:
        lines.append(f"| **mean** ({len(r['tasks'])} tasks) | | | | {_f(m['arm'])} | {_f(m['ref_mean'])} | "
                     f"{_f(m['ref_sd'])} | {_f(m['diff'], 4, True)} | {_f(m['z'], 2, True)} | {_f(m['t'], 2, True)} | "
                     f"{_f(m['p_two_sided'], 4)} | (not counted) | {m['tasks_below_ref_mean']} below ref mean |")
    lines.append("")
    if r["missing"]:
        lines.append(f"Not compared (absent from some file): {', '.join(r['missing'])}")
    if r["no_test_sd_zero"]:
        lines.append(f"No test (reference SD = 0, not counted in K): {', '.join(r['no_test_sd_zero'])}")
    if r["skipped"]:
        lines.append(f"Skipped: {r['skipped']}")
    lines.append(f"Per-task z < -2: {', '.join(r['regressions_z_below_-2']) or 'none'}; "
                 f"Holm p < {r['alpha']}: {', '.join(r['significant_holm']) or 'none'}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", nargs="+", required=True)
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--metric", default="primary", choices=["primary", "value", "acc", "acc_norm"])
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out-md")
    ap.add_argument("--out-json")
    a = ap.parse_args()
    r = compare(a.arm, a.ref, a.metric, a.tasks, a.alpha)
    md = markdown(r)
    if a.out_md:
        Path(a.out_md).write_text(md)
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(r, indent=1) + "\n")
    print(md)


if __name__ == "__main__":
    main()
