"""Device check for the swe benchmarks (D-086): the same export scored on the Spark (GB10) and on the H100, compared
item by item. Decides whether H100 numbers can stand next to the Spark's in Stage 1's no-regression rule.

  .venv/bin/python scripts/swe_device_check.py [--run swe_A128_s1_d25] [--spark runs/_swe_bench/stage1]
      [--h100 runs/_swe_bench/h100] [--out reports/swe/device_check_A_s1.json]

Per benchmark task (k = 0 and k = 5): the primary metric on each device, the number of items whose primary-metric
correctness differs, and the per-choice log-likelihood differences; the metric difference is also given in units of
the task's binomial SE, sqrt(p(1 - p) / n). Per minimal-pair set: accuracy, flipped pairs, summed-log-prob differences.
Aggregates only (no item text).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np


def items(path: Path, key) -> dict:
    with gzip.open(path, "rt") as f:
        return {key(r): r for r in map(json.loads, f)}


def bench(spark: Path, h100: Path, run: str, k: str) -> dict:
    agg_s = json.loads((spark / f"{run}_{k}.json").read_text())["tasks"]
    agg_h = json.loads((h100 / f"{run}_{k}.json").read_text())["tasks"]
    key = lambda r: (r["task"], r["doc_id"])  # noqa: E731
    it_s = items(spark / f"{run}_{k}.items.jsonl.gz", key)
    it_h = items(h100 / f"{run}_{k}.items.jsonl.gz", key)
    assert it_s.keys() == it_h.keys(), "item sets differ"
    out = {}
    for t, a in agg_s.items():
        m, b = a["metric"], agg_h[t]
        ks = [x for x in it_s if x[0] == t]
        if not ks:  # a group entry
            continue
        assert all(it_s[x]["key"] == it_h[x]["key"] for x in ks), f"{t}: item keys differ"
        flips = sum(it_s[x][m] != it_h[x][m] for x in ks)
        dll = np.concatenate([np.abs(np.array(it_s[x]["ll"]) - np.array(it_h[x]["ll"])) for x in ks])
        p, n = a["value"], len(ks)
        se = math.sqrt(max(p * (1 - p), 1e-12) / n)
        out[t] = {"metric": m, "n": n, "spark": a["value"], "h100": b["value"], "diff": b["value"] - a["value"],
                  "diff_in_se": (b["value"] - a["value"]) / se, "items_flipped": int(flips),
                  "dll_max": float(dll.max()), "dll_median": float(np.median(dll))}
    return out


def pairs(spark: Path, h100: Path, run: str, s: str) -> dict:
    key = lambda r: r["id"]  # noqa: E731
    a, b = items(spark / f"{run}_{s}.items.jsonl.gz", key), items(h100 / f"{run}_{s}.items.jsonl.gz", key)
    assert a.keys() == b.keys()
    d = np.array([abs(a[i][f] - b[i][f]) for i in a for f in ("lp_good", "lp_bad")])
    acc = lambda x: float(np.mean([r["correct"] for r in x.values()]))  # noqa: E731
    return {"n": len(a), "spark": acc(a), "h100": acc(b), "pairs_flipped": int(sum(a[i]["correct"] != b[i]["correct"]
                                                                                   for i in a)),
            "dlp_max": float(d.max()), "dlp_median": float(np.median(d))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="swe_A128_s1_d25")
    ap.add_argument("--spark", default="runs/_swe_bench/stage1")
    ap.add_argument("--h100", default="runs/_swe_bench/h100")
    ap.add_argument("--out", default="reports/swe/device_check_A_s1.json")
    a = ap.parse_args()
    S, H = Path(a.spark), Path(a.h100)
    res = {"run": a.run, "spark": a.spark, "h100": a.h100, "bench": {}, "pairs": {}}
    for k in ("k0", "k5"):
        res["bench"][k] = bench(S, H, a.run, k)
    for s in ("swe_blimp", "dalaj_pairs"):
        res["pairs"][s] = pairs(S, H, a.run, s)
    for k, r in res["bench"].items():
        res[f"summary_{k}"] = {"tasks": len(r), "items_flipped": sum(v["items_flipped"] for v in r.values()),
                               "items": sum(v["n"] for v in r.values()),
                               "max_abs_diff_in_se": max(abs(v["diff_in_se"]) for v in r.values()),
                               "dll_max": max(v["dll_max"] for v in r.values())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k in ("k0", "k5"):
        print(k, res[f"summary_{k}"])
        for t, v in res["bench"][k].items():
            print(f"  {t:24s} {v['spark']:.4f} {v['h100']:.4f} diff {v['diff']:+.4f} ({v['diff_in_se']:+.2f} SE) "
                  f"flipped {v['items_flipped']}/{v['n']} |dll| max {v['dll_max']:.2e}")
    for s, v in res["pairs"].items():
        print(s, v)


if __name__ == "__main__":
    main()
