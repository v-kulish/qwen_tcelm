"""The any-model harness reproduces the current path (the planner's task 2026-12-09 evening §6.3 test; job 5).

  python scripts/harness_repro_check.py --new DIR --ref runs/_swe_bench/h100 --name swe_B64_s0_d25 --out OUT.json

Compares, item for item, the harness outputs (`tcelm.eval.swe_harness`, no document start) with the H100 outputs of
scripts/swe_bench_h100.sh for the same export: k = 0 benchmark per-item log-likelihoods and per-task primary
metrics; swe_blimp and DaLAJ under the registered and the gated scoring (summaries and per-item log-probabilities).
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def items(p: Path) -> list[dict]:
    return [json.loads(x) for x in gzip.open(p, "rt")] if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    new, ref, n = Path(a.new), Path(a.ref), a.name
    res = {"name": n, "checks": {}}
    for k in ("k0", "k5"):
        jn, jr = new / f"{n}_{k}.json", ref / f"{n}_{k}.json"
        if not jn.exists():
            continue
        A, B = json.loads(jn.read_text()), json.loads(jr.read_text())
        same_tasks = {t: A["tasks"][t]["all"] == B["tasks"][t]["all"] for t in B["tasks"]}
        In, Ir = items(new / f"{n}_{k}.items.jsonl.gz"), items(ref / f"{n}_{k}.items.jsonl.gz")
        key = lambda r: (r["task"], r["doc_id"])
        dn, dr = {key(r): r["ll"] for r in In}, {key(r): r["ll"] for r in Ir}
        res["checks"][k] = {"tasks_identical": sum(same_tasks.values()), "tasks": len(same_tasks),
                            "items": len(dr), "items_identical": sum(dn.get(x) == v for x, v in dr.items())}
    for s in ("swe_blimp", "dalaj_pairs"):
        for suf in ("", "_gated"):
            jn, jr = new / f"{n}_{s}{suf}.json", ref / f"{n}_{s}{suf}.json"
            if not jn.exists():
                continue
            A, B = json.loads(jn.read_text()), json.loads(jr.read_text())
            keys = [x for x in ("all", "overall", "groups", "categories", "excluded") if x in B]
            In, Ir = items(new / f"{n}_{s}{suf}.items.jsonl.gz"), items(ref / f"{n}_{s}{suf}.items.jsonl.gz")
            dn = {r["id"]: (r["lp_good"], r["lp_bad"]) for r in In}
            res["checks"][f"{s}{suf}"] = {"summaries_identical": all(A[x] == B[x] for x in keys), "items": len(Ir),
                                          "items_identical": sum(dn.get(r["id"]) == (r["lp_good"], r["lp_bad"])
                                                                 for r in Ir)}
    res["pass"] = bool(res["checks"]) and all(
        (v.get("tasks_identical") == v.get("tasks") if "tasks" in v else v.get("summaries_identical"))
        and v["items_identical"] == v["items"] for v in res["checks"].values())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
