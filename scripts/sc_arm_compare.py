"""S-c comparison of an arm's decayed d2.5B checkpoint with the 5 baseline seeds (A-track amendment of 2026-12-05 12:59).

  .venv/bin/python scripts/sc_arm_compare.py <arm S-c id> <out json>
  e.g. scripts/sc_arm_compare.py a2_h6_d2p5B reports/h6_a2/h6_sc_per_position.json

Inputs: analysis_cache/sc/<id>.json and <id>_per_doc.npz (tcelm.analysis.doc_bpb sc) for the arm and s0..s4_2.5B_d.
- Paired documents: Δ bpb = (Σ nll_arm − Σ nll_seed) / (ln 2 · Σ bytes) over the same documents, with a 1,000-sample
  document bootstrap CI (documents only, not seeds).
- Per-position bins ([0, 32), [32, 128), [128, 512), [512, end)): arm bpb against the seeds' mean, range and
  2 × SD (ddof 1); share = the bin's Δ × bytes as a fraction of the total Δ × bytes.
- Late-bloomer criterion (b): a late bin ([128, 512) or [512, end)) below the seeds' mean by more than 2 × SD.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

C = Path("analysis_cache/sc")
SEEDS = [f"s{k}_2.5B_d" for k in range(5)]
SETS = ["val_fwe_clean", "val_web_raw"]
LATE = ["[128, 512)", "[512, end)"]


def paired(arm, seed, s, n_boot=1000, rng_seed=0):
    a, b = np.load(C / f"{arm}_per_doc.npz"), np.load(C / f"{seed}_per_doc.npz")
    assert np.array_equal(a[f"{s}__bytes"], b[f"{s}__bytes"]), "documents differ"
    dn, by = a[f"{s}__nll"] - b[f"{s}__nll"], a[f"{s}__bytes"].astype(np.float64)
    est = dn.sum() / (math.log(2) * by.sum())
    rng = np.random.default_rng(rng_seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(dn), len(dn))
        bs.append(dn[i].sum() / (math.log(2) * by[i].sum()))
    return {"delta_bpb": float(est), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main():
    arm, out = sys.argv[1], Path(sys.argv[2])
    A = json.loads((C / f"{arm}.json").read_text())["sets"]
    B = {m: json.loads((C / f"{m}.json").read_text())["sets"] for m in SEEDS}
    res = {"arm": arm, "paired_vs_seeds": {m: {s: paired(arm, m, s) for s in SETS} for m in SEEDS}, "bins": {},
           "late_bloomer_b": {}}
    for s in SETS:
        tot_d = A[s]["bpb"] - np.mean([B[m][s]["bpb"] for m in SEEDS])
        res["bins"][s] = {}
        for b, v in A[s]["bins"].items():
            base = np.array([B[m][s]["bins"][b]["bpb"] for m in SEEDS])
            d = v["bpb"] - base.mean()
            res["bins"][s][b] = {"arm": v["bpb"], "base_mean": float(base.mean()),
                                 "base_range": [float(base.min()), float(base.max())], "delta_mean": float(d),
                                 "two_sd": float(2 * base.std(ddof=1)),
                                 "share": float(d * v["bytes"] / (tot_d * A[s]["bytes"]))}
        res["bins"][s]["all"] = {"arm": A[s]["bpb"], "delta_mean": float(tot_d)}
        late = [b for b in LATE if res["bins"][s][b]["delta_mean"] < -res["bins"][s][b]["two_sd"]]
        e = res["bins"][s]["[0, 32)"]
        res["late_bloomer_b"][s] = {"late_bins_beyond_2sd": late, "early_bin_gain_beyond_2sd": bool(e["delta_mean"] < -e["two_sd"]),
                                    "met": bool(late)}
    res["late_bloomer_b_met"] = any(v["met"] for v in res["late_bloomer_b"].values())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({s: {b: (round(v["delta_mean"], 5), round(v.get("two_sd", float("nan")), 5)) for b, v in res["bins"][s].items()}
                      for s in SETS}, indent=1))
    print({m: {s: round(v[s]["delta_bpb"], 5) for s in SETS} for m, v in res["paired_vs_seeds"].items()})
    print("late-bloomer (b):", res["late_bloomer_b"])


if __name__ == "__main__":
    main()
