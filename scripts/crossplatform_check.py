"""Cross-platform check (TASK_P6_E1 §3.4, job 0): seed 0's H100 evaluation vs its Spark evaluation.
Tolerances: per-document loss within 2e-4 nats, benchmark accuracies within 0.003 (report, carry on; stop only
beyond 5x). Writes reports/eval/s0/crossplatform.json.
  python scripts/crossplatform_check.py
"""
import json
from pathlib import Path

E = Path("reports/eval/s0")
out = {"tolerance": {"docval_loss_nats": 2e-4, "bench_acc": 0.003}, "models": {}}
worst = {"docval": 0.0, "bench": 0.0}
for size in ("2p5B", "5B", "10B"):
    m = {}
    sp, hp = E / f"docval_{size}.json", E / "h100" / f"docval_{size}.json"
    if sp.exists() and hp.exists():
        s, h = json.loads(sp.read_text())["sets"], json.loads(hp.read_text())["sets"]
        m["docval"] = {k: {"spark": s[k]["loss"], "h100": h[k]["loss"], "diff": h[k]["loss"] - s[k]["loss"],
                           "bpb_diff": h[k]["bpb"] - s[k]["bpb"]} for k in s if k in h}
        worst["docval"] = max([worst["docval"]] + [abs(v["diff"]) for v in m["docval"].values()])
    sp, hp = E / f"packed_{size}.json", E / "h100" / f"packed_{size}.json"
    if sp.exists() and hp.exists():  # packed protocol (not in the TASK tolerance; recorded for completeness)
        s, h = json.loads(sp.read_text()), json.loads(hp.read_text())
        m["packed"] = {k: {"spark": s["sets"][k]["loss"], "h100": h["sets"][k]["loss"],
                           "diff": h["sets"][k]["loss"] - s["sets"][k]["loss"]} for k in s["sets"] if k in h["sets"]}
        m["packed"]["ece"] = {"spark": s["ece_val_fwe_small"]["ece"], "h100": h["ece_val_fwe_small"]["ece"],
                              "diff": h["ece_val_fwe_small"]["ece"] - s["ece_val_fwe_small"]["ece"]}
        m["packed"]["val_long_mean"] = {"spark": s["val_long_4k"]["mean_loss"], "h100": h["val_long_4k"]["mean_loss"],
                                        "diff": h["val_long_4k"]["mean_loss"] - s["val_long_4k"]["mean_loss"]}
    sp, hp = E / f"bench_{size}.json", E / "h100" / f"bench_{size}.json"
    if sp.exists() and hp.exists():
        s, h = json.loads(sp.read_text())["tasks"], json.loads(hp.read_text())["tasks"]
        m["bench"] = {k: {"spark": s[k]["value"], "h100": h[k]["value"], "diff": h[k]["value"] - s[k]["value"],
                          "stderr": h[k]["stderr"]} for k in s if k in h}
        worst["bench"] = max([worst["bench"]] + [abs(v["diff"]) for v in m["bench"].values()])
    if m:
        out["models"][size] = m
out["max_abs_diff"] = worst
out["within_tolerance"] = {"docval": worst["docval"] <= 2e-4, "bench": worst["bench"] <= 0.003}
out["beyond_5x"] = {"docval": worst["docval"] > 1e-3, "bench": worst["bench"] > 0.015}
(E / "crossplatform.json").write_text(json.dumps(out, indent=1))
for size, m in out["models"].items():
    for kind, v in m.items():
        print(size, kind, " ".join(f"{k}:{x['diff']:+.2e}" for k, x in v.items()))
print("max |diff|", worst, "within tolerance", out["within_tolerance"], "beyond 5x", out["beyond_5x"])
