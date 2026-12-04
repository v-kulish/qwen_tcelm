"""E2 pilot report (planning-agent decisions §5.1; docs/prereg/E2_screen.md): engineering checks on the 300-step pilot
of run 3's config, before the screen. Not a result.

  .venv/bin/python scripts/e2_pilot_report.py [runs/e2_pilot/metrics.jsonl]
  -> reports/e2_screen/pilot.json and a markdown summary on stdout (pasted into reports/e2_screen/pilot.md)

Checks:
  1. no NaN / Inf (loss, CE, grad norm, every aux and monitor value)
  2. the lambda warmup: aux coefficient = lambda_ref * min(1, step / warmup) at every step
  3. the monitor stays within 1% of training time (sum of e2_monitor/seconds vs sum of step_time)
  4. throughput and peak memory at full batch (median over plain steps; dose / monitor / diag steps separately),
     against baseline seed 0's 10B run
  5. the running mean mu: its norm changes fast early, then settles (relative change per 50 steps)
  6. N1 dose logging present and finite on every dose step; realized layer dose vs the target 0.07 * warmup fraction
  7. collapse alarms (erank/k < 0.5, PR < 10, anisotropy > 0.95): reported, not stopping
  8. CE next to baseline seed 0 at the same steps (same data order): context only
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

LAM, WARM, TARGET_DOSE, K = 0.0952, 500, 0.07, 256


def recs(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def finite(v):
    return not isinstance(v, (int, float)) or math.isfinite(v)


def main():
    p = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/e2_pilot/metrics.jsonl")
    R = [r for r in recs(p) if "step" in r and "loss" in r and "event" not in r]
    base = {r["step"]: r for r in recs("reports/baseline_s0/run/metrics.jsonl")
            if "step" in r and "loss" in r and "event" not in r and r["step"] <= 300}
    out = {"run": str(p), "steps": len(R), "last_step": R[-1]["step"], "checks": {}}
    c = out["checks"]
    bad = [(r["step"], k) for r in R for k, v in r.items() if not finite(v)] + [(r["step"], "nonfinite") for r in R if r.get("nonfinite")]
    c["1_no_nan_inf"] = {"pass": not bad, "bad": bad[:10]}
    dev = max(abs(r["aux/future_state_coef"] - LAM * min(1.0, r["step"] / WARM)) for r in R)
    c["2_lambda_warmup"] = {"pass": dev < 1e-9, "max_abs_dev": dev, "coef_at_last": R[-1]["aux/future_state_coef"]}
    mon = [r for r in R if "e2_monitor/seconds" in r]
    tot = sum(r["step_time"] for r in R[1:])
    ms = sum(r["e2_monitor/seconds"] for r in mon)
    c["3_monitor_budget"] = {"pass": ms / tot <= 0.01, "monitor_s": ms, "train_s": tot, "share": ms / tot,
                             "per_call_s": [round(r["e2_monitor/seconds"], 2) for r in mon]}
    special = {r["step"] for r in R if any(k.startswith(("dose/", "e2_monitor/", "diag/", "dash/")) for k in r)}
    plain = [r for r in R[2:] if r["step"] not in special]
    tps = st.median(r["tokens_per_s"] for r in plain)
    btps = st.median(r["tokens_per_s"] for s, r in base.items() if s > 2) if base else None
    c["4_throughput_memory"] = {
        "pass": True, "median_tok_s_plain": tps, "baseline_s0_median_tok_s_steps_3_300": btps,
        "overhead_vs_baseline": (1 - tps / btps) if btps else None,
        "median_step_time_plain": st.median(r["step_time"] for r in plain),
        "median_step_time_special": st.median(r["step_time"] for r in R if r["step"] in special) if special else None,
        "peak_mem_alloc_gb": max(r.get("mem_alloc_gb", 0) for r in R),
        "peak_mem_reserved_gb": max(r.get("mem_reserved_gb", 0) for r in R)}
    mu = {r["step"]: r["aux/future_state/mu_norm"] for r in R if "aux/future_state/mu_norm" in r}
    pts = [s for s in (1, 10, 25, 50, 100, 150, 200, 250, 300) if s in mu]
    rel = {f"{a}->{b}": abs(mu[b] - mu[a]) / max(abs(mu[a]), 1e-12) for a, b in zip(pts, pts[1:]) if a >= 50}
    late = list(rel.values())[-2:] if rel else []
    c["5_mu_settles"] = {"pass": bool(late) and max(late) < 0.1, "mu_norm": {s: mu[s] for s in pts},
                         "rel_change_after_50": rel}
    dose = [r for r in R if any(k.startswith("dose/") for k in r)]
    d_ok = bool(dose) and all(all(math.isfinite(v) for k, v in r.items() if k.startswith("dose/")) for r in dose)
    c["6_dose_logging"] = {"pass": d_ok, "steps": [r["step"] for r in dose],
                           "layers_ratio": {r["step"]: r.get("dose/ratio_layers") for r in dose},
                           "target_layers": {r["step"]: TARGET_DOSE * min(1.0, r["step"] / WARM) for r in dose},
                           "embedding_ratio": {r["step"]: r.get("dose/ratio_embedding") for r in dose},
                           "backbone_ratio": {r["step"]: r.get("dose/ratio_backbone") for r in dose}}
    alarms = []
    for r in mon:
        er, pr, an = r.get("e2_monitor/erank"), r.get("e2_monitor/pr"), r.get("e2_monitor/anisotropy")
        fired = [n for n, f in (("erank/k<0.5", er is not None and er / K < 0.5), ("PR<10", pr is not None and pr < 10),
                                ("anisotropy>0.95", an is not None and an > 0.95)) if f]
        alarms.append({"step": r["step"], "erank": er, "pr": pr, "anisotropy": an, "fired": fired})
    c["7_collapse_alarms"] = {"pass": True, "note": "reported, not stopping", "by_step": alarms,
                              "monitor_keys": sorted({k for r in mon for k in r if k.startswith("e2_monitor/")})}
    c["8_ce_vs_baseline_s0"] = {s: {"pilot": r["ce"], "baseline_s0": base[s]["ce"] if s in base else None}
                                for s in (50, 100, 150, 200, 250, 300) for r in R if r["step"] == s}
    out["pass"] = all(v["pass"] for k, v in c.items() if isinstance(v, dict) and "pass" in v)
    Path("reports/e2_screen").mkdir(parents=True, exist_ok=True)
    Path("reports/e2_screen/pilot.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v["pass"] if isinstance(v, dict) and "pass" in v else v) for k, v in c.items()}, indent=1))
    print("PASS" if out["pass"] else "FAIL")


if __name__ == "__main__":
    main()
