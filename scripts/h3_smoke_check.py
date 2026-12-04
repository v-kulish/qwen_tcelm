"""P5 check (master plan v2): the H3 smoke run's records. Losses finite; the controller acts after warmup with lambda
inside its bounds and moving toward the target dose; the R2-A mask share is plausible (positions whose next 16 tokens
stay in the document).
  .venv/bin/python scripts/h3_smoke_check.py runs/e2_h3_smoke/metrics.jsonl
"""
import json
import math
import sys

R = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "runs/e2_h3_smoke/metrics.jsonl") if l.strip()]
T = [r for r in R if "loss" in r and "event" not in r]
ok_finite = all(math.isfinite(v) for r in T for k, v in r.items() if isinstance(v, float))
ctrl = [(r["step"], r["ctrl/lambda"], r["ctrl/d_hat"], r["ctrl/d_bar"]) for r in T if "ctrl/lambda" in r]
lref, tgt = 0.0952, 0.110
in_bounds = all(lref / 32 - 1e-12 <= c[1] <= lref + 1e-12 for c in ctrl)
first_err = abs(ctrl[0][3] / tgt - 1) if ctrl else float("nan")
last_err = abs(ctrl[-1][3] / tgt - 1) if ctrl else float("nan")
mask = [r.get("aux/residual_block/mask_frac") for r in T if "aux/residual_block/mask_frac" in r]
res = {"steps": len(T), "finite": ok_finite, "controller_updates": len(ctrl), "lambda_in_bounds": in_bounds,
       "controller": [{"step": s, "lambda": round(l, 5), "d_hat": round(d, 4), "d_bar": round(b, 4)} for s, l, d, b in ctrl],
       "dose_error_first_last": [first_err, last_err], "mask_frac_range": [min(mask), max(mask)] if mask else None,
       "coef_logged": sorted({round(r["aux/residual_block_coef"], 5) for r in T if "aux/residual_block_coef" in r})[:3]}
res["pass"] = bool(ok_finite and len(ctrl) >= 5 and in_bounds and mask and 0.5 < min(mask) <= max(mask) < 1.0
                   and (last_err <= first_err or last_err < 0.25))
print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
