"""D-085 GPU smokes: finite losses and the new log fields.
  .venv/bin/python scripts/d085_smoke_check.py <run_dir> <field> [<field> ...]"""
import json
import math
import sys
from pathlib import Path

run, fields = Path(sys.argv[1]), sys.argv[2:]
recs = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines() if '"loss"' in x and '"event"' not in x]
env = json.loads(sorted(run.glob("env_step*.json"))[0].read_text())
res = {"run": str(run), "steps": len(recs), "finite": all(math.isfinite(r["loss"]) for r in recs),
       "fields": {f: sum(f in r for r in recs) for f in fields}, "last": {k: recs[-1].get(k) for k in ["loss", "grad_norm", *fields]},
       "accounting_doc_masked": {k: env["accounting"].get(k) for k in ("flops_per_token_doc_masked", "mean_ctx_doc_masked")}}
res["pass"] = bool(res["steps"] > 0 and res["finite"] and all(v == res["steps"] for v in res["fields"].values()))
print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
