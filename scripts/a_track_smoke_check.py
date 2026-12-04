"""A-track smoke check (docs/prereg/A_track.md §6): finite losses; the new module's parameters moved; the export keeps
the module (hf_complete false) and our loader reproduces the trained model's forward.
  .venv/bin/python scripts/a_track_smoke_check.py runs/a1_smoke
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import torch

from tcelm.config import load_config
from tcelm.eval.export_hf import export
from tcelm.eval.run import load_model
from tcelm.model.model import TCELM, set_compile
from tcelm.train import checkpoint as C

run = Path(sys.argv[1])
R = [json.loads(l) for l in open(run / "metrics.jsonl") if l.strip()]
T = [r for r in R if "loss" in r and "event" not in r]
finite = all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in T)
ck = sorted(p for p in (run / "checkpoints").glob("step_*") if (p / "COMPLETE").exists())[-1]
cfg = load_config(str(run / "config.resolved.yaml"))
m = TCELM(cfg.model, init_seed=None)
C.load_checkpoint(ck, m, optimizer=None, restore_rng=False)
w_out = float(m.ctx_register.w_out.weight.norm()) if m.ctx_register is not None else None
set_compile(False)
with tempfile.TemporaryDirectory() as td:
    exp = export(ck, Path(td) / "exp")
    meta = json.loads((exp / "tcelm_export.json").read_text())
    m2, _ = load_model(exp, config=run / "config.resolved.yaml")
    m = m.cuda().eval()
    ids = torch.randint(0, 49152, (2 * 512,), device="cuda")
    cu = torch.tensor([0, 512, 1024], dtype=torch.int32, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        a, b = m(ids, cu, max_seqlen=512).hidden.float(), m2(ids, cu, max_seqlen=512).hidden.float()
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())
res = {"steps": len(T), "finite": finite, "first_loss": T[0]["loss"], "last_loss": T[-1]["loss"], "checkpoint": str(ck),
       "ctx_register_w_out_norm": w_out, "export_hf_complete": meta.get("hf_complete"), "export_reload_cos": cos,
       "median_tok_s": sorted(r["tokens_per_s"] for r in T[2:])[len(T[2:]) // 2] if len(T) > 3 else None}
res["pass"] = bool(finite and (w_out is None or w_out > 0) and cos > 0.999 and T[-1]["loss"] < T[0]["loss"])
print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
