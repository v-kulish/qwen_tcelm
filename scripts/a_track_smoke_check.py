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
slow_ok, slow_detail = None, None
bias_detail = None
if cfg.model.output_bias.enabled:  # S1: the bias moved from its log-unigram init and still tracks it
    import numpy as np

    ref = TCELM(cfg.model, init_seed=None)
    ref.init_output_bias(torch.from_numpy(np.load(cfg.model.output_bias.counts_path)[cfg.model.output_bias.counts_key]))
    b0, b1 = ref.output_bias.detach().double(), m.output_bias.detach().double()
    bias_detail = {"moved_l2": float((b1 - b0).norm()), "init_l2": float(b0.norm()),
                   "corr_with_init": float(torch.corrcoef(torch.stack([b0, b1]))[0, 1])}
    del ref
if cfg.model.slow_heads.enabled:  # H6: the trained model's constrained heads still get exactly the constants
    from tcelm.model.model import GatedDeltaNet

    sh = cfg.model.slow_heads
    lay = next(x for x in m.modules() if isinstance(x, GatedDeltaNet))
    seen = {}
    gdr = lay.gdr
    lay.gdr = lambda q, k, v, g, beta, cu: (seen.update(g=g.detach(), beta=beta.detach()), gdr(q, k, v, g, beta, cu))[1]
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
    if cfg.model.slow_heads.enabled:
        hs = list(sh.heads)
        g_hs, b_hs = seen["g"][:, hs], seen["beta"][:, hs]
        g_ref = torch.tensor(-math.log(2.0) / sh.half_life, dtype=g_hs.dtype, device=g_hs.device)
        # compare in the tensors' own precision (fp32): beta = beta_scale * sigmoid(b) equals fp32(0.1) when sigmoid
        # rounds to 1, which is a hair above the Python float 0.1
        b_ref = torch.tensor(sh.beta_scale, dtype=b_hs.dtype, device=b_hs.device)
        slow_detail = {"g_unique": sorted({float(x) for x in g_hs.unique()[:4]}), "g_ref_fp32": float(g_ref),
                       "beta_max": float(b_hs.max()), "beta_min": float(b_hs.min()), "beta_ref_fp32": float(b_ref),
                       "other_heads_beta_max": float(seen["beta"][:, [h for h in range(seen["beta"].shape[1])
                                                                       if h not in hs]].max())}
        slow_ok = bool(torch.all(g_hs == g_ref) and bool(b_hs.max() <= b_ref))
res = {"steps": len(T), "finite": finite, "first_loss": T[0]["loss"], "last_loss": T[-1]["loss"], "checkpoint": str(ck),
       "ctx_register_w_out_norm": w_out, "slow_heads_constants_ok": slow_ok, "slow_heads_detail": slow_detail, "output_bias": bias_detail, "export_hf_complete": meta.get("hf_complete"), "export_reload_cos": cos,
       "median_tok_s": sorted(r["tokens_per_s"] for r in T[2:])[len(T[2:]) // 2] if len(T) > 3 else None}
res["pass"] = bool(finite and (w_out is None or w_out > 0) and slow_ok is not False and cos > 0.999
                   and (bias_detail is None or (bias_detail["moved_l2"] > 0 and bias_detail["corr_with_init"] > 0.5))
                   and T[-1]["loss"] < T[0]["loss"])
print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
