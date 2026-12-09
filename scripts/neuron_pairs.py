"""Near-duplicate, cancelling neuron pairs in the MLPs (the planner's addendum 2026-12-09 evening §1.4; CPU, static).

  .venv/bin/python scripts/neuron_pairs.py            # every model of scripts/weight_audit.py that exists here
  -> reports/weights/neuron_pairs.json

Per MLP layer: hidden units whose output norm (the down-projection column) is in the layer's top 1%; among them, the
pairs whose input weights (gate and up rows together) have cosine > 0.95 and whose output weights have cosine < -0.9
(the planner's thresholds): two units nearly cancelling with large weights. Also reported: the same count with the
input condition alone, and the largest input cosine among the top-1% units, so a zero is readable.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def pairs_in(w: dict, layer: int) -> dict:
    g = w[f"model.layers.{layer}.mlp.gate_proj.weight"]
    u = w[f"model.layers.{layer}.mlp.up_proj.weight"]
    d = w[f"model.layers.{layer}.mlp.down_proj.weight"]          # [hidden, inter]
    inp = np.concatenate([g, u], axis=1).astype(np.float64)       # [inter, 2 hidden]
    out = d.T.astype(np.float64)                                  # [inter, hidden]
    on = np.linalg.norm(out, axis=1)
    k = max(2, int(np.ceil(0.01 * len(on))))
    top = np.argsort(-on)[:k]
    A = inp[top] / np.linalg.norm(inp[top], axis=1, keepdims=True)
    B = out[top] / np.linalg.norm(out[top], axis=1, keepdims=True)
    ci, co = A @ A.T, B @ B.T
    iu = np.triu_indices(k, 1)
    ci, co = ci[iu], co[iu]
    return {"units": int(len(on)), "top_units": k, "pairs_input_gt_0.95": int((ci > 0.95).sum()),
            "pairs_cancelling": int(((ci > 0.95) & (co < -0.9)).sum()), "max_input_cos": float(ci.max()),
            "min_output_cos": float(co.min())}


def main():
    from tcelm.analysis.weight_spectra import read_safetensors
    from weight_audit import MODELS, SCRATCH, resolve

    res = {}
    for name, spec in MODELS.items():
        if spec.startswith("ckpt:"):
            ck = ROOT / spec[5:]
            p = SCRATCH / "exports" / ck.parent.parent.name / ck.name
            p = p if (p / "model.safetensors").exists() else None
        else:
            p = resolve(spec)
        if p is None:
            continue
        w = read_safetensors(p / "model.safetensors")
        layers = sorted({int(m.group(1)) for k in w for m in [re.search(r"layers\.(\d+)\.mlp\.down_proj", k)] if m})
        per = {L: pairs_in(w, L) for L in layers}
        res[name] = {"layers": len(per), "pairs_cancelling": sum(v["pairs_cancelling"] for v in per.values()),
                     "pairs_input_gt_0.95": sum(v["pairs_input_gt_0.95"] for v in per.values()),
                     "max_input_cos": max(v["max_input_cos"] for v in per.values()),
                     "min_output_cos": min(v["min_output_cos"] for v in per.values()), "per_layer": per}
        print(name, {k: v for k, v in res[name].items() if k != "per_layer"}, flush=True)
    out = ROOT / "reports" / "weights" / "neuron_pairs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
