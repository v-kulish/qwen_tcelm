"""Logit equivalence of HF exports against our own forward (the planner's task 2026-12-09 evening §6.2; the export
rule: cosine >= 0.9999). GPU (H100 queue job 5).

  python scripts/export_logit_check.py --out runs/_export_check/export_logits.json

Per export: our model code (tcelm.eval.run.load_model on the export's weights, run through the lm-eval wrapper's
forward: each row its own sequence from position 0) against transformers' AutoModelForCausalLM on the same directory,
in bf16, on 8 windows of 1,024 tokens from the model's own validation stream (TCELM: val_fwe_small; swe: val_small).
Per position: cosine of the two logit vectors (float32), max |difference|, argmax agreement; pass = mean cosine
>= 0.9999 and min cosine >= 0.999.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "TCELM s0_2.5B_d": ("runs/baseline_s0_d2p5B/exports/final_2.49981B_decayed_step002384",
                        "reports/baseline_s0/branch_d2p5B/config.resolved.yaml", "data/val", "val_fwe_small"),
    "TCELM s0_10B_d": ("runs/baseline_s0/exports/10B_decayed_step009537", "reports/baseline_s0/run/config.resolved.yaml",
                       "data/val", "val_fwe_small"),
    "swe A128 s0 d": ("runs/swe_A128_s0_d25/exports/final_2.47883B_decayed_step002364",
                      "reports/swe/runs/swe_A128_s0_d25/config.resolved.yaml", "data/swe/frozen/eval/A_128k", "val_small"),
    "swe B128 s0 d": ("runs/swe_B128_s0_d25/exports/final_2.75146B_decayed_step002624",
                      "reports/swe/runs/swe_B128_s0_d25/config.resolved.yaml", "data/swe/frozen/eval/B_128k", "val_small"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--len", type=int, default=1024)
    a = ap.parse_args()
    from transformers import AutoConfig, AutoModelForCausalLM

    from tcelm.data.loader import ValStream
    from tcelm.eval.run import _OurModelForLmEval, load_model

    res = {"windows": a.windows, "len": a.len, "models": {}}
    t0 = time.time()
    for name, (exp, cfg, vdir, vset) in MODELS.items():
        e = ROOT / exp
        if not (e / "model.safetensors").exists():
            res["models"][name] = {"skipped": "export not on this machine"}
            continue
        vs = ValStream(ROOT / vdir, vset)
        n = vs.n_tokens
        starts = np.linspace(0, n - a.len - 1, a.windows).astype(int)
        ids = torch.stack([torch.from_numpy(vs.read(int(s), a.len).astype(np.int64)) for s in starts]).cuda()
        ours_m, _ = load_model(e, config=ROOT / cfg)
        ours = _OurModelForLmEval(ours_m, AutoConfig.from_pretrained(e))
        with torch.no_grad():
            lo = ours(ids).logits.float()
        del ours, ours_m
        torch.cuda.empty_cache()
        hf = AutoModelForCausalLM.from_pretrained(e, dtype=torch.bfloat16).cuda().eval()
        with torch.no_grad():
            lh = hf(input_ids=ids).logits.float()
        del hf
        torch.cuda.empty_cache()
        V = min(lo.shape[-1], lh.shape[-1])
        lo, lh = lo[..., :V], lh[..., :V]
        cos = torch.nn.functional.cosine_similarity(lo, lh, dim=-1)
        r = {"export": exp, "positions": int(cos.numel()), "cos_mean": float(cos.mean()), "cos_min": float(cos.min()),
             "max_abs_diff": float((lo - lh).abs().max()), "argmax_agree": float((lo.argmax(-1) == lh.argmax(-1)).float().mean())}
        r["pass"] = bool(r["cos_mean"] >= 0.9999 and r["cos_min"] >= 0.999)
        res["models"][name] = r
        print(name, r, flush=True)
    res["all_pass"] = all(v.get("pass", False) for v in res["models"].values() if "skipped" not in v)
    res["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
