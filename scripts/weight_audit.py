"""Weight-spectrum audit across the swe and TCELM checkpoints (the planner's addendum 2026-12-09 evening §1; CPU,
descriptive). Runs `tcelm.analysis.weight_spectra` (in the analysis environment) on every model below that exists on
this machine, then tabulates.

  .venv/bin/python scripts/weight_audit.py run [--jobs 4]       # one process per model, OMP threads 2 each
  .venv/bin/python scripts/weight_audit.py table                # -> reports/weights/audit.md, audit.json

Models (HF exports; a trunk without an export is exported on the CPU first, bf16 like every export):
- swe: A s0-s2, B128 s0, B64 s0 and the control, decayed; the trunks of A s0-s2, B128 s0 and B64 s0 where their
  milestone checkpoint or an export is here; Bm s0 decayed and its trunk when they exist.
- TCELM: s0-s4 decayed at 2.5B; s0's trunk at the 2.5B branch point (2B stable, step 1,907) and at the 10B decay
  start (8B stable, step 7,629), and s0 decayed at 10B.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "weights"
ENV_PY = Path.home() / "envs" / "tcelm_ww" / "bin" / "python"
SCRATCH = ROOT / "runs" / "_weight_audit"
MODELS = {
    "swe A s0 d": "runs/swe_A128_s0_d25/exports/final_2.47883B_decayed_step002364",
    "swe A s1 d": "runs/swe_A128_s1_d25/exports/final_2.47883B_decayed_step002364",
    "swe A s2 d": "runs/swe_A128_s2_d25/exports/final_2.47883B_decayed_step002364",
    "swe B128 s0 d": "runs/swe_B128_s0_d25/exports/final_2.75146B_decayed_step002624",
    "swe B64 s0 d": "runs/swe_B64_s0_d25/exports/final_2.85632B_decayed_step002724",
    "swe control d": "runs/swe_A128_s0_ec_d/exports/final_2.75146B_decayed_step002624",
    "swe Bm s0 d": "runs/swe_Bm128_s0_d25/exports/*_decayed_step002390",
    "swe A s0 trunk": "ckpt:runs/swe_A128_s0/checkpoints/step_001891",
    "swe A s1 trunk": "ckpt:runs/swe_A128_s1/checkpoints/step_001891",
    "swe A s2 trunk": "ckpt:runs/swe_A128_s2/checkpoints/step_001891",
    "swe B128 s0 trunk": "ckpt:runs/swe_B128_s0/checkpoints/step_002099",
    "swe B64 s0 trunk": "ckpt:runs/swe_B64_s0/checkpoints/step_002179",
    "swe Bm s0 trunk": "ckpt:runs/swe_Bm128_s0/checkpoints/step_001912",
    **{f"TCELM s{i} d2.5B": f"runs/baseline_s{i}_d2p5B/exports/final_2.49981B_decayed_step002384" for i in range(5)},
    "TCELM s0 trunk 2B": "runs/baseline_s0/exports/2B_stable_step001907",
    "TCELM s0 trunk 8B": "runs/baseline_s0/exports/8B_stable_step007629",
    "TCELM s0 d10B": "runs/baseline_s0/exports/10B_decayed_step009537",
}


def slug(name: str) -> str:
    return name.replace(" ", "_").replace(".", "p")


def resolve(spec: str) -> Path | None:
    if spec.startswith("ckpt:"):
        ck = ROOT / spec[5:]
        exp = SCRATCH / "exports" / ck.parent.parent.name / ck.name
        if (exp / "model.safetensors").exists():  # exported elsewhere (the VM's trunks: CPU export there, fetched)
            return exp
        if not (ck / "model.pt").exists():
            return None
        if not (exp / "model.safetensors").exists():  # bf16 export on the CPU (the GPU stays untouched)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            subprocess.run([str(ROOT / ".venv/bin/python"), "-m", "tcelm.eval.export_hf", "--ckpt", str(ck), "--out",
                            str(exp)], check=True, cwd=ROOT, env=env)
        return exp
    hits = sorted(ROOT.glob(spec)) if "*" in spec else [ROOT / spec]
    hits = [h for h in hits if (h / "model.safetensors").exists()]
    return hits[-1] if hits else None


def run_one(name: str, threads: int) -> str:
    out = OUT / "models" / f"{slug(name)}.json"
    if out.exists():
        return f"skip {name}"
    path = resolve(MODELS[name])
    if path is None:
        return f"absent {name}"
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": str(threads),
           "OPENBLAS_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    r = subprocess.run(["nice", str(ENV_PY), "-m", "tcelm.analysis.weight_spectra", "--model", str(path), "--out",
                        str(out)], env=env, cwd=ROOT, capture_output=True, text=True)
    return f"{'done' if r.returncode == 0 else 'FAILED'} {name}: {r.stdout.strip()[-200:] or r.stderr[-400:]}"


def table() -> None:
    import numpy as np

    rows, res = [], {}
    for name in MODELS:
        p = OUT / "models" / f"{slug(name)}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        s = d["summary"]
        res[name] = {"input": d["input"], "weightwatcher": d["weightwatcher"], **s}
        rows.append((name, s))
    types = ["embed", "q", "k", "v", "o", "dn_qkv", "dn_z", "dn_out", "gate", "up", "down"]
    L = ["# Weight-spectrum audit (WeightWatcher 0.7.7; descriptive)", "",
         "| Model | matrices | α median | share α < 2 | share α > 6 | traps | matrices with traps |",
         "|---|---|---|---|---|---|---|"]
    for name, s in rows:
        L.append(f"| {name} | {s['matrices']} | {s['alpha_median']:.3f} | {s['share_alpha_lt_2']:.3f} | "
                 f"{s['share_alpha_gt_6']:.3f} | {s['traps_total']} | {s['matrices_with_traps']} |")
    L += ["", "**α median by matrix type**", "", "| Model | " + " | ".join(types) + " |", "|---" * (len(types) + 1) + "|"]
    for name, s in rows:
        bt = s["by_type"]
        L.append(f"| {name} | " + " | ".join(f"{bt[t]['alpha_median']:.2f}" if t in bt else "–" for t in types) + " |")
    # depth profiles: alpha per layer, mean over matrix types present
    L += ["", "**α by layer (mean over the layer's matrices)**", ""]
    prof = {}
    for name, _ in rows:
        d = json.loads((OUT / "models" / f"{slug(name)}.json").read_text())
        by = {}
        for m in d["matrices"]:
            if m["layer"] >= 0 and m["alpha"] is not None:
                by.setdefault(m["layer"], []).append(m["alpha"])
        prof[name] = {k: float(np.mean(v)) for k, v in sorted(by.items())}
    nl = max((max(p) for p in prof.values() if p), default=-1) + 1
    L.append("| Model | " + " | ".join(str(i) for i in range(nl)) + " |")
    L.append("|---" * (nl + 1) + "|")
    for name, p in prof.items():
        L.append(f"| {name} | " + " | ".join(f"{p[i]:.2f}" if i in p else "–" for i in range(nl)) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.md").write_text("\n".join(L) + "\n")
    (OUT / "audit.json").write_text(json.dumps({"summary": res, "depth_profile": prof}, indent=1))
    print("\n".join(L[:len(rows) + 4]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "table"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "table":
        return table()
    names = [n for n in MODELS if not a.only or n in a.only]
    # exports from checkpoints first, one at a time (memory), then the fits in parallel
    for n in names:
        if MODELS[n].startswith("ckpt:"):
            resolve(MODELS[n])
    with ThreadPoolExecutor(a.jobs) as ex:
        for msg in ex.map(lambda n: run_one(n, a.threads), names):
            print(msg, flush=True)
    table()


if __name__ == "__main__":
    sys.exit(main())
