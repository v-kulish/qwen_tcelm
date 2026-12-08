"""Backward-compatibility check of the current code against an older commit (swe integration §1.2; owner: every patch
must stay backward compatible with the TCELM experiments).

  .venv/bin/python scripts/compat_check.py --old d33a87e [--parts train export eval] [--out reports/swe/compat.json]

The old commit is checked out as a detached worktree under runs/_compat/ and imported through PYTHONPATH; both
versions run from this directory (same configs, data and exports), so the only difference is the tcelm package.

- train: every TCELM experiment line's own config (baseline, E2 arms H1-H3 and their controls, H4, H6, S1, S2, LR
  sweep) at full model size on synthetic data for a few deterministic steps. Attention runs on sdpa_math: the varlen
  FlashAttention backward is not bitwise deterministic run to run (checked: two runs of the same code differ at step
  2), so it cannot show identity; every other kernel is the training one. Pass = identical per-step training
  records (loss, grad norm, every logged diagnostic) and identical step-0 parameter fingerprints. The baseline also
  runs twice on the new code, to show the comparison is meaningful (the run is deterministic).
  Fields the new code adds by design (ADDED_FIELDS; D-085: `grad_norm_aux`, logged for configs with auxiliary heads)
  are listed per config and do not fail the check; every field the old code logs must be identical, and any other
  new field fails it.
- export: re-export real exports (baseline, H4 register with tcelm_extra, H6 slow heads, S1 output bias, S2) from
  their weights with both versions. Pass = every file byte-identical.
- eval: the packed protocol (internal), the per-document protocol (docval) and both benchmark paths (bench = lm-eval
  HF, bench-internal = our forward) on a baseline export with both versions (subsets: --max-tokens / --max-docs /
  --limit), plus bench-internal and docval on the H4 export. Pass = identical numbers (provenance and timing ignored).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs" / "_compat"

TRAIN_CONFIGS = [
    "configs/train/baseline.yaml",
    "configs/train/sweep/lr_1e-3.yaml",
    "configs/train/e2/run1.yaml", "configs/train/e2/run2.yaml", "configs/train/e2/run2q.yaml",
    "configs/train/e2/run3.yaml", "configs/train/e2/run3s1.yaml", "configs/train/e2/run3s2.yaml",
    "configs/train/e2/run4.yaml", "configs/train/e2/run5.yaml", "configs/train/e2/run6.yaml",
    "configs/train/e2/run6q.yaml", "configs/train/e2/run7.yaml", "configs/train/e2/run7q.yaml",
    "configs/train/e2/h3_r2a.yaml",
    "configs/train/a_track/h4_a1.yaml", "configs/train/a_track/h4_a1c.yaml", "configs/train/a_track/h6_a2.yaml",
    "configs/train/headstart/s1_output_bias.yaml", "configs/train/headstart/s2_mimetic.yaml",
]
TRAIN_OVERRIDES = ["model.attn_backend=sdpa_math", "data.synthetic=true", "data.seq_len=1024", "data.global_batch_seqs=4", "data.micro_batch_seqs=2",
                   "train.total_steps=4", "train.warmup_steps=2", "train.compile=false", "train.deterministic=true",
                   "train.val_every=0", "train.ckpt_every=0", "train.ckpt_milestones=[]", "train.diag_every=2",
                   "train.export_final=false", "train.export_every_tokens=0", "train.stop_at_step=0"]
# timing / memory / host fields differ run to run by nature
VOLATILE = {"time", "elapsed", "step_time", "wall_time", "tokens_per_s", "mfu", "data_time", "seconds"}


ADDED_FIELDS = {"grad_norm_aux"}  # D-085 (audit item 2): logged whenever auxiliary heads exist; not in older records


def volatile(k: str) -> bool:
    return k in VOLATILE or k.startswith(("gpu_", "mem_"))

EXPORTS = {
    "s0_2.5B_d": ("runs/baseline_s0_d2p5B/exports/final_2.49981B_decayed_step002384",
                  "reports/baseline_s0/branch_d2p5B/config.resolved.yaml"),
    "h4_2.5B_d": ("runs/a1_ctx_register_d2p5B/exports/final_2.49981B_decayed_step002384",
                  "runs/a1_ctx_register_d2p5B/config.resolved.yaml"),
    "h6_2.5B_d": ("runs/a2_slow_heads_d2p5B/exports/final_2.49981B_decayed_step002384",
                  "runs/a2_slow_heads_d2p5B/config.resolved.yaml"),
    "s1_1.0B_s": ("runs/hs_s1_output_bias/exports/1B_stable_step000954",
                  "runs/hs_s1_output_bias/config.resolved.yaml"),
    "s2_1.0B_s": ("runs/hs_s2_mimetic/exports/1B_stable_step000954", "runs/hs_s2_mimetic/config.resolved.yaml"),
}

REEXPORT = r'''
import json, sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from tcelm.config import load_config
from tcelm.eval.export_hf import export_state_dict
src, cfgp, out = sys.argv[1:4]
cfg = load_config(cfgp)
sd = {k[len("model."):]: v for k, v in load_file(Path(src) / "model.safetensors").items() if k.startswith("model.")}
if (Path(src) / "tcelm_extra.safetensors").exists():
    sd.update(load_file(Path(src) / "tcelm_extra.safetensors"))
export_state_dict(cfg.model, sd, out, torch.bfloat16, {"compat_check": src})
print(json.dumps({"tcelm": __import__("tcelm").__file__}))
'''


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def env_for(src: Path) -> dict:
    return {**os.environ, "PYTHONPATH": str(src), "TOKENIZERS_PARALLELISM": "false"}


def run(cmd: list, src: Path, log: Path, timeout: int = 3600) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=ROOT, env=env_for(src), stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    return r.returncode


def which_tcelm(src: Path) -> str:
    return subprocess.run([sys.executable, "-c", "import tcelm; print(tcelm.__file__)"], cwd=ROOT, env=env_for(src),
                          capture_output=True, text=True).stdout.strip()


def train_records(run_dir: Path) -> tuple[dict, dict]:
    recs = {}
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "step" in r and "loss" in r and "event" not in r:
            recs[int(r["step"])] = {k: v for k, v in r.items() if not volatile(k)}
    envj = json.loads((run_dir / "env_step000000.json").read_text())
    return recs, {"init_param_fingerprint": envj.get("init_param_fingerprint"),
                  "total_params": (envj.get("accounting") or {}).get("total_params")}


def part_train(old_src: Path, new_src: Path, configs: list) -> dict:
    out = {}
    for c in configs:
        name = Path(c).stem
        res = {}
        for ver, src in [("old", old_src), ("new", new_src)] + ([("new_repeat", new_src)] if name == "baseline" else []):
            od = WORK / "train" / ver
            rc = run([sys.executable, "-m", "tcelm.train.trainer", "--config", c, *TRAIN_OVERRIDES,
                      f"run.out_dir={od}", f"run.name={name}"], src, WORK / "logs" / f"train_{name}_{ver}.log")
            res[ver] = {"rc": rc}
            if rc == 0:
                res[ver]["records"], res[ver]["env"] = train_records(od / name)
            shutil.rmtree(od / name / "checkpoints", ignore_errors=True)  # the final-step checkpoint (5.5 GB), not needed
        ok = all(res[v]["rc"] == 0 for v in res)
        added = sorted({k for r in res.get("new", {}).get("records", {}).values() for k in r} -
                       {k for r in res.get("old", {}).get("records", {}).values() for k in r}) if ok else []
        if ok and set(added) <= ADDED_FIELDS:  # compare on the old code's fields; the documented additions are listed
            for v in [x for x in res if x != "old"]:
                res[v]["records"] = {st: {k: x for k, x in r.items() if k not in ADDED_FIELDS}
                                     for st, r in res[v]["records"].items()}
        same = ok and res["old"]["records"] == res["new"]["records"] and res["old"]["env"] == res["new"]["env"]
        diff = []
        if ok and not same:
            for s in sorted(set(res["old"]["records"]) | set(res["new"]["records"])):
                a, b = res["old"]["records"].get(s, {}), res["new"]["records"].get(s, {})
                for k in sorted(set(a) | set(b)):
                    if a.get(k) != b.get(k):
                        diff.append([s, k, a.get(k), b.get(k)])
        out[name] = {"pass": bool(same), "rc": {v: res[v]["rc"] for v in res}, "steps": len(res["new"].get("records", {})),
                     "keys_per_step": len(next(iter(res["new"].get("records", {0: {}}).values()))),
                     "loss": {v: [res[v]["records"][s]["loss"] for s in sorted(res[v]["records"])] for v in res
                              if "records" in res[v]},
                     "init_fp_equal": ok and res["old"]["env"] == res["new"]["env"], "diff": diff[:20],
                     "added_fields": added}
        if "new_repeat" in res and ok:
            out[name]["deterministic"] = res["new"]["records"] == res["new_repeat"]["records"]
        print(f"train {name}: {'PASS' if same else 'FAIL'} {out[name]['rc']}", flush=True)
    return out


def part_export(old_src: Path, new_src: Path) -> dict:
    out = {}
    for name, (exp, cfgp) in EXPORTS.items():
        if not (ROOT / exp).exists():
            out[name] = {"pass": None, "note": "export not on this machine"}
            continue
        files = {}
        for ver, src in [("old", old_src), ("new", new_src)]:
            od = WORK / "export" / ver / name
            rc = subprocess.run([sys.executable, "-c", REEXPORT, exp, cfgp, str(od)], cwd=ROOT, env=env_for(src),
                                capture_output=True, text=True, timeout=1800)
            if rc.returncode:
                files[ver] = {"error": rc.stderr[-2000:]}
                continue
            files[ver] = {p.name: sha(p) for p in sorted(od.iterdir()) if p.is_file()}
        same = "error" not in files["old"] and files["old"] == files["new"]
        out[name] = {"pass": same, "files": files["new"], "old_files": None if same else files["old"]}
        print(f"export {name}: {'PASS' if same else 'FAIL'}", flush=True)
    return out


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not volatile(k) and k not in (
            "provenance", "elapsed", "date", "out", "total_evaluation_time_seconds", "start_time", "end_time")}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def part_eval(old_src: Path, new_src: Path) -> dict:
    (s0, s0c), (h4, h4c) = EXPORTS["s0_2.5B_d"], EXPORTS["h4_2.5B_d"]
    jobs = {  # --config: the baseline branch's run dir on the Spark holds only its exports
        "s0_internal": ["internal", "--ckpt", s0, "--config", s0c, "--sets", "val_fwe_small", "val_web_raw_small",
                        "--max-tokens", "1048576", "--no-long", "--no-freq", "--no-ece"],
        "s0_internal_freq_ece": ["internal", "--ckpt", s0, "--config", s0c, "--sets", "val_fwe", "--max-tokens",
                                 "1048576", "--no-long"],
        "s0_docval": ["docval", "--ckpt", s0, "--config", s0c, "--sets", "val_fwe_small", "val_web_raw_small",
                      "--max-docs", "200"],
        "s0_bench_hf": ["bench", "--model", s0, "--limit", "100", "--batch-size", "16"],
        "s0_bench_internal": ["bench-internal", "--model", s0, "--config", s0c, "--limit", "100", "--batch-size",
                              "16"],
        "h4_docval": ["docval", "--ckpt", h4, "--config", h4c, "--sets", "val_fwe_small", "--max-docs", "200"],
        "h4_bench_internal": ["bench-internal", "--model", h4, "--config", h4c, "--limit", "100", "--batch-size",
                              "16"],
    }
    out = {}
    for name, args in jobs.items():
        res = {}
        for ver, src in [("old", old_src), ("new", new_src)]:
            o = WORK / "eval" / ver / f"{name}.json"
            o.parent.mkdir(parents=True, exist_ok=True)
            rc = run([sys.executable, "-m", "tcelm.eval.run", *args, "--out", str(o)], src,
                     WORK / "logs" / f"eval_{name}_{ver}.log", timeout=7200)
            res[ver] = strip(json.loads(o.read_text())) if rc == 0 and o.exists() else {"rc": rc}
        same = "rc" not in res["old"] and res["old"] == res["new"]
        out[name] = {"pass": same, "new": res["new"], "old": None if same else res["old"]}
        print(f"eval {name}: {'PASS' if same else 'FAIL'}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="d33a87e")
    ap.add_argument("--parts", nargs="+", default=["train", "export", "eval"])
    ap.add_argument("--configs", nargs="*", default=TRAIN_CONFIGS)
    ap.add_argument("--out", default="reports/swe/compat.json")
    a = ap.parse_args()
    old_rev = subprocess.run(["git", "rev-parse", "--short", a.old], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
    new_rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip())
    wt = WORK / f"old_{old_rev}"
    if not wt.exists():
        subprocess.run(["git", "worktree", "add", "--detach", str(wt), old_rev], cwd=ROOT, check=True)
    old_src, new_src = wt / "src", ROOT / "src"
    assert which_tcelm(old_src).startswith(str(old_src)), which_tcelm(old_src)
    assert which_tcelm(new_src).startswith(str(new_src)), which_tcelm(new_src)
    res = {"old": old_rev, "new": new_rev, "new_src_dirty": dirty, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "train_overrides": TRAIN_OVERRIDES}
    outp = ROOT / a.out
    prev = json.loads(outp.read_text()) if outp.exists() else {}
    if prev.get("old") == old_rev and prev.get("new") == new_rev:
        res = {**prev, **{k: v for k, v in res.items() if k != "started"}}
    for part in a.parts:
        res[part] = {"train": lambda: part_train(old_src, new_src, a.configs), "export": lambda: part_export(old_src, new_src),
                     "eval": lambda: part_eval(old_src, new_src)}[part]()
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1, default=str))
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    res["all_pass"] = all(v.get("pass") is not False for p in ("train", "export", "eval") if p in res
                          for v in res[p].values())
    outp.write_text(json.dumps(res, indent=1, default=str))
    print(f"ALL PASS: {res['all_pass']} -> {outp}")


if __name__ == "__main__":
    main()
