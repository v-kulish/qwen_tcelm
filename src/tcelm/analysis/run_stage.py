"""One E1 stage in its own process (scripts/e1_run.sh drives them; each stage skips if its output exists).

  python -m tcelm.analysis.run_stage core <model>        core pass (core.json + caches)
  python -m tcelm.analysis.run_stage post <model>        per-model metrics from the caches (post.json)
  python -m tcelm.analysis.run_stage fmt <model>         formatting robustness (formatting.json)
  python -m tcelm.analysis.run_stage probes <model>      probe features, F1-F3, then delete the feature cache
  python -m tcelm.analysis.run_stage probes_f2 <model>   recompute F2 and its context gain only (D-036)
  python -m tcelm.analysis.run_stage dyn <model> [x2] [x3] [keep]   E1 add-ons X1-X3 (dynamics.json)
  python -m tcelm.analysis.run_stage controls <model>    stability controls (rotation of itself; vs s0_init)
  python -m tcelm.analysis.run_stage pair <a> <b>        cross-model stability (pairs/<a>__<b>.json)
  python -m tcelm.analysis.run_stage heatmap <a> <b>     layer x layer CKA (pairs/heatmap_<a>__<b>.json)
Every output records the git commit and environment. The cache manifest (analysis_cache/e1/manifest.json) keeps
sha256 and size of every cache file, updated after each stage. Stops if the cache would exceed the TASK limit.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch

from tcelm.analysis import extract as X
from tcelm.utils import atomic_write_json, env_fingerprint, limit_gpu_memory


def cache_size_gb(root: Path) -> float:
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e9


def check_cache(cfg: dict, need_gb: float = 0.0) -> None:
    root = Path(cfg["cache_dir"])
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free / 1e9
    used = cache_size_gb(root)
    limit = min(cfg["cache_limit_gb"], 0.5 * (free + used))
    if used + need_gb > limit:
        raise SystemExit(f"STOP (TASK §12.5): E1 cache {used:.0f} GB + {need_gb:.0f} GB needed > limit {limit:.0f} GB")


def update_manifest(cfg: dict) -> None:
    root = Path(cfg["cache_dir"])
    mpath = root / "manifest.json"
    man = json.loads(mpath.read_text()) if mpath.exists() else {}
    files = {}
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.name == "manifest.json":
            continue
        rel = str(f.relative_to(root))
        st = f.stat()
        old = man.get("files", {}).get(rel)
        if old and old["size"] == st.st_size and old["mtime"] == st.st_mtime:
            files[rel] = old
            continue
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        files[rel] = {"size": st.st_size, "mtime": st.st_mtime, "sha256": h.hexdigest()}
    atomic_write_json(mpath, {"files": files, "total_gb": round(sum(v["size"] for v in files.values()) / 1e9, 2),
                              "updated": time.strftime("%Y-%m-%dT%H:%M:%S")})


def main(argv=None):
    argv = argv or sys.argv[1:]
    stage, args = argv[0], argv[1:]
    cfg = X.load_cfg()
    limit_gpu_memory()
    root = Path(cfg["cache_dir"])
    if stage == "core":
        m = args[0]
        if (root / m / "core.json").exists():
            return print(f"skip core {m}")
        check_cache(cfg, need_gb=10)
        from tcelm.analysis import core

        core.run(cfg, m)
    elif stage == "post":
        m = args[0]
        if (root / m / "post.json").exists():
            return print(f"skip post {m}")
        from tcelm.analysis import post

        post.run(cfg, m)
    elif stage == "fmt":
        m = args[0]
        out = root / m / "formatting.json"
        if out.exists():
            return print(f"skip fmt {m}")
        from tcelm.analysis import formatting

        model = X.load_model(cfg, m)
        tfs = torch.load(root / m / "transforms.pt", weights_only=False)
        res = formatting.run(cfg, model, tfs, X.probe_sets(cfg))
        res["provenance"] = env_fingerprint()
        atomic_write_json(out, res)
    elif stage == "probes":
        m = args[0]
        if (root / m / "probes.json").exists():
            return print(f"skip probes {m}")
        from tcelm.analysis import probes

        fdir = probes.feature_dir(cfg, m)
        if not (fdir / "meta.json").exists():
            check_cache(cfg, need_gb=25)
            model = X.load_model(cfg, m)
            tfs = torch.load(root / m / "transforms.pt", weights_only=False)
            probes.extract(cfg, m, model, tfs, X.probe_sets(cfg))
            del model
            torch.cuda.empty_cache()
        probes.run(cfg, m)
        shutil.rmtree(fdir)  # ~23 GB per model; TASK §8.2: delete after the probes are done
    elif stage == "f3":  # F3 only (E1 F3 definition), e.g. for models without the full probe set (TASK add-ons S4)
        m = args[0]
        if (root / m / "f3.json").exists() or (root / m / "probes.json").exists():
            return print(f"skip f3 {m} (F3 exists)")
        from tcelm.analysis import probes

        fdir = probes.feature_dir(cfg, m)
        if not (fdir / "meta.json").exists():
            check_cache(cfg, need_gb=25)
            model = X.load_model(cfg, m)
            tfs = torch.load(root / m / "transforms.pt", weights_only=False)
            probes.extract(cfg, m, model, tfs, X.probe_sets(cfg))
            del model
            torch.cuda.empty_cache()
        probes.run(cfg, m, only_f3=True)
        shutil.rmtree(fdir)
    elif stage == "dyn":  # E1 add-ons X1 (always), X2 / X3 (flags), dynamics cache kept with "keep" (TASK add-ons §3)
        m, flags = args[0], set(args[1:])
        pj = root / m / "dynamics.json"
        have = json.loads(pj.read_text()) if pj.exists() else {}
        need = ["x1_f3"] + (["x2_running_mean"] if "x2" in flags else []) + (["x3_linear_dynamics"] if "x3" in flags else [])
        if all(k in have for k in need) and not ("redo_x3" in flags and "x3_ci" not in have.get("x3_linear_dynamics", {})):
            return print(f"skip dyn {m}")
        check_cache(cfg, need_gb=25)
        from tcelm.analysis import dynamics

        dynamics.run(cfg, m, x2="x2" in flags, x3="x3" in flags, keep="keep" in flags,
                     redo_x3="redo_x3" in flags and "x3_ci" not in have.get("x3_linear_dynamics", {}))
    elif stage == "r1truth":  # R1 ground truth (TASK_spark_queue_E4_E7_R1 §5.2), sealed in r1_truth/ (not in git)
        m = args[0]
        if (Path("r1_truth") / m / "attention.json").exists():
            return print(f"skip r1truth {m}")
        from tcelm.analysis import r1_truth

        res = r1_truth.run(cfg, m)
        print(json.dumps(res))
    elif stage == "retention":  # E1 add-on X4 (DeltaNet exact memory retention)
        m = args[0]
        out = root / m / "retention.json"
        if out.exists():
            return print(f"skip retention {m}")
        from tcelm.analysis import retention

        res = retention.run(cfg, m)
        res["provenance"] = env_fingerprint()
        atomic_write_json(out, res)
    elif stage in ("influence", "depthjac", "influence_pt"):  # E1 add-on X5 (influence_pt: + per-target curves, N9)
        m = args[0]
        out = root / m / f"{stage}.json"
        if out.exists():
            return print(f"skip {stage} {m}")
        from tcelm.analysis import jacobians

        res = jacobians.influence(cfg, m) if stage in ("influence", "influence_pt") else jacobians.depth_jacobian(cfg, m)
        per_doc = res.pop("_per_doc", None)
        if per_doc is not None:  # raw per-document curves (bootstrap CIs over documents)
            import numpy as np

            np.savez(out.with_name(f"{stage}_per_doc.npz"), **per_doc)
            res["per_doc_file"] = f"{stage}_per_doc.npz"
        res["provenance"] = env_fingerprint()
        atomic_write_json(out, res)
    elif stage == "probes_f2":  # recompute F2 + its context gain only (FP32 fix, D-036), keeping F1/F3
        m = args[0]
        pj = root / m / "probes.json"
        if pj.exists() and "f2_recomputed" in json.loads(pj.read_text()):
            return print(f"skip probes_f2 {m}")
        from tcelm.analysis import probes

        fdir = probes.feature_dir(cfg, m)
        if not (fdir / "meta.json").exists():
            check_cache(cfg, need_gb=25)
            model = X.load_model(cfg, m)
            tfs = torch.load(root / m / "transforms.pt", weights_only=False)
            probes.extract(cfg, m, model, tfs, X.probe_sets(cfg))
            del model
            torch.cuda.empty_cache()
        probes.run(cfg, m, only_f2=True)
        shutil.rmtree(fdir)
    elif stage == "controls":
        m = args[0]
        out = root / m / "controls.json"
        if out.exists():
            return print(f"skip controls {m}")
        from tcelm.analysis import stability as St

        res = {"rotation_of_itself": St.self_controls(cfg, m, reps=("R1", "R3", "R4"))}
        if m != "s0_init" and (root / "s0_init" / "core.json").exists():
            res["vs_s0_init"] = St.compare_models(cfg, m, "s0_init", reps=("R1",), knn=False)
        res["provenance"] = env_fingerprint()
        atomic_write_json(out, res)
    elif stage in ("pair", "heatmap"):
        a, b = args
        out = root / "pairs" / (f"{a}__{b}.json" if stage == "pair" else f"heatmap_{a}__{b}.json")
        if out.exists():
            return print(f"skip {stage} {a} {b}")
        from tcelm.analysis import stability as St

        t0 = time.time()
        res = St.compare_models(cfg, a, b) if stage == "pair" else {"rep": "R1", "cka": St.layer_heatmap(cfg, a, b)}
        res = {"a": a, "b": b, "result": res, "seconds": round(time.time() - t0, 1), "provenance": env_fingerprint()}
        atomic_write_json(out, res)
    else:
        raise SystemExit(f"unknown stage {stage}")
    update_manifest(cfg)
    print(f"done {stage} {' '.join(args)}", flush=True)


if __name__ == "__main__":
    main()
