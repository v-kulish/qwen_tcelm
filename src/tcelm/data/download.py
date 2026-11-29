"""Select and download source parquet files (TASK section 3.2).

File selection is a pure function of (data_seed, Hub file listing at a pinned revision):
files are visited in a seeded random permutation and taken until the estimated token
count reaches `oversample` x the subset's requirement. After tokenization, `prepare.py`
verifies the actual counts; if a subset is short it extends the plan along the same
permutation (`--extend`), so the selection stays deterministic.

Usage:
    python -m tcelm.data.download --config configs/data/smollm_10b.yaml [--plan-only]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from tcelm.utils import load_yaml, atomic_write_json


def subset_need_tokens(cfg: dict, subset: str) -> float:
    share = cfg["mix"][subset]
    val_key = {"fineweb_edu": "val_fwe_tokens", "cosmopedia_v2": "val_cosmo_tokens"}[subset]
    return cfg["train_tokens"] * share + cfg["val"][val_key]


def _seeded_rng(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(tag.encode())])


def list_files(repo: str, revision: str, prefix: str) -> list[dict]:
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(repo, revision=revision, files_metadata=True)
    out = []
    for s in info.siblings:
        if s.rfilename.startswith(prefix) and s.rfilename.endswith(".parquet"):
            out.append({"repo": repo, "revision": revision, "path": s.rfilename, "size": s.size,
                        "sha256": s.lfs.sha256 if s.lfs else None})
    out.sort(key=lambda f: f["path"])
    return out


def plan_subset(cfg: dict, subset: str, n_extra: int = 0) -> dict:
    src = cfg["sources"]["corpus"]
    sub = cfg["subsets"][subset]
    files = list_files(src["repo"], src["revision"], sub["prefix"])
    total_bytes = sum(f["size"] for f in files)
    tok_per_byte = float(sub["est_total_tokens"]) / total_bytes
    need = subset_need_tokens(cfg, subset)
    perm = _seeded_rng(cfg["data_seed"], f"files/{subset}").permutation(len(files))
    chosen, est = [], 0.0
    for i in perm:
        if est >= cfg["oversample"] * need:
            break
        chosen.append(files[int(i)])
        est += files[int(i)]["size"] * tok_per_byte
    # deterministic extension along the same permutation if a previous pass came up short
    for i in perm[len(chosen):len(chosen) + n_extra]:
        chosen.append(files[int(i)])
        est += files[int(i)]["size"] * tok_per_byte
    return {"subset": subset, "need_tokens": need, "oversample": cfg["oversample"],
            "est_tokens": est, "n_files_available": len(files), "files": chosen}


def plan_fineweb_raw(cfg: dict) -> dict:
    src = cfg["sources"]["fineweb_raw"]
    files = list_files(src["repo"], src["revision"], f"data/{src['dump']}/")
    i = int(_seeded_rng(cfg["data_seed"], "files/fineweb_raw").integers(len(files)))
    return {"subset": "fineweb_raw", "dump": src["dump"], "files": [files[i]]}


def plan_pg19(cfg: dict) -> dict:
    src = cfg["sources"]["pg19"]
    files = list_files(src["repo"], src["revision"], "data/")
    fixed = [f for f in files if "/test-" in f["path"] or "/validation-" in f["path"]]
    train = [f for f in files if "/train-" in f["path"]]
    i = int(_seeded_rng(cfg["data_seed"], "files/pg19_train").integers(len(train)))
    return {"subset": "pg19", "files": fixed + [train[i]]}


def sha256_file(path: Path, bufsize: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def local_path(raw_dir: Path, f: dict) -> Path:
    return raw_dir / f["repo"].replace("/", "__") / f["path"]


def download_one(raw_dir: Path, f: dict) -> dict:
    from huggingface_hub import hf_hub_download

    dst = local_path(raw_dir, f)
    ok = dst.exists() and dst.stat().st_size == f["size"]
    t0 = time.time()
    if not ok:
        hf_hub_download(f["repo"], f["path"], repo_type="dataset", revision=f["revision"],
                        local_dir=raw_dir / f["repo"].replace("/", "__"))
    digest = sha256_file(dst)
    if f["sha256"] and digest != f["sha256"]:
        raise RuntimeError(f"checksum mismatch for {dst}: {digest} != {f['sha256']}")
    return {**f, "local": str(dst), "sha256_verified": digest, "seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/smollm_10b.yaml")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--extend", nargs="*", default=[], help="subset=N extra files along the permutation")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    raw_dir = Path(cfg["paths"]["raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    extra = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in args.extend}

    plan = {"data_seed": cfg["data_seed"], "subsets": {}}
    for subset in cfg["mix"]:
        if cfg["mix"][subset] > 0:
            plan["subsets"][subset] = plan_subset(cfg, subset, extra.get(subset, 0))
    plan["subsets"]["fineweb_raw"] = plan_fineweb_raw(cfg)
    plan["subsets"]["pg19"] = plan_pg19(cfg)
    for k, v in plan["subsets"].items():
        gb = sum(f["size"] for f in v["files"]) / 1e9
        print(f"{k:14s} files={len(v['files']):3d}  {gb:7.2f} GB  est_tokens={v.get('est_tokens', 0) / 1e9:.2f}B")
    atomic_write_json(raw_dir / "download_plan.json", plan)
    if args.plan_only:
        return

    all_files = [f for v in plan["subsets"].values() for f in v["files"]]
    # smallest first so validation sources are ready early
    all_files.sort(key=lambda f: f["size"])
    log_path = raw_dir / "download_log.json"
    done = {}
    if log_path.exists():
        done = {d["path"]: d for d in json.loads(log_path.read_text())["files"]}
    todo = [f for f in all_files if f["path"] not in done]
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(download_one, raw_dir, f): f for f in todo}
        for fut in as_completed(futs):
            rec = fut.result()
            done[rec["path"]] = rec
            atomic_write_json(log_path, {"files": sorted(done.values(), key=lambda d: d["path"])})
            print(f"[{len(done)}/{len(all_files)}] {rec['path']} {rec['size'] / 1e9:.2f} GB in {rec['seconds']}s",
                  flush=True)
    print("all downloads verified")


if __name__ == "__main__":
    main()
