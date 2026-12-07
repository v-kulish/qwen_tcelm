"""Verify the prepared training stream against data/manifest.json.

  python -m tcelm.data.verify            # sha256 of every shard + doc_index (fails loudly on mismatch)
  python -m tcelm.data.verify --quick    # sizes + stream hash recomputed from the manifest's shard hashes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tcelm.utils import stream_dtype


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text())
    tr = man["train"]
    d = Path(tr["dir"])
    if not d.exists() and (Path(a.manifest).parent / d).exists():  # swellm: train dir relative to the manifest
        d = Path(a.manifest).parent / d
    dt = stream_dtype(d)  # what the loader reads; must agree with the manifest
    errors = [] if man.get("dtype", dt.name) == dt.name else [f"manifest dtype {man['dtype']} != {d}: {dt.name}"]
    for m in tr["shards"]:
        p = d / m["file"]
        if not p.exists():
            errors.append(f"missing {p}")
        elif p.stat().st_size != dt.itemsize * m["tokens"]:
            errors.append(f"size mismatch {p}")
    stream = hashlib.sha256("".join(m["sha256"] for m in tr["shards"]).encode()).hexdigest()
    if stream != tr["stream_sha256"]:
        errors.append("manifest stream hash inconsistent with shard hashes")
    if not a.quick and not errors:
        with ThreadPoolExecutor(a.workers) as ex:
            got = list(ex.map(lambda m: (m, sha256_file(d / m["file"])), tr["shards"]))
        errors += [f"sha256 mismatch {m['file']}" for m, h in got if h != m["sha256"]]
        di = np.load(d / "doc_index.npy")
        if hashlib.sha256(di.tobytes()).hexdigest() != tr["doc_index_sha256"]:
            errors.append("doc_index sha256 mismatch")
    if errors:
        print("VERIFY FAILED:\n  " + "\n  ".join(errors))
        sys.exit(1)
    print(f"OK: {len(tr['shards'])} shards, {tr['n_tokens']} {dt.name} tokens, stream {tr['stream_sha256']}"
          + (" (quick)" if a.quick else " (full sha256)"))


if __name__ == "__main__":
    main()
