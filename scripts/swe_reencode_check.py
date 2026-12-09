"""Full re-encode check (planner's task 2026-12-09 eve §3.2): every document of a frozen eval set, encoded by the
tokenizer through the adapter (tcelm.tokenizer, swellm on this machine), plus EOS, equals the packed .bin bit for bit.

  .venv/bin/python scripts/swe_reencode_check.py --tokenizers A_128k B_128k B_64k Bm_128k [--sets val] [--workers 8]
  -> reports/swe/bm/reencode_<host>.json
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_TOK = {}


def _enc(args):
    name, texts = args
    from tcelm.tokenizer import get_tokenizer

    if name not in _TOK:
        _TOK[name] = get_tokenizer(f"swe:{name}")
    out = []
    for ids in _TOK[name].encode_batch(texts):
        out.extend(ids)
        out.append(0)
    return np.asarray(out, dtype=np.int64)


def check(name: str, set_name: str, workers: int) -> dict:
    import pyarrow.parquet as pq

    from tcelm.tokenizer import get_tokenizer, swellm_root

    t0 = time.time()
    vdir = swellm_root() / "frozen" / "eval" / name
    dtype = json.loads((vdir / "stream_meta.json").read_text())["dtype"]
    packed = np.fromfile(vdir / f"{set_name}.bin", dtype=dtype).astype(np.int64)
    texts = pq.read_table(vdir / f"{set_name}.texts.parquet", columns=["text"]).column("text").to_pylist()
    chunks = [texts[i:i + 200] for i in range(0, len(texts), 200)]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_enc, [(name, c) for c in chunks]))
    enc = np.concatenate(parts)
    same = enc.shape == packed.shape and bool(np.array_equal(enc, packed))
    first = None
    if not same:
        n = min(len(enc), len(packed))
        bad = np.nonzero(enc[:n] != packed[:n])[0]
        first = int(bad[0]) if len(bad) else n
    tok = get_tokenizer(f"swe:{name}")
    return {"tokenizer": name, "set": set_name, "docs": len(texts), "tokens": int(packed.size),
            "bit_identical": same, "first_mismatch_token": first, "encoder": type(tok.inner).__name__,
            "provenance": tok.provenance(), "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizers", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["val"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = [check(t, s, a.workers) for t in a.tokenizers for s in a.sets]
    for r in res:
        print(f"{r['tokenizer']:10s} {r['set']:8s} {'IDENTICAL' if r['bit_identical'] else 'DIFFERENT'} "
              f"{r['docs']} docs {r['tokens']} tokens {r['seconds']} s ({r['provenance']['swellm_commit']})")
    out = Path(a.out or ROOT / "reports/swe/bm" / f"reencode_{socket.gethostname()}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": socket.gethostname(),
                               "results": res, "all_identical": all(r["bit_identical"] for r in res)}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
