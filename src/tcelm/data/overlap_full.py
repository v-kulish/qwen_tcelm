"""Token 13-gram overlap with the full training stream for EVERY document of the validation sets, and
`val_fwe_clean` (TASK_P6_E1 §2.5). The manifest audit and reports/ngram_overlap.json cover a seeded 1% sample only.

  python -m tcelm.data.overlap_full [--sets val_fwe val_cosmo val_web_raw] [--workers 8] [--threshold 0.5]

Definition (identical to tcelm.data.prepare / overlap_detail): the token 13-grams of a document without its EOS,
polynomial 64-bit hash; a 13-gram is a hit if the same hash occurs anywhere in the 10.5B-token training stream; a
document's overlap is hits / its 13-grams (0 for documents shorter than 13 tokens).

Outputs
- data/val/overlap_full.npz: per-document overlap fraction and 13-gram count for each set (index = document id)
- reports/ngram_overlap_full.json: per-set summary, and a cross-check that the seeded 1% sample of the original
  audit gives exactly the numbers in reports/ngram_overlap.json
- data/val/val_fwe_clean.{bin,idx.npz}: val_fwe without documents whose overlap exceeds --threshold (original
  order, EOS kept; idx has the usual fields plus orig_doc_id), and a manifest entry val["val_fwe_clean"]
  (document and token counts, removed document ids, threshold). Evaluation-only: training-time validation is
  unchanged. The training stream hash (train.stream_sha256) is not touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tcelm.data.prepare import ngram_hashes, rng_for
from tcelm.utils import atomic_write_json, load_yaml, stream_dtype

_VAL = None


def _init(path):
    global _VAL
    _VAL = np.load(path, mmap_mode="r")


def _scan(args):
    shard, n = args
    h = ngram_hashes(np.fromfile(shard, dtype=stream_dtype(Path(shard).parent)), n)
    idx = np.searchsorted(_VAL, h)
    idx[idx >= len(_VAL)] = 0
    return np.unique(h[_VAL[idx] == h])


def doc_hashes(vdir: Path, name: str, n: int):
    toks = np.fromfile(vdir / f"{name}.bin", dtype=stream_dtype(vdir))
    starts = np.load(vdir / f"{name}.idx.npz")["doc_starts"]
    hs, ds = [], []
    for d in range(len(starts) - 1):
        h = ngram_hashes(toks[starts[d]:starts[d + 1] - 1], n)  # exclude EOS
        hs.append(h)
        ds.append(np.full(len(h), d, dtype=np.int32))
    return np.concatenate(hs), np.concatenate(ds), len(starts) - 1


def write_clean(vdir: Path, src: str, dst: str, keep: np.ndarray) -> dict:
    toks = np.fromfile(vdir / f"{src}.bin", dtype=stream_dtype(vdir))
    idx = dict(np.load(vdir / f"{src}.idx.npz"))
    starts = idx["doc_starts"]
    ids = np.flatnonzero(keep)
    parts = [toks[starts[d]:starts[d + 1]] for d in ids]
    out = np.concatenate(parts).astype(toks.dtype)  # same directory, same dtype
    new_starts = np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64)
    tmp = vdir / f"{dst}.bin.tmp"
    out.tofile(tmp)
    tmp.replace(vdir / f"{dst}.bin")
    extra = {k: v[ids] for k, v in idx.items() if k != "doc_starts" and len(v) == len(starts) - 1}
    np.savez(vdir / f"{dst}.idx.npz", doc_starts=new_starts, orig_doc_id=ids.astype(np.int64), **extra)
    return {"name": dst, "source": src, "n_docs": int(len(ids)), "n_tokens": int(len(out)),
            "n_bytes": int(extra["doc_nbytes"].sum()),
            "sha256": hashlib.sha256(out.tobytes()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/smollm_10b.yaml")
    ap.add_argument("--sets", nargs="+", default=["val_fwe", "val_cosmo", "val_web_raw"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tmp", default="data/val/.overlap_val_hashes.npy")
    a = ap.parse_args()
    t0 = time.time()
    cfg = load_yaml(a.config)
    man_path = Path(cfg["paths"]["manifest"])
    man = json.loads(man_path.read_text())
    vdir, tdir = Path(cfg["paths"]["val"]), Path(cfg["paths"]["train"])
    n = cfg["val"]["ngram_n"]
    per = {name: doc_hashes(vdir, name, n) for name in a.sets}
    allh = np.unique(np.concatenate([h for h, _, _ in per.values()]))
    np.save(a.tmp, allh)
    print(f"{len(allh):,} distinct validation 13-grams; scanning {len(man['train']['shards'])} shards", flush=True)
    found = []
    with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.tmp,)) as pool:
        for i, f in enumerate(pool.imap_unordered(_scan, [(str(tdir / m["file"]), n)
                                                          for m in man["train"]["shards"]])):
            found.append(f)
            if (i + 1) % 15 == 0:
                print(f"  {i + 1} shards ({time.time() - t0:.0f} s)", flush=True)
    found = np.unique(np.concatenate(found))
    Path(a.tmp).unlink()

    report = {"definition": "token 13-grams per document (EOS excluded), hit = hash occurs in the full training "
                            "stream; document overlap = hits / 13-grams", "n": n, "sets": {}, "check_1pct_sample": {}}
    npz = {}
    old = json.loads(Path("reports/ngram_overlap.json").read_text())
    for name, (h, d, nd) in per.items():
        hit = np.isin(h, found)
        cnt = np.bincount(d, minlength=nd)
        hits = np.bincount(d, weights=hit, minlength=nd)
        frac = np.where(cnt > 0, hits / np.maximum(cnt, 1), 0.0)
        npz[f"{name}_frac"], npz[f"{name}_ngrams"] = frac, cnt
        report["sets"][name] = {
            "n_docs": int(nd), "ngram_hit_rate": float(hit.mean()),
            "doc_frac_quantiles": {q: float(np.quantile(frac, q)) for q in (0.5, 0.9, 0.99)},
            "docs_over_10pct": float((frac > 0.1).mean()), "docs_over_50pct": float((frac > 0.5).mean()),
            "docs_over_90pct": float((frac > 0.9).mean()), "n_docs_over_threshold": int((frac > a.threshold).sum())}
        # the original audit's seeded 1% sample must reproduce reports/ngram_overlap.json exactly
        pick = np.sort(rng_for(cfg["data_seed"], f"ngram/{name}").choice(
            nd, size=max(1, int(round(cfg["val"]["ngram_sample_frac"] * nd))), replace=False))
        sel = np.isin(d, pick)
        mine = {"n_docs": int(len(pick)), "ngram_hit_rate": float(hit[sel].mean()),
                "docs_over_50pct": float((frac[pick] > 0.5).mean())}
        ref = {k: old[name][k] for k in mine} if name in old else None
        report["check_1pct_sample"][name] = {"recomputed": mine, "reports/ngram_overlap.json": ref,
                                             "match": ref is not None and all(abs(mine[k] - ref[k]) < 1e-12
                                                                              for k in mine)}
        print(name, report["sets"][name], "1% check:", report["check_1pct_sample"][name]["match"], flush=True)
    np.savez(vdir / "overlap_full.npz", **npz)

    if "val_fwe" in per:
        frac = npz["val_fwe_frac"]
        keep = frac <= a.threshold
        meta = write_clean(vdir, "val_fwe", "val_fwe_clean", keep)
        meta.update({"threshold": a.threshold, "rule": f"remove documents with 13-gram overlap > {a.threshold}",
                     "removed_doc_ids": [int(i) for i in np.flatnonzero(~keep)],
                     "n_removed": int((~keep).sum()), "built_by": "tcelm.data.overlap_full",
                     "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        man["val"]["val_fwe_clean"] = meta
        atomic_write_json(man_path, man)
        report["val_fwe_clean"] = {k: v for k, v in meta.items() if k != "removed_doc_ids"}
        print("val_fwe_clean:", report["val_fwe_clean"], flush=True)
    report["seconds"] = round(time.time() - t0, 1)
    atomic_write_json("reports/ngram_overlap_full.json", report)


if __name__ == "__main__":
    main()
