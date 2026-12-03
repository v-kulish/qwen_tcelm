"""E7 phase A, step 1: the fresh context pool (docs/TASK_spark_queue_E4_E7_R1.md §4.2; DECISIONS D-047).

  python -m tcelm.e7.pool [--workers 8]

- Sources: two smollm-corpus parquet files never selected into the training stream (checked absent from
  data/manifest.json): fineweb-edu-dedup train-00000 and cosmopedia-v2 train-00000 (data/external/e7/).
- Documents are tokenized like the training data (SmolLM2 tokenizer at the manifest revision, raw text) and kept if
  they have >= 512 tokens; only the first 512 tokens are used: context 256, gold block 16 (256-271), the next 32 for the
  reranking proxy (272-303), and the "same document, wrong place" block (T5) at 456-471.
- 13-gram filter (definition of tcelm.data.overlap_full): token 13-grams of the 512-token window, hit = the hash
  occurs anywhere in the 10.5B-token training stream; documents with overlap > 10% are dropped.
- Mix as in training (85% FineWeb-Edu, 15% Cosmopedia); document-disjoint splits train 30,000 / val 3,000 /
  test 5,000 (one context per document). OOD test: 2,000 val_web_raw documents (>= 512 tokens, 13-gram overlap
  <= 10% from data/val/overlap_full.npz).
Output: data/e7/pool.npz (tokens [N, 512] uint16, split, source, doc_index, overlap) and data/e7/pool_stats.json.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tcelm.data.prepare import ngram_hashes, rng_for

WIN, N_GRAM = 512, 13
SPLITS = {"train": 30000, "val": 3000, "test": 5000}
FILES = {"fwe": "data/external/e7/fineweb-edu-dedup_train-00000-of-00234.parquet",
         "cosmo": "data/external/e7/cosmopedia-v2_train-00000-of-00104.parquet"}
MIX = {"fwe": 0.85, "cosmo": 0.15}
_H = None


def _init(path):
    global _H
    _H = np.load(path, mmap_mode="r")


def _scan(args):
    shard, n = args
    h = ngram_hashes(np.fromfile(shard, dtype=np.uint16), n)
    idx = np.searchsorted(_H, h)
    idx[idx >= len(_H)] = 0
    return np.unique(h[_H[idx] == h])


def tokenize_source(path: str, n_docs: int, rng, tok) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["text"])
    order = rng.permutation(table.num_rows)
    toks, ids = [], []
    for i in order:
        text = table["text"][int(i)].as_py()
        enc = tok.encode(text).ids
        if len(enc) >= WIN:
            toks.append(np.asarray(enc[:WIN], dtype=np.uint16))
            ids.append(int(i))
        if len(toks) >= n_docs:
            break
    return np.stack(toks), np.asarray(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--oversample", type=float, default=1.25)
    a = ap.parse_args()
    t0 = time.time()
    man = json.loads(Path("data/manifest.json").read_text())
    present = {f["path"] for f in man["downloaded_files"]}
    for p in FILES.values():  # the TASK's condition: never selected into the training stream
        rel = p.split("/")[-1].replace("_train", "/train", 1)
        assert rel not in present, f"{rel} is in data/manifest.json"
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(man["tokenizer"]["name"], revision=man["tokenizer"]["revision"]).backend_tokenizer
    total = sum(SPLITS.values())
    rng = rng_for(20261203, "e7/pool")
    pools = {}
    for src, frac in MIX.items():
        pools[src] = tokenize_source(FILES[src], int(total * frac * a.oversample), rng, tok)
        print(f"{src}: {len(pools[src][0]):,} docs >= {WIN} tokens", flush=True)
    # 13-gram filter against the full training stream
    allh = np.unique(np.concatenate([ngram_hashes(t, N_GRAM) for p in pools.values() for t in p[0]]))
    cache = Path("data/e7/.found_hashes.npy")  # the scan's result, keyed by the pool's hash set
    key = Path("data/e7/.found_key.txt")
    import hashlib

    hkey = hashlib.sha256(allh.tobytes()).hexdigest()
    if cache.exists() and key.exists() and key.read_text() == hkey:
        found = np.load(cache)
        print(f"  reusing the 13-gram scan ({len(found):,} hits)", flush=True)
    else:
        tmp = Path("data/e7/.pool_hashes.npy")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        np.save(tmp, allh)
        tdir = Path("data/train")
        found = []
        with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(str(tmp),)) as pool:
            for i, f in enumerate(pool.imap_unordered(_scan, [(str(tdir / m["file"]), N_GRAM) for m in man["train"]["shards"]])):
                found.append(f)
                if i % 20 == 0:
                    print(f"  scanned {i + 1}/{len(man['train']['shards'])} shards", flush=True)
        found = np.unique(np.concatenate(found))
        tmp.unlink()
        np.save(cache, found)
        key.write_text(hkey)
    stats = {"window_tokens": WIN, "ngram": N_GRAM, "overlap_drop_threshold": 0.10, "sources": {}}
    keep = {}
    for src, (toks, ids) in pools.items():
        def frac_hit(t):  # sorted-array membership (np.isin re-sorts the large array on every call)
            h = ngram_hashes(t, N_GRAM)
            i = np.searchsorted(found, h)
            i[i >= len(found)] = 0
            return float((found[i] == h).mean()) if len(found) else 0.0

        ov = np.array([frac_hit(t) for t in toks])
        ok = ov <= 0.10
        keep[src] = (toks[ok], ids[ok], ov[ok])
        stats["sources"][src] = {"file": FILES[src], "candidates": int(len(toks)), "dropped_overlap_gt_10pct": int((~ok).sum()),
                                 "kept": int(ok.sum()), "overlap_mean_kept": float(ov[ok].mean()),
                                 "overlap_max_kept": float(ov[ok].max())}
    # splits in the training mix, document-disjoint (one context per document)
    rows = {"tokens": [], "split": [], "source": [], "doc_index": [], "overlap": []}
    cursor = {s: 0 for s in keep}
    for split, n in SPLITS.items():
        for src, frac in MIX.items():
            m = int(round(n * frac))
            toks, ids, ov = keep[src]
            if cursor[src] + m > len(toks):
                raise SystemExit(f"STOP (TASK §6.4): not enough unseen {src} contexts after filtering "
                                 f"({len(toks)} kept, need {cursor[src] + m})")
            sl = slice(cursor[src], cursor[src] + m)
            cursor[src] += m
            rows["tokens"].append(toks[sl]); rows["doc_index"].append(ids[sl]); rows["overlap"].append(ov[sl])
            rows["split"] += [split] * m; rows["source"] += [src] * m
    # OOD test: val_web_raw documents (>= 512 tokens, overlap <= 10%)
    vdir = Path("data/val")
    vt = np.fromfile(vdir / "val_web_raw.bin", dtype=np.uint16)
    starts = np.load(vdir / "val_web_raw.idx.npz")["doc_starts"]
    vov = np.load(vdir / "overlap_full.npz")["val_web_raw_frac"]
    cand = [d for d in range(len(starts) - 1) if starts[d + 1] - 1 - starts[d] >= WIN and vov[d] <= 0.10]
    pick = np.sort(rng_for(20261203, "e7/ood").choice(len(cand), 2000, replace=False))
    ood = np.stack([vt[starts[cand[i]]:starts[cand[i]] + WIN] for i in pick])
    rows["tokens"].append(ood); rows["doc_index"].append(np.asarray([cand[i] for i in pick]))
    rows["overlap"].append(vov[[cand[i] for i in pick]]); rows["split"] += ["ood"] * 2000; rows["source"] += ["web_raw"] * 2000
    out = {"tokens": np.concatenate(rows["tokens"]), "split": np.asarray(rows["split"]),
           "source": np.asarray(rows["source"]), "doc_index": np.concatenate(rows["doc_index"]),
           "overlap": np.concatenate(rows["overlap"])}
    np.savez(Path("data/e7/pool.npz"), **out)
    stats["splits"] = {s: {src: int(((out["split"] == s) & (out["source"] == src)).sum()) for src in ("fwe", "cosmo", "web_raw")}
                       for s in ("train", "val", "test", "ood")}
    stats["ood"] = {"candidates_ge_512_and_overlap_le_10pct": len(cand), "picked": 2000}
    stats["seconds"] = round(time.time() - t0, 1)
    Path("data/e7/pool_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
