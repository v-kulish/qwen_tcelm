#!/usr/bin/env python3
"""Prepare pinned, document-hash-split multi-genre datasets for Phase 0 (Prelude 9B & P0.6/P0.5).

Outputs under analysis_cache/phase0/datasets/:
  - en_parl_{dev,test}.npz   (copied index/exact-bytes view from prelude9b_tests)
  - sv_parl_{dev,test}.npz
  - web25_{dev,test}.npz     (2nd non-parliamentary genre: CC-MAIN-2025-26 from val_web_raw.texts.parquet)
  - long_pg19_{dev,test}.npz (4k-token PG-19 books from val_long.texts.parquet)
  - manifest.json            (exact hashes, counts, split rule, tokenizer commit)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/home/dianegative/prelude9b_tests/src")
from prelude9b.env import DOC_START, MAX_CTX, PAD, PROBE, resolve  # noqa: E402
from prelude9b.text import encode, tokenizer  # noqa: E402

OUT = Path("/home/dianegative/qwen_tcelm/analysis_cache/phase0/datasets")
OUT.mkdir(parents=True, exist_ok=True)


def split_of(doc_id: str) -> str:
    h = int(hashlib.sha1(doc_id.encode("utf-8")).hexdigest()[:8], 16)
    return "dev" if (h % 4 == 0) else "test"


def copy_mask_for_ids(text_ids: np.ndarray, ngram: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """For predicted text token t (0..L-1), return:
      is_copy: bool [L]  (5-gram ending at t occurred strictly earlier at t' < t)
      copy_dist: int32 [L] (t - last_t' if is_copy else 0)
    Note: strictly causal; matches exact repeated 5-gram continuations."""
    L = len(text_ids)
    is_copy = np.zeros(L, dtype=bool)
    dist = np.zeros(L, dtype=np.int32)
    seen: dict[tuple[int, ...], int] = {}
    arr = text_ids.tolist()
    for t in range(ngram - 1, L):
        key = tuple(arr[t - ngram + 1 : t + 1])
        prev = seen.get(key)
        if prev is not None:
            is_copy[t] = True
            dist[t] = t - prev
        seen[key] = t
    return is_copy, dist


def save_split(name: str, split: str, doc_ids: list[str], ids_list: list[np.ndarray], nbytes_list: list[np.ndarray]):
    N = len(doc_ids)
    maxL = max(len(x) for x in ids_list) if N else 0
    ids = np.full((N, maxL), PAD, dtype=np.int32)
    length = np.zeros(N, dtype=np.int32)
    nbytes = np.zeros((N, max(0, maxL - 1)), dtype=np.int16)
    copy_mask = np.zeros((N, max(0, maxL - 1)), dtype=bool)
    copy_dist = np.zeros((N, max(0, maxL - 1)), dtype=np.int32)
    for i, (x, nb) in enumerate(zip(ids_list, nbytes_list)):
        L = len(x)
        ids[i, :L] = x
        length[i] = L
        nbytes[i, : L - 1] = nb
        cm, cd = copy_mask_for_ids(x[1:], ngram=5)
        copy_mask[i, : L - 1] = cm
        copy_dist[i, : L - 1] = cd
    path = OUT / f"{name}_{split}.npz"
    np.savez_compressed(
        path,
        doc_id=np.asarray(doc_ids),
        ids=ids,
        length=length,
        nbytes=nbytes,
        copy_mask=copy_mask,
        copy_dist=copy_dist,
    )
    toks = int((length - 1).sum())
    byts = int(nbytes.sum())
    c_all = int(copy_mask.sum())
    c_long = int((copy_mask & (copy_dist > 128)).sum())
    return {
        "file": path.name,
        "n_docs": N,
        "tokens": toks,
        "bytes": byts,
        "bytes_per_tok": round(byts / max(toks, 1), 4),
        "copy5_frac": round(c_all / max(toks, 1), 5),
        "copy5_long128_frac": round(c_long / max(toks, 1), 5),
        "median_len": int(np.median(length)) if N else 0,
        "max_len": int(length.max()) if N else 0,
    }


def build_from_prelude_probe(lang: str, alias: str) -> dict:
    meta_lines = [json.loads(ln) for ln in (PROBE / f"{lang}.jsonl").read_text().splitlines()]
    z = np.load(PROBE / "tokens" / f"{lang}.npz")
    ids_all, len_all, nb_all = z["ids"], z["length"], z["nbytes"]
    res = {}
    for sp in ("dev", "test"):
        sel = [i for i, r in enumerate(meta_lines) if r["split"] == sp]
        doc_ids = [meta_lines[i]["id"] for i in sel]
        ids_l = [ids_all[i, : len_all[i]].astype(np.int64) for i in sel]
        nb_l = [nb_all[i, : len_all[i] - 1].astype(np.int64) for i in sel]
        res[sp] = save_split(alias, sp, doc_ids, ids_l, nb_l)
    return res


def build_from_parquet(
    pq_path: Path,
    alias: str,
    tok,
    min_tokens: int,
    max_docs: int,
    max_text_tokens: int = MAX_CTX - 1,
) -> dict:
    tbl = pq.read_table(pq_path)
    docs_col = tbl["doc"].to_pylist()
    texts_col = tbl["text"].to_pylist()
    kept = {"dev": ([], [], []), "test": ([], [], [])}
    n_kept = 0
    for doc_id_raw, text in zip(docs_col, texts_col):
        if n_kept >= max_docs:
            break
        if not text or len(text) < min_tokens * 2:
            continue
        ids, nb, _ = encode(text, max_text_tokens=max_text_tokens, tok=tok)
        if len(ids) - 1 < min_tokens:
            continue
        did = f"{alias}:{doc_id_raw}"
        sp = split_of(did)
        kept[sp][0].append(did)
        kept[sp][1].append(ids)
        kept[sp][2].append(nb)
        n_kept += 1
    return {sp: save_split(alias, sp, *kept[sp]) for sp in ("dev", "test")}


def main():
    t0 = time.time()
    commit = resolve("post-anneal")["commit"]
    tok = tokenizer(commit)
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prelude_post_anneal_commit": commit,
        "doc_start_token_id": DOC_START,
        "max_ctx": MAX_CTX,
        "split_rule": "sha1(id) % 4 == 0 -> dev else test",
        "datasets": {},
    }
    print("[prep] en_parl & sv_parl...", flush=True)
    manifest["datasets"]["en_parl"] = build_from_prelude_probe("en", "en_parl")
    manifest["datasets"]["sv_parl"] = build_from_prelude_probe("sv", "sv_parl")

    print("[prep] web25 (CC-MAIN-2025-26, >=1024 Prelude tokens, 240 docs)...", flush=True)
    manifest["datasets"]["web25"] = build_from_parquet(
        Path("/home/dianegative/qwen_tcelm/data/val/val_web_raw.texts.parquet"),
        "web25",
        tok,
        min_tokens=1024,
        max_docs=240,
    )

    print("[prep] long_pg19 (PG-19 books, full 4095 Prelude tokens, 128 docs)...", flush=True)
    manifest["datasets"]["long_pg19"] = build_from_parquet(
        Path("/home/dianegative/qwen_tcelm/data/val/val_long.texts.parquet"),
        "long_pg19",
        tok,
        min_tokens=4095,
        max_docs=128,
    )

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[prep] Done in {time.time()-t0:.1f}s -> {OUT / 'manifest.json'}", flush=True)
    print(json.dumps(manifest["datasets"], indent=2))


if __name__ == "__main__":
    main()
