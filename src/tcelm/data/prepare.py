"""Data preparation (TASK section 3).

Stages (each is resumable; outputs are written atomically):
  tokenize  - every downloaded parquet file -> data/work/<source>/<file>.{tok.bin, len, hash, nbytes, row}
              (doc = tokens(text) + [EOS]; normalized-text xxh64 hash; UTF-8 byte count; parquet row)
  build     - per-subset seeded doc shuffle -> validation carve-out (first) -> document-level
              interleave of the training stream with a deficit-bounded mixer -> shards, doc_index,
              unigram counts -> validation dedup (normalized hash vs. every training doc) ->
              val_web_raw, val_long, probe_docs -> 13-gram overlap audit -> fertility -> manifest

Usage:
  python -m tcelm.data.prepare tokenize --config configs/data/smollm_10b.yaml [--workers 4]
  python -m tcelm.data.prepare build    --config configs/data/smollm_10b.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import unicodedata
import zlib
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tcelm.utils import atomic_write_json, load_yaml, stream_dtype

EOS_ID = 0
SOURCE_IDS = {"fineweb_edu": 0, "cosmopedia_v2": 1}
SUBSET_PREFIX = {"fineweb_edu": "fineweb-edu-dedup/", "cosmopedia_v2": "cosmopedia-v2/"}


def rng_for(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(tag.encode())])


def normalize_text(t: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", t).lower().split())


# ============================================================================== tokenize
_TOK = None


def _worker_init(tok_name: str, revision: str, threads: int):
    os.environ["RAYON_NUM_THREADS"] = str(threads)
    os.environ["RAYON_RS_NUM_CPUS"] = str(threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    global _TOK
    from transformers import AutoTokenizer

    _TOK = AutoTokenizer.from_pretrained(tok_name, revision=revision).backend_tokenizer


def _tokenize_file(job: dict) -> dict:
    import pyarrow.parquet as pq
    import xxhash

    src, out = Path(job["src"]), Path(job["out_prefix"])
    done = out.with_suffix(".done.json")
    if done.exists():
        return json.loads(done.read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pf = pq.ParquetFile(src)
    lens, hashes, nbytes, rows = [], [], [], []
    row = 0
    tmp_bin = out.with_suffix(".tok.bin.tmp")
    n_tok = 0
    with open(tmp_bin, "wb") as fbin:
        for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
            texts = batch.column("text").to_pylist()
            keep = [i for i, t in enumerate(texts) if t]
            texts_k = [texts[i] for i in keep]
            enc = _TOK.encode_batch_fast(texts_k, add_special_tokens=False)
            for i, t, e in zip(keep, texts_k, enc):
                ids = e.ids
                arr = np.empty(len(ids) + 1, dtype=np.uint16)
                arr[:-1] = ids
                arr[-1] = EOS_ID
                fbin.write(arr.tobytes())
                lens.append(len(arr))
                hashes.append(xxhash.xxh64_intdigest(normalize_text(t).encode()))
                nbytes.append(len(t.encode("utf-8")))
                rows.append(row + i)
                n_tok += len(arr)
            row += len(texts)
    os.replace(tmp_bin, out.with_suffix(".tok.bin"))
    np.save(out.with_suffix(".len.npy"), np.asarray(lens, dtype=np.int32))
    np.save(out.with_suffix(".hash.npy"), np.asarray(hashes, dtype=np.uint64))
    np.save(out.with_suffix(".nbytes.npy"), np.asarray(nbytes, dtype=np.int64))
    np.save(out.with_suffix(".row.npy"), np.asarray(rows, dtype=np.int64))
    rec = {"src": str(src), "out_prefix": str(out), "n_docs": len(lens), "n_rows": row, "n_tokens": int(n_tok),
           "n_bytes": int(sum(nbytes)), "seconds": round(time.time() - t0, 1)}
    atomic_write_json(done, rec)
    return rec


def source_of(path: str) -> str:
    if "fineweb-edu-dedup/" in path:
        return "fineweb_edu"
    if "cosmopedia-v2/" in path:
        return "cosmopedia_v2"
    if "HuggingFaceFW__fineweb" in path:
        return "fineweb_raw"
    if "pg19" in path:
        return "pg19"
    raise ValueError(path)


def stage_tokenize(cfg: dict, workers: int, wait: bool) -> None:
    raw, work = Path(cfg["paths"]["raw"]), Path(cfg["paths"]["work"])
    plan = json.loads((raw / "download_plan.json").read_text())
    planned = [f for v in plan["subsets"].values() for f in v["files"]]
    pending = {f["path"]: f for f in planned}
    threads = max(1, (os.cpu_count() or 8) // workers)
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=_worker_init,
                  initargs=(cfg["tokenizer"]["name"], cfg["tokenizer"]["revision"], threads)) as pool:
        while pending:
            log = raw / "download_log.json"
            ready = json.loads(log.read_text())["files"] if log.exists() else []
            jobs = []
            for d in ready:
                if d["path"] in pending:
                    src = Path(d["local"])
                    out = work / source_of(str(src)) / src.name.replace(".parquet", "")
                    jobs.append({"src": str(src), "out_prefix": str(out)})
                    pending.pop(d["path"])
            for rec in pool.imap_unordered(_tokenize_file, jobs):
                print(f"tokenized {Path(rec['src']).name}: {rec['n_docs']} docs {rec['n_tokens'] / 1e6:.1f}M tok "
                      f"in {rec['seconds']}s", flush=True)
            if pending:
                if not wait:
                    print(f"{len(pending)} files not downloaded yet; rerun later or use --wait")
                    return
                time.sleep(30)
    print("tokenize: all planned files done")


# ============================================================================== doc tables
class DocTable:
    """All tokenized docs of one source, addressable in a seeded order."""

    def __init__(self, work: Path, source: str, files: list[str]):
        self.source = source
        self.prefixes = [work / source / Path(f).name.replace(".parquet", "") for f in files]
        self.files = files
        lens, hashes, nbytes, rows, fid, start = [], [], [], [], [], []
        for i, p in enumerate(self.prefixes):
            ln = np.load(p.with_suffix(".len.npy")).astype(np.int64)
            lens.append(ln)
            hashes.append(np.load(p.with_suffix(".hash.npy")))
            nbytes.append(np.load(p.with_suffix(".nbytes.npy")))
            rows.append(np.load(p.with_suffix(".row.npy")))
            fid.append(np.full(len(ln), i, dtype=np.int32))
            start.append(np.concatenate([[0], np.cumsum(ln)[:-1]]))
        self.len = np.concatenate(lens)
        self.hash = np.concatenate(hashes)
        self.nbytes = np.concatenate(nbytes)
        self.row = np.concatenate(rows)
        self.fid = np.concatenate(fid)
        self.start = np.concatenate(start).astype(np.int64)
        self._mm = [None] * len(self.prefixes)

    def __len__(self):
        return len(self.len)

    def tokens(self, i: int) -> np.ndarray:
        f = int(self.fid[i])
        if self._mm[f] is None:
            self._mm[f] = np.memmap(self.prefixes[f].with_suffix(".tok.bin"), dtype=np.uint16, mode="r")
        s = int(self.start[i])
        return self._mm[f][s:s + int(self.len[i])]

    def provenance(self, i: int) -> tuple[str, int]:
        return self.files[int(self.fid[i])], int(self.row[i])


def take_prefix(order: np.ndarray, lens: np.ndarray, n_tokens: int) -> int:
    """Number of docs from `order` needed to reach n_tokens."""
    c = np.cumsum(lens[order])
    k = int(np.searchsorted(c, n_tokens, side="left")) + 1
    return min(k, len(order))


# ============================================================================== writers
class ShardWriter:
    def __init__(self, out_dir: Path, shard_tokens: int, n_sources: int, vocab: int = 49152):
        self.dir = out_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.shard_tokens = shard_tokens
        self.buf = np.empty(shard_tokens, dtype=np.uint16)
        self.src = np.empty(shard_tokens, dtype=np.uint8)
        self.fill = 0
        self.n_shards = 0
        self.total = 0
        self.shard_meta = []
        self.counts = np.zeros((n_sources, vocab), dtype=np.int64)

    def write(self, toks: np.ndarray, source: int):
        i = 0
        while i < len(toks):
            k = min(len(toks) - i, self.shard_tokens - self.fill)
            self.buf[self.fill:self.fill + k] = toks[i:i + k]
            self.src[self.fill:self.fill + k] = source
            self.fill += k
            i += k
            if self.fill == self.shard_tokens:
                self.flush()

    def flush(self):
        if self.fill == 0:
            return
        data = self.buf[:self.fill]
        for s in range(self.counts.shape[0]):
            self.counts[s] += np.bincount(data[self.src[:self.fill] == s], minlength=self.counts.shape[1])
        path = self.dir / f"shard_{self.n_shards:05d}.bin"
        tmp = path.with_suffix(".tmp")
        data.tofile(tmp)
        os.replace(tmp, path)
        self.shard_meta.append({"file": path.name, "tokens": int(self.fill),
                                "sha256": hashlib.sha256(data.tobytes()).hexdigest()})
        self.total += self.fill
        self.n_shards += 1
        self.fill = 0


def write_val_set(out_dir: Path, name: str, table: DocTable, ids: np.ndarray, small_tokens: int | None,
                  extra: dict | None = None) -> dict:
    """Writes <name>.bin (uint16) and <name>.idx.npz (doc_starts incl. final end, doc_nbytes, provenance)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    toks = [table.tokens(int(i)) for i in ids]
    lens = np.array([len(t) for t in toks], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lens)])
    stream = np.concatenate(toks) if toks else np.zeros(0, np.uint16)
    stream.tofile(out_dir / f"{name}.bin")
    nb = table.nbytes[ids]
    np.savez(out_dir / f"{name}.idx.npz", doc_starts=starts, doc_nbytes=nb, doc_hash=table.hash[ids],
             doc_fid=table.fid[ids], doc_row=table.row[ids])
    meta = {"name": name, "n_docs": int(len(ids)), "n_tokens": int(starts[-1]), "n_bytes": int(nb.sum()),
            "bytes_per_token_excl_eos": float(nb.sum() / max(1, starts[-1] - len(ids))),
            "sha256": hashlib.sha256(stream.tobytes()).hexdigest(), "source_files": sorted(set(table.files))}
    if extra:
        meta.update(extra)
    if small_tokens:
        k = int(np.searchsorted(starts[1:], small_tokens, side="left")) + 1
        sm = write_val_set(out_dir, f"{name}_small", table, ids[:k], None, {"prefix_of": name})
        meta["small"] = sm
    return meta


def write_texts(out_dir: Path, name: str, table: DocTable, ids: np.ndarray, local_of: dict) -> None:
    """Store the raw texts of validation docs (needed by E1 formatting/word-alignment tests)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    by_file = defaultdict(list)
    for j, i in enumerate(ids):
        f, r = table.provenance(int(i))
        by_file[f].append((r, j))
    texts = [None] * len(ids)
    for f, items in by_file.items():
        local = local_of[f]
        col = pq.read_table(local, columns=["text"]).column("text")
        for r, j in items:
            texts[j] = col[r].as_py()
    pq.write_table(pa.table({"doc": np.arange(len(ids)), "text": texts}), out_dir / f"{name}.texts.parquet")


# ============================================================================== 13-gram audit
P13 = np.uint64(0x100000001B3)


def ngram_hashes(tokens: np.ndarray, n: int) -> np.ndarray:
    t = tokens.astype(np.uint64)
    if len(t) < n:
        return np.zeros(0, np.uint64)
    m = len(t) - n + 1
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h = h * P13 + t[j:j + m] + np.uint64(1)
    return h


def _scan_shard(args):
    path, n, val_sorted = args
    toks = np.fromfile(path, dtype=stream_dtype(Path(path).parent))
    h = ngram_hashes(toks, n)
    idx = np.searchsorted(val_sorted, h)
    idx[idx >= len(val_sorted)] = 0
    hit = val_sorted[idx] == h
    return np.unique(h[hit])


def ngram_overlap_audit(train_dir: Path, shards: list[str], val_samples: dict, n: int, workers: int) -> dict:
    allh = np.unique(np.concatenate([h for h, _ in val_samples.values()]))
    found = []
    ctx = get_context("spawn")
    with ctx.Pool(workers) as pool:
        for f in pool.imap_unordered(_scan_shard, [(str(train_dir / s), n, allh) for s in shards]):
            found.append(f)
    found = np.unique(np.concatenate(found)) if found else np.zeros(0, np.uint64)
    out = {}
    for name, (h, doc_of) in val_samples.items():
        hit = np.isin(h, found)
        docs_hit = np.unique(doc_of[hit])
        n_docs = len(np.unique(doc_of))
        out[name] = {"n_ngrams": int(len(h)), "ngram_hit_rate": float(hit.mean()) if len(h) else 0.0,
                     "n_docs_sampled": int(n_docs), "docs_with_any_hit": int(len(docs_hit)),
                     "doc_hit_rate": float(len(docs_hit) / max(1, n_docs))}
    return out


def sample_val_ngrams(path_bin: Path, path_idx: Path, frac: float, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    toks = np.fromfile(path_bin, dtype=stream_dtype(Path(path_bin).parent))
    starts = np.load(path_idx)["doc_starts"]
    nd = len(starts) - 1
    pick = np.sort(rng.choice(nd, size=max(1, int(round(frac * nd))), replace=False))
    hs, docs = [], []
    for d in pick:
        doc = toks[starts[d]:starts[d + 1] - 1]  # exclude EOS
        h = ngram_hashes(doc, n)
        hs.append(h)
        docs.append(np.full(len(h), d, dtype=np.int64))
    return np.concatenate(hs), np.concatenate(docs)


# ============================================================================== build
def stage_build(cfg: dict, workers: int) -> None:
    t_start = time.time()
    seed = cfg["data_seed"]
    raw, work = Path(cfg["paths"]["raw"]), Path(cfg["paths"]["work"])
    train_dir, val_dir = Path(cfg["paths"]["train"]), Path(cfg["paths"]["val"])
    plan = json.loads((raw / "download_plan.json").read_text())
    dl = {d["path"]: d for d in json.loads((raw / "download_log.json").read_text())["files"]}
    local_of = {p: d["local"] for p, d in dl.items()}
    vcfg = cfg["val"]
    manifest: dict = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "data_seed": seed, "mix": cfg["mix"],
                      "tokenizer": cfg["tokenizer"], "sources": cfg["sources"], "eos_id": EOS_ID, "bos": None,
                      "dtype": "uint16", "train_tokens": cfg["train_tokens"], "shard_tokens": cfg["shard_tokens"]}
    manifest["downloaded_files"] = [{k: dl[f["path"]][k] for k in ("repo", "revision", "path", "size", "sha256_verified")}
                                    for v in plan["subsets"].values() for f in v["files"]]

    # ---------------------------------------------------------------- tables + seeded shuffle
    tables, orders = {}, {}
    for subset in cfg["mix"]:
        files = [f["path"] for f in plan["subsets"][subset]["files"]]
        tables[subset] = DocTable(work, subset, files)
        orders[subset] = rng_for(seed, f"docs/{subset}").permutation(len(tables[subset]))
        print(f"{subset}: {len(tables[subset])} docs, {tables[subset].len.sum() / 1e9:.3f}B tokens", flush=True)

    # ---------------------------------------------------------------- 1) carve out validation first
    val_key = {"fineweb_edu": "val_fwe", "cosmopedia_v2": "val_cosmo"}
    val_candidates, queues = {}, {}
    for subset, order in orders.items():
        want = vcfg[f"{val_key[subset]}_tokens"]
        k = take_prefix(order, tables[subset].len, int(want * 1.06))  # margin for dedup removal
        val_candidates[subset] = order[:k]
        queues[subset] = order[k:]
        need = cfg["train_tokens"] * cfg["mix"][subset]
        have = tables[subset].len[queues[subset]].sum()
        print(f"{subset}: train pool {have / 1e9:.3f}B tokens for need {need / 1e9:.3f}B", flush=True)
        if have < need * 1.001:
            raise SystemExit(f"STOP: {subset} pool too small ({have} < {need}); extend the download plan "
                             f"(python -m tcelm.data.download --extend {subset}=1) and re-tokenize")

    # ---------------------------------------------------------------- 2) interleave training stream
    subsets = list(cfg["mix"])
    shares = np.array([cfg["mix"][s] for s in subsets], dtype=np.float64)
    shares = shares / shares.sum()
    max_def = cfg["mix_max_deficit_tokens"]
    total_target = cfg["train_tokens"]
    writer = ShardWriter(train_dir, cfg["shard_tokens"], len(SOURCE_IDS))
    rng = rng_for(seed, "interleave")
    ptr = [0] * len(subsets)
    counts = np.zeros(len(subsets), dtype=np.int64)
    doc_starts, doc_src, doc_fid, doc_row, doc_trunc = [], [], [], [], []
    used = {s: [] for s in subsets}
    total = 0
    draws = rng.choice(len(subsets), size=1 << 20, p=shares)
    di = 0
    t0 = time.time()
    while total < total_target:
        deficit = shares * total - counts
        j = int(np.argmax(deficit))
        if deficit[j] <= max_def:
            if di == len(draws):
                draws = rng.choice(len(subsets), size=1 << 20, p=shares)
                di = 0
            j = int(draws[di])
            di += 1
        s = subsets[j]
        doc = int(queues[s][ptr[j]])
        ptr[j] += 1
        toks = tables[s].tokens(doc)
        take = min(len(toks), total_target - total)
        doc_starts.append(total)
        doc_src.append(SOURCE_IDS[s])
        doc_fid.append(tables[s].fid[doc])
        doc_row.append(tables[s].row[doc])
        doc_trunc.append(take < len(toks))
        used[s].append(doc)
        writer.write(toks[:take], SOURCE_IDS[s])
        counts[j] += take
        total += take
        if len(doc_starts) % 1_000_000 == 0:
            print(f"  interleave: {total / 1e9:.2f}B tokens, {len(doc_starts)} docs, {time.time() - t0:.0f}s",
                  flush=True)
    writer.flush()
    doc_starts = np.asarray(doc_starts, dtype=np.int64)
    doc_src = np.asarray(doc_src, dtype=np.uint8)
    np.save(train_dir / "doc_index.npy", doc_starts)
    np.savez(train_dir / "doc_meta.npz", source=doc_src, fid=np.asarray(doc_fid, np.int32),
             row=np.asarray(doc_row, np.int64), truncated=np.asarray(doc_trunc, bool),
             source_names=np.array(list(SOURCE_IDS)))
    stream_hash = hashlib.sha256("".join(m["sha256"] for m in writer.shard_meta).encode()).hexdigest()
    manifest["train"] = {
        "dir": str(train_dir), "n_tokens": int(writer.total), "n_docs": int(len(doc_starts)),
        "n_shards": writer.n_shards, "shards": writer.shard_meta, "stream_sha256": stream_hash,
        "tokens_per_subset": {s: int(counts[j]) for j, s in enumerate(subsets)},
        "docs_per_subset": {s: int(ptr[j]) for j, s in enumerate(subsets)},
        "doc_index_sha256": hashlib.sha256(doc_starts.tobytes()).hexdigest(),
    }
    print(f"train stream: {writer.total} tokens in {writer.n_shards} shards, hash {stream_hash[:16]}", flush=True)

    # unigram counts (section 3.5)
    names = list(SOURCE_IDS)
    np.savez(cfg["paths"]["unigram"], all=writer.counts.sum(0), **{n: writer.counts[i] for i, n in enumerate(names)})
    manifest["unigram_counts"] = {"path": cfg["paths"]["unigram"],
                                  "sha256": hashlib.sha256(writer.counts.tobytes()).hexdigest(),
                                  "total": int(writer.counts.sum())}

    # ---------------------------------------------------------------- 3) dedup + write validation sets
    train_hashes = np.unique(np.concatenate([tables[s].hash[np.asarray(used[s], dtype=np.int64)] for s in subsets]))
    dedup = {}
    val_meta = {}
    for subset in subsets:
        name = val_key[subset]
        cand = val_candidates[subset]
        dup = np.isin(tables[subset].hash[cand], train_hashes)
        kept = cand[~dup]
        k = take_prefix(np.arange(len(kept)), tables[subset].len[kept], vcfg[f"{name}_tokens"])
        ids = kept[:k]
        dedup[name] = {"candidates": int(len(cand)), "removed_hash_match": int(dup.sum())}
        val_meta[name] = write_val_set(val_dir, name, tables[subset], ids, vcfg["small_tokens"])
        write_texts(val_dir, name, tables[subset], ids, local_of)
        print(f"{name}: {val_meta[name]['n_tokens'] / 1e6:.1f}M tokens, {dup.sum()} hash dups removed", flush=True)

    # val_web_raw
    fw_files = [f["path"] for f in plan["subsets"]["fineweb_raw"]["files"]]
    fw = DocTable(work, "fineweb_raw", fw_files)
    order = rng_for(seed, "docs/fineweb_raw").permutation(len(fw))
    dup = np.isin(fw.hash[order], train_hashes)
    kept = order[~dup]
    k = take_prefix(np.arange(len(kept)), fw.len[kept], vcfg["val_web_raw_tokens"])
    last_pos = int(np.nonzero(~dup)[0][k - 1])  # position in `order` of the last kept doc
    dedup["val_web_raw"] = {"candidates": int(last_pos + 1), "removed_hash_match": int(dup[:last_pos + 1].sum()),
                            "hash_matches_in_whole_file": int(dup.sum())}
    val_meta["val_web_raw"] = write_val_set(val_dir, "val_web_raw", fw, kept[:k], vcfg["small_tokens"],
                                            {"dump": cfg["sources"]["fineweb_raw"]["dump"]})
    write_texts(val_dir, "val_web_raw", fw, kept[:k], local_of)

    # val_long (PG-19): test + validation books first, then seeded books from one train file
    pg_files = [f["path"] for f in plan["subsets"]["pg19"]["files"]]
    pg = DocTable(work, "pg19", pg_files)
    long_ok = (pg.len >= vcfg["val_long_min_tokens"]) & ~np.isin(pg.hash, train_hashes)
    is_fixed = np.array(["/train-" not in pg.files[f] for f in pg.fid])
    fixed = np.nonzero(long_ok & is_fixed)[0]
    pool = np.nonzero(long_ok & ~is_fixed)[0]
    extra_n = max(0, vcfg["val_long_target_docs"] - len(fixed))
    extra = rng_for(seed, "docs/pg19_train").choice(pool, size=min(extra_n, len(pool)), replace=False)
    ids = np.concatenate([fixed, np.sort(extra)])
    if len(ids) < vcfg["val_long_min_docs"]:
        raise SystemExit(f"STOP: val_long has only {len(ids)} docs >= {vcfg['val_long_min_tokens']} tokens")
    val_meta["val_long"] = write_val_set(val_dir, "val_long", pg, ids, None,
                                         {"n_from_test_validation": int(len(fixed)), "n_from_train": int(len(extra)),
                                          "min_doc_tokens": int(pg.len[ids].min())})
    write_texts(val_dir, "val_long", pg, ids, local_of)

    # probe_docs: 2,000 docs >= 512 tokens, 50/50 from val_fwe and val_cosmo
    probe_parts = []
    for name in ["val_fwe", "val_cosmo"]:
        st = np.load(val_dir / f"{name}.idx.npz")["doc_starts"]
        lens = np.diff(st) - 1
        elig = np.nonzero(lens >= vcfg["probe_min_tokens"])[0]
        pick = np.sort(rng_for(seed, f"probe/{name}").choice(elig, size=vcfg["probe_docs"] // 2, replace=False))
        probe_parts.append((name, pick))
    np.savez(val_dir / "probe_docs.npz", val_set=np.array([n for n, p in probe_parts for _ in p]),
             doc=np.concatenate([p for _, p in probe_parts]))
    manifest["probe_docs"] = {"n": int(sum(len(p) for _, p in probe_parts)), "min_tokens": vcfg["probe_min_tokens"],
                              "from": {n: int(len(p)) for n, p in probe_parts}}

    # ---------------------------------------------------------------- 4) 13-gram overlap audit (1% sample)
    n = vcfg["ngram_n"]
    samples = {}
    for name in ["val_fwe", "val_cosmo", "val_web_raw", "val_long"]:
        samples[name] = sample_val_ngrams(val_dir / f"{name}.bin", val_dir / f"{name}.idx.npz",
                                          vcfg["ngram_sample_frac"] if name != "val_long" else 0.05, n,
                                          rng_for(seed, f"ngram/{name}"))
    overlap = ngram_overlap_audit(train_dir, [m["file"] for m in writer.shard_meta], samples, n, workers)
    manifest["dedup"] = {"method": "xxh64 of NFKC-lowercased whitespace-collapsed text vs all training docs",
                         "per_set": dedup, "ngram_overlap": {"n": n, "unit": "tokens",
                                                             "sample_frac": vcfg["ngram_sample_frac"],
                                                             "per_set": overlap}}
    manifest["val"] = val_meta
    manifest["fertility_bytes_per_token"] = {k: v["bytes_per_token_excl_eos"] for k, v in val_meta.items()}
    manifest["build_seconds"] = round(time.time() - t_start, 1)
    atomic_write_json(cfg["paths"]["manifest"], manifest)
    print(json.dumps({"overlap": overlap, "fertility": manifest["fertility_bytes_per_token"]}, indent=1))
    print(f"build done in {manifest['build_seconds']}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tokenize", "build"])
    ap.add_argument("--config", default="configs/data/smollm_10b.yaml")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wait", action="store_true", help="tokenize: keep polling until all downloads are done")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    for k in ("train_tokens", "shard_tokens", "mix_window_tokens", "mix_max_deficit_tokens"):
        cfg[k] = int(float(cfg[k]))
    if args.stage == "tokenize":
        stage_tokenize(cfg, args.workers, args.wait)
    else:
        stage_build(cfg, args.workers)


if __name__ == "__main__":
    main()
