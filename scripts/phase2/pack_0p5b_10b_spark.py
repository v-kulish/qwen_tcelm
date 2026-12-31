#!/usr/bin/env python3
"""Stage 1 (Spark): Pack clean, deduped SV + EN + FineMath-4plus raw bundle for 0.5B x 10B Phase 2.

Designed to pair with Stage 2 (`scripts/phase2/merge_0p5b_10b_hopper.py`) on Hopper, which streams
Hopper's local `/proj/sellma/prelude-posttrain/upstream/` Code (`UltraData-Stack-v3-L2` +
`Nemotron-Pretraining-Scientific-Coding`) and Textbook Math (`Nemotron-Pretraining-Math-Textbooks`)
with ZERO SSH transfer of Code or Nemotron-Math!

Default 10.0B-token Iso-Data budget (~47.20 GB UTF-8 total across Stage 1 + Stage 2):
  English (34.5%, ~3.45B tok at ~4.95 B/tok, 17.08 GB UTF-8 — reduced -1.55B proportionally):
    - fineweb_edu       : 14.52 GB (~2.93B tok, 85% of EN, skipping locked val_en)
    - cosmopedia_v2     :  2.56 GB (~0.52B tok, 15% of EN)
  Swedish (35.0%, ~3.50B tok at ~4.95 B/tok, 17.33 GB UTF-8 — trimmed -1.0B SV FineWeb & -0.5B Riksdag):
    - fineweb2hq_swe    :  5.94 GB (~1.20B tok, quality >= 0.08 prioritized, skipping eval_pool + val_sv)
    - finepdfs_swe      :  4.95 GB (~1.00B tok, top quality >= 1.15 first, skipping eval_pool)
    - hplt3_swe         :  2.97 GB (~0.60B tok, top quality >= 9.9 first, skipping eval_pool)
    - riksdag_mix       :  0.75 GB (~0.15B tok: riksdag_sfs + sampled riksdag & riksdagstryck)
    - wikipedia_sv      :  1.18 GB (~0.24B tok, skipping eval_pool)
    - lit_sv            :  1.58 GB (~0.32B tok: swedish_pd + lb_open + gutenberg_sv + wikisource_sv)
  Nordic + German (15.5%, ~1.55B tok at ~4.95 B/tok, 7.67 GB UTF-8 — swe-data-v1 proportions):
    - Danish    (0.60B) :  2.97 GB (fineweb2hq_dan 1.98G, dynaword 0.50G, ncc[dan] 0.25G, wikipedia_da 0.24G)
    - Norwegian (0.40B) :  1.98 GB (ncc[nob+nno] 0.99G, fineweb2_nob 0.59G, fineweb2_nno 0.15G, wiki_no 0.20G, wiki_nn 0.05G)
    - Icelandic (0.15B) :  0.74 GB (fineweb2_isl 0.48G, finepdfs_isl 0.20G, wikipedia_is 0.06G)
    - German    (0.40B) :  1.98 GB (fineweb2hq_deu 1.98G, quality >= 0.12 first)
  Code (10.0%, ~1.00B tok, 3.20 GB UTF-8 — Hopper local UltraData-Stack-v3-L2 + Nemotron-SciCoding)
  Math ( 5.0%, ~0.50B tok, 1.92 GB UTF-8 — 0.96 GB FineMath-4plus Spark + 0.96 GB Nemotron-Math-Textbooks Hopper)
  Overflow buffer (+8% across sources -> ~3.8 GB) for exact Iso-FLOP / Iso-Data parity.
  Disjoint tokenizer-train slice: 128 MB Spark (44 MB EN + 52 MB SV + 24 MB Nordic/DE + 8 MB FineMath) + 32 MB Hopper.

Memory safety: streaming O(1) RAM per source + 64-bucket external shuffle (< 2 GB peak RAM).
Zero leakage: blocks exact blake2b hashes of locked `val_sv.json` & `val_en.json` AND `eval_pool == True`.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

import pyarrow.parquet as pq

MB = 1_000_000
GB = 1_000_000_000

SWE_ROOT = Path("/home/dianegative/swe_llm/data/clean")
EN_FWE_GLOB = "data/raw/HuggingFaceTB__smollm-corpus/fineweb-edu-dedup/train-*.parquet"
EN_COSMO_GLOB = "data/raw/HuggingFaceTB__smollm-corpus/cosmopedia-v2/train-*.parquet"
FINEMATH_GLOB = "data/raw/HuggingFaceTB__finemath/finemath-4plus/train-*.parquet"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def hash8(b: bytes) -> bytes:
    return hashlib.blake2b(b, digest_size=8).digest()


def chunk_text(text: str, min_bytes: int = 128, max_bytes: int = 65536) -> list[str]:
    """Split long documents (> max_bytes) cleanly on paragraph/line boundaries so books/PDFs are preserved."""
    s = text.strip()
    if not s:
        return []
    b = s.encode("utf-8")
    if len(b) < min_bytes:
        return []
    if len(b) <= max_bytes:
        return [s]

    out: list[str] = []
    buf: list[str] = []
    buf_bytes = 0

    def _flush() -> None:
        nonlocal buf, buf_bytes
        if buf:
            joined = "\n\n".join(buf).strip()
            if len(joined.encode("utf-8")) >= min_bytes:
                out.append(joined)
            buf = []
            buf_bytes = 0

    for para in s.split("\n\n"):
        p = para.strip()
        if not p:
            continue
        pb = len(p.encode("utf-8"))
        if pb > max_bytes:
            _flush()
            # Fallback: split oversized paragraph by lines, then char slices
            lbuf: list[str] = []
            lbytes = 0
            for ln in p.split("\n"):
                ln_s = ln.rstrip()
                if not ln_s:
                    continue
                lb = len(ln_s.encode("utf-8"))
                if lb > max_bytes:
                    if lbuf:
                        seg = "\n".join(lbuf).strip()
                        if len(seg.encode("utf-8")) >= min_bytes:
                            out.append(seg)
                        lbuf, lbytes = [], 0
                    # Hard UTF-8-safe char slice
                    step = max(1024, max_bytes // 2)
                    cur_pos = 0
                    while cur_pos < len(ln_s):
                        piece = ln_s[cur_pos : cur_pos + step]
                        while len(piece.encode("utf-8")) > max_bytes and len(piece) > 256:
                            piece = piece[: (len(piece) * 3) // 4]
                        cur_pos += len(piece)
                        piece = piece.strip()
                        if len(piece.encode("utf-8")) >= min_bytes:
                            out.append(piece)
                else:
                    if lbytes + lb + 1 > max_bytes and lbuf:
                        seg = "\n".join(lbuf).strip()
                        if len(seg.encode("utf-8")) >= min_bytes:
                            out.append(seg)
                        lbuf, lbytes = [], 0
                    lbuf.append(ln_s)
                    lbytes += lb + 1
            if lbuf:
                seg = "\n".join(lbuf).strip()
                if len(seg.encode("utf-8")) >= min_bytes:
                    out.append(seg)
        else:
            if buf_bytes + pb + 2 > max_bytes and buf:
                _flush()
            buf.append(p)
            buf_bytes += pb + 2
    _flush()
    return out


def stream_parquet_source(
    name: str,
    files: list[str],
    *,
    tok_target: int,
    val_target: int,
    iso_target: int,
    over_target: int,
    tok_fh,
    val_out: list[str] | None,
    iso_fhs: list,
    over_fhs: list,
    seen_hashes: set[bytes],
    blocked_hashes: set[bytes],
    rng: random.Random,
    text_col: str = "text",
    quality_passes: tuple[float | None, ...] = (None,),
    has_eval_pool: bool = False,
    lang_filter: set[str] | None = None,
    shuffle_files: bool = False,
    max_doc_bytes: int = 65536,
) -> dict:
    """Multi-pass quality-prioritized streaming extractor filling [tok, val, iso, over] buckets."""
    if not files:
        raise FileNotFoundError(f"No parquet files for source {name}")

    targets = [int(tok_target), int(val_target), int(iso_target), int(over_target)]
    acc = [0, 0, 0, 0]
    counts = [0, 0, 0, 0]
    blocked_hits = 0
    eval_pool_skipped = 0
    n_iso = len(iso_fhs)
    n_over = len(over_fhs)

    def _next_stage(cur: int) -> int:
        while cur < 4 and acc[cur] >= targets[cur]:
            cur += 1
        return cur

    cur = _next_stage(0)
    if cur >= 4:
        return {"name": name, "tok_bytes": 0, "val_bytes": 0, "iso_bytes": 0, "over_bytes": 0, "docs": [0, 0, 0, 0]}

    file_order = list(files)
    if shuffle_files:
        rng.shuffle(file_order)

    for pass_i, min_q in enumerate(quality_passes):
        if cur >= 4:
            break
        for f in file_order:
            if cur >= 4:
                break
            pf = pq.ParquetFile(f)
            avail_cols = set(pf.schema_arrow.names)
            cols = [text_col]
            use_q = (min_q is not None) and ("quality" in avail_cols)
            use_ep = has_eval_pool and ("eval_pool" in avail_cols)
            use_lg = (lang_filter is not None) and ("lang" in avail_cols)
            if use_q:
                cols.append("quality")
            if use_ep:
                cols.append("eval_pool")
            if use_lg:
                cols.append("lang")

            for batch in pf.iter_batches(batch_size=4096, columns=cols):
                texts = batch.column(0).to_pylist()
                quals = batch.column(cols.index("quality")).to_pylist() if use_q else None
                eps = batch.column(cols.index("eval_pool")).to_pylist() if use_ep else None
                lgs = batch.column(cols.index("lang")).to_pylist() if use_lg else None

                for idx, raw in enumerate(texts):
                    if not isinstance(raw, str):
                        continue
                    if eps is not None and eps[idx]:
                        eval_pool_skipped += 1
                        continue
                    if lgs is not None and lgs[idx] not in lang_filter:
                        continue
                    if quals is not None:
                        qv = quals[idx]
                        if qv is None or float(qv) < float(min_q):
                            continue

                    # Fast check full-doc hash against blocked val_sv/val_en BEFORE chunking
                    raw_s = raw.strip()
                    if not raw_s:
                        continue
                    raw_b = raw_s.encode("utf-8")
                    if len(raw_b) < 128:
                        continue
                    if hash8(raw_b) in blocked_hashes:
                        blocked_hits += 1
                        continue

                    for seg in chunk_text(raw_s, min_bytes=128, max_bytes=max_doc_bytes):
                        sb = seg.encode("utf-8")
                        h = hash8(sb)
                        if h in blocked_hashes:
                            blocked_hits += 1
                            continue
                        if h in seen_hashes:
                            continue
                        seen_hashes.add(h)
                        nb = len(sb)

                        if cur == 0:
                            tok_fh.write(json.dumps(seg, ensure_ascii=False) + "\n")
                        elif cur == 1:
                            if val_out is not None:
                                val_out.append(seg)
                        elif cur == 2:
                            iso_fhs[rng.randrange(n_iso)].write(json.dumps(seg, ensure_ascii=False) + "\n")
                        elif cur == 3:
                            over_fhs[rng.randrange(n_over)].write(json.dumps(seg, ensure_ascii=False) + "\n")

                        acc[cur] += nb
                        counts[cur] += 1
                        if acc[cur] >= targets[cur]:
                            cur = _next_stage(cur + 1)
                            if cur >= 4:
                                break
                    if cur >= 4:
                        break
                if cur >= 4:
                    break

    return {
        "name": name,
        "tok_bytes": acc[0],
        "val_bytes": acc[1],
        "iso_bytes": acc[2],
        "over_bytes": acc[3],
        "tok_target": targets[0],
        "val_target": targets[1],
        "iso_target": targets[2],
        "over_target": targets[3],
        "docs": counts,
        "blocked_val_hits": blocked_hits,
        "eval_pool_skipped": eval_pool_skipped,
        "shortfall_iso_mb": round(max(0, targets[2] - acc[2]) / 1e6, 2),
    }


def shuffle_buckets_to_zst(bucket_paths: list[Path], out_zst: Path, rng: random.Random, level: int = 5) -> dict:
    """Read one external bucket at a time, shuffle in RAM, stream to zstd, and delete temp file."""
    t0 = time.time()
    n_lines = 0
    proc = subprocess.Popen(
        ["zstd", f"-{level}", "-T8", "-f", "-o", str(out_zst)],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    order = list(range(len(bucket_paths)))
    rng.shuffle(order)
    for bi in order:
        p = bucket_paths[bi]
        lines = p.read_bytes().splitlines(keepends=True)
        rng.shuffle(lines)
        for ln in lines:
            proc.stdin.write(ln)
        n_lines += len(lines)
        del lines
        p.unlink()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"zstd failed with rc={rc} on {out_zst}")
    return {
        "path": str(out_zst),
        "n_docs": n_lines,
        "zst_bytes": out_zst.stat().st_size,
        "sha256": sha256_file(out_zst),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/phase2_0p5b_10b_raw/spark_bundle")
    ap.add_argument("--locked-val-dir", default="data/nltok_pilot_128k/raw_val")
    ap.add_argument("--scale", type=float, default=1.0, help="Global byte scale (e.g., 0.002 for fast smoke test)")
    ap.add_argument("--finemath-iso-gb", type=float, default=0.96, help="FineMath-4plus Iso UTF-8 GB (0.96=50/50 hybrid, 1.92=100% FineMath)")
    ap.add_argument("--sv-fw2hq-gb", type=float, default=5.94, help="Swedish fineweb2hq Iso UTF-8 GB (default trimmed -1.0B tok)")
    ap.add_argument("--sv-riksdag-gb", type=float, default=0.75, help="Swedish riksdag mix Iso UTF-8 GB (default trimmed -0.5B tok)")
    ap.add_argument("--over-frac", type=float, default=0.08, help="Overflow buffer fraction for Iso-FLOP/Iso-Data parity")
    ap.add_argument("--zstd-level", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_buckets"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    # 1. Load locked val_sv & val_en so ZERO val docs ever leak into tok-train, iso, or over
    val_dir = Path(args.locked_val_dir)
    val_sv = json.loads((val_dir / "val_sv.json").read_text(encoding="utf-8"))
    val_en = json.loads((val_dir / "val_en.json").read_text(encoding="utf-8"))
    blocked_hashes: set[bytes] = set()
    for doc in val_sv + val_en:
        blocked_hashes.add(hash8(doc.strip().encode("utf-8")))
    print(f"[pack-10b-spark] Locked val blocklist: {len(blocked_hashes):,} hashes (SV={len(val_sv)}, EN={len(val_en)})", flush=True)

    sc = float(args.scale)
    ov = float(args.over_frac)
    rng = random.Random(args.seed)
    seen_hashes: set[bytes] = set()

    # Source specs: (name, files, tok_mb, val_mb, iso_gb, quality_passes, has_eval_pool, lang_filter, shuffle_files)
    specs = [
        # English (34.5%, ~3.45B tok = 17.08 GB UTF-8 at ~4.95 B/tok; exact 85% FineWeb-Edu + 15% Cosmopedia v2)
        ("en_fineweb_edu", sorted(glob.glob(EN_FWE_GLOB)), 37.4, 0.0, 14.52, (None,), False, None, False),
        ("en_cosmopedia_v2", sorted(glob.glob(EN_COSMO_GLOB)), 6.6, 0.0, 2.56, (None,), False, None, True),
        # Swedish (35.0%, ~3.50B tok = 17.33 GB UTF-8; trimmed -1.0B fineweb2hq & -0.5B riksdag)
        ("sv_fineweb2hq", sorted(glob.glob(str(SWE_ROOT / "fineweb2hq_swe" / "*.parquet"))), 17.5, 0.0, args.sv_fw2hq_gb, (0.08, None), True, None, False),
        ("sv_finepdfs", sorted(glob.glob(str(SWE_ROOT / "finepdfs_swe" / "*.parquet"))), 14.5, 0.0, 4.95, (1.15, 0.85, None), True, None, True),
        ("sv_hplt3", sorted(glob.glob(str(SWE_ROOT / "hplt3_swe" / "*.parquet"))), 8.8, 0.0, 2.97, (9.9, 8.0, None), True, None, False),
        ("sv_riksdag_sfs", sorted(glob.glob(str(SWE_ROOT / "riksdag_sfs" / "*.parquet"))), 0.4, 0.0, 0.10, (None,), True, None, False),
        ("sv_riksdag", sorted(glob.glob(str(SWE_ROOT / "riksdag" / "*.parquet"))), 1.4, 0.0, max(0.0, args.sv_riksdag_gb * 0.61), (None,), True, None, True),
        ("sv_riksdagstryck", sorted(glob.glob(str(SWE_ROOT / "riksdagstryck" / "*.parquet"))), 0.5, 0.0, max(0.0, args.sv_riksdag_gb * 0.26), (None,), True, None, True),
        ("sv_wikipedia", sorted(glob.glob(str(SWE_ROOT / "wikipedia_sv" / "*.parquet"))), 3.8, 0.0, 1.18, (None,), True, None, True),
        ("sv_lb_open", sorted(glob.glob(str(SWE_ROOT / "lb_open" / "*.parquet"))), 0.5, 0.0, 0.16, (None,), True, None, False),
        ("sv_gutenberg", sorted(glob.glob(str(SWE_ROOT / "gutenberg_sv" / "*.parquet"))), 0.2, 0.0, 0.042, (None,), True, None, False),
        ("sv_wikisource", sorted(glob.glob(str(SWE_ROOT / "wikisource_sv" / "*.parquet"))), 0.2, 0.0, 0.024, (None,), True, None, False),
        ("sv_swedish_pd", sorted(glob.glob(str(SWE_ROOT / "swedish_pd" / "*.parquet"))), 4.2, 0.0, 1.35, (None,), True, None, True),
        # Danish (6.0%, ~0.60B tok = 2.97 GB UTF-8: FineWeb2-HQ, DynaWord, NCC[dan], Wiki)
        ("da_fineweb2hq", sorted(glob.glob(str(SWE_ROOT / "fineweb2hq_dan" / "*.parquet"))), 6.3, 0.0, 1.98, (0.30, 0.10, None), True, None, True),
        ("da_dynaword", sorted(glob.glob(str(SWE_ROOT / "dynaword" / "*.parquet"))), 1.6, 0.0, 0.50, (None,), True, None, True),
        ("da_ncc", sorted(glob.glob(str(SWE_ROOT / "ncc" / "*.parquet"))), 0.8, 0.0, 0.25, (None,), True, {"dan"}, True),
        ("da_wikipedia", sorted(glob.glob(str(SWE_ROOT / "wikipedia_da" / "*.parquet"))), 0.8, 0.0, 0.24, (None,), True, None, True),
        # Norwegian (4.0%, ~0.40B tok = 1.98 GB UTF-8: NCC[nob+nno], FineWeb2, Wiki)
        ("no_ncc", sorted(glob.glob(str(SWE_ROOT / "ncc" / "*.parquet"))), 3.1, 0.0, 0.99, (None,), True, {"nob", "nno"}, True),
        ("no_fineweb2_nob", sorted(glob.glob(str(SWE_ROOT / "fineweb2_nob" / "*.parquet"))), 1.9, 0.0, 0.59, (None,), True, None, True),
        ("no_fineweb2_nno", sorted(glob.glob(str(SWE_ROOT / "fineweb2_nno" / "*.parquet"))), 0.5, 0.0, 0.15, (None,), True, None, True),
        ("no_wikipedia_no", sorted(glob.glob(str(SWE_ROOT / "wikipedia_no" / "*.parquet"))), 0.6, 0.0, 0.20, (None,), True, None, True),
        ("no_wikipedia_nn", sorted(glob.glob(str(SWE_ROOT / "wikipedia_nn" / "*.parquet"))), 0.15, 0.0, 0.05, (None,), True, None, True),
        # Icelandic (1.5%, ~0.15B tok = 0.74 GB UTF-8: FineWeb2, FinePDFs, Wiki)
        ("is_fineweb2", sorted(glob.glob(str(SWE_ROOT / "fineweb2_isl" / "*.parquet"))), 1.5, 0.0, 0.48, (None,), True, None, True),
        ("is_finepdfs", sorted(glob.glob(str(SWE_ROOT / "finepdfs_isl" / "*.parquet"))), 0.6, 0.0, 0.20, (0.95, 0.70, None), True, None, True),
        ("is_wikipedia", sorted(glob.glob(str(SWE_ROOT / "wikipedia_is" / "*.parquet"))), 0.15, 0.0, 0.06, (None,), True, None, False),
        # German (4.0%, ~0.40B tok = 1.98 GB UTF-8: FineWeb2-HQ)
        ("de_fineweb2hq", sorted(glob.glob(str(SWE_ROOT / "fineweb2hq_deu" / "*.parquet"))), 6.0, 0.0, 1.98, (0.12, None), True, None, True),
        # Organic Math (FineMath-4plus: 0.96 GB iso + 4.0 MB held-out val_math_finemath + 8.0 MB tok-train)
        ("math_finemath_4plus", sorted(glob.glob(FINEMATH_GLOB)), 8.0, 4.0, args.finemath_iso_gb, (None,), False, None, True),
    ]

    n_iso_b = 64 if sc >= 0.1 else 8
    n_over_b = 16 if sc >= 0.1 else 4
    iso_paths = [tmp_dir / f"iso_{i:02d}.jsonl" for i in range(n_iso_b)]
    over_paths = [tmp_dir / f"over_{i:02d}.jsonl" for i in range(n_over_b)]
    tok_path = tmp_dir / "tok_00.jsonl"

    iso_fhs = [p.open("w", encoding="utf-8", buffering=1 << 18) for p in iso_paths]
    over_fhs = [p.open("w", encoding="utf-8", buffering=1 << 18) for p in over_paths]
    tok_fh = tok_path.open("w", encoding="utf-8", buffering=1 << 18)

    val_math_fm: list[str] = []
    source_stats: list[dict] = []
    try:
        for nm, files, tok_mb, val_mb, iso_gb, q_passes, has_ep, lg_filt, shuf_f in specs:
            tok_t = int(round(tok_mb * MB * sc))
            val_t = int(round(val_mb * MB * (1.0 if sc >= 0.1 else min(1.0, sc * 20.0))))
            iso_t = int(round(iso_gb * GB * sc))
            over_t = int(round(iso_t * ov))
            st_t0 = time.time()
            st = stream_parquet_source(
                nm,
                files,
                tok_target=tok_t,
                val_target=val_t,
                iso_target=iso_t,
                over_target=over_t,
                tok_fh=tok_fh,
                val_out=val_math_fm if nm == "math_finemath_4plus" else None,
                iso_fhs=iso_fhs,
                over_fhs=over_fhs,
                seen_hashes=seen_hashes,
                blocked_hashes=blocked_hashes,
                rng=rng,
                quality_passes=q_passes,
                has_eval_pool=has_ep,
                lang_filter=lg_filt,
                shuffle_files=shuf_f,
            )
            st["elapsed_s"] = round(time.time() - st_t0, 1)
            source_stats.append(st)
            print(
                f"  [{nm:20s}] iso={st['iso_bytes']/1e9:6.3f}/{iso_t/1e9:6.3f} GB "
                f"over={st['over_bytes']/1e9:5.3f} GB tok={st['tok_bytes']/1e6:5.1f} MB "
                f"(val_blk={st['blocked_val_hits']}, ep_skip={st['eval_pool_skipped']}, {st['elapsed_s']}s)",
                flush=True,
            )
    finally:
        tok_fh.close()
        for fh in iso_fhs + over_fhs:
            fh.close()

    val_fm_path = out_dir / "val_math_finemath.json"
    val_fm_path.write_text(json.dumps(val_math_fm, ensure_ascii=False), encoding="utf-8")

    print("[pack-10b-spark] Shuffling & compressing Spark bundles...", flush=True)
    tok_info = shuffle_buckets_to_zst([tok_path], out_dir / "spark_tok.jsonl.zst", rng, level=args.zstd_level)
    iso_info = shuffle_buckets_to_zst(iso_paths, out_dir / "spark_iso.jsonl.zst", rng, level=args.zstd_level)
    over_info = shuffle_buckets_to_zst(over_paths, out_dir / "spark_over.jsonl.zst", rng, level=args.zstd_level)
    shutil.rmtree(tmp_dir)

    tot_iso_b = sum(s["iso_bytes"] for s in source_stats)
    tot_over_b = sum(s["over_bytes"] for s in source_stats)
    tot_tok_b = sum(s["tok_bytes"] for s in source_stats)
    manifest = {
        "stage": "spark_bundle_0p5b_10b",
        "seed": args.seed,
        "scale": sc,
        "over_frac": ov,
        "totals_utf8_bytes": {
            "tok": tot_tok_b,
            "val_math_finemath": sum(len(x.encode("utf-8")) for x in val_math_fm),
            "iso": tot_iso_b,
            "over": tot_over_b,
        },
        "bundles": {"tok": tok_info, "iso": iso_info, "over": over_info},
        "val_math_finemath_docs": len(val_math_fm),
        "sources": source_stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "spark_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[pack-10b-spark] DONE in {manifest['elapsed_s']}s: "
        f"iso={tot_iso_b/1e9:.3f} GB ({iso_info['zst_bytes']/1e9:.2f} GB zst), "
        f"over={tot_over_b/1e9:.3f} GB ({over_info['zst_bytes']/1e9:.2f} GB zst), "
        f"tok={tot_tok_b/1e6:.1f} MB, val_math_fm={len(val_math_fm):,} docs",
        flush=True,
    )


if __name__ == "__main__":
    main()
