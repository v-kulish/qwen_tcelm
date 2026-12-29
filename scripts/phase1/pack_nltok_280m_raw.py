#!/usr/bin/env python3
"""Stream-pack a clean, deduped, globally shuffled 26.40 GB SV+EN corpus for Track 3C 280M scale-up.

Uses the EXACT same filtering (128 <= utf8_bytes <= 65536), 8-byte blake2b dedup, and parquet order as
prep_nltok_corpus.py, skipping the exact first 40 MB (tokenizer train) + 8 MB (held-out val) per language
and asserting 100% doc-for-doc parity on the skipped val buckets against data/nltok_pilot_128k/raw_val/.

Produces compact zstd-compressed JSONL bundles (<2 GB peak RAM via 64-bucket external shuffle):
  - data/nltok_280m_128k/raw_iso_22gb.jsonl.zst    (22.00 GB UTF-8 = 11.00 GB SV + 11.00 GB EN)
  - data/nltok_280m_128k/raw_over_4p4gb.jsonl.zst  ( 4.40 GB UTF-8 =  2.20 GB SV +  2.20 GB EN)
  - data/nltok_280m_128k/raw_manifest.json         (exact counts, bytes, and SHA-256 hashes)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import shutil
import subprocess
import time
from pathlib import Path

import pyarrow.parquet as pq

SV_GLOB = "/home/dianegative/swe_llm/data/clean/fineweb2hq_swe/part-*.parquet"
EN_GLOB = "data/raw/HuggingFaceTB__smollm-corpus/fineweb-edu-dedup/train-*.parquet"

MB = 1_000_000
GB = 1_000_000_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stream_lang_into_buckets(
    pattern: str,
    val_ref_path: Path,
    iso_target_bytes: int,
    over_target_bytes: int,
    iso_fhs: list,
    over_fhs: list,
    rng: random.Random,
    min_doc_bytes: int = 128,
    max_doc_bytes: int = 65536,
) -> dict:
    """Stream parquet files sequentially, verifying exact 40MB tok + 8MB val prefix parity,
    then scatter iso & overflow docs uniformly across external shuffle bucket files."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet files matched {pattern}")

    targets = [40 * MB, 8 * MB, iso_target_bytes, over_target_bytes]
    acc = [0, 0, 0, 0]
    counts = [0, 0, 0, 0]
    cur = 0
    seen_hashes: set[bytes] = set()
    val_docs: list[str] = []
    n_iso_b = len(iso_fhs)
    n_over_b = len(over_fhs)

    for f in files:
        if cur >= 4:
            break
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
            for raw in batch.column(0).to_pylist():
                if not isinstance(raw, str):
                    continue
                s = raw.strip()
                b = s.encode("utf-8")
                nb = len(b)
                if nb < min_doc_bytes or nb > max_doc_bytes:
                    continue
                h = hashlib.blake2b(b, digest_size=8).digest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                if cur == 1:
                    val_docs.append(s)
                elif cur == 2:
                    iso_fhs[rng.randrange(n_iso_b)].write(json.dumps(s, ensure_ascii=False) + "\n")
                elif cur == 3:
                    over_fhs[rng.randrange(n_over_b)].write(json.dumps(s, ensure_ascii=False) + "\n")

                acc[cur] += nb
                counts[cur] += 1
                if acc[cur] >= targets[cur]:
                    cur += 1
                    if cur >= 4:
                        break
            if cur >= 4:
                break

    for idx, (got, want) in enumerate(zip(acc, targets)):
        if got < want:
            raise RuntimeError(f"Bucket {idx} for {pattern} got {got:,} < {want:,} bytes")

    # Verify 100% exact parity on skipped held-out val docs (zero train/val contamination!)
    val_ref = json.loads(val_ref_path.read_text())
    assert val_docs == val_ref, (
        f"Val parity FAILED for {pattern}: got {len(val_docs)} docs vs ref {len(val_ref)}!"
    )
    return {
        "tok_docs": counts[0], "tok_bytes": acc[0],
        "val_docs": counts[1], "val_bytes": acc[1],
        "iso_docs": counts[2], "iso_bytes": acc[2],
        "over_docs": counts[3], "over_bytes": acc[3],
    }


def shuffle_buckets_to_zst(bucket_paths: list[Path], out_zst: Path, rng: random.Random, level: int = 6) -> dict:
    """Read each bucket one at a time, shuffle its lines in RAM (<500 MB), stream into zstd, and unlink."""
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
        raise RuntimeError(f"zstd failed with exit code {rc} for {out_zst}")
    return {
        "path": str(out_zst),
        "n_docs": n_lines,
        "zst_bytes": out_zst.stat().st_size,
        "sha256": sha256_file(out_zst),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/nltok_280m_128k")
    ap.add_argument("--pilot-dir", default="data/nltok_pilot_128k")
    ap.add_argument("--iso-gb-per-lang", type=float, default=11.0)
    ap.add_argument("--over-gb-per-lang", type=float, default=2.2)
    ap.add_argument("--zstd-level", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    pilot_dir = Path(args.pilot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_shuffle"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    iso_target = int(round(args.iso_gb_per_lang * GB))
    over_target = int(round(args.over_gb_per_lang * GB))
    rng = random.Random(args.seed)

    iso_paths = [tmp_dir / f"iso_{i:02d}.jsonl" for i in range(64)]
    over_paths = [tmp_dir / f"over_{i:02d}.jsonl" for i in range(16)]
    iso_fhs = [p.open("w", encoding="utf-8", buffering=1 << 18) for p in iso_paths]
    over_fhs = [p.open("w", encoding="utf-8", buffering=1 << 18) for p in over_paths]

    try:
        print(f"[pack-280m] Streaming SV ({args.iso_gb_per_lang} GB iso + {args.over_gb_per_lang} GB over)...", flush=True)
        sv_stats = stream_lang_into_buckets(
            SV_GLOB, pilot_dir / "raw_val" / "val_sv.json",
            iso_target, over_target, iso_fhs, over_fhs, rng,
        )
        print(f"[pack-280m] SV OK (val parity verified!): iso={sv_stats['iso_docs']:,} docs ({sv_stats['iso_bytes']/1e9:.3f} GB), over={sv_stats['over_docs']:,} docs ({sv_stats['over_bytes']/1e9:.3f} GB)", flush=True)

        print(f"[pack-280m] Streaming EN ({args.iso_gb_per_lang} GB iso + {args.over_gb_per_lang} GB over)...", flush=True)
        en_stats = stream_lang_into_buckets(
            EN_GLOB, pilot_dir / "raw_val" / "val_en.json",
            iso_target, over_target, iso_fhs, over_fhs, rng,
        )
        print(f"[pack-280m] EN OK (val parity verified!): iso={en_stats['iso_docs']:,} docs ({en_stats['iso_bytes']/1e9:.3f} GB), over={en_stats['over_docs']:,} docs ({en_stats['over_bytes']/1e9:.3f} GB)", flush=True)
    finally:
        for fh in iso_fhs + over_fhs:
            fh.close()

    print(f"[pack-280m] Shuffling & compressing 64 iso buckets -> raw_iso_22gb.jsonl.zst (zstd -{args.zstd_level})...", flush=True)
    iso_zst_info = shuffle_buckets_to_zst(iso_paths, out_dir / "raw_iso_22gb.jsonl.zst", rng, level=args.zstd_level)
    print(f"[pack-280m] ISO zst: {iso_zst_info['n_docs']:,} docs, {iso_zst_info['zst_bytes']/1e9:.3f} GB in {iso_zst_info['elapsed_s']}s", flush=True)

    print(f"[pack-280m] Shuffling & compressing 16 over buckets -> raw_over_4p4gb.jsonl.zst (zstd -{args.zstd_level})...", flush=True)
    over_zst_info = shuffle_buckets_to_zst(over_paths, out_dir / "raw_over_4p4gb.jsonl.zst", rng, level=args.zstd_level)
    print(f"[pack-280m] OVER zst: {over_zst_info['n_docs']:,} docs, {over_zst_info['zst_bytes']/1e9:.3f} GB in {over_zst_info['elapsed_s']}s", flush=True)

    shutil.rmtree(tmp_dir)

    iso_docs_total = sv_stats["iso_docs"] + en_stats["iso_docs"]
    over_docs_total = sv_stats["over_docs"] + en_stats["over_docs"]
    assert iso_zst_info["n_docs"] == iso_docs_total
    assert over_zst_info["n_docs"] == over_docs_total

    manifest = {
        "seed": args.seed,
        "sv": sv_stats,
        "en": en_stats,
        "iso_docs": iso_docs_total,
        "iso_bytes": sv_stats["iso_bytes"] + en_stats["iso_bytes"],
        "over_docs": over_docs_total,
        "over_bytes": sv_stats["over_bytes"] + en_stats["over_bytes"],
        "total_docs": iso_docs_total + over_docs_total,
        "total_bytes": sv_stats["iso_bytes"] + en_stats["iso_bytes"] + sv_stats["over_bytes"] + en_stats["over_bytes"],
        "iso_zst": iso_zst_info,
        "over_zst": over_zst_info,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "raw_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[pack-280m] DONE in {manifest['elapsed_s']}s -> {out_dir / 'raw_manifest.json'}", flush=True)
    print(f"  Total raw UTF-8: {manifest['total_bytes']/1e9:.3f} GB ({manifest['total_docs']:,} docs)", flush=True)
    print(f"  Total compressed: {(iso_zst_info['zst_bytes'] + over_zst_info['zst_bytes'])/1e9:.3f} GB", flush=True)


if __name__ == "__main__":
    main()
