#!/usr/bin/env python3
"""Stage 2 (Hopper): Merge Spark SV+EN+FineMath bundle with Hopper local Code + Nemotron Math Textbooks.

Reads Hopper-local read-only upstream datasets under `/proj/sellma/prelude-posttrain/upstream/`
(ZERO downloads, ZERO SSH upload of Code or Nemotron-Math!):
  Code (~1.0B tok = 3.60 GB UTF-8 Iso + 8% Over + 24 MB Tok-train + 8.0 MB val_code):
    - openbmb/UltraData-Stack-v3-L2 (quality_score >= 4.5 prioritized, multi-language):
        python 40%, cpp 15%, javascript 15%, rust 8%, go 7%, java 5%, shell 5%
    - nvidia/Nemotron-Pretraining-Scientific-Coding: 5%
  Math (paired 50/50 with Spark's FineMath-4plus -> 0.5B tok total):
    - nvidia/Nemotron-Pretraining-Math-Textbooks: 1.00 GB UTF-8 Iso + 8% Over + 8 MB Tok-train + 4.0 MB val_math

Globally shuffles everything via 128-bucket external shuffle (< 2 GB peak RAM) into:
  - raw_iso_10b.jsonl.zst     (~48.95 GB UTF-8 -> ~10.0B tokens under 49k-64k NL2b-U)
  - raw_over_10b.jsonl.zst    (~3.90 GB UTF-8 overflow buffer for exact Iso-FLOP / Iso-Data parity)
  - tok_train_160mb.jsonl.zst (160 MB disjoint 4-domain tokenizer training mix)
  - raw_val/{val_sv,val_en,val_code,val_math}.json (8 MB each, exact locked val_sv/val_en preserved!)
  - raw_manifest.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.phase2.pack_0p5b_10b_spark import chunk_text, hash8, sha256_file, shuffle_buckets_to_zst

MB = 1_000_000
GB = 1_000_000_000

UPSTREAM_ROOT = Path("/proj/sellma/prelude-posttrain/upstream")
ULTRADATA_ROOT = UPSTREAM_ROOT / "openbmb" / "UltraData-Stack-v3-L2" / "data" / "UltraData-Stack-v3-L2"
NEMO_MATH_GLOB = str(
    UPSTREAM_ROOT / "nvidia" / "Nemotron-Pretraining-Specialized-v1" / "Nemotron-Pretraining-Math-Textbooks" / "*.parquet"
)
NEMO_SCICODE_GLOB = str(
    UPSTREAM_ROOT / "nvidia" / "Nemotron-Pretraining-Specialized-v1" / "Nemotron-Pretraining-Scientific-Coding" / "*.parquet"
)


def stream_hopper_parquet(
    name: str,
    files: list[str],
    *,
    text_col: str,
    quality_col: str | None,
    quality_passes: tuple[float | None, ...],
    tok_target: int,
    val_target: int,
    iso_target: int,
    over_target: int,
    tok_fhs: list,
    val_out: list[str],
    iso_fhs: list,
    over_fhs: list,
    seen_hashes: set[bytes],
    rng: random.Random,
    max_doc_bytes: int = 65536,
) -> dict:
    if not files:
        raise FileNotFoundError(f"No parquet files found for {name}")
    targets = [int(tok_target), int(val_target), int(iso_target), int(over_target)]
    acc = [0, 0, 0, 0]
    counts = [0, 0, 0, 0]

    def _next_stage(cur: int) -> int:
        while cur < 4 and acc[cur] >= targets[cur]:
            cur += 1
        return cur

    cur = _next_stage(0)
    if cur >= 4:
        return {"name": name, "tok_bytes": 0, "val_bytes": 0, "iso_bytes": 0, "over_bytes": 0, "docs": [0, 0, 0, 0]}

    file_order = list(files)
    rng.shuffle(file_order)

    for min_q in quality_passes:
        if cur >= 4:
            break
        for f in file_order:
            if cur >= 4:
                break
            pf = pq.ParquetFile(f)
            cols = [text_col]
            use_q = (min_q is not None) and (quality_col is not None) and (quality_col in set(pf.schema_arrow.names))
            if use_q:
                cols.append(quality_col)
            for batch in pf.iter_batches(batch_size=4096, columns=cols):
                texts = batch.column(0).to_pylist()
                quals = batch.column(1).to_pylist() if use_q else None
                for i, raw in enumerate(texts):
                    if not isinstance(raw, str):
                        continue
                    if quals is not None:
                        qv = quals[i]
                        if qv is None or float(qv) < float(min_q):
                            continue
                    for seg in chunk_text(raw, min_bytes=128, max_bytes=max_doc_bytes):
                        sb = seg.encode("utf-8")
                        h = hash8(sb)
                        if h in seen_hashes:
                            continue
                        seen_hashes.add(h)
                        nb = len(sb)
                        if cur == 0:
                            tok_fhs[rng.randrange(len(tok_fhs))].write(json.dumps(seg, ensure_ascii=False) + "\n")
                        elif cur == 1:
                            val_out.append(seg)
                        elif cur == 2:
                            iso_fhs[rng.randrange(len(iso_fhs))].write(json.dumps(seg, ensure_ascii=False) + "\n")
                        elif cur == 3:
                            over_fhs[rng.randrange(len(over_fhs))].write(json.dumps(seg, ensure_ascii=False) + "\n")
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
        "docs": counts,
        "shortfall_iso_mb": round(max(0, targets[2] - acc[2]) / 1e6, 2),
    }


def scatter_zst_into_buckets(zst_path: Path, bucket_fhs: list, rng: random.Random) -> tuple[int, int]:
    """Stream lines from an existing zstd JSONL bundle uniformly into external shuffle buckets."""
    proc = subprocess.Popen(["zstd", "-dc", str(zst_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    n_docs = 0
    n_bytes = 0
    n_b = len(bucket_fhs)
    for raw_ln in proc.stdout:
        ln = raw_ln.decode("utf-8")
        if not ln.strip():
            continue
        bucket_fhs[rng.randrange(n_b)].write(ln)
        n_docs += 1
        # Decode string length accurately via json.loads
        n_bytes += len(json.loads(ln).encode("utf-8"))
    rc = proc.wait()
    if rc != 0:
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        raise RuntimeError(f"zstd -dc failed (rc={rc}) on {zst_path}: {err}")
    return n_docs, n_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spark-bundle-dir", required=True, help="Dir containing spark_iso/over/tok.jsonl.zst & val_math_finemath.json")
    ap.add_argument("--locked-val-dir", default="data/nltok_pilot_128k/raw_val")
    ap.add_argument("--out-dir", default="data/phase2_0p5b_10b_raw")
    ap.add_argument("--code-iso-gb", type=float, default=3.20, help="Total Code UTF-8 GB (~1.0B tok at ~3.2 B/tok)")
    ap.add_argument("--nemotron-math-gb", type=float, default=0.96, help="Nemotron-Pretraining-Math-Textbooks UTF-8 GB (0 = 100% FineMath)")
    ap.add_argument("--over-frac", type=float, default=0.08)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--zstd-level", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    t0 = time.time()
    sb_dir = Path(args.spark_bundle_dir)
    out_dir = Path(args.out_dir)
    val_out_dir = out_dir / "raw_val"
    out_dir.mkdir(parents=True, exist_ok=True)
    val_out_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = out_dir / "_tmp_merge"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    sc = float(args.scale)
    ov = float(args.over_frac)
    rng = random.Random(args.seed)
    seen_hashes: set[bytes] = set()

    n_iso_b = 128 if sc >= 0.1 else 8
    n_over_b = 32 if sc >= 0.1 else 4
    n_tok_b = 8
    iso_paths = [tmp_dir / f"iso_{i:03d}.jsonl" for i in range(n_iso_b)]
    over_paths = [tmp_dir / f"over_{i:02d}.jsonl" for i in range(n_over_b)]
    tok_paths = [tmp_dir / f"tok_{i:02d}.jsonl" for i in range(n_tok_b)]

    iso_fhs = [p.open("w", encoding="utf-8", buffering=1 << 18) for p in iso_paths]
    over_fhs = [p.open("w", encoding="utf-8", buffering=1 << 18) for p in over_paths]
    tok_fhs = [p.open("w", encoding="utf-8", buffering=1 << 18) for p in tok_paths]

    val_code: list[str] = []
    val_math_nemo: list[str] = []
    hopper_stats: list[dict] = []

    # Code language shares summing to 1.00 (95% UltraData-Stack-v3-L2 + 5% Nemotron-Scientific-Coding)
    code_langs = [
        ("python", 0.40),
        ("cpp", 0.15),
        ("javascript", 0.15),
        ("rust", 0.08),
        ("go", 0.07),
        ("java", 0.05),
        ("shell", 0.05),
    ]

    try:
        # 1. Stream Spark SV+EN+FineMath bundles into shared global shuffle buckets
        print(f"[merge-10b-hopper] Scattering Spark bundles from {sb_dir}...", flush=True)
        sb_tok_docs, sb_tok_b = scatter_zst_into_buckets(sb_dir / "spark_tok.jsonl.zst", tok_fhs, rng)
        sb_iso_docs, sb_iso_b = scatter_zst_into_buckets(sb_dir / "spark_iso.jsonl.zst", iso_fhs, rng)
        sb_over_docs, sb_over_b = scatter_zst_into_buckets(sb_dir / "spark_over.jsonl.zst", over_fhs, rng)
        print(
            f"  Spark scattered: iso={sb_iso_docs:,} ({sb_iso_b/1e9:.3f} GB), "
            f"over={sb_over_docs:,} ({sb_over_b/1e9:.3f} GB), tok={sb_tok_docs:,} ({sb_tok_b/1e6:.1f} MB)",
            flush=True,
        )

        # 2. Stream Hopper-local Code: UltraData-Stack-v3-L2 + Nemotron-Scientific-Coding
        code_iso_tot = args.code_iso_gb * GB * sc
        code_tok_tot = 24.0 * MB * sc
        code_val_tot = 8.0 * MB * (1.0 if sc >= 0.1 else min(1.0, sc * 20.0))

        for lang, frac in code_langs:
            files = sorted(glob.glob(str(ULTRADATA_ROOT / lang / "*.parquet")))
            iso_t = int(round(code_iso_tot * frac))
            st = stream_hopper_parquet(
                f"code_ultradata_{lang}",
                files,
                text_col="content",
                quality_col="quality_score",
                quality_passes=(4.5, 3.0, None),
                tok_target=int(round(code_tok_tot * frac)),
                val_target=int(round(code_val_tot * frac)),
                iso_target=iso_t,
                over_target=int(round(iso_t * ov)),
                tok_fhs=tok_fhs,
                val_out=val_code,
                iso_fhs=iso_fhs,
                over_fhs=over_fhs,
                seen_hashes=seen_hashes,
                rng=rng,
            )
            hopper_stats.append(st)
            print(f"  [{st['name']:24s}] iso={st['iso_bytes']/1e9:5.3f} GB, val={st['val_bytes']/1e6:4.2f} MB", flush=True)

        sci_frac = 0.05
        sci_iso_t = int(round(code_iso_tot * sci_frac))
        st_sci = stream_hopper_parquet(
            "code_nemotron_scicoding",
            sorted(glob.glob(NEMO_SCICODE_GLOB)),
            text_col="text",
            quality_col=None,
            quality_passes=(None,),
            tok_target=int(round(code_tok_tot * sci_frac)),
            val_target=int(round(code_val_tot * sci_frac)),
            iso_target=sci_iso_t,
            over_target=int(round(sci_iso_t * ov)),
            tok_fhs=tok_fhs,
            val_out=val_code,
            iso_fhs=iso_fhs,
            over_fhs=over_fhs,
            seen_hashes=seen_hashes,
            rng=rng,
        )
        hopper_stats.append(st_sci)
        print(f"  [{st_sci['name']:24s}] iso={st_sci['iso_bytes']/1e9:5.3f} GB, val={st_sci['val_bytes']/1e6:4.2f} MB", flush=True)

        # 3. Stream Hopper-local Textbook Math: Nemotron-Pretraining-Math-Textbooks
        if args.nemotron_math_gb > 0:
            nm_iso_t = int(round(args.nemotron_math_gb * GB * sc))
            st_nm = stream_hopper_parquet(
                "math_nemotron_textbooks",
                sorted(glob.glob(NEMO_MATH_GLOB)),
                text_col="text",
                quality_col=None,
                quality_passes=(None,),
                tok_target=int(round(8.0 * MB * sc)),
                val_target=int(round(4.0 * MB * (1.0 if sc >= 0.1 else min(1.0, sc * 20.0)))),
                iso_target=nm_iso_t,
                over_target=int(round(nm_iso_t * ov)),
                tok_fhs=tok_fhs,
                val_out=val_math_nemo,
                iso_fhs=iso_fhs,
                over_fhs=over_fhs,
                seen_hashes=seen_hashes,
                rng=rng,
            )
            hopper_stats.append(st_nm)
            print(f"  [{st_nm['name']:24s}] iso={st_nm['iso_bytes']/1e9:5.3f} GB, val={st_nm['val_bytes']/1e6:4.2f} MB", flush=True)
    finally:
        for fh in iso_fhs + over_fhs + tok_fhs:
            fh.close()

    # 4. Write locked 4-domain held-out val sets (copy exact val_sv & val_en untouched!)
    locked_val = Path(args.locked_val_dir)
    for fn in ("val_sv.json", "val_en.json"):
        shutil.copy2(locked_val / fn, val_out_dir / fn)
    rng.shuffle(val_code)
    (val_out_dir / "val_code.json").write_text(json.dumps(val_code, ensure_ascii=False), encoding="utf-8")
    val_math_fm = json.loads((sb_dir / "val_math_finemath.json").read_text(encoding="utf-8"))
    val_math_all = val_math_fm + val_math_nemo
    rng.shuffle(val_math_all)
    (val_out_dir / "val_math.json").write_text(json.dumps(val_math_all, ensure_ascii=False), encoding="utf-8")

    # 5. Global external shuffle & zstd compression
    print("[merge-10b-hopper] Final global shuffle & zstd compression...", flush=True)
    tok_zst = shuffle_buckets_to_zst(tok_paths, out_dir / "tok_train_160mb.jsonl.zst", rng, level=args.zstd_level)
    iso_zst = shuffle_buckets_to_zst(iso_paths, out_dir / "raw_iso_10b.jsonl.zst", rng, level=args.zstd_level)
    over_zst = shuffle_buckets_to_zst(over_paths, out_dir / "raw_over_10b.jsonl.zst", rng, level=args.zstd_level)
    shutil.rmtree(tmp_dir)

    tot_iso_b = sb_iso_b + sum(s["iso_bytes"] for s in hopper_stats)
    tot_over_b = sb_over_b + sum(s["over_bytes"] for s in hopper_stats)
    tot_tok_b = sb_tok_b + sum(s["tok_bytes"] for s in hopper_stats)
    manifest = {
        "stage": "merged_0p5b_10b_raw",
        "seed": args.seed,
        "scale": sc,
        "totals_utf8_bytes": {"tok": tot_tok_b, "iso": tot_iso_b, "over": tot_over_b},
        "spark_bundle_manifest": json.loads((sb_dir / "spark_manifest.json").read_text(encoding="utf-8")),
        "hopper_sources": hopper_stats,
        "val_counts": {
            "val_code_docs": len(val_code),
            "val_code_bytes": sum(len(x.encode("utf-8")) for x in val_code),
            "val_math_docs": len(val_math_all),
            "val_math_bytes": sum(len(x.encode("utf-8")) for x in val_math_all),
        },
        "zst": {"tok": tok_zst, "iso": iso_zst, "over": over_zst},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "raw_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[merge-10b-hopper] DONE in {manifest['elapsed_s']}s: "
        f"iso={tot_iso_b/1e9:.3f} GB ({iso_zst['zst_bytes']/1e9:.2f} GB zst), "
        f"over={tot_over_b/1e9:.3f} GB, tok={tot_tok_b/1e6:.1f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
