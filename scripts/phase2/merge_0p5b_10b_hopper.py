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
FINEPDFS_ROOT = UPSTREAM_ROOT / "HuggingFaceFW" / "finepdfs" / "data"
NEMO_MATH_GLOB = str(
    UPSTREAM_ROOT / "nvidia" / "Nemotron-Pretraining-Specialized-v1" / "Nemotron-Pretraining-Math-Textbooks" / "*.parquet"
)
NEMO_SCICODE_GLOB = str(
    UPSTREAM_ROOT / "nvidia" / "Nemotron-Pretraining-Specialized-v1" / "Nemotron-Pretraining-Scientific-Coding" / "*.parquet"
)
HOPPER_SVEN_280M_DIR = Path("/proj/sellma/users/x_vadku/data/nltok_280m_128k")
HOPPER_FINEMATH_TOPUP_GLOB = "/proj/sellma/users/x_vadku/data/phase2_0p5b_10b_raw/hopper_topup/finemath_4plus_*.parquet"


def load_blocked_val_hashes(locked_val_dir: Path) -> set[bytes]:
    blocked: set[bytes] = set()
    for fn in ("val_sv.json", "val_en.json"):
        p = locked_val_dir / fn
        if p.exists():
            docs = json.loads(p.read_text(encoding="utf-8"))
            for d in docs:
                blocked.add(hash8(d.strip().encode("utf-8")))
    return blocked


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
    blocked_hashes: set[bytes] | None = None,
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
                    if blocked_hashes is not None:
                        raw_s = raw.strip()
                        if not raw_s:
                            continue
                        raw_b = raw_s.encode("utf-8")
                        if len(raw_b) < 128 or hash8(raw_b) in blocked_hashes:
                            continue
                    for seg in chunk_text(raw, min_bytes=128, max_bytes=max_doc_bytes):
                        sb = seg.encode("utf-8")
                        h = hash8(sb)
                        if blocked_hashes is not None and (h in blocked_hashes or hash8(seg.strip().encode("utf-8")) in blocked_hashes):
                            continue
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


def recover_partial_spark_zst(
    zst_path: Path,
    tok_target: int,
    tok_fhs: list,
    iso_fhs: list,
    seen_hashes: set[bytes],
    blocked_hashes: set[bytes],
    rng: random.Random,
    min_expected_bytes: int = 0,
) -> dict:
    """Recover all complete JSONL docs from a (possibly truncated) globally-shuffled zstd bundle.

    Carves the first `tok_target` UTF-8 bytes into `tok_fhs` (disjoint from `iso_fhs`) and routes
    all remaining valid docs into `iso_fhs`, recording every `hash8` in `seen_hashes`.
    """
    proc = subprocess.Popen(["zstd", "-dc", str(zst_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    tok_docs = tok_bytes = 0
    iso_docs = iso_bytes = 0
    blocked_hits = dup_hits = bad_tail_lines = 0
    n_tok = len(tok_fhs)
    n_iso = len(iso_fhs)

    for raw_ln in proc.stdout:
        try:
            ln = raw_ln.decode("utf-8")
            if not ln.strip():
                continue
            seg = json.loads(ln)
        except (UnicodeDecodeError, json.JSONDecodeError):
            bad_tail_lines += 1
            break
        if not isinstance(seg, str):
            bad_tail_lines += 1
            continue
        sb = seg.encode("utf-8")
        h = hash8(sb)
        if h in blocked_hashes or hash8(seg.strip().encode("utf-8")) in blocked_hashes:
            blocked_hits += 1
            continue
        if h in seen_hashes:
            dup_hits += 1
            continue
        seen_hashes.add(h)
        nb = len(sb)
        if not ln.endswith("\n"):
            ln = ln + "\n"
        if tok_bytes < tok_target:
            tok_fhs[rng.randrange(n_tok)].write(ln)
            tok_docs += 1
            tok_bytes += nb
        else:
            iso_fhs[rng.randrange(n_iso)].write(ln)
            iso_docs += 1
            iso_bytes += nb

    # Drain/close cleanly if we stopped on a truncated final line
    proc.stdout.close()
    if proc.poll() is None:
        proc.terminate()
    rc = proc.wait()
    err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    tot_b = tok_bytes + iso_bytes
    if rc != 0:
        if tot_b < min_expected_bytes:
            raise RuntimeError(
                f"Truncated recovery on {zst_path} only yielded {tot_b/1e9:.3f} GB "
                f"(< min {min_expected_bytes/1e9:.3f} GB); rc={rc}, stderr={err.strip()}"
            )
        print(
            f"  [recover-spark] zstd stopped at truncation cleanly (rc={rc}): {err.strip()[:160]}",
            flush=True,
        )
    return {
        "name": "spark_partial_recovered",
        "tok_docs": tok_docs,
        "tok_bytes": tok_bytes,
        "iso_docs": iso_docs,
        "iso_bytes": iso_bytes,
        "blocked_hits": blocked_hits,
        "dup_hits": dup_hits,
        "bad_tail_lines": bad_tail_lines,
        "zstd_rc": rc,
    }


def stream_zst_topup(
    name: str,
    zst_paths: list[Path],
    *,
    iso_target: int,
    over_target: int,
    iso_fhs: list,
    over_fhs: list,
    seen_hashes: set[bytes],
    blocked_hashes: set[bytes],
    rng: random.Random,
) -> dict:
    """Stream clean JSONL docs from existing Hopper zstd pools to top up missing iso/over bytes."""
    acc_iso = acc_over = 0
    cnt_iso = cnt_over = 0
    dup_hits = blocked_hits = 0
    n_iso = len(iso_fhs)
    n_over = len(over_fhs)

    for zp in zst_paths:
        if acc_iso >= iso_target and acc_over >= over_target:
            break
        if not zp.exists():
            continue
        proc = subprocess.Popen(["zstd", "-dc", str(zp)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        early_stop = False
        for raw_ln in proc.stdout:
            if acc_iso >= iso_target and acc_over >= over_target:
                early_stop = True
                break
            ln = raw_ln.decode("utf-8")
            if not ln.strip():
                continue
            seg = json.loads(ln)
            if not isinstance(seg, str):
                continue
            sb = seg.encode("utf-8")
            h = hash8(sb)
            if h in blocked_hashes or hash8(seg.strip().encode("utf-8")) in blocked_hashes:
                blocked_hits += 1
                continue
            if h in seen_hashes:
                dup_hits += 1
                continue
            seen_hashes.add(h)
            nb = len(sb)
            if not ln.endswith("\n"):
                ln = ln + "\n"
            if acc_iso < iso_target:
                iso_fhs[rng.randrange(n_iso)].write(ln)
                acc_iso += nb
                cnt_iso += 1
            elif acc_over < over_target:
                over_fhs[rng.randrange(n_over)].write(ln)
                acc_over += nb
                cnt_over += 1
        proc.stdout.close()
        if early_stop:
            proc.terminate()
        rc = proc.wait()
        if not early_stop and rc != 0:
            err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            raise RuntimeError(f"zstd -dc failed (rc={rc}) on {zp}: {err}")

    return {
        "name": name,
        "tok_bytes": 0,
        "val_bytes": 0,
        "iso_bytes": acc_iso,
        "over_bytes": acc_over,
        "docs": [0, 0, cnt_iso, cnt_over],
        "dup_hits": dup_hits,
        "blocked_hits": blocked_hits,
        "shortfall_iso_mb": round(max(0, iso_target - acc_iso) / 1e6, 2),
        "shortfall_over_mb": round(max(0, over_target - acc_over) / 1e6, 2),
    }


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
    ap.add_argument(
        "--recover-partial-spark",
        action="store_true",
        help="Recover valid docs from a partial spark_iso.jsonl.zst and top up the missing ~15% strictly on Hopper.",
    )
    ap.add_argument("--hopper-sven-dir", default=str(HOPPER_SVEN_280M_DIR))
    ap.add_argument("--hopper-finemath-glob", default=HOPPER_FINEMATH_TOPUP_GLOB)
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
    blocked_hashes = load_blocked_val_hashes(Path(args.locked_val_dir))
    print(f"[merge-10b-hopper] Loaded {len(blocked_hashes):,} locked val blocklist hashes", flush=True)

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
    val_math_fm_recovered: list[str] = []
    val_math_nemo: list[str] = []
    hopper_stats: list[dict] = []
    recovery_info: dict | None = None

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
        # 1. Stream Spark SV+EN+Nordic+DE+FineMath bundle into shared global shuffle buckets
        if args.recover_partial_spark:
            print(f"[merge-10b-hopper] RECOVERING partial Spark bundle from {sb_dir / 'spark_iso.jsonl.zst'}...", flush=True)
            spark_tok_target = int(round(128.4 * MB * sc))
            spark_iso_target = int(round(43.079 * GB * sc))
            spark_over_target = int(round(3.447 * GB * sc))
            min_rec = int(round(30.0 * GB * sc)) if sc >= 0.5 else 0
            rec = recover_partial_spark_zst(
                sb_dir / "spark_iso.jsonl.zst",
                tok_target=spark_tok_target,
                tok_fhs=tok_fhs,
                iso_fhs=iso_fhs,
                seen_hashes=seen_hashes,
                blocked_hashes=blocked_hashes,
                rng=rng,
                min_expected_bytes=min_rec,
            )
            recovery_info = rec
            sb_tok_docs, sb_tok_b = rec["tok_docs"], rec["tok_bytes"]
            sb_iso_docs, sb_iso_b = rec["iso_docs"], rec["iso_bytes"]
            sb_over_docs, sb_over_b = 0, 0
            print(
                f"  Spark recovered: iso={sb_iso_docs:,} ({sb_iso_b/1e9:.3f} GB), "
                f"tok={sb_tok_docs:,} ({sb_tok_b/1e6:.1f} MB), "
                f"blocked={rec['blocked_hits']}, dups={rec['dup_hits']}, tail_trunc={rec['bad_tail_lines']}",
                flush=True,
            )

            miss_iso = max(0, spark_iso_target - sb_iso_b)
            miss_over = spark_over_target
            print(
                f"[merge-10b-hopper] Topping up missing Spark tail on Hopper: "
                f"miss_iso={miss_iso/1e9:.3f} GB, miss_over={miss_over/1e9:.3f} GB",
                flush=True,
            )

            # 1a. SV+EN top-up (80.0% of missing Spark bytes): first recover exact unseen SV+EN from nltok_280m_128k
            sven_iso_t = int(round(miss_iso * 0.800))
            sven_over_t = int(round(miss_over * 0.800))
            sven_dir = Path(args.hopper_sven_dir)
            st_sven = stream_zst_topup(
                "topup_sven_280m_pool",
                [sven_dir / "raw_iso_22gb.jsonl.zst", sven_dir / "raw_over_4p4gb.jsonl.zst"],
                iso_target=sven_iso_t,
                over_target=sven_over_t,
                iso_fhs=iso_fhs,
                over_fhs=over_fhs,
                seen_hashes=seen_hashes,
                blocked_hashes=blocked_hashes,
                rng=rng,
            )
            hopper_stats.append(st_sven)
            print(
                f"  [{st_sven['name']:24s}] iso={st_sven['iso_bytes']/1e9:5.3f}/{sven_iso_t/1e9:5.3f} GB, "
                f"over={st_sven['over_bytes']/1e9:5.3f}/{sven_over_t/1e9:5.3f} GB (dups={st_sven['dup_hits']:,})",
                flush=True,
            )
            rem_sven_iso = max(0, sven_iso_t - st_sven["iso_bytes"])
            rem_sven_over = max(0, sven_over_t - st_sven["over_bytes"])
            if rem_sven_iso > 0 or rem_sven_over > 0:
                for lg_tag, lg_dir in (("topup_sv_finepdfs", "swe_Latn"), ("topup_en_finepdfs", "eng_Latn")):
                    st_lg = stream_hopper_parquet(
                        lg_tag,
                        sorted(glob.glob(str(FINEPDFS_ROOT / lg_dir / "train" / "*.parquet"))),
                        text_col="text",
                        quality_col=None,
                        quality_passes=(None,),
                        tok_target=0,
                        val_target=0,
                        iso_target=rem_sven_iso // 2,
                        over_target=rem_sven_over // 2,
                        tok_fhs=tok_fhs,
                        val_out=[],
                        iso_fhs=iso_fhs,
                        over_fhs=over_fhs,
                        seen_hashes=seen_hashes,
                        blocked_hashes=blocked_hashes,
                        rng=rng,
                    )
                    hopper_stats.append(st_lg)
                    print(
                        f"  [{st_lg['name']:24s}] iso={st_lg['iso_bytes']/1e9:5.3f} GB, "
                        f"over={st_lg['over_bytes']/1e9:5.3f} GB",
                        flush=True,
                    )

            # 1b. Nordic+DE top-up (17.8% of missing Spark bytes: DA 10.0% + DE 7.8% from Hopper local FinePDFs)
            for lg_tag, lg_dir, frac in (
                ("topup_da_finepdfs", "dan_Latn", 0.100),
                ("topup_de_finepdfs", "deu_Latn", 0.078),
            ):
                st_nd = stream_hopper_parquet(
                    lg_tag,
                    sorted(glob.glob(str(FINEPDFS_ROOT / lg_dir / "train" / "*.parquet"))),
                    text_col="text",
                    quality_col=None,
                    quality_passes=(None,),
                    tok_target=0,
                    val_target=0,
                    iso_target=int(round(miss_iso * frac)),
                    over_target=int(round(miss_over * frac)),
                    tok_fhs=tok_fhs,
                    val_out=[],
                    iso_fhs=iso_fhs,
                    over_fhs=over_fhs,
                    seen_hashes=seen_hashes,
                    blocked_hashes=blocked_hashes,
                    rng=rng,
                )
                hopper_stats.append(st_nd)
                print(
                    f"  [{st_nd['name']:24s}] iso={st_nd['iso_bytes']/1e9:5.3f} GB, "
                    f"over={st_nd['over_bytes']/1e9:5.3f} GB",
                    flush=True,
                )

            # 1c. FineMath-4plus top-up (2.2% of missing Spark bytes + 4.0 MB val_math_finemath from disjoint shard 00002)
            fm_val_t = int(round(4.0 * MB * (1.0 if sc >= 0.1 else min(1.0, sc * 20.0))))
            st_fm = stream_hopper_parquet(
                "topup_math_finemath4p",
                sorted(glob.glob(args.hopper_finemath_glob)),
                text_col="text",
                quality_col=None,
                quality_passes=(None,),
                tok_target=0,
                val_target=0 if (sb_dir / "val_math_finemath.json").exists() else fm_val_t,
                iso_target=int(round(miss_iso * 0.022)),
                over_target=int(round(miss_over * 0.022)),
                tok_fhs=tok_fhs,
                val_out=val_math_fm_recovered,
                iso_fhs=iso_fhs,
                over_fhs=over_fhs,
                seen_hashes=seen_hashes,
                blocked_hashes=blocked_hashes,
                rng=rng,
            )
            hopper_stats.append(st_fm)
            print(
                f"  [{st_fm['name']:24s}] iso={st_fm['iso_bytes']/1e9:5.3f} GB, "
                f"over={st_fm['over_bytes']/1e9:5.3f} GB, val={st_fm['val_bytes']/1e6:4.2f} MB",
                flush=True,
            )
        else:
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
                blocked_hashes=blocked_hashes,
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
            blocked_hashes=blocked_hashes,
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
                blocked_hashes=blocked_hashes,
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
    val_fm_path = sb_dir / "val_math_finemath.json"
    if val_fm_path.exists():
        val_math_fm = json.loads(val_fm_path.read_text(encoding="utf-8"))
    else:
        val_math_fm = val_math_fm_recovered
    assert len(val_math_fm) > 0, "Missing val_math_finemath docs!"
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
    spark_manifest_path = sb_dir / "spark_manifest.json"
    manifest = {
        "stage": "merged_0p5b_10b_raw",
        "seed": args.seed,
        "scale": sc,
        "recover_partial_spark": bool(args.recover_partial_spark),
        "recovery_info": recovery_info,
        "totals_utf8_bytes": {"tok": tot_tok_b, "iso": tot_iso_b, "over": tot_over_b},
        "spark_bundle_manifest": (
            json.loads(spark_manifest_path.read_text(encoding="utf-8")) if spark_manifest_path.exists() else None
        ),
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
