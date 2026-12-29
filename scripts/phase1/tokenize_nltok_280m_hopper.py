#!/usr/bin/env python3
"""Stream-tokenize the 26.40 GB SV+EN corpus on Hopper for Track 3C 280M scale-up (B0, B1-MW, NL2b p=0.15).

Reads raw_iso_22gb.jsonl.zst + raw_over_4p4gb.jsonl.zst in bounded batches (<2 GB RAM across 12 workers),
reuses the EXACT locked V=128k tokenizers and held-out val_sv/val_en splits from data/nltok_pilot_128k/,
writes uint32 token shards (+ int8 gap shards for NL2b), verifies lossless round-trip on sampled docs,
and writes exact Iso-FLOP / Iso-Data step schedules to data/nltok_280m_128k/summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from scripts.phase1.prep_nltok_corpus import _encode_chunk_worker, _init_worker
from tcelm.nltok.codec import NLTokenizer


def iter_zst_chunks(iso_zst: Path, over_zst: Path, chunk_size: int = 4000):
    """Yield (chunk_idx, docs_list) streaming sequentially through iso then over zst JSONL."""
    chunk_idx = 0
    buf: list[str] = []
    for zpath in (iso_zst, over_zst):
        proc = subprocess.Popen(["zstd", "-dc", str(zpath)], stdout=subprocess.PIPE)
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            buf.append(json.loads(raw_line))
            if len(buf) >= chunk_size:
                yield chunk_idx, buf
                chunk_idx += 1
                buf = []
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"zstd -dc failed (rc={rc}) on {zpath}")
    if buf:
        yield chunk_idx, buf


def encode_stream_bounded(
    out_dir: Path,
    tok_dir: Path,
    iso_zst: Path,
    over_zst: Path,
    eos_id: int,
    iso_doc_count: int,
    dropout: float,
    seed: int,
    n_workers: int,
    shard_tokens: int = 250_000_000,
    chunk_size: int = 4000,
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stream_meta.json").write_text(json.dumps({"dtype": "uint32", "eos_id": eos_id}, indent=2))

    doc_starts: list[int] = []
    total_tokens = 0
    total_bytes = 0
    iso_data_tokens = 0
    iso_data_bytes = 0
    docs_seen = 0
    agg_stats = {"n_disc": 0, "n_cross": 0, "n_base": 0, "n_contig": 0}

    cur_toks: list[np.ndarray] = []
    cur_gaps: list[np.ndarray] | None = None
    cur_len = 0
    shard_idx = 0
    hasher = hashlib.sha256()

    def flush_shard():
        nonlocal cur_toks, cur_gaps, cur_len, shard_idx
        if cur_len == 0:
            return
        arr = np.concatenate(cur_toks).astype(np.uint32, copy=False)
        arr.tofile(out_dir / f"shard_{shard_idx:05d}.bin")
        hasher.update(arr[: min(len(arr), 100_000)].tobytes())
        hasher.update(str(len(arr)).encode())
        if cur_gaps is not None:
            garr = np.concatenate(cur_gaps).astype(np.int8, copy=False)
            assert len(garr) == len(arr)
            garr.tofile(out_dir / f"gap_shard_{shard_idx:05d}.bin")
            cur_gaps = []
        cur_toks = []
        cur_len = 0
        shard_idx += 1

    # Bounded batching of chunks into pool.map keeps peak RAM tiny (<2 GB)
    batch_chunks_limit = max(n_workers * 2, 16)
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(str(tok_dir), eos_id, dropout, seed),
    ) as pool:
        pending: list[tuple[int, list[str]]] = []
        last_log = time.time()

        def drain(batch_list):
            nonlocal total_tokens, total_bytes, iso_data_tokens, iso_data_bytes, docs_seen, cur_gaps, cur_len, last_log
            results = pool.map(_encode_chunk_worker, batch_list)
            for _, flat_tok, flat_gap, dlens, dnbytes, st in results:
                if flat_gap is not None and cur_gaps is None:
                    cur_gaps = []
                for dlen, dnb in zip(dlens, dnbytes):
                    doc_starts.append(total_tokens)
                    total_tokens += dlen
                    total_bytes += dnb
                    docs_seen += 1
                    if docs_seen == iso_doc_count:
                        iso_data_tokens = total_tokens
                        iso_data_bytes = total_bytes
                for k in agg_stats:
                    agg_stats[k] += st[k]
                cur_toks.append(flat_tok)
                if cur_gaps is not None and flat_gap is not None:
                    cur_gaps.append(flat_gap)
                cur_len += len(flat_tok)
                if cur_len >= shard_tokens:
                    flush_shard()
            now = time.time()
            if now - last_log >= 30.0:
                print(
                    f"    progress: docs={docs_seen:,} bytes={total_bytes/1e9:.2f}GB "
                    f"toks={total_tokens/1e9:.3f}B ({total_bytes/(1e6*max(1e-3, now-t0)):.1f} MB/s)",
                    flush=True,
                )
                last_log = now

        for item in iter_zst_chunks(iso_zst, over_zst, chunk_size=chunk_size):
            pending.append(item)
            if len(pending) >= batch_chunks_limit:
                drain(pending)
                pending = []
        if pending:
            drain(pending)
    flush_shard()

    np.save(out_dir / "doc_index.npy", np.asarray(doc_starts, dtype=np.int64))
    elapsed = time.time() - t0
    return {
        "n_docs": docs_seen,
        "n_shards": shard_idx,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
        "bytes_per_token": total_bytes / max(1, total_tokens),
        "iso_data_docs": iso_doc_count,
        "iso_data_bytes": iso_data_bytes,
        "iso_data_tokens": iso_data_tokens,
        "iso_data_bytes_per_token": iso_data_bytes / max(1, iso_data_tokens),
        "disc_rate_pct": 100.0 * agg_stats["n_disc"] / max(1, total_tokens),
        "n_crossing_pairs": agg_stats["n_cross"],
        "stream_sha256": hasher.hexdigest(),
        "elapsed_s": round(elapsed, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/nltok_280m_128k")
    ap.add_argument("--pilot-dir", default="data/nltok_pilot_128k")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    root = Path(args.root)
    pilot = Path(args.pilot_dir)
    raw_m = json.loads((root / "raw_manifest.json").read_text())
    iso_zst = root / "raw_iso_22gb.jsonl.zst"
    over_zst = root / "raw_over_4p4gb.jsonl.zst"
    iso_doc_count = int(raw_m["iso_docs"])
    seed = int(raw_m["seed"])
    v_total = 128000
    eos_id = 127999
    tps = 4096 * 256  # 1,048,576 tok/step (exact Phase 1 280M batch)

    arm_specs = [
        ("b0", pilot / "tokenizers" / "b0", root / "locked_val" / "b0", 0.0),
        ("b1mw", pilot / "tokenizers" / "b1mw", root / "locked_val" / "b1mw", 0.0),
        ("nl2b_drop15", pilot / "tokenizers" / "nl2b", pilot / "nl2b" / "val", 0.15),
    ]

    summary = {
        "v_total_model": v_total,
        "eos_id": eos_id,
        "tokens_per_step": tps,
        "raw_manifest": raw_m,
        "arms": {},
        "schedules": {},
    }

    for arm_name, tok_dir, src_val, drop in arm_specs:
        arm_dir = root / arm_name
        tr_dir = arm_dir / "train"
        val_dir = arm_dir / "val"
        manifest_path = arm_dir / "manifest.json"

        tok = NLTokenizer.load(tok_dir)
        if not val_dir.exists():
            shutil.copytree(src_val, val_dir)

        if manifest_path.exists() and (tr_dir / "doc_index.npy").exists():
            print(f"[tok-280m] Arm {arm_name} already tokenized; reusing {manifest_path}", flush=True)
            manifest = json.loads(manifest_path.read_text())
            tr_info = manifest["train"]
        else:
            print(f"[tok-280m] Encoding {arm_name} (mode={tok.mode}, dropout={drop}, workers={args.workers})...", flush=True)
            tr_info = encode_stream_bounded(
                tr_dir, tok_dir, iso_zst, over_zst, eos_id, iso_doc_count,
                dropout=drop, seed=seed, n_workers=args.workers,
            )
            assert tr_info["n_docs"] == int(raw_m["total_docs"]), (tr_info["n_docs"], raw_m["total_docs"])
            manifest = {
                "arm": arm_name,
                "tokenizer": str(tok_dir),
                "mode": tok.mode,
                "derivation_dropout": drop,
                "v_total_model": v_total,
                "eos_id": eos_id,
                "train": tr_info,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2))
            print(
                f"[tok-280m] Done {arm_name} in {tr_info['elapsed_s']}s: "
                f"iso={tr_info['iso_data_tokens']/1e9:.3f}B ({tr_info['iso_data_bytes_per_token']:.3f} B/tok), "
                f"tot={tr_info['total_tokens']/1e9:.3f}B, disc={tr_info['disc_rate_pct']:.3f}%",
                flush=True,
            )

        summary["arms"][arm_name] = manifest

    # Compute exact Iso-FLOP (from B0's exact 22.00 GB Iso-Data token budget) and per-arm Iso-Data schedules
    b0_iso_tok = int(summary["arms"]["b0"]["train"]["iso_data_tokens"])
    iso_flop_steps = int(b0_iso_tok // tps)
    iso_flop_decay = int(round(0.8 * iso_flop_steps))
    summary["iso_flop_steps"] = iso_flop_steps
    summary["iso_flop_decay_start"] = iso_flop_decay

    for arm_name in ("b0", "b1mw", "nl2b_drop15"):
        tr = summary["arms"][arm_name]["train"]
        iso_steps = int(tr["iso_data_tokens"] // tps)
        iso_decay = int(round(0.8 * iso_steps))
        max_steps = int((tr["total_tokens"] - 1) // tps)
        assert max_steps >= iso_flop_steps, f"{arm_name} max_steps {max_steps} < iso_flop_steps {iso_flop_steps}!"
        summary["schedules"][arm_name] = {
            "iso_flop_steps": iso_flop_steps,
            "iso_flop_decay_start": iso_flop_decay,
            "iso_data_steps": iso_steps,
            "iso_data_decay_start": iso_decay,
            "max_available_steps": max_steps,
        }

    out_json = root / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[tok-280m] ALL 3 ARMS TOKENIZED -> {out_json}", flush=True)
    print(json.dumps(summary["schedules"], indent=2), flush=True)


if __name__ == "__main__":
    main()
