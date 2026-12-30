#!/usr/bin/env python3
"""Prepare V=32,768 (32k) SV+EN tokenizers and 10.50 GB packed training/val streams on Hopper
for the 8-arm 110M factorial ({B1, Loop v4, Dyn v3, FM v3} x {B1-MW, v32k_nl2b_u_v16k p=0.05}).

Strict zero-leakage partitioning reusing Hopper's already-deduplicated SV+EN zst archives:
  - Tokenizer training (80.0 MB): first 80 MB from data/nltok_280m_128k/raw_over_4p4gb.jsonl.zst
    (disjoint from BOTH raw_iso_22gb.jsonl.zst AND locked val_sv/val_en!).
  - LM training stream (10.00 GB Iso-Data + 0.50 GB buffer = 10.50 GB total): first 10.50 GB from
    data/nltok_280m_128k/raw_iso_22gb.jsonl.zst (~2.05B tok Iso-Data, ~1,955 steps @ 1.048M tok/step).
  - Held-out val: exact locked val_sv (8.02 MB) + val_en (8.00 MB) from data/nltok_pilot_128k/raw_val/.

Exact tokenizer specs (matching reports/phase1_local/nltok_elastic_cpu_sweep.md):
  1. b1mw        : v32k_b1mw_late  (mode="B1-MW", v_total=32767, W=4, onset="late", stage2_rounds=24)
  2. nl2b_u_v16k : v32k_nl2b_u_v16k (mode="NL2b", v_total=32767, W=4, disc_policy="joint_elastic",
                   v_base_override=16384, allow_d0=True, min_split_frac=0.05, min_pmi=0.0,
                   ban_punct_pairs=True, scope_mode="punct_clause", stage2_rounds=32)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import subprocess
import time
from pathlib import Path

import numpy as np

from scripts.phase1.prep_nltok_corpus import _encode_chunk_worker, _init_worker, write_val_stream
from tcelm.nltok.codec import NLTokenizer, train_nl_tokenizer


def read_zst_docs_by_bytes(zpath: Path, target_bytes: int) -> tuple[list[str], int]:
    """Stream JSONL docs from a zstd archive until reaching >= target_bytes raw UTF-8."""
    docs: list[str] = []
    acc = 0
    proc = subprocess.Popen(["zstd", "-dc", str(zpath)], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        s = json.loads(raw_line)
        docs.append(s)
        acc += len(s.encode("utf-8"))
        if acc >= target_bytes:
            break
    proc.stdout.close()
    proc.terminate()
    proc.wait()
    if acc < target_bytes:
        raise RuntimeError(f"Only got {acc} < {target_bytes} bytes from {zpath}")
    return docs, acc


def iter_zst_chunks_bounded(zpath: Path, max_bytes: int, chunk_size: int = 4000):
    """Yield (chunk_idx, docs_list) from zstd JSONL up to max_bytes raw UTF-8."""
    chunk_idx = 0
    buf: list[str] = []
    acc = 0
    proc = subprocess.Popen(["zstd", "-dc", str(zpath)], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        s = json.loads(raw_line)
        buf.append(s)
        acc += len(s.encode("utf-8"))
        if len(buf) >= chunk_size:
            yield chunk_idx, buf
            chunk_idx += 1
            buf = []
        if acc >= max_bytes:
            break
    proc.stdout.close()
    proc.terminate()
    proc.wait()
    if buf:
        yield chunk_idx, buf


def encode_stream_from_zst(
    out_dir: Path,
    tok_dir: Path,
    src_zst: Path,
    eos_id: int,
    iso_target_bytes: int,
    total_target_bytes: int,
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
    iso_data_docs = 0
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
            nonlocal total_tokens, total_bytes, iso_data_tokens, iso_data_bytes, iso_data_docs
            nonlocal docs_seen, cur_gaps, cur_len, last_log
            results = pool.map(_encode_chunk_worker, batch_list)
            for _, flat_tok, flat_gap, dlens, dnbytes, st in results:
                if flat_gap is not None and cur_gaps is None:
                    cur_gaps = []
                for dlen, dnb in zip(dlens, dnbytes):
                    doc_starts.append(total_tokens)
                    total_tokens += dlen
                    total_bytes += dnb
                    docs_seen += 1
                    if iso_data_docs == 0 and total_bytes >= iso_target_bytes:
                        iso_data_docs = docs_seen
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
            if now - last_log >= 20.0:
                print(
                    f"    progress: docs={docs_seen:,} bytes={total_bytes/1e9:.2f}GB "
                    f"toks={total_tokens/1e9:.3f}B ({total_bytes/(1e6*max(1e-3, now-t0)):.1f} MB/s)",
                    flush=True,
                )
                last_log = now

        for item in iter_zst_chunks_bounded(src_zst, total_target_bytes, chunk_size=chunk_size):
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
        "iso_data_docs": iso_data_docs,
        "iso_data_bytes": iso_data_bytes,
        "iso_data_tokens": iso_data_tokens,
        "iso_data_bytes_per_token": iso_data_bytes / max(1, iso_data_tokens),
        "disc_rate_pct": 100.0 * agg_stats["n_disc"] / max(1, total_tokens),
        "n_crossing_pairs": agg_stats["n_cross"],
        "stream_sha256": hasher.hexdigest(),
        "elapsed_s": round(elapsed, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/nltok_110m_32k")
    ap.add_argument("--raw-280m-dir", default="data/nltok_280m_128k")
    ap.add_argument("--raw-val-dir", default="data/nltok_pilot_128k/raw_val")
    ap.add_argument("--tok-train-mb", type=float, default=80.0)
    ap.add_argument("--iso-gb", type=float, default=10.0)
    ap.add_argument("--total-gb", type=float, default=10.6)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_all = time.time()
    root = Path(args.root)
    raw_dir = Path(args.raw_280m_dir)
    val_raw_dir = Path(args.raw_val_dir)
    tok_root = root / "tokenizers"
    tok_root.mkdir(parents=True, exist_ok=True)

    iso_zst = raw_dir / "raw_iso_22gb.jsonl.zst"
    over_zst = raw_dir / "raw_over_4p4gb.jsonl.zst"
    val_sv: list[str] = json.loads((val_raw_dir / "val_sv.json").read_text(encoding="utf-8"))
    val_en: list[str] = json.loads((val_raw_dir / "val_en.json").read_text(encoding="utf-8"))

    v_model = 32768
    v_tok = 32767
    eos_id = 32767
    tps = 4096 * 256  # 1,048,576 tok/step

    # 1. Train both 32k tokenizers on disjoint 80 MB from raw_over_4p4gb.jsonl.zst (0 overlap with train & val!)
    b1mw_dir = tok_root / "b1mw"
    nl2bu_dir = tok_root / "nl2b_u_v16k"

    if not (b1mw_dir / "nltok.json").exists() or not (nl2bu_dir / "nltok.json").exists():
        print(f"[prep-32k] Reading {args.tok_train_mb:.1f} MB disjoint tokenizer train docs from {over_zst}...", flush=True)
        tok_docs, tok_bytes = read_zst_docs_by_bytes(over_zst, int(args.tok_train_mb * 1_000_000))
        print(f"[prep-32k] Loaded {len(tok_docs):,} docs ({tok_bytes / 1e6:.2f} MB)", flush=True)

        if not (b1mw_dir / "nltok.json").exists():
            t0 = time.time()
            print("[prep-32k] Training b1mw (v32k_b1mw_late)...", flush=True)
            tok_b1 = train_nl_tokenizer(
                tok_docs, mode="B1-MW", v_total=v_tok, window_W=4, onset="late", stage2_rounds=24
            )
            tok_b1.save(b1mw_dir)
            print(f"[prep-32k] Saved b1mw -> {b1mw_dir} (V={tok_b1.actual_vocab_size:,}, {time.time() - t0:.1f}s)", flush=True)

        if not (nl2bu_dir / "nltok.json").exists():
            t0 = time.time()
            print("[prep-32k] Training nl2b_u_v16k (v32k_nl2b_u_v16k, allow_d0=True)...", flush=True)
            tok_nl = train_nl_tokenizer(
                tok_docs,
                mode="NL2b",
                v_total=v_tok,
                window_W=4,
                disc_policy="joint_elastic",
                v_base_override=16384,
                allow_d0=True,
                min_split_frac=0.05,
                min_pmi=0.0,
                ban_punct_pairs=True,
                scope_mode="punct_clause",
                stage2_rounds=32,
            )
            tok_nl.save(nl2bu_dir)
            print(
                f"[prep-32k] Saved nl2b_u_v16k -> {nl2bu_dir} "
                f"(V={tok_nl.actual_vocab_size:,}, base={tok_nl.v_base:,}, c={len(tok_nl.contig_merges):,}, "
                f"el={len(tok_nl.disc_rules):,}, {time.time() - t0:.1f}s)",
                flush=True,
            )
    else:
        print("[prep-32k] Reusing existing 32k tokenizers.", flush=True)

    # 2. Tokenize exact locked val_sv/val_en (100% roundtrip verified) + 10.60 GB train streams
    arm_specs = [
        ("b1mw", b1mw_dir, 0.0),
        ("nl2b_u_v16k_p05", nl2bu_dir, 0.05),
    ]
    iso_bytes = int(args.iso_gb * 1_000_000_000)
    tot_bytes = int(args.total_gb * 1_000_000_000)

    summary: dict = {
        "v_total_model": v_model,
        "eos_id": eos_id,
        "tokens_per_step": tps,
        "iso_target_gb": args.iso_gb,
        "total_target_gb": args.total_gb,
        "arms": {},
        "schedules": {},
    }

    for arm_name, tok_dir, drop in arm_specs:
        arm_dir = root / arm_name
        tr_dir = arm_dir / "train"
        val_dir = arm_dir / "val"
        manifest_path = arm_dir / "manifest.json"
        tok = NLTokenizer.load(tok_dir)

        if manifest_path.exists() and (tr_dir / "doc_index.npy").exists() and (val_dir / "val_sv.bin").exists():
            print(f"[prep-32k] Arm {arm_name} already tokenized; reusing {manifest_path}", flush=True)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            print(f"[prep-32k] Encoding locked val_sv & val_en for {arm_name} (canonical, 100% roundtrip verify)...", flush=True)
            v_sv = write_val_stream(val_dir, "val_sv", tok, val_sv, eos_id=eos_id, verify_roundtrip=True)
            v_en = write_val_stream(val_dir, "val_en", tok, val_en, eos_id=eos_id, verify_roundtrip=True)
            print(
                f"  val_sv: {v_sv['bytes_per_token']:.3f} B/tok (disc={v_sv['disc_rate_pct']:.2f}%) | "
                f"val_en: {v_en['bytes_per_token']:.3f} B/tok (disc={v_en['disc_rate_pct']:.2f}%)",
                flush=True,
            )

            print(f"[prep-32k] Encoding {args.total_gb:.2f} GB train stream for {arm_name} (dropout={drop}, workers={args.workers})...", flush=True)
            tr_info = encode_stream_from_zst(
                tr_dir, tok_dir, iso_zst, eos_id=eos_id,
                iso_target_bytes=iso_bytes, total_target_bytes=tot_bytes,
                dropout=drop, seed=args.seed, n_workers=args.workers,
            )
            manifest = {
                "arm": arm_name,
                "tokenizer": str(tok_dir),
                "mode": tok.mode,
                "derivation_dropout": drop,
                "v_total_model": v_model,
                "eos_id": eos_id,
                "train": tr_info,
                "val": {"val_sv": v_sv, "val_en": v_en},
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(
                f"[prep-32k] Done {arm_name} in {tr_info['elapsed_s']}s: "
                f"iso={tr_info['iso_data_tokens']/1e9:.3f}B ({tr_info['iso_data_bytes_per_token']:.3f} B/tok, "
                f"{tr_info['iso_data_docs']:,} docs), tot={tr_info['total_tokens']/1e9:.3f}B, disc={tr_info['disc_rate_pct']:.2f}%",
                flush=True,
            )
        summary["arms"][arm_name] = manifest

    # Verify exact same doc count & bytes in both arms!
    assert summary["arms"]["b1mw"]["train"]["iso_data_docs"] == summary["arms"]["nl2b_u_v16k_p05"]["train"]["iso_data_docs"]

    # Exact Iso-FLOP steps = max(iso_data_steps across arms), so every arm trains for the exact same token count
    # AND each arm with fewer iso_data tokens gets a matched 20% Iso-Data decay branch!
    b1_iso_steps = int(summary["arms"]["b1mw"]["train"]["iso_data_tokens"] // tps)
    nl_iso_steps = int(summary["arms"]["nl2b_u_v16k_p05"]["train"]["iso_data_tokens"] // tps)
    iso_flop_steps = max(b1_iso_steps, nl_iso_steps)
    iso_flop_decay = int(round(0.8 * iso_flop_steps))
    summary["iso_flop_steps"] = iso_flop_steps
    summary["iso_flop_decay_start"] = iso_flop_decay

    for arm_name in ("b1mw", "nl2b_u_v16k_p05"):
        tr = summary["arms"][arm_name]["train"]
        iso_steps = int(tr["iso_data_tokens"] // tps)
        iso_decay = int(round(0.8 * iso_steps))
        max_steps = int((tr["total_tokens"] - 1) // tps)
        assert max_steps >= iso_flop_steps, f"{arm_name} max_steps={max_steps} < iso_flop_steps={iso_flop_steps}"
        summary["schedules"][arm_name] = {
            "iso_flop_steps": iso_flop_steps,
            "iso_flop_decay_start": iso_flop_decay,
            "iso_data_steps": iso_steps,
            "iso_data_decay_start": iso_decay,
            "max_available_steps": max_steps,
        }

    out_json = root / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[prep-32k] ALL DONE in {time.time() - t_all:.1f}s -> {out_json}", flush=True)
    print(json.dumps(summary["schedules"], indent=2), flush=True)


if __name__ == "__main__":
    main()
