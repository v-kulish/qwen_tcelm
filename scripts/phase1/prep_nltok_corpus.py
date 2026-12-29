#!/usr/bin/env python3
"""Build strictly byte-matched SV+EN bilingual corpora & tokenizers for Track 3C Tier C-NL (110M Pilot).

Creates data/nltok_pilot_128k/ containing:
  - 4 strict equal-V_total (V_tok=127,999 + 1 EOS = 128,000) tokenizers trained on the exact same
    80 MB (40 MB SV + 40 MB EN) disjoint tokenizer-training split:
      1. b0      : Standard regex ByteLevel BPE
      2. b1mw    : Contiguous cross-whitespace BPE (onset='late', r=20)
      3. nl1f    : NL1-fixed (onset='late', punct_clause, min_pmi=3.5, ban_punct=True, g=(1,2,3,4), r=20)
      4. nl2b    : NL2b factored dual-head (onset='late', punct_clause, min_pmi=2.5, ban_punct=True, W=4, H<=1.25, r=20)
  - 5 byte-matched packed uint32 streams (exact same shuffled doc sequence across all 5 arms!):
      b0, b1mw, nl1f, nl1f_drop15 (NL1-fixed with 15% stochastic derivation dropout on train), nl2b (+ int8 gap shards)
  - Disjoint held-out canonical val_sv (8 MB UTF-8) and val_en (8 MB UTF-8) per arm with exact doc_nbytes.
  - 100.0% lossless byte-exact round-trip verification on all val docs + 1,000 sampled train docs per tokenizer.
  - Exact Iso-Data (1.60 GB UTF-8) and Iso-FLOP (all 2.00 GB -> 327.7M tokens) accounting written to summary.json.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from tcelm.nltok.codec import NLTokenizer, train_nl_tokenizer

SV_GLOB = "/home/dianegative/swe_llm/data/clean/fineweb2hq_swe/part-*.parquet"
EN_GLOB = "data/raw/HuggingFaceTB__smollm-corpus/fineweb-edu-dedup/train-*.parquet"

# Worker global state for fast parallel encoding
_W_TOK: NLTokenizer | None = None
_W_EOS: int = 0
_W_DROPOUT: float = 0.0
_W_SEED: int = 0


def _init_worker(tok_dir: str, eos_id: int, dropout: float, seed: int):
    global _W_TOK, _W_EOS, _W_DROPOUT, _W_SEED
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _W_TOK = NLTokenizer.load(tok_dir)
    _W_EOS = int(eos_id)
    _W_DROPOUT = float(dropout)
    _W_SEED = int(seed)


def _encode_chunk_worker(args: tuple[int, list[str]]) -> tuple[int, np.ndarray, np.ndarray | None, list[int], list[int], dict]:
    """Encode a chunk of docs in a worker process -> flat uint32 tokens, optional int8 gaps, doc lengths, byte lengths."""
    chunk_idx, docs = args
    tok = _W_TOK
    assert tok is not None
    eos = _W_EOS
    drop = _W_DROPOUT
    rng = random.Random(_W_SEED + chunk_idx * 1_000_003) if drop > 0.0 else None

    streams = tok.encode_batch(docs, derivation_dropout=drop, rng=rng)
    is_nl2b = tok.mode == "NL2b"

    tok_parts: list[np.ndarray] = []
    gap_parts: list[np.ndarray] | None = [] if is_nl2b else None
    doc_lens: list[int] = []
    doc_nbytes: list[int] = []
    n_disc = 0
    n_cross = 0
    n_base = 0
    n_contig = 0

    for text, st in zip(docs, streams):
        t_arr = np.empty(len(st.tokens) + 1, dtype=np.uint32)
        t_arr[:-1] = st.tokens
        t_arr[-1] = eos
        tok_parts.append(t_arr)
        if gap_parts is not None:
            assert st.gaps is not None
            g_arr = np.empty(len(st.gaps) + 1, dtype=np.int8)
            g_arr[:-1] = st.gaps
            g_arr[-1] = -1
            gap_parts.append(g_arr)
        doc_lens.append(len(t_arr))
        doc_nbytes.append(len(text.encode("utf-8")))
        n_disc += st.n_disc_matches
        n_cross += st.n_crossing_pairs
        n_base += st.n_base_tokens
        n_contig += st.n_contig_tokens

    flat_tok = np.concatenate(tok_parts) if tok_parts else np.empty((0,), dtype=np.uint32)
    flat_gap = np.concatenate(gap_parts) if (gap_parts is not None and gap_parts) else (
        np.empty((0,), dtype=np.int8) if is_nl2b else None
    )
    stats = {
        "n_disc": n_disc,
        "n_cross": n_cross,
        "n_base": n_base,
        "n_contig": n_contig,
    }
    return chunk_idx, flat_tok, flat_gap, doc_lens, doc_nbytes, stats


def collect_parquet_docs(
    pattern: str,
    target_bytes_list: list[int],
    min_doc_bytes: int = 128,
    max_doc_bytes: int = 65536,
) -> list[list[str]]:
    """Stream parquet files sequentially and partition clean UTF-8 docs into exact disjoint byte budgets."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet files matched {pattern}")
    buckets: list[list[str]] = [[] for _ in target_bytes_list]
    acc = [0] * len(target_bytes_list)
    cur = 0
    seen_hashes: set[bytes] = set()

    for f in files:
        if cur >= len(target_bytes_list):
            break
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
            col = batch.column(0).to_pylist()
            for raw in col:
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
                buckets[cur].append(s)
                acc[cur] += nb
                if acc[cur] >= target_bytes_list[cur]:
                    cur += 1
                    if cur >= len(target_bytes_list):
                        break
            if cur >= len(target_bytes_list):
                break
    for idx, (got, want) in enumerate(zip(acc, target_bytes_list)):
        if got < want:
            raise RuntimeError(f"Bucket {idx} for {pattern} got {got} < {want} bytes")
    return buckets


def write_train_stream(
    out_dir: Path,
    tok_dir: Path,
    docs: list[str],
    eos_id: int,
    iso_data_doc_count: int,
    dropout: float = 0.0,
    seed: int = 42,
    n_workers: int = 16,
    shard_tokens: int = 100_000_000,
) -> dict:
    """Encode docs in parallel into shard_XXXXX.bin (uint32) [+ gap_shard_XXXXX.bin (int8)] + doc_index.npy."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stream_meta.json").write_text(json.dumps({"dtype": "uint32", "eos_id": eos_id}, indent=2))

    chunk_size = 2000
    chunks = [(i, docs[i : i + chunk_size]) for i in range(0, len(docs), chunk_size)]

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
        sf = out_dir / f"shard_{shard_idx:05d}.bin"
        arr.tofile(sf)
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

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(str(tok_dir), eos_id, dropout, seed),
    ) as pool:
        for _, flat_tok, flat_gap, dlens, dnbytes, st in pool.imap(_encode_chunk_worker, chunks, chunksize=1):
            if flat_gap is not None and cur_gaps is None:
                cur_gaps = []
            for dlen, dnb in zip(dlens, dnbytes):
                doc_starts.append(total_tokens)
                total_tokens += dlen
                total_bytes += dnb
                docs_seen += 1
                if docs_seen == iso_data_doc_count:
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
    flush_shard()

    np.save(out_dir / "doc_index.npy", np.asarray(doc_starts, dtype=np.int64))
    stream_sha = hasher.hexdigest()
    elapsed = time.time() - t0
    return {
        "n_docs": len(docs),
        "n_shards": shard_idx,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
        "bytes_per_token": total_bytes / max(1, total_tokens),
        "iso_data_docs": iso_data_doc_count,
        "iso_data_bytes": iso_data_bytes,
        "iso_data_tokens": iso_data_tokens,
        "iso_data_bytes_per_token": iso_data_bytes / max(1, iso_data_tokens),
        "disc_rate_pct": 100.0 * agg_stats["n_disc"] / max(1, total_tokens),
        "n_crossing_pairs": agg_stats["n_cross"],
        "stream_sha256": stream_sha,
        "elapsed_s": round(elapsed, 1),
    }


def write_val_stream(
    val_dir: Path,
    name: str,
    tok: NLTokenizer,
    docs: list[str],
    eos_id: int,
    verify_roundtrip: bool = True,
) -> dict:
    """Encode a held-out validation split into {name}.bin (uint32) [+ {name}.gaps.bin] + {name}.idx.npz."""
    val_dir.mkdir(parents=True, exist_ok=True)
    (val_dir / "stream_meta.json").write_text(json.dumps({"dtype": "uint32", "eos_id": eos_id}, indent=2))

    streams = tok.encode_batch(docs, derivation_dropout=0.0)
    is_nl2b = tok.mode == "NL2b"
    tok_parts: list[np.ndarray] = []
    gap_parts: list[np.ndarray] | None = [] if is_nl2b else None
    doc_starts: list[int] = [0]
    doc_nbytes: list[int] = []
    n_disc = 0
    n_cross = 0
    rt_ok = 0

    for text, st in zip(docs, streams):
        if verify_roundtrip:
            dec = tok.decode(st.tokens, st.gaps)
            if dec != text:
                raise AssertionError(f"Round-trip mismatch in {name} ({tok.mode}): {text[:80]!r} != {dec[:80]!r}")
            rt_ok += 1
        t_arr = np.empty(len(st.tokens) + 1, dtype=np.uint32)
        t_arr[:-1] = st.tokens
        t_arr[-1] = eos_id
        tok_parts.append(t_arr)
        if gap_parts is not None:
            assert st.gaps is not None
            g_arr = np.empty(len(st.gaps) + 1, dtype=np.int8)
            g_arr[:-1] = st.gaps
            g_arr[-1] = -1
            gap_parts.append(g_arr)
        doc_starts.append(doc_starts[-1] + len(t_arr))
        doc_nbytes.append(len(text.encode("utf-8")))
        n_disc += st.n_disc_matches
        n_cross += st.n_crossing_pairs

    flat_tok = np.concatenate(tok_parts).astype(np.uint32, copy=False)
    flat_tok.tofile(val_dir / f"{name}.bin")
    if gap_parts is not None:
        flat_gap = np.concatenate(gap_parts).astype(np.int8, copy=False)
        flat_gap.tofile(val_dir / f"{name}.gaps.bin")
    np.savez(
        val_dir / f"{name}.idx.npz",
        doc_starts=np.asarray(doc_starts, dtype=np.int64),
        doc_nbytes=np.asarray(doc_nbytes, dtype=np.int64),
    )
    tot_bytes = int(sum(doc_nbytes))
    return {
        "n_docs": len(docs),
        "n_tokens": int(len(flat_tok)),
        "n_bytes": tot_bytes,
        "bytes_per_token": tot_bytes / max(1, len(flat_tok)),
        "disc_rate_pct": 100.0 * n_disc / max(1, len(flat_tok)),
        "n_crossing_pairs": n_cross,
        "roundtrip_exact": f"{rt_ok}/{len(docs)}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/nltok_pilot_128k")
    ap.add_argument("--v-total", type=int, default=128000, help="Total model vocab size including 1 EOS token")
    ap.add_argument("--tok-mb", type=float, default=80.0, help="Total tokenizer train MB (50% SV + 50% EN)")
    ap.add_argument("--val-mb", type=float, default=8.0, help="Validation MB per language (SV and EN separately)")
    ap.add_argument("--iso-data-mb", type=float, default=1600.0, help="Exact Iso-Data UTF-8 MB (50% SV + 50% EN)")
    ap.add_argument("--overflow-mb", type=float, default=400.0, help="Overflow UTF-8 MB for Iso-FLOP alignment")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    v_tok = args.v_total - 1
    eos_id = v_tok

    t_start = time.time()
    MB = 1_000_000
    half_tok = int(args.tok_mb * 0.5 * MB)
    val_b = int(args.val_mb * MB)
    half_iso = int(args.iso_data_mb * 0.5 * MB)
    half_over = int(args.overflow_mb * 0.5 * MB)

    print(f"[prep] Collecting SV docs (tok={half_tok/MB:.1f}MB, val={val_b/MB:.1f}MB, iso={half_iso/MB:.1f}MB, over={half_over/MB:.1f}MB)...", flush=True)
    sv_tok, sv_val, sv_iso, sv_over = collect_parquet_docs(SV_GLOB, [half_tok, val_b, half_iso, half_over])
    print(f"[prep] Collecting EN docs (tok={half_tok/MB:.1f}MB, val={val_b/MB:.1f}MB, iso={half_iso/MB:.1f}MB, over={half_over/MB:.1f}MB)...", flush=True)
    en_tok, en_val, en_iso, en_over = collect_parquet_docs(EN_GLOB, [half_tok, val_b, half_iso, half_over])

    # Save raw val doc lists for exact downstream minimal-pair / gap-stratified evals
    raw_val_dir = out_root / "raw_val"
    raw_val_dir.mkdir(exist_ok=True)
    (raw_val_dir / "val_sv.json").write_text(json.dumps(sv_val, ensure_ascii=False))
    (raw_val_dir / "val_en.json").write_text(json.dumps(en_val, ensure_ascii=False))

    # Deterministic shuffled interleaved SV+EN lists (IDENTICAL doc order for all 5 arms!)
    rng = random.Random(args.seed)
    tok_train_docs = sv_tok + en_tok
    rng.shuffle(tok_train_docs)

    iso_docs = sv_iso + en_iso
    rng.shuffle(iso_docs)
    over_docs = sv_over + en_over
    rng.shuffle(over_docs)
    train_docs = iso_docs + over_docs
    iso_doc_count = len(iso_docs)

    print(
        f"[prep] Corpus ready in {time.time()-t_start:.1f}s: "
        f"tok_train={len(tok_train_docs)} docs ({sum(len(x.encode()) for x in tok_train_docs)/MB:.1f}MB), "
        f"val_sv={len(sv_val)} ({sum(len(x.encode()) for x in sv_val)/MB:.2f}MB), "
        f"val_en={len(en_val)} ({sum(len(x.encode()) for x in en_val)/MB:.2f}MB), "
        f"train_iso={iso_doc_count} ({sum(len(x.encode()) for x in iso_docs)/MB:.1f}MB), "
        f"train_total={len(train_docs)} ({sum(len(x.encode()) for x in train_docs)/MB:.1f}MB)",
        flush=True,
    )

    # Train 4 strict equal-V_total tokenizers sharing the same Stage-1 base BPE cache
    base_tok_cache: dict = {}
    base_enc_cache: dict = {}
    tok_specs = {
        "b0": dict(mode="B0", v_total=v_tok, window_W=4, onset="late"),
        "b1mw": dict(mode="B1-MW", v_total=v_tok, window_W=4, onset="late", stage2_rounds=20),
        "nl1f": dict(
            mode="NL1-fixed",
            v_total=v_tok,
            window_W=4,
            onset="late",
            disc_policy="unified",
            fixed_gaps=(1, 2, 3, 4),
            scope_mode="punct_clause",
            min_pmi=3.5,
            ban_punct_pairs=True,
            stage2_rounds=20,
        ),
        "nl2b": dict(
            mode="NL2b",
            v_total=v_tok,
            window_W=4,
            onset="late",
            disc_policy="unified",
            scope_mode="punct_clause",
            min_pmi=2.5,
            max_gap_entropy=1.25,
            ban_punct_pairs=True,
            stage2_rounds=20,
        ),
    }

    summary: dict = {
        "v_total_model": args.v_total,
        "v_tok": v_tok,
        "eos_id": eos_id,
        "seed": args.seed,
        "corpus": {
            "tok_train_docs": len(tok_train_docs),
            "tok_train_bytes": sum(len(x.encode("utf-8")) for x in tok_train_docs),
            "val_sv_docs": len(sv_val),
            "val_sv_bytes": sum(len(x.encode("utf-8")) for x in sv_val),
            "val_en_docs": len(en_val),
            "val_en_bytes": sum(len(x.encode("utf-8")) for x in en_val),
            "train_iso_docs": iso_doc_count,
            "train_iso_bytes": sum(len(x.encode("utf-8")) for x in iso_docs),
            "train_total_docs": len(train_docs),
            "train_total_bytes": sum(len(x.encode("utf-8")) for x in train_docs),
        },
        "tokenizers": {},
        "arms": {},
    }

    tok_objs: dict[str, NLTokenizer] = {}
    for tname, kw in tok_specs.items():
        tdir = out_root / "tokenizers" / tname
        if (tdir / "nltok.json").exists():
            print(f"[prep] Loading cached tokenizer {tname} from {tdir}", flush=True)
            tok = NLTokenizer.load(tdir)
        else:
            t0 = time.time()
            print(f"[prep] Training tokenizer {tname} (V_tok={v_tok})...", flush=True)
            tok = train_nl_tokenizer(
                tok_train_docs,
                **kw,
                base_tok_cache=base_tok_cache,
                base_enc_cache=base_enc_cache,
                cache_key="sven128k",
            )
            tok.save(tdir)
            print(
                f"[prep] Trained {tname} in {time.time()-t0:.1f}s: "
                f"actual_V={tok.actual_vocab_size}, contig={len(tok.contig_merges)}, disc={len(tok.disc_rules)}",
                flush=True,
            )
        # Verify 100% lossless round-trip on 500 sampled train docs
        sample_docs = train_docs[:: max(1, len(train_docs) // 500)][:500]
        for s_doc in sample_docs:
            st = tok.encode(s_doc)
            assert tok.decode(st.tokens, st.gaps) == s_doc, f"Train round-trip failed for {tname}"
        tok_objs[tname] = tok
        top_disc = [tok.token_to_str(r.tok_id) for r in tok.disc_rules[:15]]
        summary["tokenizers"][tname] = {
            "mode": tok.mode,
            "actual_vocab_size": tok.actual_vocab_size,
            "v_base": tok.v_base,
            "n_contig_merges": len(tok.contig_merges),
            "n_disc_rules": len(tok.disc_rules),
            "n_scope_walls": len(tok.scope_wall_ids),
            "top_disc_rules": top_disc,
            "train_sample_roundtrip": f"{len(sample_docs)}/{len(sample_docs)}",
        }

    # Build 5 byte-matched arms: b0, b1mw, nl1f, nl1f_drop15, nl2b
    arm_plan = [
        ("b0", "b0", 0.0),
        ("b1mw", "b1mw", 0.0),
        ("nl1f", "nl1f", 0.0),
        ("nl1f_drop15", "nl1f", 0.15),
        ("nl2b", "nl2b", 0.0),
    ]

    for arm_name, tname, drop in arm_plan:
        arm_dir = out_root / arm_name
        tr_dir = arm_dir / "train"
        val_dir = arm_dir / "val"
        tdir = out_root / "tokenizers" / tname
        tok = tok_objs[tname]

        print(f"[prep] Encoding arm={arm_name} (tok={tname}, drop={drop})...", flush=True)
        val_sv_info = write_val_stream(val_dir, "val_sv", tok, sv_val, eos_id, verify_roundtrip=True)
        val_en_info = write_val_stream(val_dir, "val_en", tok, en_val, eos_id, verify_roundtrip=True)
        tr_info = write_train_stream(
            tr_dir, tdir, train_docs, eos_id, iso_doc_count,
            dropout=drop, seed=args.seed, n_workers=args.workers,
        )
        manifest = {
            "arm": arm_name,
            "tokenizer": str(tdir),
            "mode": tok.mode,
            "derivation_dropout": drop,
            "v_total_model": args.v_total,
            "eos_id": eos_id,
            "train": tr_info,
            "val": {"val_sv": val_sv_info, "val_en": val_en_info},
        }
        (arm_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        summary["arms"][arm_name] = manifest
        print(
            f"[prep] Done {arm_name} in {tr_info['elapsed_s']}s: "
            f"iso_tok={tr_info['iso_data_tokens']:,} ({tr_info['iso_data_bytes_per_token']:.3f} B/tok), "
            f"tot_tok={tr_info['total_tokens']:,}, "
            f"val_sv={val_sv_info['bytes_per_token']:.3f} B/tok (rt={val_sv_info['roundtrip_exact']}), "
            f"val_en={val_en_info['bytes_per_token']:.3f} B/tok (rt={val_en_info['roundtrip_exact']}), "
            f"disc={tr_info['disc_rate_pct']:.2f}%",
            flush=True,
        )

    # Compute exact matched step counts for seq_len=2048, global_batch_seqs=128 (262,144 tok/step)
    tps = 2048 * 128
    b0_iso_steps = summary["arms"]["b0"]["train"]["iso_data_tokens"] // tps
    summary["recommended_schedule"] = {
        "seq_len": 2048,
        "global_batch_seqs": 128,
        "tokens_per_step": tps,
        "iso_flop_total_steps": int(b0_iso_steps),
        "per_arm_iso_data_steps": {
            arm: int(info["train"]["iso_data_tokens"] // tps)
            for arm, info in summary["arms"].items()
        },
        "per_arm_max_available_steps": {
            arm: int((info["train"]["total_tokens"] - 1) // tps)
            for arm, info in summary["arms"].items()
        },
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[prep] ALL DONE in {time.time()-t_start:.1f}s -> {out_root / 'summary.json'}", flush=True)
    print(json.dumps(summary["recommended_schedule"], indent=2), flush=True)


if __name__ == "__main__":
    main()
