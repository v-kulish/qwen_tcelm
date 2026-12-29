#!/usr/bin/env python3
"""Prepare exact byte-matched NL2b derivation-dropout sweep streams on the locked 128k SV+EN pilot corpus.

Builds 4 train streams inside data/nltok_pilot_128k/ using the exact same 557,654 shuffled SV+EN
documents (seed=42, iso_data_docs=447,663) and cached tokenizers/nl2b as the original nl2b baseline:
  1. nl2b_drop05          : derivation_dropout = 0.05 throughout (Iso-FLOP 1242 + Iso-Data branch)
  2. nl2b_drop15          : derivation_dropout = 0.15 throughout (Iso-FLOP 1242 + Iso-Data branch)
  3. nl2b_drop15_cool0    : exact doc-boundary splice: dropout=0.15 for first 994*262144 tokens (80% trunk),
                            then canonical dropout=0.0 for final 20% WSD decay (steps 994..1242)
  4. nl2b_drop15_cool0_iso: exact doc-boundary splice: dropout=0.15 for first 80% of Iso-Data steps,
                            then canonical dropout=0.0 for final 20% Iso-Data decay

All arms share identical canonical (dropout=0.0) val_sv and val_en splits copied from nl2b/val.
Pure CPU, low RAM (workers=8), zero GPU usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np

from scripts.phase1.prep_nltok_corpus import (
    EN_GLOB,
    SV_GLOB,
    collect_parquet_docs,
    write_train_stream,
)
from tcelm.data.loader import TokenStream
from tcelm.nltok.codec import NLTokenizer


def splice_stream_at_token(
    src_drop_dir: Path,
    src_canon_dir: Path,
    out_dir: Path,
    switch_tok: int,
    iso_doc_count: int,
    total_bytes: int,
    iso_bytes: int,
    eos_id: int,
    shard_tokens: int = 100_000_000,
) -> dict:
    """Splice drop15 docs [0..d_sw) with canonical drop0 docs [d_sw..N) at exact document boundary."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stream_meta.json").write_text(json.dumps({"dtype": "uint32", "eos_id": eos_id}, indent=2))

    s_drop = TokenStream(src_drop_dir)
    s_canon = TokenStream(src_canon_dir)
    assert s_drop.gap_mms is not None and s_canon.gap_mms is not None
    ds_drop = np.asarray(s_drop.doc_starts, dtype=np.int64)
    ds_canon = np.asarray(s_canon.doc_starts, dtype=np.int64)
    assert len(ds_drop) == len(ds_canon), (len(ds_drop), len(ds_canon))
    n_docs = len(ds_drop)

    # Pick first document starting at or after switch_tok in the drop stream
    d_sw = int(np.searchsorted(ds_drop, switch_tok, side="left"))
    assert 0 < d_sw < n_docs, f"Invalid switch doc index {d_sw} for switch_tok={switch_tok}"

    drop_end = int(ds_drop[d_sw])
    canon_start = int(ds_canon[d_sw])
    canon_len = int(s_canon.n_tokens - canon_start)
    total_tokens = drop_end + canon_len

    # Build spliced doc_starts
    doc_starts = np.empty(n_docs, dtype=np.int64)
    doc_starts[:d_sw] = ds_drop[:d_sw]
    doc_starts[d_sw:] = (ds_canon[d_sw:] - canon_start) + drop_end
    assert int(doc_starts[d_sw]) == drop_end

    # Stream-write in shard_tokens chunks without holding whole corpus twice in RAM
    hasher = hashlib.sha256()
    shard_idx = 0
    pos = 0
    n_disc_drop = 0
    n_disc_canon = 0
    while pos < total_tokens:
        k = min(shard_tokens, total_tokens - pos)
        # Piece from drop stream [pos, min(pos+k, drop_end))
        parts_t = []
        parts_g = []
        if pos < drop_end:
            a = pos
            b = min(pos + k, drop_end)
            t_seg = s_drop.read(a, b - a)
            g_seg = s_drop.read_gaps(a, b - a)
            assert g_seg is not None
            n_disc_drop += int((g_seg >= 0).sum())
            parts_t.append(t_seg)
            parts_g.append(g_seg)
        if pos + k > drop_end:
            a = max(pos, drop_end) - drop_end + canon_start
            b = (pos + k) - drop_end + canon_start
            t_seg = s_canon.read(a, b - a)
            g_seg = s_canon.read_gaps(a, b - a)
            assert g_seg is not None
            n_disc_canon += int((g_seg >= 0).sum())
            parts_t.append(t_seg)
            parts_g.append(g_seg)

        arr = parts_t[0] if len(parts_t) == 1 else np.concatenate(parts_t)
        garr = parts_g[0] if len(parts_g) == 1 else np.concatenate(parts_g)
        arr = arr.astype(np.uint32, copy=False)
        garr = garr.astype(np.int8, copy=False)
        assert len(arr) == len(garr) == k
        arr.tofile(out_dir / f"shard_{shard_idx:05d}.bin")
        garr.tofile(out_dir / f"gap_shard_{shard_idx:05d}.bin")
        hasher.update(arr[: min(len(arr), 100_000)].tobytes())
        hasher.update(str(len(arr)).encode())
        shard_idx += 1
        pos += k

    np.save(out_dir / "doc_index.npy", doc_starts)
    iso_data_tokens = int(doc_starts[iso_doc_count])
    return {
        "n_docs": n_docs,
        "n_shards": shard_idx,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
        "bytes_per_token": total_bytes / max(1, total_tokens),
        "iso_data_docs": iso_doc_count,
        "iso_data_bytes": iso_bytes,
        "iso_data_tokens": iso_data_tokens,
        "iso_data_bytes_per_token": iso_bytes / max(1, iso_data_tokens),
        "switch_doc_idx": d_sw,
        "switch_token_actual": drop_end,
        "switch_token_target": switch_tok,
        "disc_rate_trunk_pct": 100.0 * n_disc_drop / max(1, drop_end),
        "disc_rate_decay_pct": 100.0 * n_disc_canon / max(1, canon_len),
        "disc_rate_pct": 100.0 * (n_disc_drop + n_disc_canon) / max(1, total_tokens),
        "stream_sha256": hasher.hexdigest(),
        "elapsed_s": round(time.time() - t0, 1),
    }


def copy_val_dir(src_val: Path, dst_val: Path) -> None:
    if dst_val.exists():
        shutil.rmtree(dst_val)
    shutil.copytree(src_val, dst_val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/nltok_pilot_128k")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = Path(args.root)
    base_summary = json.loads((root / "summary.json").read_text())
    seed = int(base_summary["seed"])
    v_total = int(base_summary["v_total_model"])
    eos_id = int(base_summary["eos_id"])
    tps = 2048 * 128  # 262,144 tok/step

    tok_dir = root / "tokenizers" / "nl2b"
    tok = NLTokenizer.load(tok_dir)
    assert tok.mode == "NL2b"
    nl2b_val_meta = base_summary["arms"]["nl2b"]["val"]
    nl2b_val_dir = root / "nl2b" / "val"
    nl2b_train_dir = root / "nl2b" / "train"

    MB = 1_000_000
    print("[sweep-prep] Reconstructing exact 557,654 SV+EN docs (seed=42)...", flush=True)
    _, _, sv_iso, sv_over = collect_parquet_docs(SV_GLOB, [40 * MB, 8 * MB, 800 * MB, 200 * MB])
    _, _, en_iso, en_over = collect_parquet_docs(EN_GLOB, [40 * MB, 8 * MB, 800 * MB, 200 * MB])

    # Advance RNG identically to prep_nltok_corpus.py (which shuffled tok_train_docs first!)
    sv_tok_n = int(base_summary["corpus"]["tok_train_docs"])
    rng = random.Random(seed)
    dummy = list(range(sv_tok_n))
    rng.shuffle(dummy)
    del dummy

    iso_docs = sv_iso + en_iso
    rng.shuffle(iso_docs)
    over_docs = sv_over + en_over
    rng.shuffle(over_docs)
    train_docs = iso_docs + over_docs
    iso_doc_count = len(iso_docs)
    iso_bytes = sum(len(x.encode("utf-8")) for x in iso_docs)
    total_bytes = sum(len(x.encode("utf-8")) for x in train_docs)

    assert iso_doc_count == base_summary["corpus"]["train_iso_docs"], (iso_doc_count, base_summary["corpus"]["train_iso_docs"])
    assert iso_bytes == base_summary["corpus"]["train_iso_bytes"], (iso_bytes, base_summary["corpus"]["train_iso_bytes"])
    assert len(train_docs) == base_summary["corpus"]["train_total_docs"]
    assert total_bytes == base_summary["corpus"]["train_total_bytes"]
    print(f"[sweep-prep] Verified bit-exact corpus parity: {len(train_docs):,} docs, {total_bytes:,} bytes.", flush=True)

    # Verify doc-order parity against existing nl2b/train on first 5 docs
    s_orig = TokenStream(nl2b_train_dir)
    for di in range(5):
        a = int(s_orig.doc_starts[di])
        b = int(s_orig.doc_starts[di + 1])
        st_check = tok.encode(train_docs[di], derivation_dropout=0.0)
        got = s_orig.read(a, b - a - 1).tolist()
        assert got == st_check.tokens, f"Doc order mismatch at doc {di}!"
    print("[sweep-prep] Verified exact doc-order parity on docs 0..4 against existing nl2b/train!", flush=True)

    sweep_summary = {"arms": {}, "schedules": {}}

    # 1) Encode nl2b_drop05 and nl2b_drop15
    for arm_name, drop in [("nl2b_drop05", 0.05), ("nl2b_drop15", 0.15)]:
        arm_dir = root / arm_name
        tr_dir = arm_dir / "train"
        val_dir = arm_dir / "val"
        copy_val_dir(nl2b_val_dir, val_dir)
        print(f"[sweep-prep] Encoding {arm_name} (dropout={drop}, workers={args.workers})...", flush=True)
        tr_info = write_train_stream(
            tr_dir, tok_dir, train_docs, eos_id, iso_doc_count,
            dropout=drop, seed=seed, n_workers=args.workers,
        )
        manifest = {
            "arm": arm_name,
            "tokenizer": str(tok_dir),
            "mode": tok.mode,
            "derivation_dropout": drop,
            "v_total_model": v_total,
            "eos_id": eos_id,
            "train": tr_info,
            "val": nl2b_val_meta,
        }
        (arm_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        sweep_summary["arms"][arm_name] = manifest
        iso_steps = int(tr_info["iso_data_tokens"] // tps)
        iso_decay_start = int(round(0.8 * iso_steps))
        sweep_summary["schedules"][arm_name] = {
            "iso_flop_steps": 1242,
            "iso_flop_decay_start": 994,
            "iso_data_steps": iso_steps,
            "iso_data_decay_start": iso_decay_start,
            "max_available_steps": int((tr_info["total_tokens"] - 1) // tps),
        }
        print(
            f"[sweep-prep] Done {arm_name} in {tr_info['elapsed_s']}s: "
            f"iso_tok={tr_info['iso_data_tokens']:,} (iso_steps={iso_steps}, decay_start={iso_decay_start}), "
            f"tot_tok={tr_info['total_tokens']:,}, disc={tr_info['disc_rate_pct']:.3f}%",
            flush=True,
        )

    del train_docs, iso_docs, over_docs, sv_iso, sv_over, en_iso, en_over

    # 2) Build exact doc-boundary spliced cooldown arms (drop15 trunk -> drop0 canonical decay)
    d15_iso_steps = sweep_summary["schedules"]["nl2b_drop15"]["iso_data_steps"]
    d15_iso_decay = sweep_summary["schedules"]["nl2b_drop15"]["iso_data_decay_start"]

    for arm_name, sw_step in [
        ("nl2b_drop15_cool0", 994),
        ("nl2b_drop15_cool0_iso", d15_iso_decay),
    ]:
        arm_dir = root / arm_name
        tr_dir = arm_dir / "train"
        val_dir = arm_dir / "val"
        copy_val_dir(nl2b_val_dir, val_dir)
        tr_info = splice_stream_at_token(
            root / "nl2b_drop15" / "train",
            nl2b_train_dir,
            tr_dir,
            switch_tok=sw_step * tps,
            iso_doc_count=iso_doc_count,
            total_bytes=total_bytes,
            iso_bytes=iso_bytes,
            eos_id=eos_id,
        )
        manifest = {
            "arm": arm_name,
            "tokenizer": str(tok_dir),
            "mode": tok.mode,
            "derivation_dropout": "0.15->0.0",
            "switch_step": sw_step,
            "v_total_model": v_total,
            "eos_id": eos_id,
            "train": tr_info,
            "val": nl2b_val_meta,
        }
        (arm_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        sweep_summary["arms"][arm_name] = manifest
        iso_steps = int(tr_info["iso_data_tokens"] // tps)
        sweep_summary["schedules"][arm_name] = {
            "iso_flop_steps": 1242,
            "iso_flop_decay_start": 994,
            "iso_data_steps": iso_steps,
            "iso_data_decay_start": int(round(0.8 * iso_steps)),
            "switch_step": sw_step,
            "max_available_steps": int((tr_info["total_tokens"] - 1) // tps),
        }
        print(
            f"[sweep-prep] Spliced {arm_name} in {tr_info['elapsed_s']}s: "
            f"switch_doc={tr_info['switch_doc_idx']:,} (tok={tr_info['switch_token_actual']:,}, target={sw_step*tps:,}), "
            f"disc_trunk={tr_info['disc_rate_trunk_pct']:.3f}% -> disc_decay={tr_info['disc_rate_decay_pct']:.3f}%, "
            f"iso_steps={iso_steps}",
            flush=True,
        )

    out_json = root / "sweep_nl2b_dropout_summary.json"
    out_json.write_text(json.dumps(sweep_summary, indent=2))
    print(f"[sweep-prep] ALL DONE -> {out_json}", flush=True)
    print(json.dumps(sweep_summary["schedules"], indent=2), flush=True)


if __name__ == "__main__":
    main()
