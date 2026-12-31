#!/usr/bin/env python3
"""Prepare V=49,152 (49k) clean NL2b-U tokenizer (`nl2b_u_49k_s50`, allow_d0=True, Fix N1)
and stream-tokenize the locked 10.0B Phase 2 4-domain corpus (SV + EN + Nordic/DE + Code + Math)
plus 4-domain held-out val sets (`val_sv`, `val_en`, `val_code`, `val_math`) on Hopper.

Designed to run on Hopper's `berzelius-hopper-cpu` partition (64+ CPUs, 0.000 GPU-h!).

Strict zero-leakage partitioning:
  - Tokenizer training (160 MB): disjoint `tok_train_160mb.jsonl.zst` (32.5% SV / 27.5% EN / 15% Nordic+DE / 15% Code / 10% Math)
  - LM training stream: `raw_iso_10b.jsonl.zst` (~47.2 GB UTF-8 -> ~10.0B tok) + `raw_over_10b.jsonl.zst` (+8% buffer)
  - Held-out val: `raw_val/{val_sv,val_en,val_code,val_math}.json` (8 MB each, 100% roundtrip verified)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.phase1.diag_nltok_d0_clean_cpu import _audit_arm
from scripts.phase1.eval_nltok_pilot import build_minimal_pairs, extract_gap_stratified_clauses
from scripts.phase1.prep_nltok_110m_32k_hopper import read_zst_docs_by_bytes
from scripts.phase1.prep_nltok_corpus import _encode_chunk_worker, _init_worker, write_val_stream
from tcelm.nltok.codec import NLTokenizer, train_nl_tokenizer


def iter_two_zst_chunks(iso_zst: Path, over_zst: Path, chunk_size: int = 4000):
    """Stream all docs from iso_zst (tagged is_iso=True), then over_zst (is_iso=False)."""
    chunk_idx = 0
    for is_iso, zpath in ((True, iso_zst), (False, over_zst)):
        if not zpath.exists():
            continue
        buf: list[str] = []
        proc = subprocess.Popen(["zstd", "-dc", str(zpath)], stdout=subprocess.PIPE)
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            s = json.loads(raw_line)
            buf.append(s)
            if len(buf) >= chunk_size:
                yield chunk_idx, is_iso, buf
                chunk_idx += 1
                buf = []
        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"zstd -dc failed (rc={rc}) on {zpath}")
        if buf:
            yield chunk_idx, is_iso, buf
            chunk_idx += 1


def encode_two_zst_stream(
    out_dir: Path,
    tok_dir: Path,
    iso_zst: Path,
    over_zst: Path,
    eos_id: int,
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

    def flush_shard() -> None:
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

    batch_limit = max(n_workers * 2, 16)
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(str(tok_dir), eos_id, dropout, seed),
    ) as pool:
        pending_meta: list[bool] = []
        pending_args: list[tuple[int, list[str]]] = []

        def drain() -> None:
            nonlocal total_tokens, total_bytes, iso_data_tokens, iso_data_bytes, iso_data_docs, docs_seen, cur_gaps, cur_len
            if not pending_args:
                return
            for is_iso, (_cid, toks, gaps, dlens, dnbytes, stats) in zip(pending_meta, pool.map(_encode_chunk_worker, pending_args)):
                if gaps is not None and cur_gaps is None:
                    cur_gaps = []
                off = total_tokens
                for dlen in dlens:
                    doc_starts.append(off)
                    off += int(dlen)
                nt = int(len(toks))
                nbytes = int(sum(dnbytes))
                total_tokens += nt
                total_bytes += nbytes
                docs_seen += len(dlens)
                if is_iso:
                    iso_data_tokens += nt
                    iso_data_bytes += nbytes
                    iso_data_docs += len(dlens)
                for k in agg_stats:
                    agg_stats[k] += int(stats[k])
                cur_toks.append(toks)
                if cur_gaps is not None and gaps is not None:
                    cur_gaps.append(gaps)
                cur_len += nt
                if cur_len >= shard_tokens:
                    flush_shard()
            pending_args.clear()
            pending_meta.clear()
            dt = time.time() - t0
            print(
                f"  [encode-10b] docs={docs_seen:,} tot={total_tokens/1e9:.3f}B "
                f"(iso={iso_data_tokens/1e9:.3f}B, {total_bytes/1e9:.2f} GB, "
                f"B/tok={total_bytes/max(1,total_tokens):.3f}, {total_tokens/max(1e-6,dt)/1e6:.2f}M tok/s)",
                flush=True,
            )

        for cid, is_iso, docs in iter_two_zst_chunks(iso_zst, over_zst, chunk_size=chunk_size):
            pending_args.append((cid, docs))
            pending_meta.append(is_iso)
            if len(pending_args) >= batch_limit:
                drain()
        drain()

    flush_shard()
    np.save(out_dir / "doc_index.npy", np.asarray(doc_starts, dtype=np.int64))
    has_gaps = (out_dir / "gap_shard_00000.bin").exists()
    elapsed = round(time.time() - t0, 1)
    return {
        "n_shards": shard_idx,
        "has_gaps": has_gaps,
        "total_tokens": int(total_tokens),
        "total_bytes": int(total_bytes),
        "total_docs": int(docs_seen),
        "bytes_per_token": total_bytes / max(1, total_tokens),
        "iso_data_tokens": int(iso_data_tokens),
        "iso_data_bytes": int(iso_data_bytes),
        "iso_data_docs": int(iso_data_docs),
        "iso_data_bytes_per_token": iso_data_bytes / max(1, iso_data_tokens),
        "disc_rate_pct": 100.0 * agg_stats["n_disc"] / max(1, total_tokens),
        "stats": agg_stats,
        "fingerprint_sha256": hasher.hexdigest(),
        "elapsed_s": elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/phase2_0p5b_10b_raw")
    ap.add_argument("--out-root", default="data/phase2_0p5b_10b_49k")
    ap.add_argument("--vocab-size", type=int, default=49152)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--also-b1mw", action="store_true", help="Also train & tokenize matched 49k B1-MW baseline")
    ap.add_argument("--diag-only", action="store_true", help="Train tokenizer & run health diagnostics without encoding 10B stream")
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    t_all = time.time()
    raw_dir = Path(args.raw_dir)
    out_root = Path(args.out_root)
    tok_root = out_root / "tokenizers"
    tok_root.mkdir(parents=True, exist_ok=True)

    tok_zst = raw_dir / "tok_train_160mb.jsonl.zst"
    iso_zst = raw_dir / "raw_iso_10b.jsonl.zst"
    over_zst = raw_dir / "raw_over_10b.jsonl.zst"
    val_dir_raw = raw_dir / "raw_val"

    val_sets = {
        k: json.loads((val_dir_raw / f"{k}.json").read_text(encoding="utf-8"))
        for k in ("val_sv", "val_en", "val_code", "val_math")
    }
    val_sv, val_en = val_sets["val_sv"], val_sets["val_en"]
    val_sven_bytes = sum(len(d.encode("utf-8")) for d in val_sv) + sum(len(d.encode("utf-8")) for d in val_en)

    v_model = int(args.vocab_size)
    v_tok = v_model - 1
    eos_id = v_model - 1
    v_base = int(round(0.60 * v_tok))  # 60% base BPE (29,491 at 49,152) — proven V_init sweet spot!
    tps = 4096 * 256  # 1,048,576 tok/step

    k_tag = "49k" if v_model == 49152 else f"{round(v_model / 1000)}k"
    tok_name = f"nl2b_u_{k_tag}_s50"
    arm_name = f"{tok_name}_p05"
    tok_dir = tok_root / tok_name
    train_kw = dict(
        mode="NL2b",
        v_total=v_tok,
        window_W=4,
        disc_policy="joint_elastic",
        v_base_override=v_base,
        allow_d0=True,
        min_split_frac=0.50,
        min_pmi=3.0,
        max_gap_entropy=None,
        ban_punct_pairs=True,
        scope_mode="punct_clause",
        stage2_rounds=32,
    )

    # 1. Train 49k clean NL2b-U tokenizer on disjoint 160 MB 5-group mix
    if not (tok_dir / "nltok.json").exists():
        print(f"[prep-10b-49k] Loading disjoint 160 MB tokenizer train corpus from {tok_zst}...", flush=True)
        tok_docs, tok_bytes = read_zst_docs_by_bytes(tok_zst, 150_000_000)
        print(f"[prep-10b-49k] Loaded {len(tok_docs):,} docs ({tok_bytes/1e6:.2f} MB); training {tok_name} (V={v_tok:,}, base={v_base:,})...", flush=True)
        t0 = time.time()
        tok = train_nl_tokenizer(tok_docs, **train_kw)
        tok.save(tok_dir)
        print(
            f"[prep-10b-49k] Saved {tok_name} -> {tok_dir} "
            f"(V={tok.actual_vocab_size:,}, base={tok.v_base:,}, c={len(tok.contig_merges):,}, "
            f"el={len(tok.disc_rules):,}, {time.time() - t0:.1f}s)",
            flush=True,
        )
    else:
        print(f"[prep-10b-49k] Reusing existing tokenizer at {tok_dir}", flush=True)
        tok = NLTokenizer.load(tok_dir)

    # 2. Full automated tokenizer diagnostic audit + hard health gates BEFORE tokenizing 10B!
    diag_path = out_root / "tokenizer_diag.json"
    print("[prep-10b-49k] Running full tokenizer diagnostic audit (SV+EN+Code+Math roundtrip, OOB, walls, d0, stopword/MP hijacks)...", flush=True)
    fit_docs, fit_bytes = read_zst_docs_by_bytes(iso_zst, 20_000_000)
    g0_sv = extract_gap_stratified_clauses(tok, val_sv, max_per_bucket=250).get("gap_0", [])
    g0_en = extract_gap_stratified_clauses(tok, val_en, max_per_bucket=250).get("gap_0", [])
    mp_suites = build_minimal_pairs()
    diag = _audit_arm(
        tok=tok,
        spec={"name": tok_name, "train_kw": train_kw},
        ngram_fit_docs=fit_docs,
        val_sv=val_sv,
        val_en=val_en,
        val_all_bytes=val_sven_bytes,
        g0_sv=g0_sv,
        g0_en=g0_en,
        mp_suites=mp_suites,
        ud_sv_path=Path("data/ud/sv_talbanken-ud-dev.conllu"),
        ud_en_path=Path("data/ud/en_ewt-ud-dev.conllu"),
        seed=args.seed,
    )
    has_the_of_the = any(
        tok.token_to_str(r.a).strip().lower() == "the"
        and tok.token_to_str(r.b).strip().lower() in ("of", "of the")
        for r in tok.disc_rules
    )
    diag["has_the_of_the"] = has_the_of_the

    # Extra 4-domain compression & 100% roundtrip audit across val_sv, val_en, val_code, val_math
    domain_stats = {}
    for dname, ddocs in val_sets.items():
        sts = tok.encode_batch(ddocs, derivation_dropout=0.0)
        rt_fail = 0
        nb = nt = nd = 0
        for doc, st in zip(ddocs, sts):
            nb += len(doc.encode("utf-8"))
            nt += len(st.tokens)
            nd += sum(1 for t in st.tokens if t in tok._disc_by_id)
            dec, d_diag = tok.decode(st.tokens, st.gaps, return_diag=True)
            if dec != doc or not d_diag["valid"]:
                rt_fail += 1
        domain_stats[dname] = {
            "n_docs": len(ddocs),
            "bytes_per_token": round(nb / max(1, nt), 4),
            "disc_rate_pct": round(100.0 * nd / max(1, nt), 3),
            "rt_fail": rt_fail,
        }
    diag["val_4domain"] = domain_stats
    diag_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(
        f"[prep-10b-49k] Diag: El={diag['n_disc']}, gap_bpb={diag['gap_cond_bpb']}, "
        f"d0%={diag['d0_firing_pct']}%, >=90%d0={diag['ge90_d0_rules_pct']}%, "
        f"d0_bit_share={diag['ge50_d0_bit_share_pct']}%, the_of={diag['has_the_of']}/{has_the_of_the}, "
        f"EN-PC G/B={diag['mp_audit']['en_phrasal_corr']['good_only']}/{diag['mp_audit']['en_phrasal_corr']['bad_only_hijack']}, "
        f"RT/OOB/Wall={diag['rt_fail']}/{diag['oob_gaps']}/{diag['wall_leak_rate']}",
        flush=True,
    )
    print(f"  4-domain val: {domain_stats}", flush=True)

    # Hard health gates
    assert diag["rt_fail"] == 0, f"FAIL: SV/EN rt_fail={diag['rt_fail']}"
    for dname, ds in domain_stats.items():
        assert ds["rt_fail"] == 0, f"FAIL: {dname} rt_fail={ds['rt_fail']}"
    assert diag["oob_gaps"] == 0, f"FAIL: oob_gaps={diag['oob_gaps']}"
    assert diag["wall_leak_rate"] == 0.0, f"FAIL: wall_leak_rate={diag['wall_leak_rate']}"
    assert not diag["has_the_of"] and not has_the_of_the, "FAIL: 'the|of( the)' leaked!"
    assert diag["mp_audit"]["en_phrasal_corr"]["bad_only_hijack"] <= 2
    assert diag["ge50_d0_bit_share_pct"] < 10.0
    assert diag["ge90_d0_rules_pct"] < 3.0
    print("[prep-10b-49k] ALL TOKENIZER DIAGNOSTIC GATES PASSED!", flush=True)

    if args.diag_only:
        return

    # 3. Encode 4 held-out val sets + full 10B train stream (+8% overflow)
    arm_dir = out_root / arm_name
    tr_dir = arm_dir / "train"
    val_dir = arm_dir / "val"
    manifest_path = arm_dir / "manifest.json"

    val_info = {}
    for dname, ddocs in val_sets.items():
        val_info[dname] = write_val_stream(val_dir, dname, tok, ddocs, eos_id=eos_id, verify_roundtrip=True)
        print(
            f"  encoded {dname}: {val_info[dname]['bytes_per_token']:.3f} B/tok "
            f"(disc={val_info[dname]['disc_rate_pct']:.2f}%, {val_info[dname]['n_tokens']:,} tok)",
            flush=True,
        )

    print(f"[prep-10b-49k] Encoding 10B train stream ({arm_name}, p={args.dropout}, workers={args.workers})...", flush=True)
    tr_info = encode_two_zst_stream(
        tr_dir, tok_dir, iso_zst, over_zst, eos_id=eos_id,
        dropout=args.dropout, seed=args.seed, n_workers=args.workers,
    )
    iso_steps = int(tr_info["iso_data_tokens"] // tps)
    max_steps = int((tr_info["total_tokens"] - 1) // tps)
    target_10b_steps = min(max_steps, 9537)  # 9,537 * 2^20 = 10.000B tokens

    manifest = {
        "arm": arm_name,
        "tokenizer": str(tok_dir),
        "mode": tok.mode,
        "derivation_dropout": args.dropout,
        "v_total_model": v_model,
        "eos_id": eos_id,
        "train": tr_info,
        "val": val_info,
        "schedule": {
            "tokens_per_step": tps,
            "iso_data_steps": iso_steps,
            "iso_data_decay_start": int(round(0.8 * iso_steps)),
            "target_10b_steps": target_10b_steps,
            "target_10b_decay_start": int(round(0.8 * target_10b_steps)),
            "max_available_steps": max_steps,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary = {
        "v_total_model": v_model,
        "eos_id": eos_id,
        "tokens_per_step": tps,
        "tokenizer_diag_path": str(diag_path),
        "arms": {arm_name: manifest},
        "elapsed_s": round(time.time() - t_all, 1),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[prep-10b-49k] ALL DONE in {summary['elapsed_s']}s: "
        f"iso={tr_info['iso_data_tokens']/1e9:.3f}B ({iso_steps} steps, {tr_info['iso_data_bytes_per_token']:.3f} B/tok), "
        f"tot={tr_info['total_tokens']/1e9:.3f}B ({max_steps} steps), disc={tr_info['disc_rate_pct']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
