#!/usr/bin/env python3
"""Prepare clean V=32,768 (32k) NL2b-U (`nl2b_u_v20k_s50`, allow_d0=True, Fix N1) tokenizer,
run full automated tokenizer diagnostics + hard health assertions, and stream-tokenize 10.60 GB
(10.00 GB Iso-Data) + locked val_sv/val_en on Hopper for the 6-arm fixed 110M x 32k v2 wave:
  1. B1          x clean NL2b-U (norm_tok_emb=True, gap_emb no_decay)
  2. Dyn v4      x clean NL2b-U
  3. Loop v4 K=4 x clean NL2b-U (20% T=1 freeze)
  4. Loop v4 K=8 x clean NL2b-U (20% T=1 freeze)
  5. LoopDyn D1  x clean NL2b-U (20% T=1 freeze)
  6. LoopFM  K=8 x clean NL2b-U (F1a/A2, 20% T=1 freeze)

Strict zero-leakage partitioning identical to data/nltok_110m_32k:
  - Tokenizer training (80.0 MB): first 80 MB from data/nltok_280m_128k/raw_over_4p4gb.jsonl.zst
  - LM training stream (10.00 GB Iso-Data + 0.60 GB buffer): first 10.60 GB from raw_iso_22gb.jsonl.zst
  - Held-out val: exact locked val_sv (8.02 MB) + val_en (8.00 MB) from data/nltok_pilot_128k/raw_val/
  - Iso-FLOP schedule pinned to b1mw's exact 1,936 steps (decay_start=1,549) for cross-wave parity.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scripts.phase1.diag_nltok_d0_clean_cpu import _audit_arm
from scripts.phase1.eval_nltok_pilot import build_minimal_pairs, extract_gap_stratified_clauses
from scripts.phase1.prep_nltok_110m_32k_hopper import encode_stream_from_zst, read_zst_docs_by_bytes
from scripts.phase1.prep_nltok_corpus import write_val_stream
from tcelm.nltok.codec import NLTokenizer, train_nl_tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/nltok_110m_32k_v2")
    ap.add_argument("--ref-v1-summary", default="data/nltok_110m_32k/summary.json")
    ap.add_argument("--raw-280m-dir", default="data/nltok_280m_128k")
    ap.add_argument("--raw-val-dir", default="data/nltok_pilot_128k/raw_val")
    ap.add_argument("--tok-train-mb", type=float, default=80.0)
    ap.add_argument("--iso-gb", type=float, default=10.0)
    ap.add_argument("--total-gb", type=float, default=10.6)
    ap.add_argument("--dropout", type=float, default=0.05)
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
    val_all_bytes = sum(len(d.encode("utf-8")) for d in val_sv) + sum(len(d.encode("utf-8")) for d in val_en)

    v_model = 32768
    v_tok = 32767
    eos_id = 32767
    tps = 4096 * 256  # 1,048,576 tok/step

    tok_name = "nl2b_u_v20k_s50"
    arm_name = "nl2b_u_v20k_s50_p05"
    tok_dir = tok_root / tok_name
    train_kw = dict(
        mode="NL2b",
        v_total=v_tok,
        window_W=4,
        disc_policy="joint_elastic",
        v_base_override=19660,  # 60% of 32,767
        allow_d0=True,
        min_split_frac=0.50,
        min_pmi=3.0,            # Fix N1: enforces both total pmi >= 3.0 and split_pmi >= 3.0 (kills 'the|of the' & 'det|att' on 80MB)
        max_gap_entropy=None,   # Preserves genuine variable-width delimiters & correlatives
        ban_punct_pairs=True,
        scope_mode="punct_clause",
        stage2_rounds=32,
    )

    # 1. Train clean NL2b-U tokenizer on exact same 80 MB disjoint raw_over_4p4gb.jsonl.zst
    if not (tok_dir / "nltok.json").exists():
        print(f"[prep-32k-v2] Reading {args.tok_train_mb:.1f} MB disjoint tokenizer train docs from {over_zst}...", flush=True)
        tok_docs, tok_bytes = read_zst_docs_by_bytes(over_zst, int(args.tok_train_mb * 1_000_000))
        print(f"[prep-32k-v2] Loaded {len(tok_docs):,} docs ({tok_bytes / 1e6:.2f} MB)", flush=True)
        t0 = time.time()
        print(f"[prep-32k-v2] Training {tok_name} (V_init=19660, min_pmi=3.0, min_split_frac=0.50, allow_d0=True)...", flush=True)
        tok = train_nl_tokenizer(tok_docs, **train_kw)
        tok.save(tok_dir)
        print(
            f"[prep-32k-v2] Saved {tok_name} -> {tok_dir} "
            f"(V={tok.actual_vocab_size:,}, base={tok.v_base:,}, c={len(tok.contig_merges):,}, "
            f"el={len(tok.disc_rules):,}, {time.time() - t0:.1f}s)",
            flush=True,
        )
    else:
        print(f"[prep-32k-v2] Reusing existing tokenizer at {tok_dir}", flush=True)
        tok = NLTokenizer.load(tok_dir)

    # 2. Full automated tokenizer diagnostic audit + hard health assertions BEFORE tokenizing 10.6 GB
    diag_path = root / "tokenizer_diag.json"
    print("[prep-32k-v2] Running full tokenizer diagnostic audit (roundtrip, OOB, walls, d0, stopword/MP hijacks, KN+gap)...", flush=True)
    fit_docs, fit_bytes = read_zst_docs_by_bytes(iso_zst, 20_000_000)
    print(f"  n-gram proxy fit sample: {len(fit_docs):,} docs ({fit_bytes / 1e6:.2f} MB)", flush=True)
    # Use v1's old nl2b_u_v16k as reference for gap_0 continuous-clause extraction if available, else self
    ref_v1_tok_dir = Path("data/nltok_110m_32k/tokenizers/nl2b_u_v16k")
    ref_tok = NLTokenizer.load(ref_v1_tok_dir) if (ref_v1_tok_dir / "nltok.json").exists() else tok
    g0_sv = extract_gap_stratified_clauses(ref_tok, val_sv, max_per_bucket=250).get("gap_0", [])
    g0_en = extract_gap_stratified_clauses(ref_tok, val_en, max_per_bucket=250).get("gap_0", [])
    mp_suites = build_minimal_pairs()
    diag = _audit_arm(
        tok=tok,
        spec={"name": tok_name, "train_kw": train_kw},
        ngram_fit_docs=fit_docs,
        val_sv=val_sv,
        val_en=val_en,
        val_all_bytes=val_all_bytes,
        g0_sv=g0_sv,
        g0_en=g0_en,
        mp_suites=mp_suites,
        ud_sv_path=Path("data/ud/sv_talbanken-ud-dev.conllu"),
        ud_en_path=Path("data/ud/en_ewt-ud-dev.conllu"),
        seed=args.seed,
    )
    # Extra check: ensure neither ' the| of' nor ' the| of the' slipped in
    has_the_of_the = any(
        tok.token_to_str(r.a).strip().lower() == "the"
        and tok.token_to_str(r.b).strip().lower() in ("of", "of the")
        for r in tok.disc_rules
    )
    diag["has_the_of_the"] = has_the_of_the
    diag_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(
        f"[prep-32k-v2] Tokenizer diag: El={diag['n_disc']}, B/tok={diag['b_per_tok_all']} "
        f"(g0={diag['g0_b_per_tok_sv']}/{diag['g0_b_per_tok_en']}), "
        f"H1+gap={diag['h1_total_bpb']}, KN+gap={diag['kn_total_bpb']}, gap_bpb={diag['gap_cond_bpb']}, "
        f"d0%={diag['d0_firing_pct']}%, >=90%d0={diag['ge90_d0_rules_pct']}%, "
        f"d0_bit_share={diag['ge50_d0_bit_share_pct']}%, Shr%={diag['shared_d0_dpos_pct']}%, "
        f"the_of={diag['has_the_of']}/{has_the_of_the}, "
        f"EN-PC G/B={diag['mp_audit']['en_phrasal_corr']['good_only']}/{diag['mp_audit']['en_phrasal_corr']['bad_only_hijack']}, "
        f"RT/OOB/Wall={diag['rt_fail']}/{diag['oob_gaps']}/{diag['wall_leak_rate']}",
        flush=True,
    )
    print(f"  top_cost[:6]: {diag['top_cost'][:6]}", flush=True)

    # Hard health assertions: fail fast if any old or new tokenizer bug reappears!
    assert diag["rt_fail"] == 0, f"FAIL: roundtrip failures = {diag['rt_fail']}"
    assert diag["oob_gaps"] == 0, f"FAIL: OOB gaps = {diag['oob_gaps']}"
    assert diag["wall_leak_rate"] == 0.0, f"FAIL: clause-wall leaks = {diag['wall_leak_rate']}"
    assert not diag["has_the_of"] and not has_the_of_the, "FAIL: ' the' [_] ' of( the)' slipped through Fix N1!"
    assert diag["mp_audit"]["en_phrasal_corr"]["bad_only_hijack"] <= 2, (
        f"FAIL: EN-PC bad hijacks = {diag['mp_audit']['en_phrasal_corr']['bad_only_hijack']}"
    )
    assert diag["mp_audit"]["en_phrasal_corr"]["good_only"] >= 20, (
        f"FAIL: EN-PC good hits too low = {diag['mp_audit']['en_phrasal_corr']['good_only']}"
    )
    assert diag["ge50_d0_bit_share_pct"] < 10.0, f"FAIL: d0 bit share too high = {diag['ge50_d0_bit_share_pct']}%"
    assert diag["ge90_d0_rules_pct"] < 3.0, f"FAIL: >=90% d0 rules too high = {diag['ge90_d0_rules_pct']}%"
    print("[prep-32k-v2] ALL TOKENIZER DIAGNOSTIC GATES PASSED!", flush=True)

    # 3. Tokenize exact locked val_sv/val_en (100% roundtrip verified) + 10.60 GB train stream
    arm_dir = root / arm_name
    tr_dir = arm_dir / "train"
    val_dir = arm_dir / "val"
    manifest_path = arm_dir / "manifest.json"
    iso_bytes = int(args.iso_gb * 1_000_000_000)
    tot_bytes = int(args.total_gb * 1_000_000_000)

    if manifest_path.exists() and (tr_dir / "doc_index.npy").exists() and (val_dir / "val_sv.bin").exists():
        print(f"[prep-32k-v2] Arm {arm_name} already tokenized; reusing {manifest_path}", flush=True)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        print(f"[prep-32k-v2] Encoding locked val_sv & val_en for {arm_name} (canonical, 100% roundtrip verify)...", flush=True)
        v_sv = write_val_stream(val_dir, "val_sv", tok, val_sv, eos_id=eos_id, verify_roundtrip=True)
        v_en = write_val_stream(val_dir, "val_en", tok, val_en, eos_id=eos_id, verify_roundtrip=True)
        print(
            f"  val_sv: {v_sv['bytes_per_token']:.3f} B/tok (disc={v_sv['disc_rate_pct']:.2f}%) | "
            f"val_en: {v_en['bytes_per_token']:.3f} B/tok (disc={v_en['disc_rate_pct']:.2f}%)",
            flush=True,
        )

        print(f"[prep-32k-v2] Encoding {args.total_gb:.2f} GB train stream for {arm_name} (dropout={args.dropout}, workers={args.workers})...", flush=True)
        tr_info = encode_stream_from_zst(
            tr_dir, tok_dir, iso_zst, eos_id=eos_id,
            iso_target_bytes=iso_bytes, total_target_bytes=tot_bytes,
            dropout=args.dropout, seed=args.seed, n_workers=args.workers,
        )
        manifest = {
            "arm": arm_name,
            "tokenizer": str(tok_dir),
            "mode": tok.mode,
            "derivation_dropout": args.dropout,
            "v_total_model": v_model,
            "eos_id": eos_id,
            "train": tr_info,
            "val": {"val_sv": v_sv, "val_en": v_en},
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[prep-32k-v2] Done {arm_name} in {tr_info['elapsed_s']}s: "
            f"iso={tr_info['iso_data_tokens']/1e9:.3f}B ({tr_info['iso_data_bytes_per_token']:.3f} B/tok, "
            f"{tr_info['iso_data_docs']:,} docs), tot={tr_info['total_tokens']/1e9:.3f}B, disc={tr_info['disc_rate_pct']:.2f}%",
            flush=True,
        )

    # 4. Lock Iso-FLOP steps to exact Wave 1 b1mw reference (1,936 steps, decay_start=1,549) + exact Iso-Data schedule
    ref_summary_path = Path(args.ref_v1_summary)
    if ref_summary_path.exists():
        ref_s = json.loads(ref_summary_path.read_text(encoding="utf-8"))
        ref_b1_steps = int(ref_s["schedules"]["b1mw"]["iso_flop_steps"])
        ref_b1_docs = int(ref_s["arms"]["b1mw"]["train"]["iso_data_docs"])
        assert manifest["train"]["iso_data_docs"] == ref_b1_docs, (
            f"iso_data_docs mismatch vs Wave 1 b1mw: {manifest['train']['iso_data_docs']} != {ref_b1_docs}"
        )
    else:
        ref_b1_steps = 1936

    tr = manifest["train"]
    iso_steps = int(tr["iso_data_tokens"] // tps)
    iso_decay = int(round(0.8 * iso_steps))
    iso_flop_steps = max(ref_b1_steps, iso_steps)
    iso_flop_decay = int(round(0.8 * iso_flop_steps))
    max_steps = int((tr["total_tokens"] - 1) // tps)
    assert max_steps >= iso_flop_steps, f"{arm_name} max_steps={max_steps} < iso_flop_steps={iso_flop_steps}"

    summary = {
        "v_total_model": v_model,
        "eos_id": eos_id,
        "tokens_per_step": tps,
        "iso_target_gb": args.iso_gb,
        "total_target_gb": args.total_gb,
        "ref_b1mw_iso_flop_steps": ref_b1_steps,
        "iso_flop_steps": iso_flop_steps,
        "iso_flop_decay_start": iso_flop_decay,
        "tokenizer_diag_path": str(diag_path),
        "arms": {arm_name: manifest},
        "schedules": {
            arm_name: {
                "iso_flop_steps": iso_flop_steps,
                "iso_flop_decay_start": iso_flop_decay,
                "iso_data_steps": iso_steps,
                "iso_data_decay_start": iso_decay,
                "max_available_steps": max_steps,
            }
        },
    }
    out_json = root / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[prep-32k-v2] ALL DONE in {time.time() - t_all:.1f}s -> {out_json}", flush=True)
    print(json.dumps(summary["schedules"], indent=2), flush=True)


if __name__ == "__main__":
    main()
