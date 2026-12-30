#!/usr/bin/env python3
"""Spark CPU Diagnostic Sweep for Unified Elastic NL2b (Track 3C).

Tests three key tokenizer design hypotheses on strictly disjoint 80 MB SV+EN train
+ locked 16 MB held-out val_sv/val_en (identical splits to data/nltok_pilot_128k):
  1. Allow gap = 0 (d in {0..W}) so adjacent & split frames share ONE vocab slot / embedding.
  2. Drop preset contig/disc budgets via unconstrained round-by-round Shannon MDL competition
     (disc_policy="joint_elastic", elastic_cap_frac=None) and observe the natural balance.
  3. Sweep vocab size V_model in {32768, 49152, 65536, 128000} and Stage-1 intra-word base
     V_init in {4096, 8192, 16384}, against equal-V B0, B1-MW (late & matched V_init),
     and legacy NL2b (allow_d0=False, onset="late").

Reports:
  - Natural % elastic vs % contig (zero preset quota)
  - Held-out B/tok, elastic firing rate (k=0 vs k>=1 split), % shared-ID rules firing at BOTH k=0 & k>=1
  - Exact held-out unigram H1 & Kneser-Ney H2 + conditional gap bits/byte (strict M24 accounting)
  - 100.0% canonical & p=0.15 dropout lossless round-trip verification
  - PBP clause-wall open-frame audit (0.0% target)
  - UD SV/EN gold discontinuous alignment (partikelverb, SV double definiteness, EN phrasal verbs)
  - Measured single-core encoding speed (MB/s) & estimated 48-core Hopper shard time for 26.4 GB
  - Top learned SV/EN elastic rules with exact held-out k=0 vs k>=1 counts

Outputs:
  - reports/phase1_local/nltok_elastic_cpu_sweep.json
  - reports/phase1_local/nltok_elastic_cpu_sweep.md
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from tcelm.nltok.codec import EncodedStream, NLTokenizer, train_nl_tokenizer
from tcelm.nltok.metrics import (
    compute_ngram_bpb,
    compute_pbp_audit,
    compute_renyi_efficiency,
    evaluate_ud_discontinuous_alignment,
)

SV_GLOB = "/home/dianegative/swe_llm/data/clean/fineweb2hq_swe/part-*.parquet"
EN_GLOB = "data/raw/HuggingFaceTB__smollm-corpus/fineweb-edu-dedup/train-*.parquet"
VAL_SV_PATH = Path("data/nltok_pilot_128k/raw_val/val_sv.json")
VAL_EN_PATH = Path("data/nltok_pilot_128k/raw_val/val_en.json")
UD_SV_PATH = Path("data/p08_nltok/ud/SV.conllu")
UD_EN_PATH = Path("data/p08_nltok/ud/EN.conllu")
OLD_128K_TOK_DIR = Path("data/nltok_pilot_128k/tokenizers")


def _doc_hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def collect_disjoint_train_docs(
    pattern: str,
    target_bytes: int,
    exclude_hashes: set[bytes],
    min_doc_bytes: int = 128,
    max_doc_bytes: int = 65536,
) -> list[str]:
    """Stream parquet files sequentially to collect target_bytes disjoint from exclude_hashes."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet files matched {pattern}")
    docs: list[str] = []
    acc = 0
    seen: set[bytes] = set(exclude_hashes)

    for f in files:
        if acc >= target_bytes:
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
                if h in seen:
                    continue
                seen.add(h)
                docs.append(s)
                acc += nb
                if acc >= target_bytes:
                    break
            if acc >= target_bytes:
                break
    if acc < target_bytes:
        raise RuntimeError(f"Collected {acc} < {target_bytes} bytes from {pattern}")
    return docs


def _summarize_split(
    tok: NLTokenizer,
    docs: list[str],
    streams: list[EncodedStream],
    train_streams: list[EncodedStream],
    disc_ids: set[int],
    verify_roundtrip: bool = True,
) -> dict[str, Any]:
    n_bytes = 0
    total_steps = 0
    total_base = 0
    total_disc = 0
    total_cross = 0
    rt_ok = 0
    tok_counts: Counter[int] = Counter()
    gap_hist: Counter[int] = Counter()
    per_rule_k0: Counter[int] = Counter()
    per_rule_kpos: Counter[int] = Counter()

    for d, st in zip(docs, streams):
        if verify_roundtrip:
            dec, diag = tok.decode(st.tokens, st.gaps, return_diag=True)
            if dec == d and diag["valid"]:
                rt_ok += 1
        n_bytes += len(d.encode("utf-8"))
        total_steps += st.lm_steps
        total_base += st.n_base_tokens
        total_disc += st.n_disc_matches
        total_cross += st.n_crossing_pairs
        tok_counts.update(st.tokens)
        if st.gaps is not None:
            for tid, g in zip(st.tokens, st.gaps):
                if g >= 0:
                    gap_hist[g] += 1
                    if g == 0:
                        per_rule_k0[tid] += 1
                    else:
                        per_rule_kpos[tid] += 1

    ngram = compute_ngram_bpb(
        train_streams=train_streams,
        test_streams=streams,
        test_utf8_bytes=n_bytes,
        v_total=tok.v_total,
        window_W=tok.window_W,
        mode=tok.mode,
    )

    k0_cnt = gap_hist.get(0, 0)
    kpos_cnt = sum(cnt for k, cnt in gap_hist.items() if k > 0)
    el_cnt = k0_cnt + kpos_cnt
    mean_gap_all = (
        sum(k * cnt for k, cnt in gap_hist.items()) / el_cnt if el_cnt > 0 else 0.0
    )
    mean_gap_pos = (
        sum(k * cnt for k, cnt in gap_hist.items() if k > 0) / kpos_cnt
        if kpos_cnt > 0
        else 0.0
    )

    active_total = len(tok_counts)
    active_disc = sum(1 for t in tok_counts if t in disc_ids)
    active_both_k0_kpos = sum(
        1 for t in disc_ids if per_rule_k0.get(t, 0) > 0 and per_rule_kpos.get(t, 0) > 0
    )
    active_only_k0 = sum(
        1 for t in disc_ids if per_rule_k0.get(t, 0) > 0 and per_rule_kpos.get(t, 0) == 0
    )
    active_only_kpos = sum(
        1 for t in disc_ids if per_rule_k0.get(t, 0) == 0 and per_rule_kpos.get(t, 0) > 0
    )

    top_rules = []
    for tid, cnt in tok_counts.most_common():
        if tid in disc_ids:
            c0 = per_rule_k0.get(tid, 0)
            cp = per_rule_kpos.get(tid, 0)
            top_rules.append(
                {
                    "id": tid,
                    "repr": tok.token_to_str(tid),
                    "total": cnt,
                    "k0": c0,
                    "kpos": cp,
                    "k0_pct": round(100.0 * c0 / max(1, c0 + cp), 1),
                }
            )
            if len(top_rules) >= 20:
                break

    return {
        "n_docs": len(docs),
        "n_bytes": n_bytes,
        "lm_steps": total_steps,
        "bytes_per_tok": n_bytes / max(1, total_steps),
        "bytes_per_base_tok": n_bytes / max(1, total_base),
        "roundtrip_exact": f"{rt_ok}/{len(docs)}",
        "roundtrip_ok": rt_ok == len(docs),
        "disc_matches": total_disc,
        "elastic_rate_pct": 100.0 * total_disc / max(1, total_steps),
        "k0_rate_pct": 100.0 * k0_cnt / max(1, total_steps),
        "kpos_rate_pct": 100.0 * kpos_cnt / max(1, total_steps),
        "k0_share_of_elastic_pct": 100.0 * k0_cnt / max(1, el_cnt) if el_cnt > 0 else 0.0,
        "gap_hist": {str(k): int(gap_hist.get(k, 0)) for k in range(tok.window_W + 1)},
        "mean_gap_all": mean_gap_all,
        "mean_gap_pos": mean_gap_pos,
        "n_crossing_pairs": total_cross,
        "crossing_pct_of_elastic": 100.0 * total_cross / max(1, total_disc) if total_disc > 0 else 0.0,
        "vocab_util_total": active_total / max(1, tok.v_total),
        "vocab_util_disc": active_disc / max(1, len(disc_ids)) if disc_ids else 0.0,
        "active_disc_rules": active_disc,
        "active_both_k0_kpos": active_both_k0_kpos,
        "active_both_pct": 100.0 * active_both_k0_kpos / max(1, active_disc) if active_disc > 0 else 0.0,
        "active_only_k0": active_only_k0,
        "active_only_kpos": active_only_kpos,
        "renyi_eff_2p5": compute_renyi_efficiency(tok_counts, alpha=2.5),
        **ngram,
        "top_disc_rules": top_rules,
    }


def build_arm_specs() -> list[dict[str, Any]]:
    """Define the controlled 26-arm SV+EN sweep matrix across V in {32k, 49k, 64k, 128k}."""
    specs: list[dict[str, Any]] = []

    for v_model, v_tag in [(32768, "32k"), (49152, "49k"), (65536, "64k")]:
        v_tok = v_model - 1
        specs.extend(
            [
                {
                    "name": f"v{v_tag}_b0",
                    "v_model": v_model,
                    "group": v_tag,
                    "label": "B0",
                    "train_kw": dict(mode="B0", v_total=v_tok, window_W=4, onset="late"),
                },
                {
                    "name": f"v{v_tag}_b1mw_late",
                    "v_model": v_model,
                    "group": v_tag,
                    "label": "B1-MW (late 0.8V)",
                    "train_kw": dict(
                        mode="B1-MW", v_total=v_tok, window_W=4, onset="late", stage2_rounds=24
                    ),
                },
                {
                    "name": f"v{v_tag}_b1mw_v16k",
                    "v_model": v_model,
                    "group": v_tag,
                    "label": "B1-MW (V_init=16k)",
                    "train_kw": dict(
                        mode="B1-MW",
                        v_total=v_tok,
                        window_W=4,
                        v_base_override=16384,
                        stage2_rounds=28,
                    ),
                },
                {
                    "name": f"v{v_tag}_nl2b_old",
                    "v_model": v_model,
                    "group": v_tag,
                    "label": "NL2b-old (late, no d0)",
                    "train_kw": dict(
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
                },
                {
                    "name": f"v{v_tag}_nl2b_u_v16k",
                    "v_model": v_model,
                    "group": v_tag,
                    "label": "NL2b-U (V_init=16k, d0)",
                    "train_kw": dict(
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
                    ),
                },
                {
                    "name": f"v{v_tag}_nl2b_u_v8k",
                    "v_model": v_model,
                    "group": v_tag,
                    "label": "NL2b-U (V_init=8k, d0)",
                    "train_kw": dict(
                        mode="NL2b",
                        v_total=v_tok,
                        window_W=4,
                        disc_policy="joint_elastic",
                        v_base_override=8192,
                        allow_d0=True,
                        min_split_frac=0.05,
                        min_pmi=0.0,
                        ban_punct_pairs=True,
                        scope_mode="punct_clause",
                        stage2_rounds=32,
                    ),
                },
            ]
        )

        # Mechanistic ablations at V=49k (middle sweet-spot vocab for 280M-0.5B):
        if v_tag == "49k":
            specs.extend(
                [
                    {
                        "name": "v49k_nl2b_u_v4k",
                        "v_model": v_model,
                        "group": "49k",
                        "label": "NL2b-U (V_init=4k, d0)",
                        "train_kw": dict(
                            mode="NL2b",
                            v_total=v_tok,
                            window_W=4,
                            disc_policy="joint_elastic",
                            v_base_override=4096,
                            allow_d0=True,
                            min_split_frac=0.05,
                            min_pmi=0.0,
                            ban_punct_pairs=True,
                            scope_mode="punct_clause",
                            stage2_rounds=36,
                        ),
                    },
                    {
                        "name": "v49k_nl2b_u_v16k_nod0",
                        "v_model": v_model,
                        "group": "49k",
                        "label": "NL2b-U (V_init=16k, NO d0)",
                        "train_kw": dict(
                            mode="NL2b",
                            v_total=v_tok,
                            window_W=4,
                            disc_policy="joint_elastic",
                            v_base_override=16384,
                            allow_d0=False,
                            min_split_frac=0.0,
                            min_pmi=0.0,
                            ban_punct_pairs=True,
                            scope_mode="punct_clause",
                            stage2_rounds=32,
                        ),
                    },
                    {
                        "name": "v49k_nl2b_u_v16k_pmi2",
                        "v_model": v_model,
                        "group": "49k",
                        "label": "NL2b-U (V_init=16k, d0, PMI>=2)",
                        "train_kw": dict(
                            mode="NL2b",
                            v_total=v_tok,
                            window_W=4,
                            disc_policy="joint_elastic",
                            v_base_override=16384,
                            allow_d0=True,
                            min_split_frac=0.05,
                            min_pmi=2.0,
                            ban_punct_pairs=True,
                            scope_mode="punct_clause",
                            stage2_rounds=32,
                        ),
                    },
                ]
            )

    # 128k reference tier (comparing against the exact existing 280M tokenizers!)
    v128_tok = 127999
    specs.extend(
        [
            {
                "name": "v128k_b0",
                "v_model": 128000,
                "group": "128k",
                "label": "B0 (existing 280M)",
                "load_dir": str(OLD_128K_TOK_DIR / "b0"),
            },
            {
                "name": "v128k_b1mw_late",
                "v_model": 128000,
                "group": "128k",
                "label": "B1-MW (existing 280M)",
                "load_dir": str(OLD_128K_TOK_DIR / "b1mw"),
            },
            {
                "name": "v128k_nl2b_old",
                "v_model": 128000,
                "group": "128k",
                "label": "NL2b-old (existing 280M)",
                "load_dir": str(OLD_128K_TOK_DIR / "nl2b"),
            },
            {
                "name": "v128k_b1mw_v16k",
                "v_model": 128000,
                "group": "128k",
                "label": "B1-MW (V_init=16k)",
                "train_kw": dict(
                    mode="B1-MW",
                    v_total=v128_tok,
                    window_W=4,
                    v_base_override=16384,
                    stage2_rounds=32,
                ),
            },
            {
                "name": "v128k_nl2b_u_v16k",
                "v_model": 128000,
                "group": "128k",
                "label": "NL2b-U (V_init=16k, d0)",
                "train_kw": dict(
                    mode="NL2b",
                    v_total=v128_tok,
                    window_W=4,
                    disc_policy="joint_elastic",
                    v_base_override=16384,
                    allow_d0=True,
                    min_split_frac=0.05,
                    min_pmi=0.0,
                    ban_punct_pairs=True,
                    scope_mode="punct_clause",
                    stage2_rounds=36,
                ),
            },
        ]
    )
    return specs


def render_markdown(results: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = results["meta"]
    lines.append("# Unified Elastic NL2b (`d ∈ {0..W}`, Zero Preset Quota) — Spark CPU Diagnostic Sweep")
    lines.append("")
    lines.append(
        f"- **Corpus:** `{meta['tok_train_mb']:.1f} MB` disjoint SV+EN train (`{meta['tok_train_docs']:,}` docs, 0 hash overlap with val) | "
        f"N-gram fit: `{meta['ngram_fit_mb']:.1f} MB` (`{meta['ngram_fit_docs']:,}` docs) | "
        f"Locked held-out val: `val_sv = {meta['val_sv_mb']:.2f} MB` (`{meta['val_sv_docs']:,}` docs) + "
        f"`val_en = {meta['val_en_mb']:.2f} MB` (`{meta['val_en_docs']:,}` docs)."
    )
    lines.append(
        "- **Strict Accounting:** All `H1` and Kneser-Ney `H2-KN` bpb figures strictly add Dirichlet-smoothed conditional gap cross-entropy "
        "`-log2 P_train(k | tok)` (`gap_cond_bpb`) for `NL2b`. All models verified 100.0% lossless on canonical & `p=0.15` dropout."
    )
    lines.append("")

    for grp in ["32k", "49k", "64k", "128k"]:
        arms = [a for a in results["arms"] if a["group"] == grp]
        if not arms:
            continue
        lines.append(f"## Vocab Tier `V = {grp}`")
        lines.append("")
        lines.append(
            "| Arm | `V_base` | `Contig` | `Elastic` (`%S2`) | `B/tok` (All / SV / EN) | "
            "`Elastic%` (`k=0` / `k≥1`) | `Shared%` | `KN+gap bpb` (All / SV / EN) | "
            "`gap_bpb` (`b/el`) | `Clause PBP` | `Enc MB/s` (`26.4GB@48c`) |"
        )
        lines.append(
            "|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|"
        )
        for a in arms:
            va = a["val_all"]
            vs = a["val_sv"]
            ve = a["val_en"]
            el_str = (
                f"{va['elastic_rate_pct']:.2f}% ({va['k0_rate_pct']:.2f}/{va['kpos_rate_pct']:.2f})"
                if a["n_disc"] > 0
                else "0.00%"
            )
            sh_str = f"{va['active_both_pct']:.1f}%" if a["n_disc"] > 0 else "—"
            gap_str = (
                f"{va['gap_cond_bpb']:.4f} ({va['mean_gap_bits_per_disc']:.2f}b)"
                if a["n_disc"] > 0
                else "0.0000"
            )
            lines.append(
                f"| `{a['name']}` | {a['v_base']:,} | {a['n_contig']:,} | "
                f"{a['n_disc']:,} ({a['pct_elastic_stage2']:.1f}%) | "
                f"**{va['bytes_per_tok']:.3f}** ({vs['bytes_per_tok']:.3f} / {ve['bytes_per_tok']:.3f}) | "
                f"{el_str} | {sh_str} | "
                f"**{va['h2_kn_total_bpb']:.4f}** ({vs['h2_kn_total_bpb']:.4f} / {ve['h2_kn_total_bpb']:.4f}) | "
                f"{gap_str} | {100.0 * a['pbp']['pbp_clause_open_frame_rate']:.2f}% | "
                f"{a['enc_mb_per_s']:.2f} ({a['est_26gb_48c_min']:.1f}m) |"
            )
        lines.append("")

    # UD Linguistic Alignment summary table (SV + EN)
    lines.append("## Universal Dependencies Gold Discontinuous Alignment (`SV.conllu` & `EN.conllu`)")
    lines.append("")
    lines.append(
        "| Arm | `SV steps/w` | `SV Split PV%` | `SV Double-Def%` | `SV Intra-Word Lemma%` | "
        "`EN steps/w` | `EN Split PV%` | `H1+gap bpb` | `Rényi 2.5` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in results["arms"]:
        us = a.get("ud_sv", {})
        ue = a.get("ud_en", {})
        lines.append(
            f"| `{a['name']}` | {us.get('ud_steps_per_word', 0.0):.3f} | "
            f"{100.0 * us.get('ud_split_particle_verb_disc_rate', 0.0):.1f}% | "
            f"{100.0 * us.get('ud_sv_double_def_disc_rate', 0.0):.1f}% | "
            f"{100.0 * us.get('ud_intra_word_lemma_disc_share_rate', 0.0):.1f}% | "
            f"{ue.get('ud_steps_per_word', 0.0):.3f} | "
            f"{100.0 * ue.get('ud_split_particle_verb_disc_rate', 0.0):.1f}% | "
            f"{a['val_all']['h1_total_bpb']:.4f} | {a['val_all']['renyi_eff_2p5']:.4f} |"
        )
    lines.append("")

    # Qualitative top learned rules for flagship arms
    lines.append("## Top 15 Held-Out Firing Elastic Rules (Selected Unified Arms)")
    lines.append("")
    show_names = {
        "v32k_nl2b_u_v16k",
        "v49k_nl2b_u_v16k",
        "v49k_nl2b_u_v8k",
        "v49k_nl2b_u_v4k",
        "v49k_nl2b_u_v16k_nod0",
        "v49k_nl2b_u_v16k_pmi2",
        "v64k_nl2b_u_v16k",
        "v128k_nl2b_u_v16k",
    }
    for a in results["arms"]:
        if a["name"] not in show_names:
            continue
        lines.append(f"### `{a['name']}` ({a['label']})")
        sv_top = ", ".join(
            f"`{r['repr']}` ({r['k0']}:{r['kpos']})" for r in a["val_sv"]["top_disc_rules"][:12]
        )
        en_top = ", ".join(
            f"`{r['repr']}` ({r['k0']}:{r['kpos']})" for r in a["val_en"]["top_disc_rules"][:12]
        )
        lines.append(f"- **SV top (`k=0 : k≥1`):** {sv_top}")
        lines.append(f"- **EN top (`k=0 : k≥1`):** {en_top}")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-mb", type=float, default=80.0, help="Total SV+EN tokenizer train MB")
    ap.add_argument("--ngram-fit-docs", type=int, default=6000, help="Disjoint train docs to fit n-gram LM")
    ap.add_argument("--out-json", default="reports/phase1_local/nltok_elastic_cpu_sweep.json")
    ap.add_argument("--out-md", default="reports/phase1_local/nltok_elastic_cpu_sweep.md")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    t_all = time.time()

    val_sv: list[str] = json.loads(VAL_SV_PATH.read_text(encoding="utf-8"))
    val_en: list[str] = json.loads(VAL_EN_PATH.read_text(encoding="utf-8"))
    val_all = val_sv + val_en
    val_hashes = {_doc_hash(d) for d in val_all}

    MB = 1_000_000
    half_tok = int(args.tok_mb * 0.5 * MB)
    print(f"[sweep] Loading {args.tok_mb:.1f} MB disjoint SV+EN train docs...", flush=True)
    sv_train = collect_disjoint_train_docs(SV_GLOB, half_tok, exclude_hashes=val_hashes)
    en_train = collect_disjoint_train_docs(EN_GLOB, half_tok, exclude_hashes=val_hashes)

    # Verify strict 0 overlap with val
    tr_hashes = {_doc_hash(d) for d in sv_train} | {_doc_hash(d) for d in en_train}
    assert len(tr_hashes & val_hashes) == 0, "Data leakage detected between train and val!"

    rng = random.Random(args.seed)
    tok_train_docs = sv_train + en_train
    rng.shuffle(tok_train_docs)

    # Balanced n-gram fit subset (exact same docs for every arm!)
    n_half_fit = min(args.ngram_fit_docs // 2, len(sv_train), len(en_train))
    ngram_fit_docs = sv_train[:n_half_fit] + en_train[:n_half_fit]
    ngram_fit_bytes = sum(len(d.encode("utf-8")) for d in ngram_fit_docs)
    val_sv_bytes = sum(len(d.encode("utf-8")) for d in val_sv)
    val_en_bytes = sum(len(d.encode("utf-8")) for d in val_en)
    val_all_bytes = val_sv_bytes + val_en_bytes

    print(
        f"[sweep] Ready in {time.time() - t_all:.1f}s: "
        f"train={len(tok_train_docs):,} docs ({sum(len(d.encode()) for d in tok_train_docs)/MB:.1f} MB), "
        f"ngram_fit={len(ngram_fit_docs):,} docs ({ngram_fit_bytes/MB:.1f} MB), "
        f"val_sv={len(val_sv):,} ({val_sv_bytes/MB:.2f} MB), "
        f"val_en={len(val_en):,} ({val_en_bytes/MB:.2f} MB)",
        flush=True,
    )

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "meta": {
            "tok_train_docs": len(tok_train_docs),
            "tok_train_mb": sum(len(d.encode("utf-8")) for d in tok_train_docs) / MB,
            "ngram_fit_docs": len(ngram_fit_docs),
            "ngram_fit_mb": ngram_fit_bytes / MB,
            "val_sv_docs": len(val_sv),
            "val_sv_mb": val_sv_bytes / MB,
            "val_en_docs": len(val_en),
            "val_en_mb": val_en_bytes / MB,
            "seed": args.seed,
        },
        "arms": [],
    }

    base_tok_cache: dict = {}
    base_enc_cache: dict = {}
    specs = build_arm_specs()
    drop_sample = val_sv[:250] + val_en[:250]

    for idx, spec in enumerate(specs, start=1):
        name = spec["name"]
        t0 = time.time()
        print(f"\n[{idx}/{len(specs)}] Running {name} ({spec['label']})...", flush=True)
        if "load_dir" in spec:
            tok = NLTokenizer.load(spec["load_dir"])
            train_s = 0.0
        else:
            tok = train_nl_tokenizer(
                tok_train_docs,
                **spec["train_kw"],
                base_tok_cache=base_tok_cache,
                base_enc_cache=base_enc_cache,
                cache_key=f"sven_{int(args.tok_mb)}mb",
            )
            train_s = time.time() - t0

        # Measure single-core wall-clock encoding throughput on locked 16 MB val_all
        t_enc0 = time.time()
        val_sv_st = tok.encode_batch(val_sv)
        val_en_st = tok.encode_batch(val_en)
        enc_s = time.time() - t_enc0
        enc_mb_s = (val_all_bytes / MB) / max(enc_s, 1e-6)
        # Conservative 40x parallel speedup on 48 Hopper cores for 26.4 GB (26,400 MB)
        est_26gb_48c_min = (26400.0 / max(enc_mb_s * 40.0, 1e-6)) / 60.0

        # Fit n-gram + conditional gap model on disjoint train subset
        fit_st = tok.encode_batch(ngram_fit_docs)

        # Verify p=0.15 derivation dropout 100% lossless round-trip
        drop_rng = random.Random(args.seed + 999)
        drop_sts = tok.encode_batch(drop_sample, derivation_dropout=0.15, rng=drop_rng)
        drop_ok = sum(
            1
            for d, st in zip(drop_sample, drop_sts)
            if tok.decode(st.tokens, st.gaps) == d
        )
        assert drop_ok == len(drop_sample), f"Dropout round-trip failed for {name}: {drop_ok}/{len(drop_sample)}"

        disc_ids = {r.tok_id for r in tok.disc_rules}
        res_sv = _summarize_split(tok, val_sv, val_sv_st, fit_st, disc_ids, verify_roundtrip=True)
        res_en = _summarize_split(tok, val_en, val_en_st, fit_st, disc_ids, verify_roundtrip=True)
        res_all = _summarize_split(
            tok, val_all, val_sv_st + val_en_st, fit_st, disc_ids, verify_roundtrip=False
        )
        # All docs already verified in res_sv & res_en
        assert res_sv["roundtrip_ok"] and res_en["roundtrip_ok"], f"Canonical round-trip failed for {name}!"
        res_all["roundtrip_exact"] = f"{len(val_all)}/{len(val_all)}"
        res_all["roundtrip_ok"] = True

        pbp = compute_pbp_audit(tok, val_all, n_cuts=600, seed=args.seed)
        ud_sv = evaluate_ud_discontinuous_alignment(tok, UD_SV_PATH, lang="SV", max_sents=1000)
        ud_en = evaluate_ud_discontinuous_alignment(tok, UD_EN_PATH, lang="EN", max_sents=1000)

        n_c = len(tok.contig_merges)
        n_d = len(tok.disc_rules)
        n_s2 = n_c + n_d
        arm_rec = {
            "name": name,
            "group": spec["group"],
            "label": spec["label"],
            "mode": tok.mode,
            "v_model": spec["v_model"],
            "v_tok": tok.v_total,
            "actual_vocab_size": tok.actual_vocab_size,
            "v_base": tok.v_base,
            "n_contig": n_c,
            "n_disc": n_d,
            "pct_elastic_stage2": 100.0 * n_d / max(1, n_s2) if n_s2 > 0 else 0.0,
            "pct_elastic_vtotal": 100.0 * n_d / max(1, tok.v_total),
            "n_scope_walls": len(tok.scope_wall_ids),
            "unified_heap": tok.unified_heap,
            "allow_d0": tok.allow_d0,
            "train_s": round(train_s, 2),
            "enc_val_s": round(enc_s, 2),
            "enc_mb_per_s": round(enc_mb_s, 3),
            "est_26gb_48c_min": round(est_26gb_48c_min, 2),
            "drop15_roundtrip": f"{drop_ok}/{len(drop_sample)}",
            "meta": tok.meta,
            "pbp": pbp,
            "ud_sv": ud_sv,
            "ud_en": ud_en,
            "val_sv": res_sv,
            "val_en": res_en,
            "val_all": res_all,
        }
        results["arms"].append(arm_rec)

        print(
            f"  -> train={train_s:.1f}s | V={tok.actual_vocab_size:,} (base={tok.v_base:,}, c={n_c:,}, el={n_d:,} [{arm_rec['pct_elastic_stage2']:.1f}% S2]) | "
            f"B/tok={res_all['bytes_per_tok']:.3f} (SV {res_sv['bytes_per_tok']:.3f} / EN {res_en['bytes_per_tok']:.3f}) | "
            f"el={res_all['elastic_rate_pct']:.2f}% (k0={res_all['k0_rate_pct']:.2f}%, k+={res_all['kpos_rate_pct']:.2f}%, shared={res_all['active_both_pct']:.1f}%) | "
            f"KN+gap={res_all['h2_kn_total_bpb']:.4f} (gap={res_all['gap_cond_bpb']:.4f}) | "
            f"clausePBP={100*pbp['pbp_clause_open_frame_rate']:.2f}% | "
            f"enc={enc_mb_s:.2f} MB/s",
            flush=True,
        )

        # Incremental save after every arm
        out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        out_md.write_text(render_markdown(results), encoding="utf-8")

    print(f"\n[sweep] ALL {len(specs)} ARMS COMPLETE in {time.time() - t_all:.1f}s!", flush=True)
    print(f"  JSON: {out_json}", flush=True)
    print(f"  MD:   {out_md}", flush=True)


if __name__ == "__main__":
    main()
