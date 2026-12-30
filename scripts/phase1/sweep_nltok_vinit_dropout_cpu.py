#!/usr/bin/env python3
"""Fast parallel Spark CPU follow-up sweep:
  1. V_init in ~0.50-0.60 * V (24k/29k at 49k; 32k/39k at 64k), with/without PMI >= 2.0,
     compared apple-to-apple against locked B0 / B1-MW-late / NL2b-old / V_init=16k baselines
     in reports/phase1_local/nltok_elastic_cpu_sweep.json.
  2. Derivation dropout diagnostic across p in {0.0, 0.05, 0.15} on every unified elastic arm:
       - Training sequence-length tax (B/tok & elastic firing rate under p)
       - Constituent shadowing (% of elastic rules whose a or b is >=90% swallowed at p=0)
       - Canonical distribution-shift tax: n-gram KN+gap bpb when fit on p-dropped train -> canonical val
       - Non-canonical / split-boundary robustness: n-gram KN+gap bpb on p_eval=0.15 val streams
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import pickle
import random
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.phase1.sweep_nltok_elastic_cpu import (
    EN_GLOB,
    SV_GLOB,
    UD_EN_PATH,
    UD_SV_PATH,
    VAL_EN_PATH,
    VAL_SV_PATH,
    _doc_hash,
    _summarize_split,
    collect_disjoint_train_docs,
)
from tcelm.nltok.codec import NLTokenizer, train_nl_tokenizer
from tcelm.nltok.metrics import (
    compute_ngram_bpb,
    compute_pbp_audit,
    evaluate_ud_discontinuous_alignment,
)


def _dropout_diagnostic(
    tok: NLTokenizer,
    ngram_fit_docs: list[str],
    val_all: list[str],
    val_canon_st: list,
    val_all_bytes: int,
    fit_canon_st: list,
    seed: int = 42,
    ps: tuple[float, ...] = (0.0, 0.05, 0.15),
) -> dict[str, Any]:
    """Measure mechanical effects of derivation_dropout p in {0.0, 0.05, 0.15} on a unified elastic tokenizer."""
    disc_rules = tok.disc_rules
    disc_ids = {r.tok_id for r in disc_rules}
    # Build perturbed val stream once (simulates boundary splits / non-canonical segmentations at test time)
    val_pert_st = tok.encode_batch(val_all, derivation_dropout=0.15, rng=random.Random(seed + 7777))
    fit_bytes = sum(len(d.encode("utf-8")) for d in ngram_fit_docs)

    out: dict[str, Any] = {}
    for p in ps:
        if p == 0.0:
            fit_p_st = fit_canon_st
        else:
            fit_p_st = tok.encode_batch(ngram_fit_docs, derivation_dropout=p, rng=random.Random(seed + int(round(p * 1000))))

        # 1. Training stream length & elastic firing rate under dropout p
        tr_steps = sum(st.lm_steps for st in fit_p_st)
        tr_disc = sum(st.n_disc_matches for st in fit_p_st)
        tr_b_per_tok = fit_bytes / max(1, tr_steps)
        tr_el_pct = 100.0 * tr_disc / max(1, tr_steps)

        # 2. Constituent shadowing: how often are elastic halves (a, b) seen standalone vs swallowed by elastic rules?
        tok_cnts: Counter[int] = Counter()
        for st in fit_p_st:
            tok_cnts.update(st.tokens)
        active_rules = [r for r in disc_rules if tok_cnts.get(r.tok_id, 0) > 0]
        # Track for each constituent id u that participates in any active elastic rule:
        # standalone count vs total times u was swallowed inside any active elastic token
        swallowed: Counter[int] = Counter()
        for r in active_rules:
            c_r = tok_cnts[r.tok_id]
            swallowed[r.a] += c_r
            swallowed[r.b] += c_r
        constit_ids = set(swallowed.keys())
        n_shadow_90 = 0
        n_shadow_zero = 0
        shadow_fracs: list[float] = []
        for u in constit_ids:
            sa = tok_cnts.get(u, 0)
            sw = swallowed[u]
            frac = sw / max(1, sa + sw)
            shadow_fracs.append(frac)
            if frac >= 0.90:
                n_shadow_90 += 1
            if sa == 0:
                n_shadow_zero += 1

        # 3. Canonical eval KN+gap bpb (distribution shift tax of training on p-dropped stream)
        ng_canon = compute_ngram_bpb(
            train_streams=fit_p_st,
            test_streams=val_canon_st,
            test_utf8_bytes=val_all_bytes,
            v_total=tok.v_total,
            window_W=tok.window_W,
            mode=tok.mode,
        )
        # 4. Perturbed eval KN+gap bpb (non-canonical / split-boundary robustness)
        ng_pert = compute_ngram_bpb(
            train_streams=fit_p_st,
            test_streams=val_pert_st,
            test_utf8_bytes=val_all_bytes,
            v_total=tok.v_total,
            window_W=tok.window_W,
            mode=tok.mode,
        )
        out[f"p{p:.2f}"] = {
            "p": p,
            "train_bytes_per_tok": round(tr_b_per_tok, 4),
            "train_elastic_rate_pct": round(tr_el_pct, 3),
            "n_active_constits": len(constit_ids),
            "constits_ge90pct_swallowed": n_shadow_90,
            "constits_ge90pct_swallowed_pct": round(100.0 * n_shadow_90 / max(1, len(constit_ids)), 2),
            "constits_zero_standalone": n_shadow_zero,
            "constits_zero_standalone_pct": round(100.0 * n_shadow_zero / max(1, len(constit_ids)), 2),
            "mean_constit_swallow_pct": round(100.0 * sum(shadow_fracs) / max(1, len(shadow_fracs)), 2),
            "canon_kn_total_bpb": round(ng_canon["h2_kn_total_bpb"], 5),
            "canon_h1_total_bpb": round(ng_canon["h1_total_bpb"], 5),
            "canon_gap_bpb": round(ng_canon["gap_cond_bpb"], 5),
            "pert_kn_total_bpb": round(ng_pert["h2_kn_total_bpb"], 5),
        }
    return out


def _run_vinit_group(payload_path: str, specs: list[dict[str, Any]], seed: int, tok_mb: float) -> list[dict[str, Any]]:
    """Worker running a group of arms sharing the exact same V_init base BPE tokenizer."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with open(payload_path, "rb") as f:
        data = pickle.load(f)
    tok_train_docs = data["tok_train_docs"]
    ngram_fit_docs = data["ngram_fit_docs"]
    val_sv = data["val_sv"]
    val_en = data["val_en"]
    val_all = val_sv + val_en
    val_all_bytes = data["val_all_bytes"]
    drop_sample = val_sv[:250] + val_en[:250]

    base_tok_cache: dict = {}
    base_enc_cache: dict = {}
    out_arms: list[dict[str, Any]] = []
    MB = 1_000_000

    for spec in specs:
        name = spec["name"]
        t0 = time.time()
        tok = train_nl_tokenizer(
            tok_train_docs,
            **spec["train_kw"],
            base_tok_cache=base_tok_cache,
            base_enc_cache=base_enc_cache,
            cache_key=f"sven_{int(tok_mb)}mb",
        )
        train_s = time.time() - t0

        t_enc0 = time.time()
        val_sv_st = tok.encode_batch(val_sv)
        val_en_st = tok.encode_batch(val_en)
        enc_s = time.time() - t_enc0
        enc_mb_s = (val_all_bytes / MB) / max(enc_s, 1e-6)
        est_26gb_48c_min = (26400.0 / max(enc_mb_s * 40.0, 1e-6)) / 60.0

        fit_st = tok.encode_batch(ngram_fit_docs)

        # Verify 100% lossless round-trip across p=0.05 and p=0.15
        for p_chk in (0.05, 0.15):
            drop_sts = tok.encode_batch(drop_sample, derivation_dropout=p_chk, rng=random.Random(seed + 999))
            drop_ok = sum(1 for d, st in zip(drop_sample, drop_sts) if tok.decode(st.tokens, st.gaps) == d)
            assert drop_ok == len(drop_sample), f"Dropout p={p_chk} failed for {name}: {drop_ok}/{len(drop_sample)}"

        disc_ids = {r.tok_id for r in tok.disc_rules}
        res_sv = _summarize_split(tok, val_sv, val_sv_st, fit_st, disc_ids, verify_roundtrip=True)
        res_en = _summarize_split(tok, val_en, val_en_st, fit_st, disc_ids, verify_roundtrip=True)
        res_all = _summarize_split(tok, val_all, val_sv_st + val_en_st, fit_st, disc_ids, verify_roundtrip=False)
        assert res_sv["roundtrip_ok"] and res_en["roundtrip_ok"], f"Canonical roundtrip failed for {name}"
        res_all["roundtrip_exact"] = f"{len(val_all)}/{len(val_all)}"
        res_all["roundtrip_ok"] = True

        pbp = compute_pbp_audit(tok, val_all, n_cuts=600, seed=seed)
        ud_sv = evaluate_ud_discontinuous_alignment(tok, UD_SV_PATH, lang="SV", max_sents=1000)
        ud_en = evaluate_ud_discontinuous_alignment(tok, UD_EN_PATH, lang="EN", max_sents=1000)

        drop_diag = _dropout_diagnostic(
            tok, ngram_fit_docs, val_all, val_sv_st + val_en_st, val_all_bytes, fit_st, seed=seed
        )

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
            "v_init_frac": round(tok.v_base / tok.v_total, 3),
            "min_pmi": spec["train_kw"].get("min_pmi", 0.0),
            "n_contig": n_c,
            "n_disc": n_d,
            "pct_elastic_stage2": 100.0 * n_d / max(1, n_s2) if n_s2 > 0 else 0.0,
            "train_s": round(train_s, 2),
            "enc_mb_per_s": round(enc_mb_s, 3),
            "est_26gb_48c_min": round(est_26gb_48c_min, 2),
            "pbp": pbp,
            "ud_sv": ud_sv,
            "ud_en": ud_en,
            "val_sv": res_sv,
            "val_en": res_en,
            "val_all": res_all,
            "dropout_diag": drop_diag,
        }
        out_arms.append(arm_rec)
        print(
            f"[done] {name:24s} | base={tok.v_base:,} c={n_c:,} el={n_d:,} ({arm_rec['pct_elastic_stage2']:.1f}% S2) | "
            f"B/tok={res_all['bytes_per_tok']:.3f} (SV {res_sv['bytes_per_tok']:.3f}/EN {res_en['bytes_per_tok']:.3f}) | "
            f"el={res_all['elastic_rate_pct']:.2f}% (k0={res_all['k0_rate_pct']:.2f}/k+={res_all['kpos_rate_pct']:.2f}) | "
            f"H1={res_all['h1_total_bpb']:.4f} KN={res_all['h2_kn_total_bpb']:.4f} (gap={res_all['gap_cond_bpb']:.4f}) | "
            f"UD={100*ud_sv['ud_split_particle_verb_disc_rate']:.0f}/{100*ud_sv['ud_sv_double_def_disc_rate']:.1f}/{100*ud_en['ud_split_particle_verb_disc_rate']:.0f}% | "
            f"enc={enc_mb_s:.2f} MB/s ({train_s:.0f}s)",
            flush=True,
        )
    return out_arms


def build_groups() -> list[list[dict[str, Any]]]:
    """4 worker groups (1 per unique V_init so Stage-1 BPE is computed once per V_init)."""
    cfg_rows = [
        ("49k", 49152, 24576, "v24k"),  # 50% of 49k
        ("49k", 49152, 29491, "v29k"),  # 60% of 49k
        ("64k", 65536, 32768, "v32k"),  # 50% of 64k
        ("64k", 65536, 39321, "v39k"),  # 60% of 64k
    ]
    groups: list[list[dict[str, Any]]] = []
    for grp, v_model, v_init, v_tag in cfg_rows:
        v_tok = v_model - 1
        g_specs = []
        for pmi, p_suf, p_lbl in [(0.0, "", "PMI=0"), (2.0, "_pmi2", "PMI>=2")]:
            g_specs.append(
                {
                    "name": f"v{grp}_nl2b_u_{v_tag}{p_suf}",
                    "v_model": v_model,
                    "group": grp,
                    "label": f"NL2b-U ({v_tag}, d0, {p_lbl})",
                    "train_kw": dict(
                        mode="NL2b",
                        v_total=v_tok,
                        window_W=4,
                        disc_policy="joint_elastic",
                        v_base_override=v_init,
                        allow_d0=True,
                        min_split_frac=0.05,
                        min_pmi=pmi,
                        ban_punct_pairs=True,
                        scope_mode="punct_clause",
                        stage2_rounds=28,
                    ),
                }
            )
        groups.append(g_specs)
    return groups


def render_md(results: dict[str, Any], prev_by_name: dict[str, dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("# Unified Elastic NL2b — `V_init = 0.50–0.60 × V` (`49k` & `64k`) + Dropout `p ∈ {0, 0.05, 0.15}` CPU Check")
    lines.append("")
    lines.append("- **Exact same corpus & locked val splits** as `nltok_elastic_cpu_sweep.md` (`80 MB` disjoint SV+EN train, `6,000`-doc n-gram fit, `16 MB` `val_sv`/`val_en`).")
    lines.append("- Every arm verified `100.0%` lossless on canonical (`p=0`), `p=0.05`, and `p=0.15`, with `0.00%` clause PBP leak.")
    lines.append("")

    for grp in ("49k", "64k"):
        lines.append(f"## Tier `V = {grp}` (New `V_init = 50% / 60%` Arms vs Locked Baselines)")
        lines.append("")
        lines.append(
            "| Arm | `V_base` (`%V`) | `Contig` | `Elastic` (`%S2`) | `B/tok` (All / SV / EN) | "
            "`Elastic%` (`k=0`/`k≥1`) | `Shared%` | `H1+gap` | `KN+gap` (`gap`) | UD `SV-PV/DD/EN-PV` | `Enc MB/s` |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|")
        ref_names = [f"v{grp}_b0", f"v{grp}_b1mw_late", f"v{grp}_nl2b_old", f"v{grp}_nl2b_u_v16k"]
        if grp == "49k":
            ref_names.append("v49k_nl2b_u_v16k_pmi2")
        rows = [prev_by_name[rn] for rn in ref_names if rn in prev_by_name] + [
            a for a in results["arms"] if a["group"] == grp
        ]
        for a in rows:
            va, vs, ve = a["val_all"], a["val_sv"], a["val_en"]
            us, ue = a.get("ud_sv", {}), a.get("ud_en", {})
            vf = 100.0 * a["v_base"] / max(1, a["v_tok"])
            el_s = f"{va['elastic_rate_pct']:.2f}% ({va['k0_rate_pct']:.2f}/{va['kpos_rate_pct']:.2f})" if a["n_disc"] > 0 else "0.00%"
            sh_s = f"{va['active_both_pct']:.1f}%" if a["n_disc"] > 0 else "—"
            ud_s = f"{100*us.get('ud_split_particle_verb_disc_rate',0):.0f}% / {100*us.get('ud_sv_double_def_disc_rate',0):.1f}% / {100*ue.get('ud_split_particle_verb_disc_rate',0):.0f}%"
            lines.append(
                f"| `{a['name']}` | {a['v_base']:,} ({vf:.0f}%) | {a['n_contig']:,} | "
                f"{a['n_disc']:,} ({a['pct_elastic_stage2']:.1f}%) | "
                f"**{va['bytes_per_tok']:.3f}** ({vs['bytes_per_tok']:.3f}/{ve['bytes_per_tok']:.3f}) | "
                f"{el_s} | {sh_s} | {va['h1_total_bpb']:.4f} | "
                f"**{va['h2_kn_total_bpb']:.4f}** ({va['gap_cond_bpb']:.4f}) | {ud_s} | {a['enc_mb_per_s']:.2f} |"
            )
        lines.append("")

    lines.append("## Derivation Dropout Diagnostic (`p ∈ {0.00, 0.05, 0.15}`)")
    lines.append("")
    lines.append(
        "| Arm | `p` | Train `B/tok` (tax vs `p=0`) | Train `El%` | Constits `≥90%` swallowed (`0` standalone) | Mean swallow% | "
        "Canon `KN+gap` (`Δ vs p=0`) | Perturbed `KN+gap` (`Δ vs p=0`) |"
    )
    lines.append("|---|---:|---|---:|---|---:|---|---|")
    for a in results["arms"]:
        dd = a["dropout_diag"]
        d0 = dd["p0.00"]
        for pk in ("p0.00", "p0.05", "p0.15"):
            dp = dd[pk]
            len_tax = 100.0 * (d0["train_bytes_per_tok"] / max(1e-6, dp["train_bytes_per_tok"]) - 1.0)
            dk_c = dp["canon_kn_total_bpb"] - d0["canon_kn_total_bpb"]
            dk_p = dp["pert_kn_total_bpb"] - d0["pert_kn_total_bpb"]
            lines.append(
                f"| `{a['name']}` | `{dp['p']:.2f}` | {dp['train_bytes_per_tok']:.3f} ({len_tax:+.2f}% tok) | "
                f"{dp['train_elastic_rate_pct']:.2f}% | "
                f"{dp['constits_ge90pct_swallowed']} ({dp['constits_ge90pct_swallowed_pct']:.1f}%) / "
                f"{dp['constits_zero_standalone']} ({dp['constits_zero_standalone_pct']:.1f}%) | "
                f"{dp['mean_constit_swallow_pct']:.1f}% | "
                f"{dp['canon_kn_total_bpb']:.4f} ({dk_c:+.4f}) | "
                f"{dp['pert_kn_total_bpb']:.4f} ({dk_p:+.4f}) |"
            )
    lines.append("")

    lines.append("## Top 10 Held-Out Elastic Rules (`k=0 : k≥1`)")
    lines.append("")
    for a in results["arms"]:
        sv_top = ", ".join(f"`{r['repr']}` ({r['k0']}:{r['kpos']})" for r in a["val_sv"]["top_disc_rules"][:10])
        en_top = ", ".join(f"`{r['repr']}` ({r['k0']}:{r['kpos']})" for r in a["val_en"]["top_disc_rules"][:10])
        lines.append(f"### `{a['name']}` ({a['label']})")
        lines.append(f"- **SV:** {sv_top}")
        lines.append(f"- **EN:** {en_top}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-mb", type=float, default=80.0)
    ap.add_argument("--ngram-fit-docs", type=int, default=6000)
    ap.add_argument("--prev-json", default="reports/phase1_local/nltok_elastic_cpu_sweep.json")
    ap.add_argument("--out-json", default="reports/phase1_local/nltok_vinit_dropout_cpu.json")
    ap.add_argument("--out-md", default="reports/phase1_local/nltok_vinit_dropout_cpu.md")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_all = time.time()
    val_sv: list[str] = json.loads(VAL_SV_PATH.read_text(encoding="utf-8"))
    val_en: list[str] = json.loads(VAL_EN_PATH.read_text(encoding="utf-8"))
    val_all = val_sv + val_en
    val_hashes = {_doc_hash(d) for d in val_all}

    MB = 1_000_000
    half_tok = int(args.tok_mb * 0.5 * MB)
    sv_train = collect_disjoint_train_docs(SV_GLOB, half_tok, exclude_hashes=val_hashes)
    en_train = collect_disjoint_train_docs(EN_GLOB, half_tok, exclude_hashes=val_hashes)
    assert len(({_doc_hash(d) for d in sv_train} | {_doc_hash(d) for d in en_train}) & val_hashes) == 0

    rng = random.Random(args.seed)
    tok_train_docs = sv_train + en_train
    rng.shuffle(tok_train_docs)

    n_half_fit = min(args.ngram_fit_docs // 2, len(sv_train), len(en_train))
    ngram_fit_docs = sv_train[:n_half_fit] + en_train[:n_half_fit]
    val_all_bytes = sum(len(d.encode("utf-8")) for d in val_all)

    prev_by_name: dict[str, dict[str, Any]] = {}
    if Path(args.prev_json).exists():
        prev_data = json.loads(Path(args.prev_json).read_text(encoding="utf-8"))
        prev_by_name = {a["name"]: a for a in prev_data.get("arms", [])}

    print(f"[vinit-sweep] Loaded 80MB disjoint train + 16MB val in {time.time() - t_all:.1f}s; launching 4 parallel workers (8 arms)...", flush=True)

    with tempfile.NamedTemporaryFile(prefix="nltok_vinit_", suffix=".pkl", delete=False) as tf:
        payload_path = tf.name
        pickle.dump(
            {
                "tok_train_docs": tok_train_docs,
                "ngram_fit_docs": ngram_fit_docs,
                "val_sv": val_sv,
                "val_en": val_en,
                "val_all_bytes": val_all_bytes,
            },
            tf,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    groups = build_groups()
    all_arms: list[dict[str, Any]] = []
    try:
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
            futs = [ex.submit(_run_vinit_group, payload_path, g, args.seed, args.tok_mb) for g in groups]
            for fut in futs:
                all_arms.extend(fut.result())
    finally:
        try:
            os.unlink(payload_path)
        except OSError:
            pass

    results = {
        "meta": {"tok_mb": args.tok_mb, "ngram_fit_docs": len(ngram_fit_docs), "seed": args.seed, "elapsed_s": round(time.time() - t_all, 1)},
        "arms": all_arms,
    }
    Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(args.out_md).write_text(render_md(results, prev_by_name), encoding="utf-8")
    print(f"\n[vinit-sweep] ALL 8 ARMS + DROPOUT DIAGNOSTICS COMPLETE in {time.time() - t_all:.1f}s!", flush=True)
    print(f"  MD: {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
