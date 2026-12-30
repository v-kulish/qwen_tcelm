#!/usr/bin/env python3
"""Exhaustive CPU diagnostic sweep for NL2b-U (joint_elastic, allow_d0=True) under Fix N1
(`min_pmi` + `min_split_pmi` + `min_split_frac` + `max_gap_entropy`).

Audits EVERY old problem AND potential new failure mode on SV+EN:
  1. Compression & LM proxies: B/tok (SV/EN/All), gap_0 continuous-clause B/tok vs B1-MW,
     H1_total_bpb, H2_KN_total_bpb, exact gap_cond_bpb & H(k|rule).
  2. d=0 & stopword/contraction pollution: % d=0 firings, % rules >=90% d=0, % H(k|rule)
     from >=50%-d0 rules, % active rules genuinely shared across d=0 & d>=1, stopword-pair
     count, contraction/URL fragment count, top-10 rules & top-8 gap-cost rules.
  3. 512 Minimal-Pairs audit (SV-PV, SV-DD, EN-PC, Delim): good-only hits vs ungrammatical
     bad-only hijacks (e.g. ' the' [_] ' of' corrupting EN-PC).
  4. Hard correctness & new-problem checks: 100% lossless round-trip (p=0.0, 0.05, 0.50),
     0 OOB gaps, 0.0% clause-wall leaks, dead-rule fraction on val, constituent shadowing,
     and UD SV+EN discontinuous syntactic alignment.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.phase1.eval_nltok_pilot import build_minimal_pairs, extract_gap_stratified_clauses
from scripts.phase1.sweep_nltok_elastic_cpu import (
    EN_GLOB,
    SV_GLOB,
    UD_EN_PATH,
    UD_SV_PATH,
    VAL_EN_PATH,
    VAL_SV_PATH,
    collect_disjoint_train_docs,
)
from tcelm.nltok.codec import NLTokenizer, train_nl_tokenizer
from tcelm.nltok.metrics import (
    compute_ngram_bpb,
    compute_pbp_audit,
    evaluate_ud_discontinuous_alignment,
)

STOPWORDS = {
    "the", "of", "to", "a", "in", "is", "that", "for", "on", "with", "as", "by", "at", "from", "an",
    "be", "are", "was", "were", "it", "this", "or", "and", "have", "has", "had", "can", "will",
    "och", "i", "att", "det", "som", "en", "på", "är", "av", "för", "med", "till", "den", "har",
    "de", "inte", "om", "ett", "men", "var", "jag", "sig", "från", "vi", "så", "kan", "man", "när",
}


def _norm_word(s: str) -> str:
    return s.strip().lower()


def _audit_arm(
    tok: NLTokenizer,
    spec: dict[str, Any],
    ngram_fit_docs: list[str],
    val_sv: list[str],
    val_en: list[str],
    val_all_bytes: int,
    g0_sv: list[str],
    g0_en: list[str],
    mp_suites: dict[str, list[dict]],
    ud_sv_path: Path,
    ud_en_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    val_all = val_sv + val_en
    t_enc = time.time()
    val_sv_st = tok.encode_batch(val_sv, derivation_dropout=0.0)
    val_en_st = tok.encode_batch(val_en, derivation_dropout=0.0)
    val_all_st = val_sv_st + val_en_st
    fit_st = tok.encode_batch(ngram_fit_docs, derivation_dropout=0.0)
    enc_s = time.time() - t_enc

    sv_bytes = sum(len(d.encode("utf-8")) for d in val_sv)
    en_bytes = sum(len(d.encode("utf-8")) for d in val_en)
    sv_toks = sum(st.lm_steps for st in val_sv_st)
    en_toks = sum(st.lm_steps for st in val_en_st)
    all_toks = sv_toks + en_toks

    # 1. Continuous-clause (gap_0) B/tok check
    g0_sv_st = tok.encode_batch(g0_sv, derivation_dropout=0.0)
    g0_en_st = tok.encode_batch(g0_en, derivation_dropout=0.0)
    g0_sv_bt = sum(len(s.encode("utf-8")) for s in g0_sv) / max(1, sum(st.lm_steps for st in g0_sv_st))
    g0_en_bt = sum(len(s.encode("utf-8")) for s in g0_en) / max(1, sum(st.lm_steps for st in g0_en_st))

    # 2. N-gram LM proxies (H1 + KN + gap_cond_bpb)
    ng = compute_ngram_bpb(
        train_streams=fit_st,
        test_streams=val_all_st,
        test_utf8_bytes=val_all_bytes,
        v_total=tok.v_total,
        window_W=tok.window_W,
        mode=tok.mode,
    )

    # 3. Hard lossless round-trip + OOB gap check (p=0.0, 0.05, 0.50)
    rt_fail = 0
    oob_gaps = 0
    sample_rt = val_sv[:150] + val_en[:150]
    for p_drop in (0.0, 0.05, 0.50):
        rng = random.Random(seed + int(p_drop * 1000))
        sts = tok.encode_batch(sample_rt, derivation_dropout=p_drop, rng=rng)
        for doc, st in zip(sample_rt, sts):
            if st.gaps is not None:
                for t, g in zip(st.tokens, st.gaps):
                    if t in tok._disc_by_id:
                        if not (0 <= g <= tok.window_W):
                            oob_gaps += 1
                    elif g != -1:
                        oob_gaps += 1
            dec, diag = tok.decode(st.tokens, st.gaps, return_diag=True)
            if dec != doc or not diag["valid"]:
                rt_fail += 1

    # 4. Clause-wall PBP audit
    pbp = compute_pbp_audit(tok, val_sv[:120] + val_en[:120], n_cuts=200, seed=seed)

    # 5. Deep d=0, gap entropy, stopword/contraction pollution & dead-rule audit
    rule_gaps: dict[int, list[int]] = defaultdict(lambda: [0] * (tok.window_W + 1))
    gap_tot = Counter()
    tot_disc = 0
    for st in val_all_st:
        if st.gaps is None:
            continue
        for t, g in zip(st.tokens, st.gaps):
            if g >= 0:
                rule_gaps[t][g] += 1
                gap_tot[g] += 1
                tot_disc += 1

    n_rules = len(tok.disc_rules)
    n_fired_rules = len(rule_gaps)
    dead_rule_pct = 100.0 * (n_rules - n_fired_rules) / max(1, n_rules) if n_rules else 0.0
    d0_firing_pct = 100.0 * gap_tot[0] / max(1, tot_disc) if tot_disc else 0.0
    ge90_d0_rules = sum(1 for arr in rule_gaps.values() if arr[0] >= 0.90 * sum(arr))
    ge90_d0_pct = 100.0 * ge90_d0_rules / max(1, n_fired_rules) if n_fired_rules else 0.0
    shared_rules = sum(1 for arr in rule_gaps.values() if arr[0] > 0 and sum(arr[1:]) > 0)
    shared_pct = 100.0 * shared_rules / max(1, n_fired_rules) if n_fired_rules else 0.0

    cond_bits = 0.0
    ge50_d0_bits = 0.0
    cost_list = []
    for tid, arr in rule_gaps.items():
        s = sum(arr)
        h_r = -sum((c / s) * math.log2(c / s) for c in arr if c > 0)
        b_r = s * h_r
        cond_bits += b_r
        if arr[0] >= 0.50 * s:
            ge50_d0_bits += b_r
        r = tok._disc_by_id[tid]
        cost_list.append((b_r, s, arr, tok.token_to_str(r.a), tok.token_to_str(r.b)))
    h_cond_per_firing = cond_bits / max(1, tot_disc) if tot_disc else 0.0
    ge50_d0_bit_share = 100.0 * ge50_d0_bits / max(1e-9, cond_bits) if cond_bits > 0 else 0.0

    # Stopword-both, contraction, and URL-slash counts across ALL admitted elastic rules
    n_stop_both = 0
    n_contraction = 0
    n_url_slash = 0
    has_the_of = False
    for r in tok.disc_rules:
        sa = tok.token_to_str(r.a)
        sb = tok.token_to_str(r.b)
        wa, wb = _norm_word(sa), _norm_word(sb)
        if wa in STOPWORDS and wb in STOPWORDS:
            n_stop_both += 1
        if (wa == "the" and wb == "of"):
            has_the_of = True
        if sa.endswith("'") or sb.startswith("'"):
            n_contraction += 1
        if "/" in sa or "/" in sb:
            n_url_slash += 1

    # Constituent shadowing under p=0.0 vs p=0.05
    shadow = {}
    for p_s in (0.0, 0.05):
        sts = fit_st if p_s == 0.0 else tok.encode_batch(ngram_fit_docs, derivation_dropout=p_s, rng=random.Random(seed + 55))
        tc = Counter()
        for st in sts:
            tc.update(st.tokens)
        sw = Counter()
        for r in tok.disc_rules:
            c_r = tc.get(r.tok_id, 0)
            if c_r > 0:
                sw[r.a] += c_r
                sw[r.b] += c_r
        n90 = sum(1 for u, s_u in sw.items() if s_u / max(1, s_u + tc.get(u, 0)) >= 0.90)
        shadow[f"p{p_s:.2f}_ge90_pct"] = round(100.0 * n90 / max(1, len(sw)), 2) if sw else 0.0

    # 6. 512 Minimal-Pairs audit (good-only hits vs bad-only hijacks)
    mp_audit = {}
    for sname, plist in mp_suites.items():
        g_only = b_only = both_diff = 0
        bad_hijack_rules = Counter()
        good_hit_rules = Counter()
        for p in plist:
            sg = tok.encode(p["good"])
            sb = tok.encode(p["bad"])
            dg = Counter(
                tok.token_to_str(tok._disc_by_id[t].a) + "|" + tok.token_to_str(tok._disc_by_id[t].b)
                for t in sg.tokens
                if t in tok._disc_by_id
            )
            db = Counter(
                tok.token_to_str(tok._disc_by_id[t].a) + "|" + tok.token_to_str(tok._disc_by_id[t].b)
                for t in sb.tokens
                if t in tok._disc_by_id
            )
            if dg != db:
                both_diff += 1
                extra_g = dg - db
                extra_b = db - dg
                if extra_g and not extra_b:
                    g_only += 1
                if extra_b and not extra_g:
                    b_only += 1
                for k, v in extra_b.items():
                    bad_hijack_rules[k] += v
                for k, v in extra_g.items():
                    good_hit_rules[k] += v
        mp_audit[sname] = {
            "diff_pairs": both_diff,
            "good_only": g_only,
            "bad_only_hijack": b_only,
            "top_bad_hijacks": bad_hijack_rules.most_common(3),
            "top_good_hits": good_hit_rules.most_common(3),
        }

    # 7. UD syntactic discontinuous alignment (SV + EN)
    ud_sv = evaluate_ud_discontinuous_alignment(tok, ud_sv_path, "SV", max_sents=800) if ud_sv_path.exists() else {}
    ud_en = evaluate_ud_discontinuous_alignment(tok, ud_en_path, "EN", max_sents=800) if ud_en_path.exists() else {}

    top_rules = [
        (r.rank, tok.token_to_str(r.a) + "|" + tok.token_to_str(r.b), r.train_count)
        for r in sorted(tok.disc_rules, key=lambda x: x.rank)[:12]
    ]
    top_cost = [
        (round(b, 1), s, arr, sa + "|" + sb) for b, s, arr, sa, sb in sorted(cost_list, reverse=True)[:8]
    ]

    return {
        "name": spec["name"],
        "mode": tok.mode,
        "v_total": tok.actual_vocab_size,
        "v_base": tok.v_base,
        "n_contig": len(tok.contig_merges),
        "n_disc": n_rules,
        "params": {k: spec["train_kw"].get(k) for k in ("min_pmi", "min_split_pmi", "min_split_frac", "max_gap_entropy", "allow_d0")},
        "b_per_tok_sv": round(sv_bytes / max(1, sv_toks), 4),
        "b_per_tok_en": round(en_bytes / max(1, en_toks), 4),
        "b_per_tok_all": round((sv_bytes + en_bytes) / max(1, all_toks), 4),
        "g0_b_per_tok_sv": round(g0_sv_bt, 4),
        "g0_b_per_tok_en": round(g0_en_bt, 4),
        "h1_total_bpb": round(ng["h1_total_bpb"], 5),
        "kn_total_bpb": round(ng["h2_kn_total_bpb"], 5),
        "gap_cond_bpb": round(ng["gap_cond_bpb"], 5),
        "disc_rate_pct": round(100.0 * tot_disc / max(1, all_toks), 3),
        "d0_firing_pct": round(d0_firing_pct, 1),
        "ge90_d0_rules_pct": round(ge90_d0_pct, 1),
        "shared_d0_dpos_pct": round(shared_pct, 1),
        "h_cond_bits_per_firing": round(h_cond_per_firing, 3),
        "ge50_d0_bit_share_pct": round(ge50_d0_bit_share, 1),
        "dead_rule_pct": round(dead_rule_pct, 1),
        "n_stop_both": n_stop_both,
        "has_the_of": has_the_of,
        "n_contraction": n_contraction,
        "n_url_slash": n_url_slash,
        "shadow": shadow,
        "rt_fail": rt_fail,
        "oob_gaps": oob_gaps,
        "wall_leak_rate": pbp["pbp_clause_open_frame_rate"],
        "mp_audit": mp_audit,
        "ud_sv_pv": round(100.0 * ud_sv.get("ud_split_particle_verb_disc_rate", 0.0), 1),
        "ud_sv_dd": round(100.0 * ud_sv.get("ud_sv_double_def_disc_rate", 0.0), 1),
        "ud_en_pv": round(100.0 * ud_en.get("ud_split_particle_verb_disc_rate", 0.0), 1),
        "ud_sv_del": round(100.0 * ud_sv.get("ud_balanced_delim_disc_rate", 0.0), 1),
        "ud_en_del": round(100.0 * ud_en.get("ud_balanced_delim_disc_rate", 0.0), 1),
        "top_rules": top_rules,
        "top_cost": top_cost,
        "enc_s": round(enc_s, 1),
    }


def _worker(payload_path: str, specs: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with open(payload_path, "rb") as f:
        data = pickle.load(f)
    base_tok_cache: dict = {}
    base_enc_cache: dict = {}
    out = []
    for spec in specs:
        t0 = time.time()
        tok = train_nl_tokenizer(
            data["tok_train_docs"],
            base_tok_cache=base_tok_cache,
            base_enc_cache=base_enc_cache,
            cache_key="sv_en_diag",
            **spec["train_kw"],
        )
        train_s = time.time() - t0
        res = _audit_arm(
            tok,
            spec,
            data["ngram_fit_docs"],
            data["val_sv"],
            data["val_en"],
            data["val_all_bytes"],
            data["g0_sv"],
            data["g0_en"],
            data["mp_suites"],
            Path(UD_SV_PATH),
            Path(UD_EN_PATH),
            seed=seed,
        )
        res["train_s"] = round(train_s, 1)
        out.append(res)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-mb", type=float, default=40.0)
    ap.add_argument("--fit-mb", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/phase1_local/nltok_d0_clean_diag.json")
    args = ap.parse_args()

    t_all = time.time()
    val_sv = json.loads(Path(VAL_SV_PATH).read_text(encoding="utf-8"))
    val_en = json.loads(Path(VAL_EN_PATH).read_text(encoding="utf-8"))
    val_all_bytes = sum(len(d.encode("utf-8")) for d in val_sv + val_en)
    import hashlib
    val_hashes = {hashlib.blake2b(d.encode("utf-8"), digest_size=8).digest() for d in (val_sv + val_en)}

    half_tok_b = int(args.tok_mb * 500_000)
    half_fit_b = int(args.fit_mb * 500_000)
    sv_pool = collect_disjoint_train_docs(SV_GLOB, half_tok_b + half_fit_b, val_hashes)
    en_pool = collect_disjoint_train_docs(EN_GLOB, half_tok_b + half_fit_b, val_hashes)

    def _split_by_bytes(pool: list[str], first_b: int) -> tuple[list[str], list[str]]:
        a, b, acc = [], [], 0
        for d in pool:
            if acc < first_b:
                a.append(d)
                acc += len(d.encode("utf-8"))
            else:
                b.append(d)
        return a, b

    sv_tok, sv_fit = _split_by_bytes(sv_pool, half_tok_b)
    en_tok, en_fit = _split_by_bytes(en_pool, half_tok_b)
    tok_docs = sv_tok + en_tok
    fit_docs = sv_fit + en_fit
    rng_sh = random.Random(args.seed)
    rng_sh.shuffle(tok_docs)
    rng_sh.shuffle(fit_docs)
    # Build gap_0 continuous-clause buckets using a fast temporary reference tokenizer or simple regex sentences
    # Use sentences with zero punctuation-internal parens/quotes as clean gap_0 probe, or build via old NL2b-U
    ref_tok = train_nl_tokenizer(
        tok_docs[:2500], mode="NL2b", v_total=8192, window_W=4, disc_policy="joint_elastic",
        v_base_override=4096, allow_d0=False, min_pmi=2.5, ban_punct_pairs=True, scope_mode="punct_clause",
        stage2_rounds=12,
    )
    g0_sv = extract_gap_stratified_clauses(ref_tok, val_sv, max_per_bucket=250).get("gap_0", [])
    g0_en = extract_gap_stratified_clauses(ref_tok, val_en, max_per_bucket=250).get("gap_0", [])
    mp_suites = build_minimal_pairs()

    V = 32767
    # Group specs by v_base so each worker trains Stage-1 base BPE only ONCE!
    groups: list[list[dict[str, Any]]] = [
        [
            {"name": "b1mw_32k_late", "train_kw": dict(mode="B1-MW", v_total=V, window_W=4, onset="late", stage2_rounds=24)},
        ],
        [
            {"name": "nl2bu_old_p0_s05", "train_kw": dict(mode="NL2b", v_total=V, window_W=4, disc_policy="joint_elastic", v_base_override=16384, allow_d0=True, min_split_frac=0.05, min_pmi=0.0, ban_punct_pairs=True, scope_mode="punct_clause", stage2_rounds=32)},
            {"name": "nl2bu_pmi2p0_s25", "train_kw": dict(mode="NL2b", v_total=V, window_W=4, disc_policy="joint_elastic", v_base_override=16384, allow_d0=True, min_split_frac=0.25, min_pmi=2.0, ban_punct_pairs=True, scope_mode="punct_clause", stage2_rounds=32)},
            {"name": "nl2bu_pmi2p0_s35", "train_kw": dict(mode="NL2b", v_total=V, window_W=4, disc_policy="joint_elastic", v_base_override=16384, allow_d0=True, min_split_frac=0.35, min_pmi=2.0, ban_punct_pairs=True, scope_mode="punct_clause", stage2_rounds=32)},
        ],
        [
            {"name": "nl2bu_pmi2p5_s35", "train_kw": dict(mode="NL2b", v_total=V, window_W=4, disc_policy="joint_elastic", v_base_override=16384, allow_d0=True, min_split_frac=0.35, min_pmi=2.5, ban_punct_pairs=True, scope_mode="punct_clause", stage2_rounds=32)},
            {"name": "nl2bu_pmi2p5_s35_h1p5", "train_kw": dict(mode="NL2b", v_total=V, window_W=4, disc_policy="joint_elastic", v_base_override=16384, allow_d0=True, min_split_frac=0.35, min_pmi=2.5, max_gap_entropy=1.5, ban_punct_pairs=True, scope_mode="punct_clause", stage2_rounds=32)},
            {"name": "nl2bu_pmi2p5_s50", "train_kw": dict(mode="NL2b", v_total=V, window_W=4, disc_policy="joint_elastic", v_base_override=16384, allow_d0=True, min_split_frac=0.50, min_pmi=2.5, ban_punct_pairs=True, scope_mode="punct_clause", stage2_rounds=32)},
            {"name": "nl2bu_pmi3p0_s35", "train_kw": dict(mode="NL2b", v_total=V, window_W=4, disc_policy="joint_elastic", v_base_override=16384, allow_d0=True, min_split_frac=0.35, min_pmi=3.0, ban_punct_pairs=True, scope_mode="punct_clause", stage2_rounds=32)},
        ],
        [
            {"name": "nl2bu_v20k_pmi2p5_s35", "train_kw": dict(mode="NL2b", v_total=V, window_W=4, disc_policy="joint_elastic", v_base_override=19660, allow_d0=True, min_split_frac=0.35, min_pmi=2.5, ban_punct_pairs=True, scope_mode="punct_clause", stage2_rounds=32)},
            {"name": "nl2bu_v20k_pmi2p5_s35_h1p5", "train_kw": dict(mode="NL2b", v_total=V, window_W=4, disc_policy="joint_elastic", v_base_override=19660, allow_d0=True, min_split_frac=0.35, min_pmi=2.5, max_gap_entropy=1.5, ban_punct_pairs=True, scope_mode="punct_clause", stage2_rounds=32)},
        ],
    ]

    payload = {
        "tok_train_docs": tok_docs,
        "ngram_fit_docs": fit_docs,
        "val_sv": val_sv,
        "val_en": val_en,
        "val_all_bytes": val_all_bytes,
        "g0_sv": g0_sv,
        "g0_en": g0_en,
        "mp_suites": mp_suites,
    }
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tf:
        pickle.dump(payload, tf)
        payload_path = tf.name

    results: list[dict[str, Any]] = []
    try:
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(groups)), mp_context=ctx) as ex:
            futs = [ex.submit(_worker, payload_path, grp, args.seed) for grp in groups]
            for fut in concurrent.futures.as_completed(futs):
                results.extend(fut.result())
    finally:
        try:
            os.unlink(payload_path)
        except OSError:
            pass

    order = [s["name"] for grp in groups for s in grp]
    results.sort(key=lambda r: order.index(r["name"]))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"elapsed_s": round(time.time() - t_all, 1), "arms": results}, indent=2), encoding="utf-8")

    # Compact console table
    print(f"\n=== NL2b-U Clean allow_d0=True Diagnostic Sweep ({time.time() - t_all:.1f}s) ===")
    hdr = f"{'Arm':28s} | {'El#':5s} | {'B/tok':6s} | {'g0 SV/EN':11s} | {'H1+g':7s} | {'KN+g':7s} | {'gap_bpb':7s} | {'d0%':5s} | {'>=90d0':6s} | {'Shr%':5s} | {'Stp/Ctr/Url':11s} | {'EN-PC G/B':9s} | {'UD PV/DD/EPV':12s} | {'RT/OOB/W':8s}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        en_mp = r["mp_audit"]["en_phrasal_corr"]
        print(
            f"{r['name']:28s} | {r['n_disc']:5d} | {r['b_per_tok_all']:6.4f} | "
            f"{r['g0_b_per_tok_sv']:.2f}/{r['g0_b_per_tok_en']:.2f}  | "
            f"{r['h1_total_bpb']:7.4f} | {r['kn_total_bpb']:7.4f} | {r['gap_cond_bpb']:7.4f} | "
            f"{r['d0_firing_pct']:5.1f} | {r['ge90_d0_rules_pct']:6.1f} | {r['shared_d0_dpos_pct']:5.1f} | "
            f"{r['n_stop_both']:3d}/{r['n_contraction']:3d}/{r['n_url_slash']:3d} | "
            f"{en_mp['good_only']:3d} / {en_mp['bad_only_hijack']:3d} | "
            f"{r['ud_sv_pv']:3.0f}/{r['ud_sv_dd']:4.1f}/{r['ud_en_pv']:3.0f} | "
            f"{r['rt_fail']}/{r['oob_gaps']}/{r['wall_leak_rate']:.1f}"
        )
    print("\n--- Detailed Top Rules & EN-PC Hijack Audit ---")
    for r in results:
        if r["n_disc"] == 0:
            continue
        en_mp = r["mp_audit"]["en_phrasal_corr"]
        sv_mp = r["mp_audit"]["sv_partikelverb"]
        dd_mp = r["mp_audit"]["sv_double_def"]
        print(f"\n[{r['name']}] n_disc={r['n_disc']} has_the_of={r['has_the_of']} dead={r['dead_rule_pct']}% h_cond={r['h_cond_bits_per_firing']:.3f}b d0_bit_share={r['ge50_d0_bit_share_pct']}% shadow={r['shadow']}")
        print(f"  MP EN-PC: good_only={en_mp['good_only']} bad_hijack={en_mp['bad_only_hijack']} top_bad={en_mp['top_bad_hijacks']} top_good={en_mp['top_good_hits']}")
        print(f"  MP SV-PV: good_only={sv_mp['good_only']} bad_hijack={sv_mp['bad_only_hijack']} | SV-DD: good_only={dd_mp['good_only']} bad_hijack={dd_mp['bad_only_hijack']}")
        print(f"  top_rules[:8]: {[x[1] for x in r['top_rules'][:8]]}")
        print(f"  top_cost[:5]:  {[(x[3], x[0], x[2]) for x in r['top_cost'][:5]]}")


if __name__ == "__main__":
    main()
