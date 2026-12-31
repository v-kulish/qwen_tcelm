#!/usr/bin/env python3
"""Extended 6-Pillar Evaluation Suite for Phase 2 0.5B x 10B (NL2b-U 49k + Two-Clock / LoopFM).

Modes:
  - hopper-core      : 100% offline, runs on Hopper GPU 0 right after training (~4 min):
                         1. 4-Domain Exact Canonical UTF-8 BPB (val_sv, val_en, val_code, val_math)
                         2. 512 Controlled Long-Range Minimal Pairs (L in {1, 3, 6, 10})
                         3. Free-Running Generation Audit (128 Prose SV+EN + 64 Code prompts)
                         4. Interleaved 4-Domain tc_loop_audit (PR/d99, T in {1,2,4,8}, T4_last_kv, T1->T4 self-spec)
                         5. Copy-vs-Non-Copy BPB (copy_long > 128, copy_short <= 128, noncopy) + Synthetic 1k/4k KV Lookup
                         6. FM World-Model Audit + H=1..4 Rollout + 4-Domain 5-Mode Reranker (with w calibration sweep)
  - spark-downstream : Runs on Spark GPU (0.000 Hopper GPU-h, enforces limit_gpu_memory()):
                         7. Universal English lm_eval (hellaswag, arc_easy, arc_challenge, piqa, winogrande,
                            openbookqa, lambada_openai, sciq) via exact joint token+gap NLTokenizerLM
                         8. Swedish Suite (swe_blimp + swe_hellaswag, swe_goldenswag, swe_arc, swe_belebele,
                            swe_winogrande, swe_swesat_synonyms, swe_swesat10_ord, swe_swenli, swe_mmlu, swe_skolprov)
                         9. Direct Downstream LoopFM det_h12 Reranking A/B on hellaswag & swe_hellaswag (with vs without FM)
  - spark-full       : Runs BOTH hopper-core and spark-downstream in one call.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TCELM_GPU_MEM_FRACTION", "0.5")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.phase1.eval_nltok_pilot import (
    eval_free_generation,
    eval_minimal_pairs,
    score_texts_exact_nll,
)
from tcelm.eval.copy_lookup import classify_copy_strata
from tcelm.eval.minimal_pairs import load_blimp, summarize as summarize_blimp
from tcelm.eval.run import load_model
from tcelm.hooks.latent_fm import (
    VALID_RERANK_ALIGN_MODES,
    load_latent_fm_from_extra,
    rerank_candidates_latent_fm,
)
from tcelm.model.kernels import same_doc
from tcelm.model.loss import IGNORE, token_logprobs
from tcelm.model.model import set_compile
from tcelm.nltok.codec import NLTokenizer
from tcelm.utils import atomic_write_json, limit_gpu_memory

LN2 = math.log(2.0)

EN_LM_EVAL_TASKS = [
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "piqa",
    "winogrande",
    "openbookqa",
    "lambada_openai",
    "sciq",
]

SWE_LM_EVAL_TASKS = [
    "swe_hellaswag",
    "swe_goldenswag",
    "swe_arc",
    "swe_belebele",
    "swe_winogrande",
    "swe_swesat_synonyms",
    "swe_swesat10_ord",
    "swe_swenli",
    "swe_mmlu",
    "swe_skolprov",
]


# ===================================================================== Pillar 4: Interleaved 4-Domain TC Loop Audit
@torch.no_grad()
def eval_tc_audit_multidomain(
    model,
    tok: NLTokenizer,
    val_sets: dict[str, list[str]],
    eos_id: int,
    device: torch.device,
    seq_len: int = 2048,
    loop_steps: tuple[int, ...] = (1, 2, 4, 8),
    fm_extra_path: str | None = None,
) -> dict:
    """Interleaved 4-domain chunk manifold health + T_think sweep + self-spec + FM world model & H=1..4 rollout."""
    if not getattr(getattr(model, "cfg", None), "two_clock", None) or not model.cfg.two_clock.enabled:
        return {}

    is_nl2b = tok.mode == "NL2b"
    use_amp = device.type == "cuda"

    # Interleave across all available val domains so manifold & dyn_stats never saturate on 1 domain!
    keys = [k for k in ("val_sv", "val_en", "val_code", "val_math") if k in val_sets and val_sets[k]]
    sample_docs: list[tuple[str, str]] = []
    max_per = 40
    for i in range(max_per):
        for k in keys:
            if i < len(val_sets[k]):
                sample_docs.append((k, val_sets[k][i]))

    streams = tok.encode_batch([d for _, d in sample_docs], derivation_dropout=0.0)
    z_parts = []
    cu_parts = [0]
    n_collected = 0
    dyn_acc: dict[str, dict[str, list[float]]] = {"all": {}, **{k: {} for k in keys}}

    for (dom, _), st in zip(sample_docs, streams):
        toks = [eos_id] + list(st.tokens[: seq_len - 1])
        if len(toks) < 16:
            continue
        ids_t = torch.tensor(toks, dtype=torch.long, device=device)
        cu = torch.tensor([0, len(toks)], dtype=torch.int32, device=device)
        ig_t = (
            torch.tensor([-1] + list(st.gaps[: seq_len - 1]), dtype=torch.long, device=device)
            if (is_nl2b and st.gaps is not None)
            else None
        )
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(ids_t, cu, input_gaps=ig_t)
        if getattr(out, "tc_stats", None):
            for sk, sv in out.tc_stats.items():
                dyn_acc["all"].setdefault(sk, []).append(float(sv))
                dyn_acc[dom].setdefault(sk, []).append(float(sv))
        if getattr(out, "chunk_latents", None) is not None and out.chunk_latents.shape[0] > 0:
            zc_doc = out.chunk_latents.detach().float().cpu()
            z_parts.append(zc_doc)
            n_collected += int(zc_doc.shape[0])
            cu_parts.append(n_collected)
            if n_collected >= 12000:
                break

    manifold: dict = {"n_chunks": 0}
    Z_all = None
    if z_parts:
        Z_all = torch.cat(z_parts, dim=0)
        Z = Z_all[:12000]
        m, d = Z.shape
        raw_rms = float(Z.pow(2).mean().sqrt().item())
        Zn = F.rms_norm(Z, (d,))
        Zc = Zn - Zn.mean(dim=0, keepdim=True)
        C = (Zc.t() @ Zc) / float(m)
        evals = torch.linalg.eigvalsh(C).clamp(min=0.0).flip(0)
        tot = float(evals.sum().item()) + 1e-12
        pr = float((tot * tot) / (evals.pow(2).sum().item() + 1e-12))
        csum = torch.cumsum(evals, dim=0) / tot
        d90 = int((csum < 0.90).sum().item()) + 1
        d99 = int((csum < 0.99).sum().item()) + 1
        top1 = float((evals[0] / tot).item())
        sub = F.normalize(Zn[: min(1024, m)], dim=-1)
        G = sub @ sub.t()
        off = G.abs().sum() - G.diagonal().abs().sum()
        mean_abs_cos = float((off / max(1, sub.shape[0] * (sub.shape[0] - 1))).item())
        manifold = {
            "n_chunks": int(m),
            "d_model": int(d),
            "raw_rms": round(raw_rms, 4),
            "pr": round(pr, 2),
            "d90": d90,
            "d99": d99,
            "top1_var_share": round(top1, 5),
            "mean_abs_pairwise_cos": round(mean_abs_cos, 5),
        }

    dyn_stats = {
        sp: {k: round(sum(vs) / len(vs), 4) for k, vs in kv.items()}
        for sp, kv in dyn_acc.items()
        if kv
    }

    fm_audit: dict = {}
    fm_rollout: dict = {}
    if fm_extra_path and Path(fm_extra_path).exists() and Z_all is not None:
        extra_sd = torch.load(fm_extra_path, map_location="cpu", weights_only=False)
        fm_mod = load_latent_fm_from_extra(extra_sd, model.cfg, device=device)
        if fm_mod is not None:
            Z_dev = Z_all.to(device)
            cu_dev = torch.tensor(cu_parts, dtype=torch.int32, device=device)
            fm_audit = fm_mod.eval_pairs_audit(Z_dev, cu_dev, max_pairs=2048, n_steps=5, k_samples=8, seed=0)
            # H=1..4 autonomous rollout
            d = int(model.cfg.d_model)
            Zn_dev = F.rms_norm(Z_dev, (d,))
            v_roll = same_doc(cu_dev, int(Zn_dev.shape[0]), 5).nonzero().squeeze(1)
            if v_roll.numel() >= 8:
                sel = (v_roll + 1)[:1024]
                z_cur = Zn_dev[sel]
                z_prev = Zn_dev[sel - 1]
                det_traj = fm_mod.rollout_latent_world_model(z_cur, z_prev, horizon=4, use_fm=False)
                fm_k8_traj = fm_mod.rollout_latent_world_model(z_cur, z_prev, horizon=4, use_fm=True, n_steps=5, n_samples=8, seed=0)
                stride = int(model.cfg.two_clock.stride)
                for hi in range(4):
                    zt = Zn_dev[sel + hi + 1]
                    fm_rollout[f"h{hi + 1}"] = {
                        "tokens_ahead": (hi + 1) * stride,
                        "persistence_cos": round(float(F.cosine_similarity(z_cur, zt, dim=-1).mean().item()), 4),
                        "det_rollout_cos": round(float(F.cosine_similarity(det_traj[:, hi], zt, dim=-1).mean().item()), 4),
                        "fm_k8_rollout_cos": round(float(F.cosine_similarity(fm_k8_traj[:, hi], zt, dim=-1).mean().item()), 4),
                    }

    # Test-time loop depth sweep across all domains + 512 MP + T4_last_kv + T1->T4 self-spec
    sweep: dict = {}
    self_spec: dict = {}
    if getattr(model, "tc_loop", None) is not None:
        sub_by_dom = {k: val_sets[k][:150] for k in keys}
        has_llkv = hasattr(model, "set_tc_last_kv")
        try:
            def _eval_loop_cfg(T_val: int, last_kv: bool) -> dict:
                model.set_tc_loop_steps(T_val)
                if has_llkv:
                    model.set_tc_last_kv(last_kv)
                dom_bpb = {}
                tot_n = tot_g = tot_b = 0.0
                for k, docs in sub_by_dom.items():
                    tn, gn, _, nb = score_texts_exact_nll(model, tok, docs, eos_id, device, seq_len=seq_len)
                    sn, sg, sb = sum(tn), sum(gn), sum(nb)
                    dom_bpb[k] = round(sn / (LN2 * max(1, sb)), 5)
                    tot_n += sn; tot_g += sg; tot_b += sb
                mp = eval_minimal_pairs(model, tok, eos_id, device)
                by_L = {
                    L_k: round(sum(mp[s]["by_L"][L_k]["acc"] for s in ("sv_partikelverb", "sv_double_def", "en_phrasal_corr", "balanced_delim")) / 4.0, 4)
                    for L_k in ("1", "3", "6", "10")
                }
                return {
                    "T_think": T_val,
                    "use_last_kv": last_kv,
                    "combined_sub_bpb": round(tot_n / (LN2 * max(1, tot_b)), 5),
                    "gap_sub_bpb": round(tot_g / (LN2 * max(1, tot_b)), 5),
                    "by_domain_bpb": dom_bpb,
                    "mp_overall_acc": round(mp["overall"]["acc"], 4),
                    "mp_overall_margin_bits": round(mp["overall"]["mean_margin_bits"], 4),
                    "mp_by_L_acc": by_L,
                }

            for T in loop_steps:
                sweep[f"T{T}"] = _eval_loop_cfg(int(T), False)
            if has_llkv and 4 in loop_steps:
                r_ll = _eval_loop_cfg(4, True)
                r_ll["delta_vs_per_loop_bpb"] = round(r_ll["combined_sub_bpb"] - sweep["T4"]["combined_sub_bpb"], 5)
                sweep["T4_last_kv"] = r_ll

            from tcelm.model.twoclock_infer import eval_self_spec_agreement
            spec_docs = [val_sets[k][i] for i in range(10) for k in keys if i < len(val_sets[k])]
            spec_streams = tok.encode_batch(spec_docs, derivation_dropout=0.0)
            spec_batches = []
            for st in spec_streams:
                toks = [eos_id] + list(st.tokens[: seq_len - 1])
                if len(toks) < 16:
                    continue
                ids_t = torch.tensor(toks[:-1], dtype=torch.long, device=device)
                lab_t = torch.tensor(toks[1:], dtype=torch.long, device=device)
                cu_t = torch.tensor([0, len(toks) - 1], dtype=torch.int32, device=device)
                ig_t = tg_t = None
                if is_nl2b and st.gaps is not None:
                    gaps = [-1] + list(st.gaps[: seq_len - 1])
                    ig_t = torch.tensor(gaps[:-1], dtype=torch.long, device=device)
                    tg_t = torch.tensor(gaps[1:], dtype=torch.long, device=device)
                spec_batches.append({
                    "input_ids": ids_t, "cu_seqlens": cu_t, "labels": lab_t,
                    "max_seqlen": len(toks) - 1, "input_gaps": ig_t, "target_gaps": tg_t,
                })
            if spec_batches:
                self_spec["T1_to_T4_per_loop"] = eval_self_spec_agreement(model, spec_batches, T_verify=4, draft_len=4, use_last_kv_verify=False)
                if has_llkv:
                    self_spec["T1_to_T4_last_kv"] = eval_self_spec_agreement(model, spec_batches, T_verify=4, draft_len=4, use_last_kv_verify=True)
        finally:
            model.set_tc_loop_steps(None)
            if has_llkv:
                model.set_tc_last_kv(None)

    return {
        "manifold": manifold,
        "loop_sweep": sweep,
        **({"self_speculative": self_spec} if self_spec else {}),
        **({"dyn_stats": dyn_stats} if dyn_stats else {}),
        **({"fm_world_model": fm_audit} if fm_audit else {}),
        **({"fm_rollout_h4": fm_rollout} if fm_rollout else {}),
    }


# ===================================================================== Pillar 5: Copy-vs-Non-Copy + 1k/4k KV Lookup
@torch.no_grad()
def eval_copy_and_kv_lookup(
    model,
    tok: NLTokenizer,
    val_sets: dict[str, list[str]],
    eos_id: int,
    device: torch.device,
    seq_len: int = 2048,
    max_docs_per_dom: int = 120,
    kv_prompts: int = 48,
) -> dict:
    """Measure copy_long/copy_short/noncopy BPB + synthetic 1k & 4k exact KV lookup recall."""
    is_nl2b = tok.mode == "NL2b"
    use_amp = device.type == "cuda"
    copy_res = {}

    for dname in ("val_sv", "val_en", "val_code"):
        docs = val_sets.get(dname, [])[:max_docs_per_dom]
        if not docs:
            continue
        sts = tok.encode_batch(docs, derivation_dropout=0.0)
        nll_by = [0.0, 0.0, 0.0]  # 0=noncopy, 1=copy_short, 2=copy_long
        cnt_by = [0, 0, 0]
        tot_bytes = 0
        tot_toks = 0
        for doc, st in zip(docs, sts):
            toks = [eos_id] + list(st.tokens[: seq_len - 1])
            if len(toks) < 16:
                continue
            tot_bytes += len(doc.encode("utf-8"))
            tot_toks += len(st.tokens)
            strata = classify_copy_strata(toks, ngram=4, long_dist=128)
            ids_t = torch.tensor(toks[:-1], dtype=torch.long, device=device)
            lab_t = torch.tensor(toks[1:], dtype=torch.long, device=device)
            cu_t = torch.tensor([0, len(toks) - 1], dtype=torch.int32, device=device)
            ig_t = tg_t = None
            if is_nl2b and st.gaps is not None:
                gs = [-1] + list(st.gaps[: seq_len - 1])
                ig_t = torch.tensor(gs[:-1], dtype=torch.long, device=device)
                tg_t = torch.tensor(gs[1:], dtype=torch.long, device=device)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(ids_t, cu_t, input_gaps=ig_t)
                tnll, _, _ = token_logprobs(out.hidden, model.output_weight, lab_t, bias=model.logit_bias())
                nll_np = tnll.float().cpu().numpy().astype(np.float64)
                if is_nl2b and model.gap_head is not None and tg_t is not None:
                    gm = (lab_t != IGNORE) & (tg_t >= 0)
                    if gm.any():
                        gl = model.predict_gap_logits(out.hidden[gm], lab_t[gm]).float()
                        nll_np[gm.cpu().numpy()] += F.cross_entropy(gl, tg_t[gm], reduction="none").cpu().numpy()
            for s_id in (0, 1, 2):
                m = strata == s_id
                if m.any():
                    nll_by[s_id] += float(nll_np[m].sum())
                    cnt_by[s_id] += int(m.sum())
        bpt = tot_bytes / max(1, tot_toks)
        copy_res[dname] = {
            "noncopy_nll": round(nll_by[0] / max(1, cnt_by[0]), 4),
            "copy_short_nll": round(nll_by[1] / max(1, cnt_by[1]), 4),
            "copy_long_nll": round(nll_by[2] / max(1, cnt_by[2]), 4),
            "copy_long_frac_pct": round(100.0 * cnt_by[2] / max(1, sum(cnt_by)), 2),
            "noncopy_est_bpb": round(nll_by[0] / (LN2 * max(1, cnt_by[0]) * bpt), 4),
            "copy_long_est_bpb": round(nll_by[2] / (LN2 * max(1, cnt_by[2]) * bpt), 4),
        }

    # Synthetic 1k and 4k KV lookup recall (needle placed in first 25% of context, queried at end!)
    kv_res = {}
    rng = random.Random(20261231)
    filler_pool = [
        "The regional council reviewed the autumn transport budget during the Tuesday session. ",
        "Under hösten ökade antalet resenärer på sträckan mellan Göteborg och Stockholm. ",
        "In numerical optimization, step size schedules strongly govern late-stage convergence. ",
        "Rapporten sammanfattar resultaten från årets mätningar i de nordiska kustvattnen. ",
    ]
    for ctx_target in (1024, 3840):
        n_ok = 0
        nll_sum = 0.0
        n_tot = 0
        for qi in range(kv_prompts):
            k_code = f"K{rng.randint(1000, 9999)}"
            v_code = f"V{rng.randint(10000, 99999)}"
            prefix_lines = [f"Record {k_code} has value {v_code}.\n"]
            # Add distractor records + prose filler until reaching target token length
            for di in range(8):
                prefix_lines.append(f"Record K{rng.randint(1000, 9999)} has value V{rng.randint(10000, 99999)}.\n")
            rng.shuffle(prefix_lines)
            needle_block = "".join(prefix_lines)
            # Estimate ~5 bytes/tok; build filler to target length
            filler_target_chars = max(200, int((ctx_target - 140) * 4.7))
            filler = []
            acc_c = 0
            while acc_c < filler_target_chars:
                s = rng.choice(filler_pool)
                filler.append(s)
                acc_c += len(s)
            prompt = needle_block + "".join(filler) + f"\nQuery: Record {k_code} has value "
            st_p = tok.encode(prompt, derivation_dropout=0.0)
            st_f = tok.encode(prompt + v_code, derivation_dropout=0.0)
            pt = [eos_id] + list(st_p.tokens)
            ft = [eos_id] + list(st_f.tokens)
            pg = ([-1] + list(st_p.gaps)) if (is_nl2b and st_p.gaps is not None) else None
            fg = ([-1] + list(st_f.gaps)) if (is_nl2b and st_f.gaps is not None) else None
            # Find common prefix
            lcp = 0
            while lcp < min(len(pt), len(ft)) - 1 and pt[lcp] == ft[lcp] and (pg is None or pg[lcp] == fg[lcp]):
                lcp += 1
            if lcp >= len(ft) or len(ft) > 4096:
                continue
            ids_t = torch.tensor(ft[:-1], dtype=torch.long, device=device)
            lab_t = torch.tensor(ft[1:], dtype=torch.long, device=device)
            cu_t = torch.tensor([0, len(ft) - 1], dtype=torch.int32, device=device)
            ig_t = torch.tensor(fg[:-1], dtype=torch.long, device=device) if fg is not None else None
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(ids_t, cu_t, input_gaps=ig_t)
                h_seg = out.hidden[lcp - 1 :]
                logits = h_seg.float() @ model.output_weight.float().t()
                b = model.logit_bias()
                if b is not None:
                    logits = logits + b.float()
                tgt = lab_t[lcp - 1 :]
                nll = F.cross_entropy(logits, tgt, reduction="sum").item()
                exact = bool((logits.argmax(dim=-1) == tgt).all().item())
            nll_sum += nll
            n_ok += int(exact)
            n_tot += 1
        kv_res[f"ctx_{ctx_target}"] = {
            "n_prompts": n_tot,
            "exact_match_pct": round(100.0 * n_ok / max(1, n_tot), 2),
            "mean_value_nll": round(nll_sum / max(1, n_tot), 4),
        }

    return {"copy_strata": copy_res, "kv_lookup": kv_res}


# ===================================================================== Pillar 6: 4-Domain FM Reranker Eval + Calibration
@torch.no_grad()
def eval_fm_reranker_4domain(
    model,
    fm_mod,
    tok: NLTokenizer,
    val_sets: dict[str, list[str]],
    eos_id: int,
    device: torch.device,
    prompts_per_domain: int = 50,
    l_prompt: int = 128,
    l_cont: int = 16,
) -> dict:
    """Evaluate refactored 5-mode rerank_candidates_latent_fm across SV/EN/Code/Math + w calibration sweep."""
    is_nl2b = tok.mode == "NL2b"
    rng = np.random.default_rng(42)
    items = []
    for dname in ("val_sv", "val_en", "val_code", "val_math"):
        docs = val_sets.get(dname, [])
        pool = []
        for doc in docs:
            st = tok.encode(doc, derivation_dropout=0.0)
            if len(st.tokens) >= l_prompt + l_cont + 8:
                t = [eos_id] + list(st.tokens)
                g = ([-1] + list(st.gaps)) if (is_nl2b and st.gaps is not None) else None
                pool.append((t, g))
            if len(pool) >= prompts_per_domain + 20:
                break
        n_p = min(prompts_per_domain, max(0, len(pool) - 4))
        for i in range(n_p):
            d_idxs = rng.choice([j for j in range(len(pool)) if j != i], size=3, replace=False).tolist()
            pt = torch.tensor(pool[i][0][:l_prompt], dtype=torch.long, device=device)
            pg = torch.tensor(pool[i][1][:l_prompt], dtype=torch.long, device=device) if pool[i][1] is not None else None
            c_ids = [torch.tensor(pool[i][0][l_prompt : l_prompt + l_cont], dtype=torch.long, device=device)] + [
                torch.tensor(pool[dj][0][l_prompt : l_prompt + l_cont], dtype=torch.long, device=device) for dj in d_idxs
            ]
            c_gaps = (
                [torch.tensor(pool[i][1][l_prompt : l_prompt + l_cont], dtype=torch.long, device=device)] + [
                    torch.tensor(pool[dj][1][l_prompt : l_prompt + l_cont], dtype=torch.long, device=device) for dj in d_idxs
                ]
                if pg is not None
                else None
            )
            items.append((dname, pt, pg, c_ids, c_gaps, 1000 + len(items)))

    if not items:
        return {}

    res = {"n_prompts": len(items), "modes": {}}
    cal_weights = [0.0, 2.0, 4.0, 5.0, 8.0, 10.0, 15.0, 20.0]
    for mode in ("det_h12", "det_h1", "fm_mean", "fm_max", "hybrid"):
        t0 = time.perf_counter()
        recs = []
        for dname, pt, pg, ci, cg, sd in items:
            rr = rerank_candidates_latent_fm(
                model, fm_mod, pt, ci, prompt_gaps=pg, candidate_gaps=cg,
                fm_weight=10.0, align_mode=mode, scale_fm_by_len=True, seed=sd,
            )
            recs.append((dname, rr))
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3 / len(items)
        lm_ok = sum(1 for _, rr in recs if max(range(4), key=lambda k: rr["candidates"][k]["lm_logp"]) == 0)
        pure_ok = sum(1 for _, rr in recs if max(range(4), key=lambda k: rr["candidates"][k]["align"]) == 0)
        by_w = {}
        for w in cal_weights:
            ok = sum(
                1 for _, rr in recs
                if max(range(4), key=lambda k: rr["candidates"][k]["lm_logp"] + w * l_cont * rr["candidates"][k]["align"]) == 0
            )
            by_w[str(w)] = round(100.0 * ok / len(recs), 2)
        res["modes"][mode] = {
            "ms_per_prompt": round(ms, 2),
            "lm_only_pct": round(100.0 * lm_ok / len(recs), 2),
            "pure_latent_pct": round(100.0 * pure_ok / len(recs), 2),
            "default_w10_pct": by_w["10.0"],
            "calibration_sweep_pct": by_w,
        }
    return res


# ===================================================================== Pillar 7-9: Spark Downstream lm_eval + SweBench + FM HellaSwag
def _build_nltok_lm_eval_wrapper(model, tok: NLTokenizer, eos_id: int, device: torch.device, batch_tokens: int = 8192):
    """Native lm_eval.api.model.LM wrapper scoring exact joint token+gap log-likelihoods for NLTokenizer."""
    from lm_eval.api.model import LM

    class NLTokenizerLM(LM):
        def __init__(self):
            super().__init__()
            self._rank = 0
            self._world_size = 1
            self.is_nl2b = tok.mode == "NL2b"
            self.use_amp = device.type == "cuda"

        def _encode_ctx_cont(self, context: str, continuation: str):
            full_s = context + continuation
            st_f = tok.encode(full_s, derivation_dropout=0.0)
            ft = [eos_id] + list(st_f.tokens)
            fg = ([-1] + list(st_f.gaps)) if (self.is_nl2b and st_f.gaps is not None) else None
            if context:
                st_c = tok.encode(context, derivation_dropout=0.0)
                ct = [eos_id] + list(st_c.tokens)
                cg = ([-1] + list(st_c.gaps)) if (self.is_nl2b and st_c.gaps is not None) else None
                lcp = 0
                lim = min(len(ct), len(ft) - 1)
                while lcp < lim and ct[lcp] == ft[lcp] and (cg is None or cg[lcp] == fg[lcp]):
                    lcp += 1
                lcp = max(1, lcp)
            else:
                lcp = 1
            # Truncate from left if exceeding max_seq_len
            max_len = int(model.cfg.max_seq_len)
            if len(ft) > max_len:
                drop = len(ft) - max_len
                ft = ft[drop:]
                if fg is not None:
                    fg = fg[drop:]
                lcp = max(1, lcp - drop)
            return ft, fg, lcp

        @torch.no_grad()
        def loglikelihood(self, requests):
            encoded = [self._encode_ctx_cont(r.args[0], r.args[1]) for r in requests]
            out_vals: list[tuple[float, bool]] = [(0.0, False)] * len(encoded)

            i = 0
            while i < len(encoded):
                batch_idx = []
                btok = 0
                while i < len(encoded) and btok + max(1, len(encoded[i][0]) - 1) <= batch_tokens:
                    batch_idx.append(i)
                    btok += max(1, len(encoded[i][0]) - 1)
                    i += 1
                if not batch_idx:
                    batch_idx = [i]
                    i += 1

                in_parts, lab_parts, ig_parts, tg_parts = [], [], [], []
                lens = []
                for idx in batch_idx:
                    ft, fg, _ = encoded[idx]
                    in_parts.append(np.asarray(ft[:-1], dtype=np.int64))
                    lab_parts.append(np.asarray(ft[1:], dtype=np.int64))
                    lens.append(len(ft) - 1)
                    if self.is_nl2b and fg is not None:
                        ig_parts.append(np.asarray(fg[:-1], dtype=np.int64))
                        tg_parts.append(np.asarray(fg[1:], dtype=np.int64))

                ids_t = torch.from_numpy(np.concatenate(in_parts)).to(device)
                lab_t = torch.from_numpy(np.concatenate(lab_parts)).to(device)
                cu_t = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=device)
                ig_t = torch.from_numpy(np.concatenate(ig_parts)).to(device) if ig_parts else None
                tg_t = torch.from_numpy(np.concatenate(tg_parts)).to(device) if tg_parts else None

                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                    out = model(ids_t, cu_t, input_gaps=ig_t)
                    tnll, _, _ = token_logprobs(out.hidden, model.output_weight, lab_t, bias=model.logit_bias())
                    tnll_f = tnll.float()
                    if self.is_nl2b and model.gap_head is not None and tg_t is not None:
                        gm = (lab_t != IGNORE) & (tg_t >= 0)
                        if gm.any():
                            gl = model.predict_gap_logits(out.hidden[gm], lab_t[gm]).float()
                            tnll_f = tnll_f.clone()
                            tnll_f[gm] = tnll_f[gm] + F.cross_entropy(gl, tg_t[gm], reduction="none")

                off = 0
                for idx, ln in zip(batch_idx, lens):
                    ft, fg, lcp = encoded[idx]
                    s0 = off + lcp - 1
                    s1 = off + ln
                    seg_nll = tnll_f[s0:s1]
                    ll = float(-seg_nll.double().sum().item())
                    # Exact greedy check on the continuation slice only (cheap!)
                    h_seg = out.hidden[s0:s1]
                    logits = h_seg.float() @ model.output_weight.float().t()
                    b = model.logit_bias()
                    if b is not None:
                        logits = logits + b.float()
                    is_greedy = bool((logits.argmax(dim=-1) == lab_t[s0:s1]).all().item())
                    out_vals[idx] = (ll, is_greedy)
                    off += ln

            return out_vals

        def loglikelihood_rolling(self, requests):
            # Score full string rolling log-likelihood
            res = []
            for r in requests:
                tn, _, _, _ = score_texts_exact_nll(model, tok, [r.args[0]], eos_id, device, seq_len=model.cfg.max_seq_len)
                res.append((-tn[0],))
            return res

        def generate_until(self, requests):
            raise NotImplementedError("generate_until not needed for log-likelihood benchmark suite")

    return NLTokenizerLM()


def eval_spark_downstream(
    model,
    tok: NLTokenizer,
    eos_id: int,
    device: torch.device,
    fm_mod=None,
    limit: int = 0,
    en_tasks: list[str] | None = None,
    swe_tasks: list[str] | None = None,
    fm_hellaswag_limit: int = 300,
) -> dict:
    """Run universal EN lm_eval + Swedish swe_bench + swe_blimp + optional LoopFM det_h12 HellaSwag A/B."""
    import lm_eval
    from lm_eval.tasks import TaskManager

    out: dict = {}
    lm = _build_nltok_lm_eval_wrapper(model, tok, eos_id, device)

    # 1. Universal English tasks
    e_tasks = en_tasks if en_tasks is not None else EN_LM_EVAL_TASKS
    if e_tasks:
        t0 = time.time()
        ev = lm_eval.simple_evaluate(model=lm, tasks=e_tasks, num_fewshot=0, limit=limit or None)
        out["en_lm_eval"] = {
            "seconds": round(time.time() - t0, 1),
            "tasks": {
                t: {
                    "acc": r.get("acc,none"),
                    "acc_norm": r.get("acc_norm,none"),
                    "perplexity": r.get("perplexity,none"),
                    "stderr": r.get("acc_norm_stderr,none", r.get("acc_stderr,none")),
                }
                for t, r in ev["results"].items()
            },
        }

    # 2. Swedish swe_bench tasks (local YAML + local parquet under data/swe_bench/)
    s_tasks = swe_tasks if swe_tasks is not None else SWE_LM_EVAL_TASKS
    swe_yaml_dir = ROOT / "src" / "tcelm" / "eval" / "swe_bench"
    if s_tasks and swe_yaml_dir.exists():
        t0 = time.time()
        tm = TaskManager(include_path=str(swe_yaml_dir))
        ev_s = lm_eval.simple_evaluate(model=lm, tasks=s_tasks, num_fewshot=0, limit=limit or None, task_manager=tm)
        out["swe_bench"] = {
            "seconds": round(time.time() - t0, 1),
            "tasks": {
                t: {
                    "acc": r.get("acc,none"),
                    "acc_norm": r.get("acc_norm,none"),
                    "stderr": r.get("acc_norm_stderr,none", r.get("acc_stderr,none")),
                }
                for t, r in ev_s["results"].items()
            },
        }

    # 3. swe_blimp exact joint token+gap minimal pairs
    blimp_csv = ROOT / "data" / "swe_bench" / "swe_blimp" / "swe_blimp_v1.csv"
    if blimp_csv.exists():
        t0 = time.time()
        items = load_blimp(blimp_csv)
        if limit:
            items = items[:limit]
        goods = [it["good"] for it in items]
        bads = [it["bad"] for it in items]
        gn, _, gnt, gnb = score_texts_exact_nll(model, tok, goods, eos_id, device, seq_len=512)
        bn, _, bnt, bnb = score_texts_exact_nll(model, tok, bads, eos_id, device, seq_len=512)
        rows = []
        for it, g_nll, b_nll, g_b, b_b in zip(items, gn, bn, gnb, bnb):
            lg, lb = -g_nll, -b_nll
            rows.append(dict(
                it,
                correct=1.0 if lg > lb else (0.5 if lg == lb else 0.0),
                correct_per_byte=1.0 if lg / g_b > lb / b_b else (0.5 if lg / g_b == lb / b_b else 0.0),
            ))
        bsum = summarize_blimp(rows, "swe_blimp")
        out["swe_blimp"] = {
            "seconds": round(time.time() - t0, 1),
            "overall": bsum.get("overall"),
            "categories": bsum.get("categories"),
            "all": bsum.get("all"),
        }

    # 4. Direct Downstream LoopFM det_h12 Reranking A/B on swe_hellaswag & swe_goldenswag (JSONL)
    if fm_mod is not None and fm_hellaswag_limit > 0:
        for tname in ("swe_hellaswag", "swe_goldenswag"):
            jpath = ROOT / "data" / "swe_bench" / tname / "test.jsonl"
            if not jpath.exists():
                continue
            t0 = time.time()
            rows_j = []
            with jpath.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.strip():
                        rows_j.append(json.loads(ln))
                    if len(rows_j) >= fm_hellaswag_limit:
                        break
            is_nl2b = tok.mode == "NL2b"
            lm_raw_ok = lm_norm_ok = fm_w5_ok = fm_w10_ok = elig_cnt = n_scored = 0
            for idx, row in enumerate(rows_j):
                ctx = str(row.get("query") or row.get("ctx") or row.get("context") or "")
                choices = row.get("choices") or row.get("endings") or []
                gold = int(row.get("gold") if row.get("gold") is not None else row.get("label", 0))
                if not ctx or not choices:
                    continue
                st_p = tok.encode(ctx, derivation_dropout=0.0)
                pt = torch.tensor([eos_id] + list(st_p.tokens), dtype=torch.long, device=device)
                pg = torch.tensor([-1] + list(st_p.gaps), dtype=torch.long, device=device) if (is_nl2b and st_p.gaps is not None) else None
                c_ids, c_gaps, c_bytes = [], [], []
                ok_c = True
                for ch in choices:
                    ch_s = (" " + str(ch)) if (not str(ch).startswith(" ") and not ctx.endswith(" ")) else str(ch)
                    st_c = tok.encode(ch_s, derivation_dropout=0.0)
                    if not st_c.tokens:
                        ok_c = False
                        break
                    c_ids.append(torch.tensor(st_c.tokens, dtype=torch.long, device=device))
                    c_gaps.append(torch.tensor(st_c.gaps, dtype=torch.long, device=device) if (is_nl2b and st_c.gaps is not None) else None)
                    c_bytes.append(max(1, len(ch_s.encode("utf-8"))))
                if not ok_c:
                    continue
                rr = rerank_candidates_latent_fm(
                    model, fm_mod, pt, c_ids, prompt_gaps=pg, candidate_gaps=c_gaps if pg is not None else None,
                    fm_weight=10.0, align_mode="det_h12", scale_fm_by_len=True, seed=idx,
                )
                cs = rr["candidates"]
                n_scored += 1
                if rr["all_have_h1"]:
                    elig_cnt += 1
                if max(range(len(cs)), key=lambda k: cs[k]["lm_logp"]) == gold:
                    lm_raw_ok += 1
                if max(range(len(cs)), key=lambda k: cs[k]["lm_logp"] / c_bytes[k]) == gold:
                    lm_norm_ok += 1
                # Compare normalized logp/byte + alpha * align (note ~5 bytes/tok, so w=5/5=1.0 and w=10/5=2.0 per byte)
                if max(range(len(cs)), key=lambda k: cs[k]["lm_logp"] / c_bytes[k] + 1.0 * cs[k]["align"]) == gold:
                    fm_w5_ok += 1
                if max(range(len(cs)), key=lambda k: cs[k]["lm_logp"] / c_bytes[k] + 2.0 * cs[k]["align"]) == gold:
                    fm_w10_ok += 1
            out[f"fm_rerank_{tname}"] = {
                "n_items": n_scored,
                "fm_eligible": elig_cnt,
                "lm_acc_pct": round(100.0 * lm_raw_ok / max(1, n_scored), 2),
                "lm_acc_norm_pct": round(100.0 * lm_norm_ok / max(1, n_scored), 2),
                "with_det_h12_w5_pct": round(100.0 * fm_w5_ok / max(1, n_scored), 2),
                "with_det_h12_w10_pct": round(100.0 * fm_w10_ok / max(1, n_scored), 2),
                "seconds": round(time.time() - t0, 1),
            }

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hopper-core", "spark-downstream", "spark-full"], default="hopper-core")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--raw-val-dir", default="data/phase2_0p5b_10b_raw/raw_val")
    ap.add_argument("--eos-id", type=int, default=49151)
    ap.add_argument("--fm-extra", default="")
    ap.add_argument("--gen-samples", type=int, default=128)
    ap.add_argument("--gen-steps", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="Limit items for fast smoke tests (0 = full)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    if args.mode in ("spark-downstream", "spark-full"):
        limit_gpu_memory()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.ckpt, device=device)
    set_compile(False)
    model.eval()
    tok = NLTokenizer.load(args.tokenizer)
    fm_mod = None
    if args.fm_extra and Path(args.fm_extra).exists():
        extra_sd = torch.load(args.fm_extra, map_location="cpu", weights_only=False)
        fm_mod = load_latent_fm_from_extra(extra_sd, model.cfg, device=device)

    payload: dict = {
        "mode": args.mode,
        "ckpt": str(args.ckpt),
        "tokenizer": str(args.tokenizer),
        "tok_mode": tok.mode,
        "eos_id": args.eos_id,
    }

    if args.mode in ("hopper-core", "spark-full"):
        vdir = Path(args.raw_val_dir)
        val_sets = {}
        for k in ("val_sv", "val_en", "val_code", "val_math"):
            p = vdir / f"{k}.json"
            if p.exists():
                docs = json.loads(p.read_text(encoding="utf-8"))
                val_sets[k] = docs[: args.limit] if args.limit else docs

        # 1. Exact 4-domain canonical UTF-8 BPB
        val_res = {}
        all_n = all_g = all_t = all_b = 0.0
        sv_en_n = sv_en_g = sv_en_t = sv_en_b = 0.0
        for name, docs in val_sets.items():
            tn, gn, nt, nb = score_texts_exact_nll(model, tok, docs, args.eos_id, device, seq_len=cfg.data.seq_len)
            sn, sg, st_c, sb = sum(tn), sum(gn), sum(nt), sum(nb)
            all_n += sn; all_g += sg; all_t += st_c; all_b += sb
            if name in ("val_sv", "val_en"):
                sv_en_n += sn; sv_en_g += sg; sv_en_t += st_c; sv_en_b += sb
            val_res[name] = {
                "n_docs": len(docs),
                "n_tokens": int(st_c),
                "n_bytes": int(sb),
                "bytes_per_token": round(sb / max(1, st_c), 4),
                "total_bpb": round(sn / (LN2 * max(1, sb)), 5),
                "token_bpb": round((sn - sg) / (LN2 * max(1, sb)), 5),
                "gap_bpb": round(sg / (LN2 * max(1, sb)), 5),
            }
            print(f"  {name:10s}: bpb={val_res[name]['total_bpb']:.5f} (gap={val_res[name]['gap_bpb']:.5f}, B/tok={val_res[name]['bytes_per_token']:.3f})", flush=True)
        val_res["combined_all"] = {
            "total_bpb": round(all_n / (LN2 * max(1, all_b)), 5),
            "token_bpb": round((all_n - all_g) / (LN2 * max(1, all_b)), 5),
            "gap_bpb": round(all_g / (LN2 * max(1, all_b)), 5),
            "bytes_per_token": round(all_b / max(1, all_t), 4),
        }
        if sv_en_b > 0:
            val_res["combined_sven"] = {
                "total_bpb": round(sv_en_n / (LN2 * max(1, sv_en_b)), 5),
                "token_bpb": round((sv_en_n - sv_en_g) / (LN2 * max(1, sv_en_b)), 5),
                "gap_bpb": round(sv_en_g / (LN2 * max(1, sv_en_b)), 5),
            }
        payload["val"] = val_res

        # 2. 512 Controlled Long-Range Minimal Pairs
        mp_res = eval_minimal_pairs(model, tok, args.eos_id, device)
        payload["minimal_pairs"] = mp_res
        print(f"  MP 512: acc={100*mp_res['overall']['acc']:.2f}%, margin={mp_res['overall']['mean_margin_bits']:+.3f}b", flush=True)

        # 3. Free-generation audit (prose SV+EN + code)
        prose_prompts = [d for pair in zip(val_sets.get("val_sv", []), val_sets.get("val_en", [])) for d in pair]
        gsamp = min(args.gen_samples, 16) if args.limit else args.gen_samples
        gstep = 32 if args.limit else args.gen_steps
        payload["free_generation_prose"] = eval_free_generation(
            model, tok, prose_prompts, args.eos_id, device, n_samples=gsamp, gen_steps=gstep,
        )
        if val_sets.get("val_code"):
            payload["free_generation_code"] = eval_free_generation(
                model, tok, val_sets["val_code"], args.eos_id, device, n_samples=max(8, gsamp // 2), gen_steps=gstep,
            )

        # 4. Interleaved 4-domain TC loop + FM world-model audit
        if getattr(cfg.model, "two_clock", None) and cfg.model.two_clock.enabled:
            payload["tc_loop_audit"] = eval_tc_audit_multidomain(
                model, tok, val_sets, args.eos_id, device,
                seq_len=min(2048, cfg.data.seq_len),
                loop_steps=(1, 4) if args.limit else (1, 2, 4, 8),
                fm_extra_path=args.fm_extra or None,
            )

        # 5. Copy-vs-Non-Copy + 1k/4k KV lookup recall
        payload["copy_and_kv"] = eval_copy_and_kv_lookup(
            model, tok, val_sets, args.eos_id, device,
            max_docs_per_dom=8 if args.limit else 120,
            kv_prompts=8 if args.limit else 48,
        )

        # 6. 4-Domain 5-Mode FM Reranker + calibration sweep
        if fm_mod is not None:
            payload["fm_reranker_4domain"] = eval_fm_reranker_4domain(
                model, fm_mod, tok, val_sets, args.eos_id, device,
                prompts_per_domain=6 if args.limit else 50,
            )

    if args.mode in ("spark-downstream", "spark-full"):
        payload["downstream"] = eval_spark_downstream(
            model, tok, args.eos_id, device, fm_mod=fm_mod,
            limit=args.limit,
            en_tasks=["hellaswag", "arc_easy"] if args.limit else EN_LM_EVAL_TASKS,
            swe_tasks=["swe_hellaswag", "swe_arc"] if args.limit else SWE_LM_EVAL_TASKS,
            fm_hellaswag_limit=min(args.limit, 16) if args.limit else 300,
        )

    payload["elapsed_s"] = round(time.time() - t0, 1)
    atomic_write_json(args.out, payload)
    print(f"[eval_0p5b_extended] Wrote {args.out} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
