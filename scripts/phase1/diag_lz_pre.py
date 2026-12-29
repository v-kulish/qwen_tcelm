#!/usr/bin/env python3
"""Mechanistic diagnostic for Phase 1 280M LZ-Pre checkpoint.

Isolates WHY LZ-Pre trailed B1 on val_fwe (+0.0154 bpb), copy strata (+85% on copy_short,
+67% on copy_long), kv_lookup (4.7% vs 85.9%), and throughput (109k vs 215k tok/s):
  1. p_local=1.0 vs p_local=0.0 on the EXACT same trained LZ-Pre weights (val_fwe copy strata + kv_1024).
  2. Macro vs base target NLL breakdown + canonical probability splitting:
     when target is local macro u=(u_1..u_k), how much mass goes to u vs base prefix u_1 vs other macros?
  3. EPHN residual norm vs constituent mean norm, and component-level timing breakdown
     (Python encode_batch vs EPHN vs backbone vs per-doc local_lse vs base CE).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tcelm.data.loader import ValStream
from tcelm.eval.copy_lookup import (
    _exact_token_bytes_for_cfg,
    build_synthetic_kv_prompts,
    classify_copy_strata,
    eval_copy_strata,
    eval_kv_lookup,
)
from tcelm.eval.run import _doc_windows, load_model
from tcelm.model.loss import IGNORE
from tcelm.model.model import add_rmsnorm_f, set_compile
from tcelm.tokenizer import SmolLM2Tokenizer
from tcelm.utils import atomic_write_json

LN2 = math.log(2.0)


@torch.no_grad()
def eval_p0_copy_and_kv(model, vs: ValStream, tok_bytes: np.ndarray, prompts, device: torch.device, max_docs: int = 250):
    """Run identical copy-strata and kv_lookup eval with macros disabled (p_local=0.0) by temporarily disabling lz_pre."""
    saved_lz = model.lz_pre
    saved_en = model.cfg.lz_pre.enabled
    model.lz_pre = None
    model.cfg.lz_pre.enabled = False
    try:
        strata = eval_copy_strata(model, vs, tok_bytes, device, seq_len=4096, max_docs=max_docs)
        kv = eval_kv_lookup(model, prompts, device, do_greedy=True)
        # Also time 4k prefill with lz_pre off
        x = torch.randint(10, 40000, (4096,), dtype=torch.long, device=device)
        cu = torch.tensor([0, 4096], dtype=torch.int32, device=device)
        for _ in range(5):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(x, cu)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(x, cu)
        torch.cuda.synchronize()
        ms_p0 = 1000.0 * (time.perf_counter() - t0) / 20.0
    finally:
        model.lz_pre = saved_lz
        model.cfg.lz_pre.enabled = saved_en
    return strata, kv, ms_p0


@torch.no_grad()
def diag_macro_vs_base_and_timing(model, vs: ValStream, tok_bytes: np.ndarray, device: torch.device, max_docs: int = 120):
    """Decompose per-macro NLL by length (1,2,3,4), measure canonical probability split P(u) vs P(u_1),
    EPHN delta/mean ratio, and time every sub-stage of LZ-Pre forward."""
    wins = list(_doc_windows(vs, 4096, max_docs))
    # Per target length k in {1,2,3,4}: [count_macros, sum_nll, sum_base_tokens, sum_bytes]
    by_len = {k: [0, 0.0, 0, 0] for k in (1, 2, 3, 4)}
    # Canonical probability split stats on macro targets (k>=2)
    p_true_macro = []
    p_first_base = []
    p_any_local = []
    p_same_prefix_other_local = []
    rank_base_beats_macro = 0
    macro_targets_checked = 0

    ephn_mean_rms = []
    ephn_delta_rms = []
    ephn_cos = []

    t_encode = 0.0
    t_embed = 0.0
    t_backbone = 0.0
    t_loc_lse = 0.0
    t_base_lse = 0.0
    n_batches = 0

    w_out = model.output_weight.float()
    b_out = model.logit_bias()
    b_out_f = b_out.float() if b_out is not None else None
    len_bias = model.lz_pre.ephn.len_logit_bias.float()

    i = 0
    while i < len(wins):
        batch, ntok = [], 0
        while i < len(wins) and ntok + (wins[i][2] - wins[i][1]) <= 16384:
            batch.append(wins[i])
            ntok += wins[i][2] - wins[i][1]
            i += 1
        if not batch:
            batch = [wins[i]]
            i += 1
        n_batches += 1

        seg_arrs = [vs.read(s, e - s).astype(np.int64) for _, s, e in batch]
        ids = np.concatenate(seg_arrs)
        lens = [len(a) for a in seg_arrs]
        cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=device)
        lab = np.concatenate([np.append(a[1:], IGNORE) for a in seg_arrs])
        ids_t = torch.from_numpy(ids).to(device)
        lab_t = torch.from_numpy(lab).to(device)

        torch.cuda.synchronize()
        ts = time.perf_counter()
        plan = model.lz_pre.encode_batch(ids_t, cu, lab_t, p_local=1.0, seed=0)
        torch.cuda.synchronize()
        t_encode += time.perf_counter() - ts

        ts = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.make_context(plan.cu_macros, plan.n_macros, position_ids=plan.macro_pos_ids, max_seqlen=plan.max_macros)
            x, uniq_emb = model.lz_pre.embed_inputs(plan, model.embed_tokens.weight)
            x = x.to(torch.bfloat16)
        torch.cuda.synchronize()
        t_embed += time.perf_counter() - ts

        # EPHN geometry on first 20 batches
        if n_batches <= 20 and plan.n_uniq > 0:
            emb_w = model.embed_tokens.weight.float()
            pos = torch.arange(model.lz_pre.n_max, device=device)[None, :]
            mask = (pos < plan.uniq_lens[:, None]).float()
            const = F.embedding(plan.uniq_pad, emb_w)
            mean_e = (const * mask[:, :, None]).sum(dim=1) / plan.uniq_lens[:, None].float()
            u_e = uniq_emb.float()
            delta = u_e - mean_e
            ephn_mean_rms.append(mean_e.pow(2).mean().sqrt().item())
            ephn_delta_rms.append(delta.pow(2).mean().sqrt().item())
            ephn_cos.append(F.cosine_similarity(u_e, mean_e, dim=-1).mean().item())

        ts = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pending = None
            for layer in model.layers:
                x, pending = layer(x, ctx, None, pending)
            _, h = add_rmsnorm_f(x, pending, model.norm.weight, model.cfg.norm_eps)
        torch.cuda.synchronize()
        t_backbone += time.perf_counter() - ts

        ts = time.perf_counter()
        lse_loc, tgt_loc = model.lz_pre._local_lse_and_target(h, uniq_emb, plan)
        torch.cuda.synchronize()
        t_loc_lse += time.perf_counter() - ts

        ts = time.perf_counter()
        from tcelm.model.lz_pre import _ChunkedBaseLogSumExpAndTarget
        lse_base, tgt_base = _ChunkedBaseLogSumExpAndTarget.apply(
            h, model.output_weight, b_out, plan.tgt_base_id, 8192, torch.bfloat16, None
        )
        torch.cuda.synchronize()
        t_base_lse += time.perf_counter() - ts

        lse_tot = torch.logaddexp(lse_base, lse_loc)
        tgt_tot = torch.where(plan.tgt_is_loc, tgt_loc, tgt_base)
        nll = (lse_tot - tgt_tot).cpu().numpy()

        valid = plan.tgt_valid.cpu().numpy()
        t_len = plan.tgt_base_len.cpu().numpy()
        t_st = plan.tgt_base_start.cpu().numpy()
        for j in np.nonzero(valid)[0]:
            k = int(t_len[j])
            st = int(t_st[j])
            nb = int(tok_bytes[lab[st : st + k]].sum())
            by_len[k][0] += 1
            by_len[k][1] += float(nll[j])
            by_len[k][2] += k
            by_len[k][3] += nb

        # Detailed probability-split audit on first 10 batches for macro targets
        if n_batches <= 10:
            h_f = h.float()
            u_f = uniq_emb.float()
            for j0, j1, u0, u1 in plan.seg_slices:
                if u1 <= u0:
                    continue
                is_loc_s = (plan.tgt_is_loc[j0:j1] & plan.tgt_valid[j0:j1]).nonzero().squeeze(1)
                if is_loc_s.numel() == 0:
                    continue
                # Sample up to 64 macro targets per doc
                if is_loc_s.numel() > 64:
                    is_loc_s = is_loc_s[:64]
                j_abs = j0 + is_loc_s
                loc_local = plan.tgt_loc_local[j_abs]
                u_abs = u0 + loc_local
                first_tok = plan.uniq_pad[u_abs, 0]  # base token u_1

                hs = h_f[j_abs]  # [M, d]
                ltot = lse_tot[j_abs]  # [M]
                lloc = lse_loc[j_abs]  # [M]
                tloc = tgt_loc[j_abs]  # [M]

                # Logit of base prefix token u_1
                w_u1 = w_out[first_tok]
                base_u1_logit = (hs * w_u1).sum(dim=-1)
                if b_out_f is not None:
                    base_u1_logit = base_u1_logit + b_out_f[first_tok]

                pm = torch.exp((tloc - ltot).clamp(max=0.0))
                pu1 = torch.exp((base_u1_logit - ltot).clamp(max=0.0))
                pal = torch.exp((lloc - ltot).clamp(max=0.0))

                # Also check all active local macros sharing u_1
                ws_all = u_f[u0:u1]
                lb_all = len_bias[plan.uniq_lens[u0:u1]]
                all_loc_logits = hs @ ws_all.t() + lb_all[None, :]  # [M, U_s]
                t_step = (is_loc_s.to(torch.int32) + 1)[:, None]
                act = (plan.uniq_birth[u0:u1][None, :] <= t_step) & (t_step < plan.uniq_evict[u0:u1][None, :])
                same_u1 = plan.uniq_pad[u0:u1, 0][None, :] == first_tok[:, None]
                not_self = torch.arange(u1 - u0, device=device)[None, :] != loc_local[:, None]
                comp_mask = act & same_u1 & not_self
                comp_logits = all_loc_logits.masked_fill(~comp_mask, float("-inf"))
                comp_lse = torch.logsumexp(comp_logits, dim=-1)
                p_comp = torch.where(comp_mask.any(dim=-1), torch.exp((comp_lse - ltot).clamp(max=0.0)), torch.zeros_like(pm))

                p_true_macro.extend(pm.cpu().tolist())
                p_first_base.extend(pu1.cpu().tolist())
                p_any_local.extend(pal.cpu().tolist())
                p_same_prefix_other_local.extend(p_comp.cpu().tolist())
                rank_base_beats_macro += int((base_u1_logit > tloc).sum().item())
                macro_targets_checked += int(is_loc_s.numel())

    len_summary = {}
    for k, (cnt, snll, stoks, sbytes) in by_len.items():
        len_summary[f"len_{k}"] = {
            "n_targets": cnt,
            "base_tokens": stoks,
            "bytes": sbytes,
            "nll_per_target": snll / max(1, cnt),
            "nll_per_base_tok": snll / max(1, stoks),
            "bpb": snll / (LN2 * max(1, sbytes)),
        }

    tot_t = t_encode + t_embed + t_backbone + t_loc_lse + t_base_lse
    return {
        "n_batches": n_batches,
        "by_target_len": len_summary,
        "macro_prob_split": {
            "n_checked": macro_targets_checked,
            "mean_p_true_macro": float(np.mean(p_true_macro)) if p_true_macro else 0.0,
            "mean_p_first_base_u1": float(np.mean(p_first_base)) if p_first_base else 0.0,
            "mean_p_other_same_prefix_macro": float(np.mean(p_same_prefix_other_local)) if p_same_prefix_other_local else 0.0,
            "mean_p_any_local_macro": float(np.mean(p_any_local)) if p_any_local else 0.0,
            "frac_base_u1_beats_macro": rank_base_beats_macro / max(1, macro_targets_checked),
            "mean_log2_loss_from_u1_split": float(np.mean([
                math.log2((pm + pu1 + pc + 1e-12) / (pm + 1e-12))
                for pm, pu1, pc in zip(p_true_macro, p_first_base, p_same_prefix_other_local)
            ])) if p_true_macro else 0.0,
        },
        "ephn_geometry": {
            "mean_emb_rms": float(np.mean(ephn_mean_rms)) if ephn_mean_rms else 0.0,
            "delta_rms": float(np.mean(ephn_delta_rms)) if ephn_delta_rms else 0.0,
            "delta_to_mean_ratio": (float(np.mean(ephn_delta_rms)) / max(1e-8, float(np.mean(ephn_mean_rms)))) if ephn_mean_rms else 0.0,
            "cos_uniq_vs_mean": float(np.mean(ephn_cos)) if ephn_cos else 0.0,
        },
        "forward_timing_s": {
            "encode_batch_cpu": round(t_encode, 3),
            "embed_inputs_ephn": round(t_embed, 3),
            "backbone": round(t_backbone, 3),
            "local_lse_loop": round(t_loc_lse, 3),
            "base_chunked_lse": round(t_base_lse, 3),
            "total": round(tot_t, 3),
            "encode_share_pct": round(100.0 * t_encode / max(1e-9, tot_t), 1),
            "local_lse_share_pct": round(100.0 * t_loc_lse / max(1e-9, tot_t), 1),
            "backbone_share_pct": round(100.0 * t_backbone / max(1e-9, tot_t), 1),
        },
    }


@torch.no_grad()
def diag_kv_mechanism(model, prompts, tok, device: torch.device) -> dict:
    """Isolate KV-lookup failure modes:
      1. Boundary-merge skip rate in teacher-forced eval_kv_lookup (tgt_valid=False across pref/val seam).
      2. Greedy with LZ-compressed prefix + BASE-ONLY output (separates input scrambling from output macro competition).
      3. Inspect first 3 prompts' predicted vs gold tokens under p_local=1.0, base-only output, and p_local=0.0.
    """
    n_prompts = len(prompts)
    n_boundary_merged = 0
    n_val_toks_total = 0
    n_val_toks_skipped = 0
    base_only_exact = 0
    base_only_tok = 0
    base_only_tot = 0
    samples = []

    for idx, (pref_ids, val_ids) in enumerate(prompts):
        full = pref_ids + val_ids
        ids = torch.tensor(full[:-1], dtype=torch.long, device=device)
        lab = torch.full((len(full) - 1,), IGNORE, dtype=torch.long, device=device)
        v_start = len(pref_ids) - 1
        lab[v_start:] = torch.tensor(val_ids, dtype=torch.long, device=device)
        cu = torch.tensor([0, len(ids)], dtype=torch.int32, device=device)
        plan = model.lz_pre.encode_batch(ids, cu, lab, p_local=1.0, seed=0)
        # Check which value token positions received a valid macro
        covered = np.zeros(len(val_ids), dtype=bool)
        st = plan.tgt_base_start.cpu().numpy()
        ln = plan.tgt_base_len.cpu().numpy()
        ok = plan.tgt_valid.cpu().numpy()
        for s_i, l_i, o_i in zip(st, ln, ok):
            if o_i:
                for r in range(int(l_i)):
                    pos = int(s_i) + r - v_start
                    if 0 <= pos < len(val_ids):
                        covered[pos] = True
        skipped = int((~covered).sum())
        if skipped > 0:
            n_boundary_merged += 1
        n_val_toks_total += len(val_ids)
        n_val_toks_skipped += skipped

        # Greedy with LZ-compressed prefix but suppressing local macros at output (base-only output)
        cur = list(pref_ids)
        gen_bo: list[int] = []
        while len(gen_bo) < len(val_ids):
            ids_g = torch.tensor(cur, dtype=torch.long, device=device)
            cu_g = torch.tensor([0, len(cur)], dtype=torch.int32, device=device)
            p_g = model.lz_pre.encode_batch(ids_g, cu_g, None, p_local=1.0, seed=0)
            ctx_g = model.make_context(p_g.cu_macros, p_g.n_macros, position_ids=p_g.macro_pos_ids, max_seqlen=p_g.max_macros)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_g, _ = model.lz_pre.embed_inputs(p_g, model.embed_tokens.weight)
                x_g = x_g.to(torch.bfloat16)
                pending = None
                for layer in model.layers:
                    x_g, pending = layer(x_g, ctx_g, None, pending)
                _, h_g = add_rmsnorm_f(x_g, pending, model.norm.weight, model.cfg.norm_eps)
            h_last = h_g[-1].float()
            logits = h_last @ model.output_weight.float().t()
            b = model.logit_bias()
            if b is not None:
                logits = logits + b.float()
            nxt_id = int(logits.argmax().item())
            gen_bo.append(nxt_id)
            cur.append(nxt_id)
        if gen_bo == val_ids:
            base_only_exact += 1
        base_only_tok += sum(1 for a, b in zip(gen_bo, val_ids) if a == b)
        base_only_tot += len(val_ids)

        if idx < 3:
            # Also get full p_local=1.0 greedy output
            cur1 = list(pref_ids)
            gen1: list[int] = []
            while len(gen1) < len(val_ids):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    nxt1 = model.lz_greedy_next(cur1, device=device)
                gen1.extend(nxt1)
                cur1.extend(nxt1)
            gen1 = gen1[: len(val_ids)]
            samples.append({
                "prompt_idx": idx,
                "gold": tok.decode(val_ids),
                "p1_full_greedy": tok.decode(gen1),
                "p1_base_only_out": tok.decode(gen_bo),
                "val_toks_skipped_tf": skipped,
            })

    return {
        "n_prompts": n_prompts,
        "prompts_with_tf_boundary_skip": n_boundary_merged,
        "val_toks_skipped_tf_pct": round(100.0 * n_val_toks_skipped / max(1, n_val_toks_total), 2),
        "lz_input_base_only_output_exact_acc": base_only_exact / max(1, n_prompts),
        "lz_input_base_only_output_tok_acc": base_only_tok / max(1, base_only_tot),
        "sample_traces": samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-dir", default="data/val")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    model, cfg = load_model(args.ckpt, device=device)
    set_compile(False)
    tok_bytes = _exact_token_bytes_for_cfg(cfg)
    tok = SmolLM2Tokenizer()

    vs_fwe = ValStream(Path(args.val_dir), "val_fwe")
    prompts_1k = build_synthetic_kv_prompts(tok, target_ctx_tokens=1024, n_prompts=64, seed=2026)

    print("[diag_lz_pre] 1. Running p_local=1.0 (default) on val_fwe (250 docs) + kv_1024...", flush=True)
    strata_p1 = eval_copy_strata(model, vs_fwe, tok_bytes, device, seq_len=4096, max_docs=250)
    kv_p1 = eval_kv_lookup(model, prompts_1k, device, do_greedy=True)

    print("[diag_lz_pre] 2. Running KV mechanism audit (boundary skips + LZ-input base-only output)...", flush=True)
    kv_mech = diag_kv_mechanism(model, prompts_1k, tok, device)

    print("[diag_lz_pre] 3. Running p_local=0.0 (macros OFF, exact same weights) on val_fwe (250 docs) + kv_1024...", flush=True)
    strata_p0, kv_p0, ms_p0 = eval_p0_copy_and_kv(model, vs_fwe, tok_bytes, prompts_1k, device, max_docs=250)

    print("[diag_lz_pre] 4. Running macro-vs-base NLL, probability split, EPHN geometry & timing audit...", flush=True)
    detail = diag_macro_vs_base_and_timing(model, vs_fwe, tok_bytes, device, max_docs=120)

    payload = {
        "ckpt": args.ckpt,
        "elapsed_s": round(time.time() - t0, 1),
        "p_local_1": {"val_fwe_250": strata_p1, "kv_1024": kv_p1},
        "kv_mechanism": kv_mech,
        "p_local_0": {"val_fwe_250": strata_p0, "kv_1024": kv_p0, "prefill_4k_ms": round(ms_p0, 2)},
        "detail": detail,
    }
    atomic_write_json(args.out, payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
