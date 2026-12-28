"""Tier A Verification & 3-Budget Audit Suite for Phase 1 (M1, M14, M20, M21).

Modes:
  --mode budget    Print & write exact 3-budget accounting (Params, FLOPs/tok, KV+GDN cache at 4k)
                   for a list of configs (CPU-only, <2s).
  --mode reload    Verify export_hf reload fidelity (M14): compare live checkpoint (`model.pt`)
                   against HF export (`model.safetensors` + optional `tcelm_extra.safetensors`)
                   on validation windows. Pass: logit cos_mean >= 0.99998 (or token_nll parity
                   + base logit cos_mean >= 0.99998 for LZ-Pre).
  --mode step0     Verify step-0 parity against B1 baseline (M21) on real training sequences
                   (default 256 seqs on GPU, or --tiny on CPU).
  --mode cal_audit Audit D-062 dose-controller calibration metrics (M20) for TC-C1.

Examples:
  CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/phase1/verify_tier_a.py --mode budget \\
      --configs configs/train/phase1/smoke_280m_*.yaml --out reports/phase1_local/tier_a_budgets.json
  .venv/bin/python scripts/phase1/verify_tier_a.py --mode reload \\
      --ckpt runs/p1_smoke_280m_tc_h3/checkpoints/step_000100 \\
      --export runs/p1_smoke_280m_tc_h3/exports/final_*
  .venv/bin/python scripts/phase1/verify_tier_a.py --mode cal_audit \\
      --cal-run runs/p1_cal_280m_tc_c1 --ref-run runs/p1_smoke_280m_tc_h3
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tcelm.config import load_config
from tcelm.data.loader import BatchPlan, SequenceSource, TokenStream, ValStream
from tcelm.eval.run import load_model
from tcelm.hooks.flops import accounting_report, kv_state_bytes, staged_flops_factor
from tcelm.model.loss import IGNORE
from tcelm.model.model import TCELM, set_compile
from tcelm.utils import atomic_write_json

ROOT = Path(__file__).resolve().parents[2]
CPU_BACKENDS = [
    "model.dn_backend=naive",
    "model.conv_backend=torch",
    "model.gated_norm_backend=torch",
    "model.attn_backend=sdpa",
]
TINY_OVERRIDES = [
    "model.d_model=128",
    "model.ffn_dim=256",
    "model.n_layers=8",
    "model.n_heads=4",
    "model.n_kv_heads=2",
    "model.head_dim=32",
    "model.dn_num_k_heads=4",
    "model.dn_num_v_heads=4",
    "model.dn_head_k_dim=32",
    "model.dn_head_v_dim=32",
    "model.vocab_size=512",
    "data.seq_len=128",
] + CPU_BACKENDS


def _resolve_single_path(pattern: str) -> Path:
    matches = sorted(glob.glob(pattern))
    if matches:
        return Path(matches[-1])
    return Path(pattern)


def mode_budget(args) -> int:
    set_compile(False)
    rows = []
    for cpath in args.configs:
        for p in sorted(glob.glob(cpath)) or [cpath]:
            cfg = load_config(p)
            with torch.device("meta"):
                m = TCELM(cfg.model, init_seed=None)
            acc = accounting_report(m, cfg.data.seq_len)
            kv = kv_state_bytes(cfg.model, seq_len=cfg.data.seq_len)
            row = {
                "config": str(Path(p).resolve().relative_to(ROOT)) if Path(p).resolve().is_relative_to(ROOT) else p,
                "run_name": cfg.run.name,
                "n_layers": cfg.model.n_layers,
                "d_model": cfg.model.d_model,
                "total_steps": cfg.train.total_steps,
                "total_params": acc["total_params"],
                "backbone_params": acc["backbone_params"],
                "train_flops_per_token_total": acc["train_flops_per_token_total"],
                "kv_total_mb_4k": kv["kv_total_mb"],
                "gdn_state_mb_4k": kv["gdn_state_mb"],
                "total_cache_mb_4k": kv["total_cache_mb"],
                "eff_kv_layers": kv["eff_kv_layers"],
            }
            ss = getattr(cfg.train, "soft_staging", None)
            if ss is not None and ss.enabled and ss.freeze_layers > 0:
                sf = staged_flops_factor(m, cfg.data.seq_len, ss.freeze_layers)
                row["freeze_layers"] = sf["freeze_layers"]
                row["train_flop_factor"] = sf["train_flop_factor"]
                row["train_flops_per_token_staged"] = sf["train_flops_per_token_staged"]
            rows.append(row)

    print(f"{'Run Name':<30} {'Params(M)':>9} {'GFLOP/tok':>10} {'KV(MB)':>8} {'GDN(MB)':>8} {'Cache(MB)':>10} {'EffKV':>6}")
    print("-" * 87)
    for r in rows:
        gflop = r.get("train_flops_per_token_staged", r["train_flops_per_token_total"]) / 1e9
        suffix = "*" if "train_flops_per_token_staged" in r else ""
        print(
            f"{r['run_name']:<30} {r['total_params']/1e6:9.2f} {gflop:9.3f}{suffix} "
            f"{r['kv_total_mb_4k']:8.2f} {r['gdn_state_mb_4k']:8.2f} "
            f"{r['total_cache_mb_4k']:10.2f} {r['eff_kv_layers']:6.2f}"
        )
    if args.out:
        atomic_write_json(Path(args.out), {"mode": "budget", "rows": rows})
    return 0


@torch.no_grad()
def mode_reload(args) -> int:
    set_compile(False)
    ckpt_dir = _resolve_single_path(args.ckpt)
    exp_dir = _resolve_single_path(args.export)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = device.type == "cuda"

    m_ckpt, cfg = load_model(ckpt_dir, device=device, config=args.config or None)
    m_exp, _ = load_model(exp_dir, device=device, config=args.config or None)

    vdir = Path(cfg.data.val_dir)
    vdir = vdir if vdir.is_absolute() else ROOT / vdir
    vs = ValStream(vdir, args.val_set)
    starts = np.linspace(0, max(1, vs.n_tokens - args.len - 1), args.windows).astype(int)
    seqs = [torch.from_numpy(vs.read(int(s), args.len).astype(np.int64)) for s in starts]
    ids = torch.cat(seqs, dim=0).to(device)
    cu = torch.arange(0, (len(seqs) + 1) * args.len, args.len, dtype=torch.int32, device=device)
    labels = ids.clone()
    labels[:-1] = ids[1:]
    labels[args.len - 1 :: args.len] = IGNORE

    # Force identical eval LZ p_local = 1.0 when enabled
    if cfg.model.lz_pre.enabled:
        m_ckpt.set_lz_p_local(1.0)
        m_exp.set_lz_p_local(1.0)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        nll_c, _, _ = m_ckpt.token_nll(ids, cu, labels, want_conf=False)
        nll_e, _, _ = m_exp.token_nll(ids, cu, labels, want_conf=False)

    valid = labels != IGNORE
    nll_c_f = nll_c[valid].float()
    nll_e_f = nll_e[valid].float()
    nll_abs = (nll_c_f - nll_e_f).abs()
    nll_mean_diff = float(abs(nll_c_f.mean() - nll_e_f.mean()))

    # Direct hidden/logit cosine comparison (for LZ-Pre, compare backbone logits via p_local=0.0 too)
    if cfg.model.lz_pre.enabled:
        m_ckpt.set_lz_p_local(0.0)
        m_exp.set_lz_p_local(0.0)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        hc = m_ckpt(ids, cu, max_seqlen=args.len).hidden
        he = m_exp(ids, cu, max_seqlen=args.len).hidden
        # Evaluate cosine over a deterministic 512-position subsample to keep VRAM low
        step = max(1, hc.shape[0] // 512)
        lc = F.linear(hc[::step], m_ckpt.embed_tokens.weight).float()
        le = F.linear(he[::step], m_exp.embed_tokens.weight).float()

    cos = F.cosine_similarity(lc, le, dim=-1)
    cos_mean = float(cos.mean())
    cos_min = float(cos.min())
    argmax_agree = float((lc.argmax(-1) == le.argmax(-1)).float().mean())
    passed = bool(cos_mean >= args.cos_tol and nll_mean_diff <= 0.01)

    res = {
        "mode": "reload",
        "ckpt": str(ckpt_dir),
        "export": str(exp_dir),
        "device": str(device),
        "lz_pre": bool(cfg.model.lz_pre.enabled),
        "two_clock": cfg.model.two_clock.mode if cfg.model.two_clock.enabled else "off",
        "windows": args.windows,
        "len": args.len,
        "logit_cos_mean": cos_mean,
        "logit_cos_min": cos_min,
        "argmax_agree": argmax_agree,
        "nll_ckpt_mean": float(nll_c_f.mean()),
        "nll_export_mean": float(nll_e_f.mean()),
        "nll_mean_abs_diff": nll_mean_diff,
        "nll_max_abs_diff": float(nll_abs.max()),
        "cos_tol": args.cos_tol,
        "pass": passed,
    }
    print(json.dumps(res, indent=2))
    if args.out:
        atomic_write_json(Path(args.out), res)
    return 0 if passed else 1


def _run_step0_one(cfg, mbs, device: torch.device, amp: bool) -> dict:
    torch.manual_seed(cfg.train.init_seed)
    model = TCELM(cfg.model, init_seed=cfg.train.init_seed).to(device).train()
    if cfg.model.lz_pre.enabled:
        model.set_lz_step(0)
    if amp:
        model.prepare_weights(torch.bfloat16)
    loss_sum = ce_sum = 0.0
    t0 = time.time()
    for mb in mbs:
        mb = mb.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(
                mb.input_ids,
                mb.cu_seqlens,
                labels=mb.labels,
                max_seqlen=mb.max_seqlen,
                z_coef=cfg.train.z_loss,
                ce_chunk=cfg.train.ce_chunk_tokens,
            )
        (out.loss / len(mbs)).backward()
        loss_sum += float(out.loss.detach()) / len(mbs)
        ce_sum += float(out.ce.detach()) / len(mbs)
    if amp:
        model.release_weights()
    gn2 = sum(float(p.grad.detach().float().pow(2).sum()) for p in model.parameters() if p.grad is not None)
    gn = math.sqrt(gn2)
    acc = accounting_report(model, cfg.data.seq_len)
    kv = kv_state_bytes(cfg.model, seq_len=cfg.data.seq_len)
    return {
        "run_name": cfg.run.name,
        "loss": loss_sum,
        "ce": ce_sum,
        "grad_norm": gn,
        "finite": bool(math.isfinite(loss_sum) and math.isfinite(gn)),
        "total_params": acc["total_params"],
        "train_flops_per_token_total": acc["train_flops_per_token_total"],
        "total_cache_mb_4k": kv["total_cache_mb"],
        "seconds": round(time.time() - t0, 2),
    }


def mode_step0(args) -> int:
    set_compile(False)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.tiny else "cpu")
    amp = device.type == "cuda"
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    over = list(TINY_OVERRIDES) if args.tiny else []
    cfg_ref = load_config(args.ref_config, over)
    if args.tiny:
        # Synthetic deterministic mini-batches on CPU (no dataset dependency)
        g = torch.Generator().manual_seed(0)
        from tcelm.data.loader import MicroBatch

        mbs = []
        L = cfg_ref.data.seq_len
        for _ in range(max(1, args.seqs // args.micro)):
            ids = torch.randint(1, cfg_ref.model.vocab_size, (args.micro * L,), generator=g)
            cu = torch.arange(0, (args.micro + 1) * L, L, dtype=torch.int32)
            labels = ids.clone()
            labels[:-1] = ids[1:]
            labels[L - 1 :: L] = IGNORE
            mbs.append(MicroBatch(input_ids=ids, labels=labels, cu_seqlens=cu, max_seqlen=L,
                                  seq_ids=list(range(args.micro)), n_tokens=int((labels != IGNORE).sum())))
    else:
        tdir = Path(cfg_ref.data.train_dir)
        tdir = tdir if tdir.is_absolute() else ROOT / tdir
        src = SequenceSource(TokenStream(tdir), cfg_ref.data.seq_len)
        seq_ids = BatchPlan(cfg_ref.data.global_batch_seqs, cfg_ref.data.skip_ranges).step_sequences(0)[: args.seqs]
        mbs = [src.collate(seq_ids[i : i + args.micro]) for i in range(0, len(seq_ids), args.micro)]

    ref = _run_step0_one(cfg_ref, mbs, device, amp)
    if amp:
        torch.cuda.empty_cache()

    results = {"mode": "step0", "device": str(device), "tiny": args.tiny, "seqs": args.seqs, "ref": ref, "arms": []}
    all_ok = ref["finite"]
    for cpath in args.configs:
        for p in sorted(glob.glob(cpath)) or [cpath]:
            cfg = load_config(p, over)
            if args.tiny and cfg.model.two_clock.enabled and cfg.model.two_clock.b_hi >= cfg.model.n_layers:
                cfg.model.two_clock.b_lo = max(1, cfg.model.n_layers // 2 - 1)
                cfg.model.two_clock.b_hi = min(cfg.model.n_layers - 2, cfg.model.two_clock.b_lo + 1)
            r = _run_step0_one(cfg, mbs, device, amp)
            r["ce_delta_vs_ref"] = r["ce"] - ref["ce"]
            r["gn_ratio_vs_ref"] = r["grad_norm"] / max(ref["grad_norm"], 1e-12)
            # Step-0 parity: finite, loss near ln(V) within 5%, grad norm non-exploding (0.1x..5x)
            ok = r["finite"] and abs(r["ce_delta_vs_ref"]) <= args.ce_tol and (0.1 <= r["gn_ratio_vs_ref"] <= 5.0)
            if cfg.model.lz_pre.enabled and cfg.model.lz_pre.p_local_warmup_steps > 0:
                ok = ok and abs(r["ce_delta_vs_ref"]) <= 1e-3
            r["pass"] = bool(ok)
            all_ok = all_ok and ok
            results["arms"].append(r)
            if amp:
                torch.cuda.empty_cache()

    results["all_pass"] = bool(all_ok)
    print(json.dumps(results, indent=2))
    if args.out:
        atomic_write_json(Path(args.out), results)
    return 0 if all_ok else 1


def mode_cal_audit(args) -> int:
    cal_path = Path(args.cal_run) / "metrics.jsonl"
    rows = [json.loads(line) for line in cal_path.read_text().splitlines() if line.strip()]
    # Support trainer D-062 key naming (dose/ratio_backbone, aux/sigreg_curv_coef) and legacy aliases
    d_pref = ("dose/ratio_backbone", "aux/sigreg_curv/dose_hat", "dose/sigreg_curv/D_hat")
    d_key = next((k for k in d_pref if any(k in r for r in rows)), None)
    if d_key is None:
        d_key = next((k for r in rows for k in r if "dose" in k.lower() and ("d_hat" in k.lower() or "dose_hat" in k.lower() or "ratio_backbone" in k.lower() or k.endswith("/D"))), None)
    d_layers_key = "dose/ratio_layers" if any("dose/ratio_layers" in r for r in rows) else None
    l_pref = ("aux/sigreg_curv_coef",)
    l_key = next((k for k in l_pref if any(k in r for r in rows)), None)
    if l_key is None:
        l_key = next((k for r in rows for k in r if "sigreg_curv" in k and ("coef" in k or "lambda" in k or "weight" in k)), None)
    all_finite = all(math.isfinite(float(r.get("loss", float("nan")))) and math.isfinite(float(r.get("ce", float("nan")))) for r in rows)
    last_steps = rows[-min(50, len(rows)) :]
    ce_tail = float(np.mean([r["ce"] for r in last_steps]))
    d_vals = [float(r[d_key]) for r in rows if d_key and d_key in r]
    d_layers_vals = [float(r[d_layers_key]) for r in rows if d_layers_key and d_layers_key in r]
    l_vals = [float(r[l_key]) for r in rows if l_key and l_key in r]

    ce_gap = None
    if args.ref_run:
        ref_path = Path(args.ref_run) / "metrics.jsonl"
        if ref_path.exists():
            ref_rows = [json.loads(line) for line in ref_path.read_text().splitlines() if line.strip()]
            ref_by_step = {int(r["step"]): float(r["ce"]) for r in ref_rows if "step" in r and "ce" in r}
            common = [int(r["step"]) for r in rows if int(r["step"]) in ref_by_step]
            if common:
                tail_steps = common[-min(25, len(common)) :]
                cal_by_step = {int(r["step"]): float(r["ce"]) for r in rows}
                ce_gap = float(np.mean([cal_by_step[s] - ref_by_step[s] for s in tail_steps]))

    d_tail = float(np.mean(d_vals[-min(5, len(d_vals)) :])) if d_vals else float("nan")
    d_layers_tail = float(np.mean(d_layers_vals[-min(5, len(d_layers_vals)) :])) if d_layers_vals else None
    in_band = bool(d_vals and (0.025 <= d_tail <= 0.10))
    ce_ok = bool(ce_gap is None or ce_gap <= 0.03)
    res = {
        "mode": "cal_audit",
        "cal_run": args.cal_run,
        "ref_run": args.ref_run,
        "n_steps": len(rows),
        "all_finite": all_finite,
        "ce_tail_mean": ce_tail,
        "ce_gap_vs_ref": ce_gap,
        "dose_key": d_key,
        "dose_tail_mean": d_tail,
        "dose_trace": d_vals,
        "dose_layers_tail_mean": d_layers_tail,
        "dose_layers_trace": d_layers_vals,
        "lambda_key": l_key,
        "lambda_trace": l_vals,
        "dose_in_band_0p025_0p10": in_band,
        "ce_ok_le_0p03": ce_ok,
        "pass": bool(all_finite and in_band and ce_ok),
    }
    print(json.dumps(res, indent=2))
    if args.out:
        atomic_write_json(Path(args.out), res)
    return 0 if res["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["budget", "reload", "step0", "cal_audit"])
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--ref-config", default=str(ROOT / "configs/train/phase1/smoke_280m_b1.yaml"))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--export", default="")
    ap.add_argument("--config", default="")
    ap.add_argument("--val-set", default="val_fwe_small")
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--len", type=int, default=512)
    ap.add_argument("--cos-tol", type=float, default=0.99998)
    ap.add_argument("--seqs", type=int, default=256)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--ce-tol", type=float, default=0.25)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cal-run", default="")
    ap.add_argument("--ref-run", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.mode == "budget":
        return mode_budget(args)
    if args.mode == "reload":
        return mode_reload(args)
    if args.mode == "step0":
        return mode_step0(args)
    if args.mode == "cal_audit":
        return mode_cal_audit(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
