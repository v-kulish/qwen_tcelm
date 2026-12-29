"""Phase 1B Post-Training Latent Reasoning Evaluation Suite (Hopper 110M x 2B).

Evaluates the completed Phase 1B v1 vs v2 Fix Pack checkpoints on four targeted tests:
  1. Test-Time Recurrence Scaling (TC-C1-Loop v2 vs v1):
       Sweeps T_think in {1, 2, 4, 6, 8} via model.set_tc_loop_steps(T) on held-out
       val_fwe_small & val_cosmo_small BPB, kv_1024 & kv_3800 EM/TokAcc/NLL, and 4k prefill ms.
  2. Latent World-Model & Heun ODE Flow Matching (TC-C1-FM v2 vs v1):
       Loads milestone extra.pt (losses.latent_fm.*) into LatentWorldFMLoss and evaluates
       h=1, 2, 4 chunk prediction (persistence vs deterministic rollout vs Heun ODE FM with
       n_steps in {1, 3, 5, 10} and best-of-4 multimodal oracle cosine + sample diversity).
  3. Latent Manifold Geometry (all v2 vs v1 arms):
       Participation ratio (PR), d90, d99, top10_var, curvature, and h=1,2,4 Ridge/MLP R^2.
  4. Item 1 Chunk Beam Search (B1, TC-C1-Loop v2, TC-C1-FM v2, TC-Pyr v2, TC-Dyn v2):
       kv_1024, kv_3800, multi_kv_1024, and 32-token continuations cross-scored by B1.

Usage:
  python scripts/phase1/eval_phase1b_latent_reasoning.py --runs-dir /proj/sellma/users/x_vadku/runs --out out.json
  python scripts/phase1/eval_phase1b_latent_reasoning.py --smoke --out /tmp/p1b_eval_smoke.json
"""
from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tcelm.data.loader import ValStream
from tcelm.eval.copy_lookup import build_synthetic_kv_prompts
from tcelm.eval.run import _doc_windows, load_model
from tcelm.hooks.latent_fm import LatentWorldFMLoss
from tcelm.model.kernels import same_doc
from tcelm.model.loss import token_logprobs
from tcelm.model.model import set_compile
from tcelm.utils import atomic_write_json

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_phase0_latent_probes import (  # noqa: E402
    analyze_latent_manifold,
    build_multi_kv_prompts,
    cross_score_continuations,
    extract_chunk_latents,
    run_probe_0c_for_model,
    token_beam_generate,
)

LN2 = math.log(2.0)


def _latest_export(run_dir: Path) -> Path | None:
    exps = sorted((run_dir / "exports").glob("final_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return exps[0] if exps else None


@torch.no_grad()
def eval_doc_bpb(
    model,
    vs: ValStream,
    device: torch.device,
    seq_len: int = 4096,
    max_docs: int = 128,
    batch_tokens: int = 16384,
) -> dict:
    """Exact document-isolated NLL and BPB on up to `max_docs` windows."""
    wins = list(_doc_windows(vs, seq_len, max_docs))
    use_amp = device.type == "cuda"
    tot_nll = 0.0
    tot_tok = 0
    tot_bytes = 0
    bpt = float(getattr(vs, "bytes_per_token", 4.58))

    i = 0
    while i < len(wins):
        batch, ntok = [], 0
        while i < len(wins) and ntok + (wins[i][2] - wins[i][1]) <= batch_tokens:
            batch.append(wins[i])
            ntok += wins[i][2] - wins[i][1]
            i += 1
        if not batch:
            batch = [wins[i]]
            i += 1
        seg_arrs = [vs.read(s, e - s).astype(np.int64) for _, s, e in batch]
        ids_list, lab_list, lens = [], [], []
        for a in seg_arrs:
            if len(a) < 2:
                continue
            ids_list.append(a[:-1])
            lab_list.append(a[1:])
            lens.append(len(a) - 1)
        if not lens:
            continue
        ids_t = torch.from_numpy(np.concatenate(ids_list)).to(device)
        lab_t = torch.from_numpy(np.concatenate(lab_list)).to(device)
        cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            h = model(ids_t, cu).hidden
            nll, _, _ = token_logprobs(h, model.output_weight, lab_t, bias=model.logit_bias())
        tot_nll += float(nll.double().sum().item())
        tot_tok += int(lab_t.numel())
        tot_bytes += int(round(lab_t.numel() * bpt))

    mean_nll = tot_nll / max(1, tot_tok)
    bpb = (tot_nll / LN2) / max(1, tot_bytes)
    return {"loss": round(mean_nll, 5), "bpb": round(bpb, 5), "tokens": tot_tok}


@torch.no_grad()
def eval_kv_greedy_and_nll(model, prompts: list[tuple[list[int], list[int]]], device: torch.device) -> dict:
    """Evaluate teacher-forced value NLL and greedy EM/TokAcc on synthetic KV prompts."""
    use_amp = device.type == "cuda"
    tot_nll, tot_tok = 0.0, 0
    em, tok_ok, tok_all = 0, 0, 0
    for pref, val in prompts:
        full = pref + val
        ids = torch.tensor(full[:-1], dtype=torch.long, device=device)
        lab = torch.tensor(full[1:], dtype=torch.long, device=device)
        cu = torch.tensor([0, len(ids)], dtype=torch.int32, device=device)
        s0 = len(pref) - 1
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            h = model(ids, cu).hidden
            nll, _, _ = token_logprobs(h, model.output_weight, lab, bias=model.logit_bias())
        tot_nll += float(nll[s0:].double().sum().item())
        tot_tok += len(val)
        gen, _ = token_beam_generate(model, pref, len(val), 1, device)
        if gen == val:
            em += 1
        tok_ok += sum(1 for a, b in zip(gen, val) if a == b)
        tok_all += len(val)
    return {
        "nll": round(tot_nll / max(1, tot_tok), 4),
        "em": round(em / max(1, len(prompts)), 4),
        "tok_acc": round(tok_ok / max(1, tok_all), 4),
    }


@torch.no_grad()
def bench_prefill_ms(model, device: torch.device, seq_len: int = 4096, iters: int = 8) -> float:
    use_amp = device.type == "cuda"
    ids = torch.randint(1, min(1000, model.cfg.vocab_size), (seq_len,), device=device)
    cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    for _ in range(3):
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            _ = model(ids, cu)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            _ = model(ids, cu)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round(1000.0 * (time.perf_counter() - t0) / iters, 2)


def eval_loop_scaling(
    model,
    vs_fwe: ValStream,
    vs_cosmo: ValStream,
    kv_1k: list,
    kv_38k: list,
    device: torch.device,
    t_grid: tuple[int, ...] = (1, 2, 4, 6, 8),
    seq_len: int = 4096,
    max_docs: int = 128,
) -> dict:
    out = {}
    for t in t_grid:
        model.set_tc_loop_steps(int(t))
        fwe = eval_doc_bpb(model, vs_fwe, device, seq_len=seq_len, max_docs=max_docs)
        cosmo = eval_doc_bpb(model, vs_cosmo, device, seq_len=seq_len, max_docs=max_docs)
        k1 = eval_kv_greedy_and_nll(model, kv_1k, device)
        k38 = eval_kv_greedy_and_nll(model, kv_38k, device)
        ms = bench_prefill_ms(model, device, seq_len=min(seq_len, 4096))
        out[f"T{t}"] = {
            "T_think": int(t),
            "val_fwe_small": fwe,
            "val_cosmo_small": cosmo,
            "kv_1024": k1,
            "kv_3800": k38,
            "prefill_ms": ms,
        }
        print(
            f"  [loop T={t}] fwe={fwe['bpb']:.5f} cosmo={cosmo['bpb']:.5f} "
            f"kv1k={k1['em']*100:.1f}% (nll={k1['nll']:.3f}) kv3.8k={k38['em']*100:.1f}% ms={ms:.2f}",
            flush=True,
        )
    model.set_tc_loop_steps(None)
    return out


def eval_latent_fm_head(
    model,
    extra_pt: Path,
    z_raw: torch.Tensor,
    cu_chunks: torch.Tensor,
    device: torch.device,
    max_pairs: int = 4096,
) -> dict:
    """Load trained LatentWorldFMLoss from extra.pt and evaluate det + Heun ODE FM rollouts."""
    extra = torch.load(extra_pt, map_location="cpu", weights_only=False)
    aux_sd = extra.get("aux", {})
    pref = "losses.latent_fm."
    fm_sd = {k[len(pref) :]: v for k, v in aux_sd.items() if k.startswith(pref)}
    if not fm_sd:
        return {"error": "no_latent_fm_weights_in_extra_pt"}
    hidden_dim = int(fm_sd["ctx_enc.0.weight"].shape[0])
    fm_in_dim = int(fm_sd["fm_in.weight"].shape[1])
    d = int(model.cfg.d_model)
    time_dim = fm_in_dim - 2 * d
    fm = LatentWorldFMLoss(model.cfg, hidden_dim=hidden_dim, time_dim=time_dim).to(device).eval()
    fm.load_state_dict(fm_sd, strict=True)

    m = z_raw.shape[0]
    z = F.rms_norm(z_raw.float(), (d,))
    cu32 = cu_chunks.to(dtype=torch.int32)
    # Need m-1, m, m+1..m+4 all within the same doc -> offset 5 from m-1
    v4 = same_doc(cu32, m, 5).nonzero().squeeze(1)
    if v4.numel() < 8:
        return {"error": f"too_few_horizon4_pairs ({v4.numel()})"}
    v4 = v4[:max_pairs]
    m_idx = v4 + 1
    z_prev = z[v4].to(device)
    z_cur = z[m_idx].to(device)
    targets = {h: z[m_idx + h].to(device) for h in (1, 2, 3, 4)}

    def _metrics(pred: torch.Tensor, tgt: torch.Tensor) -> dict:
        pred_n = F.rms_norm(pred.float(), (d,))
        mse = float(F.mse_loss(pred_n, tgt).item())
        cos = float(F.cosine_similarity(pred_n, tgt, dim=-1).mean().item())
        ss_tot = float(((tgt - tgt.mean(dim=0, keepdim=True)) ** 2).sum().item()) + 1e-12
        r2 = 1.0 - float(((pred_n - tgt) ** 2).sum().item()) / ss_tot
        return {"cos": round(cos, 4), "mse": round(mse, 5), "r2": round(r2, 4)}

    res: dict = {"n_pairs": int(v4.numel()), "hidden_dim": hidden_dim, "time_dim": time_dim}
    # Persistence baseline
    res["persistence"] = {f"h{h}": _metrics(z_cur, targets[h]) for h in (1, 2, 4)}

    # Deterministic 1-step & 2-step heads + H=4 autoregressive rollout
    p1, p2 = fm.predict_det(z_cur, z_prev)
    res["det_direct"] = {"h1": _metrics(p1, targets[1]), "h2": _metrics(p2, targets[2])}
    det_traj = fm.rollout_latent_world_model(z_cur, z_prev, horizon=4, use_fm=False)
    res["det_rollout"] = {f"h{h}": _metrics(det_traj[:, h - 1, :], targets[h]) for h in (1, 2, 4)}

    # Heun ODE Flow Matching sweep over n_steps in {1, 3, 5, 10} with 4 samples (multimodal best-of-4)
    fm_steps_out = {}
    for ns in (1, 3, 5, 10):
        t0 = time.perf_counter()
        samps = fm.sample_next_chunk_fm(z_cur, z_prev, n_steps=ns, n_samples=4, seed=100 + ns)  # [B, 4, d]
        dt_ms = round(1000.0 * (time.perf_counter() - t0), 1)
        m_s0 = _metrics(samps[:, 0, :], targets[1])
        m_mean = _metrics(samps.mean(dim=1), targets[1])
        # Best-of-4 oracle cosine against ground-truth next chunk
        cos_all = F.cosine_similarity(samps, targets[1][:, None, :], dim=-1)  # [B, 4]
        best4_cos = float(cos_all.max(dim=1).values.mean().item())
        # Pairwise diversity across the 4 sampled continuations (1 - mean pairwise cos)
        pair_cos = F.cosine_similarity(samps[:, 0, :], samps[:, 1, :], dim=-1).mean().item()
        fm_steps_out[f"steps_{ns}"] = {
            "sample0": m_s0,
            "mean4": m_mean,
            "best_of_4_cos": round(best4_cos, 4),
            "sample_pair_cos": round(float(pair_cos), 4),
            "elapsed_ms": dt_ms,
        }
    res["fm_heun_h1"] = fm_steps_out

    # H=4 autoregressive FM rollout (5 Heun steps per chunk)
    fm_traj = fm.rollout_latent_world_model(z_cur, z_prev, horizon=4, use_fm=True, n_steps=5, seed=77)
    res["fm_rollout_5step"] = {f"h{h}": _metrics(fm_traj[:, h - 1, :], targets[h]) for h in (1, 2, 4)}
    return res


def _run_smoke(out_path: str):
    from tcelm.config import ModelConfig, TwoClockConfig
    from tcelm.model.model import TCELM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_kw = dict(
        vocab_size=256, d_model=64, n_layers=6, ffn_dim=128,
        layer_pattern=["linear", "linear", "linear", "full"],
        n_heads=4, n_kv_heads=2, head_dim=16,
        dn_num_k_heads=4, dn_num_v_heads=4, dn_head_k_dim=16, dn_head_v_dim=16,
        attn_backend="sdpa", dn_backend="naive", conv_backend="torch", gated_norm_backend="torch",
    )
    m_loop = TCELM(
        ModelConfig(
            **base_kw,
            two_clock=TwoClockConfig(
                enabled=True, mode="h3_dual", stride=4, b_lo=2, b_hi=4,
                loop_max_steps=4, loop_train_steps=[1, 2, 4], loop_eval_steps=4,
            ),
        ),
        init_seed=1,
    ).to(device).eval()

    rng = np.random.default_rng(7)
    docs = [rng.integers(1, 250, size=64, dtype=np.int64) for _ in range(16)]
    buf = np.concatenate(docs)
    starts = np.cumsum([0] + [len(d) for d in docs[:-1]])

    class _FakeVS:
        doc_starts = starts
        n_tokens = len(buf)
        bytes_per_token = 4.5
        def read(self, s, n):
            return buf[s : s + n]

    vs = _FakeVS()
    kv = build_synthetic_kv_prompts(None, 32, n_prompts=2, seed=1, vocab_size=250)
    loop_res = eval_loop_scaling(m_loop, vs, vs, kv, kv, device, t_grid=(1, 2, 4), seq_len=64, max_docs=8)

    # Test FM extra.pt load + rollout
    fm = LatentWorldFMLoss(m_loop.cfg, hidden_dim=64, time_dim=16)
    tmp_extra = Path("/tmp/_smoke_p1b_extra.pt")
    torch.save({"aux": {f"losses.latent_fm.{k}": v for k, v in fm.state_dict().items()}}, tmp_extra)
    z, cu_c = extract_chunk_latents(m_loop, vs, device, seq_len=64, max_docs=16)
    fm_res = eval_latent_fm_head(m_loop, tmp_extra, z, cu_c, device, max_pairs=64)
    tmp_extra.unlink(missing_ok=True)
    atomic_write_json(out_path, {"smoke": True, "loop": loop_res, "fm": fm_res})
    print("Phase 1B latent reasoning eval smoke PASS ->", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--runs-dir", default="/proj/sellma/users/x_vadku/runs")
    ap.add_argument("--val-dir", default="data/val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-docs", type=int, default=128)
    ap.add_argument("--kv-prompts", type=int, default=64)
    ap.add_argument("--cont-prompts", type=int, default=32)
    ap.add_argument("--cont-steps", type=int, default=32)
    args = ap.parse_args()

    if args.smoke:
        _run_smoke(args.out)
        return

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_compile(False)
    runs_dir = Path(args.runs_dir)

    vs_fwe = ValStream(args.val_dir, "val_fwe_small")
    vs_cosmo = ValStream(args.val_dir, "val_cosmo_small")

    from transformers import AutoTokenizer

    b1_exp = _latest_export(runs_dir / "p1b_110m_b1_s0")
    assert b1_exp is not None, "Missing p1b_110m_b1_s0 export"
    tok = AutoTokenizer.from_pretrained(str(b1_exp))

    kv_1k = build_synthetic_kv_prompts(tok, 1024, n_prompts=args.kv_prompts, seed=101)
    kv_38k = build_synthetic_kv_prompts(tok, 3800, n_prompts=args.kv_prompts, seed=202)
    multi_kv = build_multi_kv_prompts(tok, 1024, n_prompts=args.kv_prompts, seed=303)

    # 32 held-out continuation prefixes (16 fwe + 16 cosmo, 192 tokens each)
    cont_prefixes = []
    for vs in (vs_fwe, vs_cosmo):
        for _, s, e in list(_doc_windows(vs, 512, 200)):
            if e - s >= 256:
                cont_prefixes.append(vs.read(s, 192).astype(np.int64).tolist())
            if len(cont_prefixes) >= (args.cont_prompts // 2 if vs is vs_fwe else args.cont_prompts):
                break

    results: dict = {
        "runs_dir": str(runs_dir),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "loop_scaling": {},
        "fm_world_model": {},
        "manifold_0a": {},
        "chunk_beam_0c": {},
    }

    # 1. Manifold + Loop + FM + Beam evaluations per arm
    arms_all = [
        ("tc_c1_loop_v2", "p1b_110m_tc_c1_loop_v2_s0", True, False, True),
        ("tc_c1_loop_v1", "p1b_110m_tc_c1_loop_s0", True, False, False),
        ("tc_c1_fm_v2", "p1b_110m_tc_c1_fm_v2_s0", False, True, True),
        ("tc_c1_fm_v1", "p1b_110m_tc_c1_fm_s0", False, True, False),
        ("tc_pyr_v2", "p1b_110m_tc_pyr_v2_s0", False, False, True),
        ("tc_dyn_v2", "p1b_110m_tc_dyn_v2_s0", False, False, True),
        ("tc_c1_v2", "p1b_110m_tc_c1_v2_s0", False, False, False),
        ("tc_c1_v1", "p1b_110m_tc_c1_s0", False, False, False),
        ("tc_pyr_v1", "p1b_110m_tc_pyr_s0", False, False, False),
    ]

    all_gens: dict[str, dict[str, list[list[int]]]] = {}

    for label, rname, do_loop, do_fm, do_beam in arms_all:
        rdir = runs_dir / rname
        exp = _latest_export(rdir)
        if exp is None:
            print(f"[skip] {label}: no export in {rdir}", flush=True)
            continue
        print(f"\n=== Evaluating {label} ({exp.name}) ===", flush=True)
        model, _ = load_model(exp)
        model = model.to(device).eval()

        # Manifold probe (Probe 0A)
        z_raw, cu_c = extract_chunk_latents(model, vs_fwe, device, seq_len=4096, max_docs=args.max_docs)
        m_res = analyze_latent_manifold(z_raw, cu_c, device, horizons=(1, 2, 4), mlp_steps=150)
        results["manifold_0a"][label] = m_res
        print(
            f"  [manifold] PR={m_res.get('participation_ratio')} d90={m_res.get('d90')} "
            f"top10={m_res.get('top10_var_share')} h1_ridge={m_res.get('predictability',{}).get('h1',{}).get('ridge',{}).get('r2')}",
            flush=True,
        )

        # Test-time recurrence scaling
        if do_loop:
            results["loop_scaling"][label] = eval_loop_scaling(
                model, vs_fwe, vs_cosmo, kv_1k, kv_38k, device,
                t_grid=(1, 2, 4, 6, 8), seq_len=4096, max_docs=args.max_docs,
            )

        # Latent FM + World-Model ODE eval
        if do_fm:
            extra_pt = rdir / "checkpoints" / "step_001907" / "extra.pt"
            if extra_pt.exists():
                fm_res = eval_latent_fm_head(model, extra_pt, z_raw, cu_c, device, max_pairs=4096)
                results["fm_world_model"][label] = fm_res
                print(
                    f"  [fm] det_h1_cos={fm_res.get('det_direct',{}).get('h1',{}).get('cos')} "
                    f"fm5_s0_cos={fm_res.get('fm_heun_h1',{}).get('steps_5',{}).get('sample0',{}).get('cos')} "
                    f"fm5_best4={fm_res.get('fm_heun_h1',{}).get('steps_5',{}).get('best_of_4_cos')} "
                    f"h4_det={fm_res.get('det_rollout',{}).get('h4',{}).get('cos')} "
                    f"h4_fm={fm_res.get('fm_rollout_5step',{}).get('h4',{}).get('cos')}",
                    flush=True,
                )

        # Item 1 Chunk Beam Search
        if do_beam:
            p0c, gens = run_probe_0c_for_model(
                model, label, kv_1k, kv_38k, multi_kv, cont_prefixes, device,
                cont_steps=args.cont_steps, chunk_stride=4,
            )
            results["chunk_beam_0c"][label] = p0c
            all_gens[label] = gens

        del model, z_raw, cu_c
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Load B1 once for beam baseline + continuation cross-scoring
    print(f"\n=== Evaluating B1 anchor & cross-scoring continuations ===", flush=True)
    m_b1, _ = load_model(b1_exp)
    m_b1 = m_b1.to(device).eval()
    b1_p0c, b1_gens = run_probe_0c_for_model(
        m_b1, "b1", kv_1k, kv_38k, multi_kv, cont_prefixes, device,
        cont_steps=args.cont_steps, chunk_stride=4,
    )
    results["chunk_beam_0c"]["b1"] = b1_p0c
    all_gens["b1"] = b1_gens

    for label, gens_by_mode in all_gens.items():
        for mname, gens in gens_by_mode.items():
            ref_nll = cross_score_continuations(m_b1, cont_prefixes, gens, device)
            results["chunk_beam_0c"][label]["continuations"][mname]["ref_B1_nll"] = ref_nll

    results["elapsed_s"] = round(time.time() - t0, 1)
    atomic_write_json(args.out, results)
    print(f"\nDONE in {results['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
