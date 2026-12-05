"""HS-12 pre-check (D-066): do the baseline seeds converge to a consistent per-layer distribution of DeltaNet decay
half-lives and write strengths that differs from the initial one?  CPU only, weights + existing X4 outputs.
  .venv/bin/python scripts/hs12_precheck.py  -> reports/hs12/hs12_precheck.json, .md
Per Gated DeltaNet layer and value head:
- bias-only decay half-life h0 = ln 2 / (exp(A_log) * softplus(dt_bias))  (g at a = 0; init vs the decayed d2.5B export)
- realized decay timescale (median over tokens of -1/ln alpha) and realized write strength beta (median), from X4 on
  the trained model (analysis_cache/a_track/<model>/x4.json, probe_id); not available at init.
Our beta = sigmoid(b) has no bias parameter (in_proj_b has none), so 'write-strength bias' is reported as the realized
beta of the trained model.
"""
import glob
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from tcelm.config import load_config
from tcelm.model.model import TCELM, GatedDeltaNet

SEEDS = range(5)
OUT = Path("reports/hs12")


def h0(A_log, dt_bias):
    A, dt = np.exp(np.asarray(A_log, float)), np.log1p(np.exp(np.asarray(dt_bias, float)))
    return math.log(2) / (A * dt)


def main():
    cfg = load_config("configs/train/baseline.yaml")
    res = {"layers": {}, "seeds": list(SEEDS)}
    init, final, real_tau, real_beta = {}, {}, {}, {}
    for k in SEEDS:
        m = TCELM(cfg.model, init_seed=k)
        dn = [(i + 1, l.mixer) for i, l in enumerate(m.layers) if isinstance(l.mixer, GatedDeltaNet)]
        init[k] = {li: h0(mx.A_log.detach().numpy(), mx.dt_bias.detach().numpy()) for li, mx in dn}
        del m
        f = sorted(glob.glob(f"runs/baseline_s{k}_d2p5B/exports/*_decayed_step*/model.safetensors"))[-1]
        with safe_open(f, "pt") as s:
            final[k] = {li: h0(s.get_tensor(f"model.layers.{li - 1}.linear_attn.A_log").float().numpy(),
                               s.get_tensor(f"model.layers.{li - 1}.linear_attn.dt_bias").float().numpy()) for li, _ in dn}
        x4 = json.load(open(f"analysis_cache/a_track/s{k}_2.5B_d/x4.json"))["layers"]["probe_id"]
        real_tau[k] = {li: np.array([h["alpha_timescale_quantiles"]["0.5"] for h in x4[str(li)]]) for li, _ in dn}
        real_beta[k] = {li: np.array([h["beta_quantiles"]["0.5"] for h in x4[str(li)]]) for li, _ in dn}
    lis = sorted(init[0])
    for li in lis:
        I = np.stack([init[k][li] for k in SEEDS]); F = np.stack([final[k][li] for k in SEEDS])
        T = np.stack([real_tau[k][li] for k in SEEDS]); B = np.stack([real_beta[k][li] for k in SEEDS])
        # per-layer distribution summaries per seed (sorted over heads: head identity is not aligned across seeds)
        sI, sF, sT, sB = (np.sort(x, 1) for x in (I, F, T, B))
        res["layers"][str(li)] = {
            "init_h0_median_per_seed": np.median(I, 1).tolist(), "final_h0_median_per_seed": np.median(F, 1).tolist(),
            "init_h0_sorted_heads_mean_over_seeds": sI.mean(0).tolist(), "final_h0_sorted_heads_mean_over_seeds": sF.mean(0).tolist(),
            "final_h0_sorted_heads_cv_over_seeds": (sF.std(0) / sF.mean(0)).tolist(),
            "log2_shift_median": float(np.median(np.log2(F / I))),
            "realized_tau_sorted_mean_over_seeds": sT.mean(0).tolist(), "realized_tau_sorted_cv_over_seeds": (sT.std(0) / sT.mean(0)).tolist(),
            "realized_beta_sorted_mean_over_seeds": sB.mean(0).tolist(), "realized_beta_sorted_cv_over_seeds": (sB.std(0) / sB.mean(0)).tolist()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hs12_precheck.json").write_text(json.dumps(res, indent=1))
    L = ["# HS-12 pre-check: DeltaNet decay and write strength, init vs trained (5 seeds, d2.5B)", "",
         "Per Gated DeltaNet layer: bias-only decay half-life h0 = ln 2 / (exp(A_log) softplus(dt_bias)) (tokens), median over the 8 heads, "
         "init vs trained (mean over 5 seeds, [min-max]); the across-seed coefficient of variation of the sorted trained per-head values "
         "(median over heads); realized median decay timescale and write strength beta from X4 (trained only).", "",
         "| Layer | h0 init | h0 trained | CV trained (sorted heads) | realized tau (median head) | CV | realized beta (median head) | CV |",
         "|---|---|---|---|---|---|---|---|"]
    for li in lis:
        e = res["layers"][str(li)]
        fi, ff = e["init_h0_median_per_seed"], e["final_h0_median_per_seed"]
        L.append(f"| {li} | {np.mean(fi):.2f} [{min(fi):.2f}-{max(fi):.2f}] | {np.mean(ff):.2f} [{min(ff):.2f}-{max(ff):.2f}] | "
                 f"{np.median(e['final_h0_sorted_heads_cv_over_seeds']):.2f} | {np.median(e['realized_tau_sorted_mean_over_seeds']):.2f} | "
                 f"{np.median(e['realized_tau_sorted_cv_over_seeds']):.2f} | {np.median(e['realized_beta_sorted_mean_over_seeds']):.3f} | "
                 f"{np.median(e['realized_beta_sorted_cv_over_seeds']):.2f} |")
    (OUT / "hs12_precheck.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
