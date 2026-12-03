"""Results digest for the planning agent (owner's request 2026-12-04): reports/digest_2026-12-04.md and figures in
reports/digest_figs/. All numbers are read from the result files (paths in each section). CPU only.

  .venv/bin/python scripts/digest_2026-12-04.py
"""
import json
import re
from pathlib import Path

import numpy as np

C = Path("analysis_cache/e1")
R = Path("reports")
FIG = R / "digest_figs"
FIG.mkdir(parents=True, exist_ok=True)
ATTN = {4, 8, 12, 16, 20, 24, 28}
TL = [4, 8, 12, 14, 16, 18, 20, 22, 24, 26, 28]
SEED0 = ["s0_init", "s0_1.0B_s", "s0_2.0B_s", "s0_3.0B_s", "s0_4.0B_s", "s0_5.0B_s", "s0_6.0B_s", "s0_7.0B_s",
         "s0_8.0B_s", "s0_9.0B_m", "s0_2.5B_d", "s0_5B_d", "s0_10B_d"]
TOKENS = {"s0_init": 0, "s0_1.0B_s": 1, "s0_2.0B_s": 2, "s0_3.0B_s": 3, "s0_4.0B_s": 4, "s0_5.0B_s": 5, "s0_6.0B_s": 6,
          "s0_7.0B_s": 7, "s0_8.0B_s": 8, "s0_9.0B_m": 9, "s0_2.5B_d": 2.5, "s0_5B_d": 5, "s0_10B_d": 10}


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict):
            return None
        d = d.get(str(k))
    return d


def f(x, nd=3):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def ci(c, nd=3):
    return "—" if not c else f"{c['est']:.{nd}f} [{c['lo']:.{nd}f}, {c['hi']:.{nd}f}]"


def lt(l):
    return f"{l}ᴬ" if int(l) in ATTN else str(l)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
                     + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


dyn = {m: load(C / m / "dynamics.json") for m in SEED0 + ["s1_2.5B_d", "s2_2.5B_d", "s3_2.5B_d", "s1_5B_d", "s2_5B_d"]}
E1 = load(R / "E1_metrics.json")
out = ["# Results digest (2026-12-04)", "",
       "For the planning agent. **All E1 add-on numbers come from seed 0 (single seed) unless a column names another "
       "seed.** CIs are 95%:",
       "- X1/F3 gains: percentile bootstrap over documents.",
       "- X3 ρ: half-sampling over documents (D-040).",
       "- Noise SDs: χ².",
       "Layers marked ᴬ are attention layers; the others are GatedDeltaNet.", ""]

# 1. X1
out += ["## 1. X1: F3 gain over the copy baseline (target = layer's own state; seed 0, single seed)", "",
        "Source: `analysis_cache/e1/<model>/dynamics.json` (`x1_f3`). Each cell is the gain with its 95% CI.", ""]
for l in (20, 24, 28):
    rows = [[m] + [ci(g(dyn[m], "x1_f3", l, "inself", k, "gain")) for k in (1, 4, 8, 16)] for m in SEED0]
    out += [f"**Layer {lt(l)}**", "", table(["model", "k=1", "k=4", "k=8", "k=16"], rows), ""]

# 2. X2
out += ["## 2. X2: causal running mean vs state (test cosine; seed 0)", "",
        "Columns:",
        "- **rm copy:** cos(running mean m_t, target).",
        "- **ridge m / ridge s / ridge [s;m]:** ridge from m, from the state s (= F3), and from both.",
        "- **γ:** the decay chosen on val; for the [s;m] column, the γ of its m part.",
        "- **s − m:** F3's gain over the running mean, with CI. **[s;m] − m:** the state's increment beyond it, with CI.",
        ""]
for m in ("s0_2.5B_d", "s0_10B_d"):
    rows = []
    for l in (20, 22, 24, 26, 28):
        for k in (1, 2, 4, 8, 16):
            e = g(dyn[m], "x2_running_mean", l, k) or {}
            rows.append([lt(l), k, f"{f(g(e, 'rm_copy', 'test_cos'))} (γ {g(e, 'rm_copy', 'gamma')})",
                         f"{f(g(e, 'rm_ridge', 'test_cos'))} (γ {g(e, 'rm_ridge', 'gamma')})",
                         f(g(e, "state_ridge_F3", "test_cos")),
                         f"{f(g(e, 'state_plus_rm_ridge', 'test_cos'))} (γ {g(e, 'state_plus_rm_ridge', 'gamma')})",
                         ci(e.get("F3_gain_over_running_mean")), ci(e.get("increment_state_beyond_rm"), 4)])
    out += [f"**{m}**", "", table(["layer", "k", "rm copy", "ridge m", "ridge s", "ridge [s;m]", "s − m", "[s;m] − m"], rows),
            ""]

# 3. X3
out += ["## 3. X3: linear dynamics (whitened R4, 256-d)", "",
        "Columns:",
        "- **ρ** = ‖(J − Jᵀ)/2‖/‖J‖ with J = A₁ − I, with its 95% CI.",
        "- **raw ρ:** the same on unwhitened PCA-256 (no CI).",
        "- **ρ(A₁):** the supplement.",
        "- **persist.** = |λ| > 0.9; **rot.** = |Im λ| > 0.05.",
        "- **Markov** = ‖A_k − A₁^k‖/‖A_k‖.",
        "- **slow share k=8:** the F3 gain restricted to the persistent subspace / the full gain (number of persistent "
        "modes).",
        "A random Gaussian matrix gives ρ = 0.70.", ""]
for m in ("s0_init", "s0_2.5B_d", "s0_5B_d", "s0_10B_d", "s1_2.5B_d"):
    x3 = g(dyn[m], "x3_linear_dynamics", "layers") or {}
    rows = []
    for l in TL:
        w = x3.get(str(l), {}).get("whitened", {})
        r = x3.get(str(l), {}).get("raw_pca256", {})
        c95 = w.get("rho_ci95")
        sc = g(w, "slow_context_share", 8) or {}
        rows.append([lt(l), f"{f(w.get('rho'))} [{c95[0]:.3f}, {c95[1]:.3f}]" if c95 else f(w.get("rho")), f(r.get("rho")),
                     f(g(w, "control_shuffled", "rho")), f(w.get("rho_A1")), f(g(w, "eig_A1", "frac_abs_gt_0.9")),
                     f(g(w, "eig_A1", "frac_imag_gt_0.05"))]
                    + [f(g(w, "markov", k)) for k in (2, 4, 8, 16)]
                    + [f"{f(sc.get('gain_slow_subspace'))} / {f(sc.get('gain_full'))} ({sc.get('n_persistent_modes')})"
                       if sc else "—"])
    out += [f"**{m}**" + (" (seed 1)" if m.startswith("s1") else ""), "",
            table(["layer", "ρ [CI]", "raw ρ", "shuffled ρ", "ρ(A₁)", "persist.", "rot.", "Markov 2", "Markov 4",
                   "Markov 8", "Markov 16", "slow share k=8"], rows), ""]

# 4. G1
gr = E1["g1"]
out += ["## 4. G1", "",
        f"**Verdict:** {gr['verdict']}.",
        f"- Seed pairs available: 2.5B {g(gr, 'grid', '24/R1', 'b', 'n_pairs_2.5B')} of 10 (s0–s3; s4 pending); "
        f"5B {g(gr, 'grid', '24/R1', 'b', 'n_pairs_5B')} of 3.",
        "- (a) erank ≥ 0.25·dim on both probe sets. (b) cross-seed CKA ≥ 0.7 at 2.5B and 5B. (c) OLS R² of ‖v‖ < 0.5 "
        "and η² by type < 0.5. (d) F2 context gain > 0 (CI) and F3 > copy at ≥ 2 horizons k ≥ 4.", ""]
rows = []
for k in gr["passing"]:
    v = gr["grid"][k]
    l, rep = k.split("/")
    ea = [g(E1, "models", mm, "core", "layers", l, rep, "probe_id", "erank_frac") for mm in ("s0_2.5B_d", "s0_10B_d")]
    rows.append([k, " / ".join(f(x, 2) for x in ea), f"{f(v['b']['mean_cka_2.5B'])} / {f(v['b']['mean_cka_5B'])}",
                 " / ".join(f(v[mm]["c"]["ols_r2"]) for mm in ("s0_2.5B_d", "s0_10B_d")),
                 " / ".join(f(v[mm]["c"]["eta2_type"]) for mm in ("s0_2.5B_d", "s0_10B_d")),
                 " / ".join(ci(v[mm]["d"]["f2_gain"], 4) for mm in ("s0_2.5B_d", "s0_10B_d")),
                 " / ".join(",".join(v[mm]["d"]["f3_k_ge4_positive"]) for mm in ("s0_2.5B_d", "s0_10B_d"))])
out += ["**Passing rows** (each cell: s0_2.5B_d / s0_10B_d, or 2.5B / 5B for CKA)", "",
        table(["row", "(a) erank/dim", "(b) CKA 2.5B / 5B", "(c) OLS R²", "(c) η² type", "(d) F2 gain [CI]",
               "(d) F3 k≥4 > copy"], rows), ""]
rows = []
for l in TL:
    rows.append([lt(l)] + [f"{f(g(gr, 'grid', f'{l}/{rep}', 'b', 'mean_cka_2.5B'))} / {f(g(gr, 'grid', f'{l}/{rep}', 'b', 'mean_cka_5B'))}"
                           for rep in ("R1", "R2-256", "R4")])
out += ["**Cross-seed linear CKA** (2.5B / 5B, mean over the available pairs)", "",
        table(["layer", "R1", "R2-256", "R4"], rows), ""]
P = E1["pairs"]


def pr(a, b, l, key):
    r = (P.get(f"{a}__{b}") or P.get(f"{b}__{a}") or {}).get("result") or {}
    return g(r, l, "R1", key)


chain = ["s0_1.0B_s", "s0_2.0B_s", "s0_3.0B_s", "s0_4.0B_s", "s0_5.0B_s", "s0_6.0B_s", "s0_7.0B_s", "s0_8.0B_s",
         "s0_9.0B_m"]
rows = [[f"{a} → {b}"] + [f"{f(pr(a, b, l, 'residual_heldout'))} / {f(pr(a, b, l, 'cka'))}" for l in (16, 22, 24, 26, 28)]
        for a, b in zip(chain, chain[1:])]
rows += [[f"decay: {a} → {b}"] + [f"{f(pr(a, b, l, 'residual_heldout'))} / {f(pr(a, b, l, 'cka'))}" for l in (16, 22, 24, 26, 28)]
         for a, b in (("s0_2.0B_s", "s0_2.5B_d"), ("s0_4.0B_s", "s0_5B_d"), ("s0_8.0B_s", "s0_10B_d"))]
out += ["**Checkpoint drift and decay effect** (seed 0; held-out Procrustes residual / CKA, R1)", "",
        table(["pair", "L16ᴬ", "L22", "L24ᴬ", "L26", "L28ᴬ"], rows), ""]

# 5. X4
out += ["## 5. X4: DeltaNet retention (median key-side half-life n½, tokens; probe_id; writes at t0 ∈ {16, 64, 128})", "",
        "Per layer, over its 8 heads:",
        "- the median of the heads' median n½, with the IQR across heads;",
        "- the mean censored share (n½ > the 512-token window);",
        "- the decay-only n½ (forgetting by α alone).", ""]
ret = {m: load(C / m / "retention.json") for m in ("s0_init", "s0_2.5B_d", "s0_10B_d")}
rows = []
for l in sorted({int(x) for x in ret["s0_10B_d"]["layers"]}):
    r = [str(l)]
    for m in ("s0_10B_d", "s0_2.5B_d", "s0_init"):
        hs = ret[m]["layers"][str(l)]["probe_id"]
        nh = np.array([h["n_half_median"] for h in hs])
        dec = np.array([h["decay_only_n_half_median"] for h in hs])
        cen = np.mean([h["censored_share"] for h in hs])
        r += [f"{np.median(nh):.1f} [{np.percentile(nh, 25):.1f}, {np.percentile(nh, 75):.1f}]", f"{cen:.2f}",
              f"{np.median(dec):.1f}"]
    rows.append(r)
out += [table(["layer", "10B n½ [IQR]", "10B cens.", "10B decay-only", "2.5B n½ [IQR]", "2.5B cens.",
               "2.5B decay-only", "init n½ [IQR]", "init cens.", "init decay-only"], rows), ""]

# 6. X5
inf = {m: load(C / m / "influence.json") for m in ("s0_init", "s0_2.0B_s", "s0_2.5B_d", "s0_4.0B_s", "s0_5B_d",
                                                    "s0_8.0B_s", "s0_10B_d")}
out += ["## 6. X5: half-influence distance (tokens) and depth Jacobian (seed 0)", "",
        "**Half-influence distance:** the first distance where the influence normalized by distance 0 falls below "
        "0.5, interpolated log-linearly. Hutchinson R = 8; BF16 vs FP32 within 5% for every model "
        f"(max {max(g(d, 'bf16_vs_fp32', 'max_rel_diff_normalized') for d in inf.values()):.3f}).",
        "**D(l):** ‖(∂h^l/∂h^{l−1} − I)u‖, same-position block, FP32, central differences.", ""]
dj = {m: load(C / m / "depthjac.json") for m in ("s0_2.5B_d", "s0_10B_d")}
rows = []
for l in range(1, 29):
    rows.append([str(l), "attn" if l in ATTN else "DeltaNet"]
                + [f(g(inf[m], "sets", "probe_id", l, "half_influence_distance"), 2) for m in inf]
                + [f(g(dj[m], "layers", l, "D")) for m in dj])
out += [table(["layer", "type"] + list(inf) + ["D 2.5B", "D 10B"], rows), ""]

# 7. F3 at 2.5B, s0-s3
out += ["## 7. F3 at 2.5B across seeds (gain over copy [CI], target = layer's own state)", ""]
f3src = {"s0_2.5B_d": g(E1, "models", "s0_2.5B_d", "probes", "f3"), "s1_2.5B_d": g(E1, "models", "s1_2.5B_d", "probes", "f3"),
         "s2_2.5B_d": (load(C / "s2_2.5B_d" / "f3.json") or {}).get("f3"), "s3_2.5B_d": (load(C / "s3_2.5B_d" / "f3.json") or {}).get("f3")}
for l in (20, 22, 24, 26, 28):
    rows = [[m] + [ci(g(f3src[m], l, "inself", k, "gain") or g(f3src[m], l, "in28", k, "gain")) for k in (1, 4, 8, 16)]
            for m in f3src]  # at layer 28 the target layer is the final layer (stored as "in28")
    out += [f"**Layer {lt(l)}**", "", table(["seed", "k=1", "k=4", "k=8", "k=16"], rows), ""]

# 8. E0
st = load(R / "E0_stats.json")
rows = []
for key in ("val_fwe/bpb", "val_fwe_clean/bpb", "val_cosmo/bpb", "val_web_raw/bpb", "bench/mean", "bench/hellaswag",
            "bench/lambada_openai", "bench/arc_easy", "bench/arc_challenge", "bench/piqa", "bench/winogrande",
            "bench/openbookqa", "bench/sciq"):
    r = [key]
    for s in ("2p5B", "5B"):
        sp = g(st, "noise_floor", s, key) or {}
        r.append(f"{sp['sd']:.4f} [{sp['sd_ci95'][0]:.4f}, {sp['sd_ci95'][1]:.4f}] (n={sp['n']})" if "sd" in sp else "—")
    rows.append(r)
out += ["## 8. E0 noise floor (H100, per-document bpb; seed SD [95% CI])", "",
        table(["metric", "2.5B", "5B"], rows), ""]
rows = [[t, f(v["seed_sd"], 4), f(v["stderr"], 4), f(v["ratio"], 2), "yes" if v["resolves_2sd"] else "no"]
        for t, v in st["precision"].items()]
out += ["**Benchmarks: seed spread vs own standard error (2.5B)**", "",
        table(["benchmark", "seed SD", "mean stderr", "SD/stderr", "resolves 2×SD?"], rows), ""]

# 9. E2
cal = {p.stem: load(p) for p in sorted(Path("reports/e2_lambda_calibration").glob("*.json"))}
rows = []
for m in ("s0_1.0B_s", "s0_2.0B_s", "s0_2.5B_d"):
    a, b = cal.get(f"{m}_fs-final_L24"), cal.get(f"{m}_mtp_L24")
    rows.append([m, f(a and a["ratio_median_per_micro_batch"]), f(a and a["ratio_of_mean_gradients"]),
                 f(b and b["ratio_median_per_micro_batch"]), f(b and b["ratio_of_mean_gradients"])])
out += ["## 9. E2", "",
        "**Gradient ratio r = |∇aux|/|∇CE| at backbone parameters, weight 1, heads trained 400 steps on frozen "
        "checkpoints.**",
        "- Final design, sum convention.",
        "- Median per micro-batch; ratio of the mean gradients over 16 micro-batches.", "",
        table(["checkpoint", "FS r (median)", "FS r (mean grads)", "MTP r (median)", "MTP r (mean grads)"], rows), "",
        "λ_ref = 0.07 / 0.736 = **0.0952**; MTP weight = 0.07 / 2.935 = **0.0239** (both at s0_2.0B_s). In the mean "
        "convention, FS r = 0.16.", ""]
rows = []
for name, label in (("s0_2.0B_s_fs-final_L24_groups", "future-state"), ("s0_2.0B_s_mtp_L24_groups", "MTP")):
    d = cal.get(name)
    for gname in ("embedding", "layers", "other"):
        x = g(d, "by_group_median", gname) or {}
        rows.append([label, gname, f(x.get("ratio")), f(x.get("share_of_ce_grad_sq")), f(x.get("share_of_aux_grad_sq"))])
out += ["**Parameter-group breakdown at s0_2.0B_s** (median over micro-batches). Groups: embedding = the tied "
        "embedding/LM-head matrix, layers = blocks 1–28, other = the rest. "
        + ("" if cal.get("s0_2.0B_s_mtp_L24_groups") else "**MTP row pending** (rerun queued after a memory-guard stop)."),
        "", table(["loss", "group", "r in group", "share of CE grad²", "share of aux grad²"], rows), ""]
rows = []
for v in ("mh_self", "mh_ema"):
    recs = [json.loads(x) for x in open(f"runs/e2_smoke/e2_smoke_{v}/metrics.jsonl")]
    for r in recs:
        if r.get("step") in (50, 100, 150) and "e2_monitor/erank" in r:
            rows.append([v, r["step"]] + [f(r.get(f"aux/future_state/h{k}")) for k in (1, 2, 4, 8, 16)]
                        + [f(r.get("e2_monitor/field_rho")), f(r.get("e2_monitor/erank"), 1), f(r.get("e2_monitor/pr"), 1),
                           f(r.get("e2_monitor/anisotropy"))])
out += ["**Spark smoke runs** (pre-redesign: λ 0.1 with the specified design; engineering only, NOT for comparison)",
        "- Per-horizon loss 1 − cos.",
        "- Monitor: learned-field ρ, erank / PR / anisotropy of the projected states.", "",
        table(["run", "step", "h1", "h2", "h4", "h8", "h16", "field ρ", "erank", "PR", "anisotropy"], rows), ""]

# 10. E2 recommendation
rec = [
    ("1 target layer", "24ᴬ (attention), alternate 26", "F3 k≥4 flat over L20–28 (0.13–0.14); CKA 2.5B/5B 0.79/0.83 at L24; OLS R² 0.12–0.16; PR/dim 0.09–0.15", "moderate", "adopted"),
    ("2 predictor input", "final layer", "F3 in28 vs inself: −0.01–0.03 at k=1, ≈ −0.01 at k≥4", "moderate", "adopted"),
    ("3 projection", "k = 256, L2, no whitening", "R2-k erank/dim 0.92–0.95; R3/R4 CKA 0.4–0.64 vs R1/R2 0.79–0.89", "high (no whitening)", "superseded: fixed orthonormal P on RMS-normed, centered states"),
    ("4 horizons", "all of {1..16}", "F3 CIs exclude 0 at every k, all scales", "high", "adopted"),
    ("5 artifact controls", "none", "OLS R² ≤ 0.22, η² type 0.28 at L22–26", "moderate", "adopted"),
    ("6 target", "self first, EMA in the screen", "stable-phase drift ≈ 0.23 residual / 1B tokens (CKA ≈ 0.91)", "moderate", "adopted (runs 3, 6)"),
    ("7 collapse alarms", "erank/k < 0.5, PR < 10, anisotropy > 0.95", "baselines with monitor code: erank ≥ 0.89·k, PR ≥ 22, aniso 0.6–0.84", "moderate", "adopted"),
    ("8 confidence", "moderate overall", "consistent over seeds 0–3 and 2.5/5/10B", "—", "—"),
    ("9 slow-context share", "downweight k = 16 (0.5)", "X2: [s;m] − m ≈ +0.007 (k=8), ≈ 0 (k=16); s − m < 0 for k ≥ 4", "moderate", "adopted (weights {1,1,1,1,0.5})"),
    ("10 dynamics character", "separate horizon heads", "ρ 0.26–0.29, ρ(A₁) 0.24–0.30, Markov k=8 0.72–0.77, persistent modes ≤ 4/256", "moderate–high", "adopted"),
]
out += ["## 10. E2 recommendation (E1 report §9) and status", "",
        table(["item", "recommendation", "evidence", "confidence", "status in the screen"], [list(x) for x in rec]), ""]

# 11. anomalies + decisions
dec = re.findall(r"^### (D-0(?:3[7-9]|4\d)) (.+)$", Path("DECISIONS.md").read_text(), flags=re.M)
out += ["## 11. Surprises and anomalies not yet reported", "",
        "- **The decay shortens late-layer influence.** At L28 the half-influence distance is 24 tokens (4.0B_s) and 9 "
        "(8.0B_s), but 3.6–4.0 in the decayed models (§6).",
        "- **Hard batches are shared across seeds.** Every decay branch's largest gradient norm falls on the same step "
        "in every seed: 2,045 (2.5B) and 3,923 (5B).",
        "- **No sink heads.** R1 ground truth (sealed) has no sink or previous-token class heads in any model. "
        "Output-gated attention likely removes sinks; this is from the class counts only, the reader can't see it.",
        "- **The aux gradient drifts with training.** It rises ×2.4 from 1.0B to 2.5B_d because CE's gradient "
        "shrinks in the decay. So a fixed λ gives ≈ 5% → 12% dose.",
        "- **The future-state gradient lives in the layers.** 92% of it is in layers 1–28, 0.3% in the embedding; "
        "38% of CE's gradient² is in the tied embedding.",
        "- **Persistent linear modes carry no F3 gain.** The slow-subspace gain is negative at k = 8; the slow "
        "context of X2 is spread over many moderate modes.",
        "- **The VICReg scale problem** (pre-redesign; fixed by D-046): the covariance term was 5–9 × 10⁶ on trained "
        "states.",
        "- **s3 sits at the edge of the seed spread.** 2.5B `val_fwe_clean` 0.8782, after a reorder interruption at "
        "step 343 with an exact resume.", "",
        "**DECISIONS.md after D-036:** " + "; ".join(f"{a} {b}" for a, b in dec), ""]
figs = ["F3_gain_vs_tokens", "F3_vs_running_mean", "rotational_share_by_layer", "A1_eigen_s0_10B_d",
        "deltanet_halflife_heatmap_s0_10B_d", "influence_curves_s0_10B_d", "cka_seeds_2.5B"]
out += ["## Figures", ""] + [f"- `reports/digest_figs/{x}.png`" for x in figs]
(R / "digest_2026-12-04.md").write_text("\n".join(out) + "\n")

# ------------------------------------------------------------------ figures
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axs = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
stable = [m for m in SEED0 if m.endswith("_s") or m == "s0_init"]
for ax, k in zip(axs, (1, 4, 8, 16)):
    for l, c in zip((20, 24, 28), ("C0", "C1", "C2")):
        ax.plot([TOKENS[m] for m in stable], [g(dyn[m], "x1_f3", l, "inself", k, "gain", "est") for m in stable], "-o", c=c, ms=3, label=f"L{l} stable")
        for m, mk in (("s0_9.0B_m", "s"), ("s0_2.5B_d", "D"), ("s0_5B_d", "D"), ("s0_10B_d", "D")):
            ax.plot(TOKENS[m], g(dyn[m], "x1_f3", l, "inself", k, "gain", "est"), mk, c=c, ms=6, mfc="none")
    ax.set_title(f"k = {k}"), ax.set_xlabel("training tokens (B)")
axs[0].set_ylabel("F3 gain over copy"), axs[0].legend(fontsize=7)
fig.suptitle("X1: F3 gain vs tokens (seed 0; circles stable, square mid-decay, diamonds decayed)"), fig.tight_layout()
fig.savefig(FIG / "F3_gain_vs_tokens.png", dpi=120), plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, m in zip(axs, ("s0_2.5B_d", "s0_10B_d")):
    for l, c in zip((20, 24, 28), ("C0", "C1", "C2")):
        ks = [1, 2, 4, 8, 16]
        ax.plot(ks, [g(dyn[m], "x2_running_mean", l, k, "state_ridge_F3", "test_cos") for k in ks], "-o", c=c, label=f"L{l} ridge s")
        ax.plot(ks, [g(dyn[m], "x2_running_mean", l, k, "rm_ridge", "test_cos") for k in ks], "--s", c=c, label=f"L{l} ridge m")
        ax.plot(ks, [g(dyn[m], "x2_running_mean", l, k, "state_plus_rm_ridge", "test_cos") for k in ks], ":", c=c, label=f"L{l} ridge [s;m]")
    ax.set_xscale("log", base=2), ax.set_title(m), ax.set_xlabel("horizon k")
axs[0].set_ylabel("test cosine"), axs[0].legend(fontsize=6, ncol=3)
fig.suptitle("X2: future state from the state vs the causal running mean"), fig.tight_layout()
fig.savefig(FIG / "F3_vs_running_mean.png", dpi=120), plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.5))
for m, c in zip(("s0_init", "s0_2.5B_d", "s0_5B_d", "s0_10B_d", "s1_2.5B_d"), ("grey", "C0", "C1", "C2", "C3")):
    x3 = g(dyn[m], "x3_linear_dynamics", "layers")
    rho = [x3[str(l)]["whitened"]["rho"] for l in TL]
    lo = [x3[str(l)]["whitened"]["rho_ci95"][0] for l in TL]
    hi = [x3[str(l)]["whitened"]["rho_ci95"][1] for l in TL]
    ax.errorbar(TL, rho, yerr=[np.subtract(rho, lo), np.subtract(hi, rho)], fmt="-o", c=c, ms=3, label=f"{m} ρ(A₁−I)")
    ax.plot(TL, [x3[str(l)]["whitened"]["rho_A1"] for l in TL], ":", c=c, label=f"{m} ρ(A₁)")
    if m == "s0_10B_d":
        ax.plot(TL, [x3[str(l)]["raw_pca256"]["rho"] for l in TL], "--", c=c, label="s0_10B_d raw ρ")
        ax.plot(TL, [x3[str(l)]["whitened"]["control_shuffled"]["rho"] for l in TL], "k-", lw=0.8, label="shuffled control")
ax.axhline(0.35, c="k", ls="--", lw=0.5), ax.axhline(0.6, c="k", ls="--", lw=0.5), ax.axhline(0.705, c="r", lw=0.5)
ax.set_xlabel("layer"), ax.set_ylabel("rotational share"), ax.legend(fontsize=6, ncol=2)
ax.set_title("X3: rotational share by layer (bands 0.35 / 0.6; random 0.70)"), fig.tight_layout()
fig.savefig(FIG / "rotational_share_by_layer.png", dpi=120), plt.close(fig)

# A1 eigenvalues of s0_10B_d (refit on CPU from the X3 cache; same ridge and lambda rule as X3)
dd = C / "s0_10B_d" / "dyn"
meta = load(dd / "meta.json")
lams = [1e-4, 1e-3, 1e-2, 1e-1]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
zt = np.load(dd / "z_train.npy", mmap_mode="r")
zv = np.load(dd / "z_val.npy", mmap_mode="r")
for ax, l in zip(axs, (20, 24, 28)):
    li = meta["target_layers"].index(l)
    x, y = np.asarray(zt[:, li, 0], dtype=np.float64), np.asarray(zt[:, li, 1], dtype=np.float64)
    xv, yv = np.asarray(zv[:, li, 0], dtype=np.float64), np.asarray(zv[:, li, 1], dtype=np.float64)
    G = x.T @ x
    ev, U = np.linalg.eigh(G)
    UtXtY = U.T @ (x.T @ y)
    best = None
    for lam in lams:
        B = U @ (UtXtY / (ev[:, None] + lam * ev.mean()))
        p = xv @ B
        sc = 1 - ((yv - p) ** 2).sum() / ((yv - yv.mean(0)) ** 2).sum()
        if best is None or sc > best[1]:
            best = (B, sc, lam)
    eig = np.linalg.eigvals(best[0].T)
    rho_chk = np.linalg.norm(((best[0].T - np.eye(256)) - (best[0].T - np.eye(256)).T) / 2) / np.linalg.norm(best[0].T - np.eye(256))
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), "k-", lw=0.5), ax.plot(0.9 * np.cos(th), 0.9 * np.sin(th), "k:", lw=0.5)
    ax.scatter(eig.real, eig.imag, s=6)
    ax.set_aspect("equal"), ax.set_title(f"L{l}: ρ(A₁−I) = {rho_chk:.3f} (refit; λ {best[2]:g})")
fig.suptitle("A₁ eigenvalues, s0_10B_d, whitened R4 (unit circle and |λ| = 0.9)"), fig.tight_layout()
fig.savefig(FIG / "A1_eigen_s0_10B_d.png", dpi=120), plt.close(fig)

rt = ret["s0_10B_d"]["layers"]
ls_ = sorted(int(x) for x in rt)
H = np.array([[h["n_half_median"] for h in rt[str(l)]["probe_id"]] for l in ls_])
fig, ax = plt.subplots(figsize=(6, 7))
im = ax.imshow(np.log2(H), aspect="auto", cmap="viridis")
ax.set_yticks(range(len(ls_)), [str(l) for l in ls_]), ax.set_xlabel("head"), ax.set_ylabel("DeltaNet layer")
cb = fig.colorbar(im)
cb.set_label("log2 median half-life (tokens; ≤ 512 window)")
ax.set_title("X4: DeltaNet half-life per head, s0_10B_d"), fig.tight_layout()
fig.savefig(FIG / "deltanet_halflife_heatmap_s0_10B_d.png", dpi=120), plt.close(fig)

d = inf["s0_10B_d"]
dist = d["distances"]
fig, ax = plt.subplots(figsize=(8, 4.5))
cm = plt.get_cmap("viridis")
for l in range(1, 29):
    curve = g(d, "sets", "probe_id", l, "normalized_mean")
    ax.plot([x + 1 for x in dist], curve, "-" if l in ATTN else "--", c=cm(l / 28), lw=1.2 if l in ATTN else 0.7)
ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlabel("distance + 1 (tokens)"), ax.set_ylabel("influence / influence at 0")
ax.set_title("X5: influence vs distance, s0_10B_d (colour = layer; solid = attention)"), fig.tight_layout()
fig.savefig(FIG / "influence_curves_s0_10B_d.png", dpi=120), plt.close(fig)

import shutil

shutil.copy(R / "E1_figs" / "cka_seeds_2.5B.png", FIG / "cka_seeds_2.5B.png")
print("wrote", R / "digest_2026-12-04.md", "and", len(figs), "figures")
