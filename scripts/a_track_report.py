"""A-track arm-specific measures (docs/prereg/A_track.md §3 H4, §5 H6) -> a markdown section, a JSON and two figures
for the arm's note. CPU only: it reads stored stage outputs and recomputes nothing that needs a model. Missing inputs
are listed as pending (with the stage that produces them), so it can run while the queue is still working.

  .venv/bin/python scripts/a_track_report.py h4|h6 [--model ID] [--out DIR] [--e1-root DIR] [--at-root DIR]
  -> <out>/a_track_measures.md, <out>/a_track_measures.json, <out>/a_track_<arm>_{1,2}.png
     (default out: reports/h4_a1 or reports/h6_a2, next to the arm's TE readout)

Inputs (per model; arm = a1_h4_2.5B_d / a2_h6_2.5B_d, baselines = s0..s4_2.5B_d):
- N7 lookahead on residual targets: analysis_cache/e1/<m>/two_timescale.json (python -m tcelm.analysis.two_timescale)
- E1 X2 running-mean baselines: analysis_cache/e1/<m>/dynamics.json "x2_running_mean" (run_stage dyn <m> x2)
- X5: analysis_cache/e1/<m>/influence_pt.json, else influence.json (run_stage influence_pt <m>); per-document curves
  (influence_pt_per_doc.npz) give bootstrap CIs over documents
- a_track stages (python -m tcelm.analysis.a_track <stage> <m>): attn, gate, weights, x4 in analysis_cache/a_track/<m>/;
  for baselines without an a_track x4, retention.json (pooled half-lives only)

Comparison sets:
- X2 (N7): the five baseline seeds at d2.5B (all have two_timescale.json); X2 (E1): the baselines with an X2 fit
  (s0_2.5B_d; seeds 1-4 only if run_stage dyn <seed> x2 keep was queued).
- X5: s0_2.5B_d (influence.json; seeds 1-4 only if queued, ~50 min each).
- Attention mass: every baseline seed with an a_track attn output; paired per-document differences vs s0_2.5B_d.
- X4: per-layer summaries of the baseline seeds' X4 (a_track x4, else retention.json).
- Gate and W_out: the arm alone (the register does not exist in the baseline; W_out starts at 0).

Derived numbers:
- N9 summaries of the normalized influence curve I(k)/I(0) on k in {0, 1, 2, 4, ..., 256} (probe_id, targets pooled):
  mean distance sum_k k I / sum_k I; far influence = mean of I(128) and I(256); far uptick max(I(128), I(256)) / min
  I(16..64) (scripts/a1_x5_summary.py).
- The N7 "gap" is R^2(from state) - R^2(from running mean) and the increment R^2([state; mean]) - R^2(mean), on target
  e_{t+k} = z_{t+k} - mu_doc. The E1 X2 gap is F3 - best running-mean baseline (cosine), the increment [s; m] - m.

R1 isolation (DECISIONS: per-head attention masses and per-head X4 half-lives are close to the R1 reader's ground
truth for s0_2.5B_d / s0_10B_d): the outputs carry per-layer summaries only, for every model; the one exception is the
H6 arm's constrained heads 6 and 7, whose half-lives are the protection check (they are not R1 targets: the baseline
has no constrained heads).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as FS  # noqa: E402

ARMS = {"h4": {"model": "a1_h4_2.5B_d", "out": "reports/h4_a1", "title": "H4 (A-1 context register)"},
        "h6": {"model": "a2_h6_2.5B_d", "out": "reports/h6_a2", "title": "H6 (A-2 protected slow heads)"}}
SEEDS = [f"s{k}_2.5B_d" for k in range(5)]
REF = "s0_2.5B_d"
ATTN = [4, 8, 12, 16, 20, 24, 28]
LATE = [20, 24, 28]
X2_LAYERS = [20, 22, 24, 26, 28]
N7_K = ["1", "4", "8", "16"]
X2_K = ["4", "8", "16"]
X5_LAYERS = list(range(12, 29))
DIST = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
BINS = ["[0, 32)", "[32, 128)", "[128, 512)", "[512, end)"]
SEED = 20261202


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def f(v, nd=4):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def fci(e, nd=4):
    if not e:
        return "–"
    return f"{e['est']:.{nd}f} [{e['lo']:.{nd}f}, {e['hi']:.{nd}f}]"


def boot_mean(x, n=1000, seed=SEED):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return {"est": float(x.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "n_docs": int(len(x))}


def band(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None
    return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)),
            "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "n": len(v)}


def fband(b, nd=4):
    if not b:
        return "–"
    return f"{b['mean']:.{nd}f} ({b['min']:.{nd}f}–{b['max']:.{nd}f}, n={b['n']})"


class Data:
    def __init__(self, e1_root: Path, at_root: Path):
        self.e1, self.at = Path(e1_root), Path(at_root)
        self.pending = []

    def need(self, path: Path, how: str):
        d = load(path)
        if d is None:
            self.pending.append(f"`{path}` ({how})")
        return d

    # --------------------------------------------------------------------------- X2
    def n7(self, m, required=True):
        p = self.e1 / m / "two_timescale.json"
        d = self.need(p, f"python -m tcelm.analysis.two_timescale {m}, after a_track fit {m}") if required else load(p)
        if not d:
            return None
        out = {}
        for l, e in d["layers"].items():
            la = e["lookahead_residual_R2"]
            out[int(l)] = {"share": e["variance_share_context"],
                           "k": {k: {"incr": v["increment_state_beyond_mean"],
                                     "gap": v["from_state"] - v["from_running_mean"],
                                     "from_state": v["from_state"], "from_mean": v["from_running_mean"]}
                                 for k, v in la.items()}}
        return out

    def x2(self, m, required=True):
        p = self.e1 / m / "dynamics.json"
        d = self.need(p, f"run_stage dyn {m} x2, after a_track fit {m}") if required else load(p)
        x = (d or {}).get("x2_running_mean")
        if not x:
            if d and required:
                self.pending.append(f"`{p}` has no x2_running_mean (run_stage dyn {m} x2)")
            return None
        return {int(l): {k: {"gap": v["F3_gain_over_running_mean"], "incr": v["increment_state_beyond_rm"],
                             "f3": v["state_ridge_F3"]["test_cos"], "rm": v["rm_ridge"]["test_cos"],
                             "rm_gamma": v["rm_ridge"]["gamma"]} for k, v in e.items()} for l, e in x.items()}

    # --------------------------------------------------------------------------- X5
    def x5(self, m, required=True):
        for name in ("influence_pt", "influence"):
            d = load(self.e1 / m / f"{name}.json")
            if d:
                break
        else:
            if required:
                self.pending.append(f"`{self.e1 / m / 'influence_pt.json'}` (run_stage influence_pt {m}, ~50 min)")
            return None
        out = {int(l): n9(e["normalized_mean"], d["distances"]) for l, e in d["sets"]["probe_id"].items()}
        docs = self.x5_docs(m)
        if docs:  # bootstrap over documents of the N9 summaries
            layers, curves, _ = docs
            for li, l in enumerate(layers):
                for key, v in n9_boot(curves[:, li], None, d["distances"]).items():
                    out[l][f"{key}_ci"] = v
        return out

    def x5_docs(self, m):
        """(layers, raw curves [docs, layers, targets, distances], document indices) on probe_id, or None."""
        for name in ("influence_pt", "influence"):
            pd = self.e1 / m / f"{name}_per_doc.npz"
            if pd.exists():
                z = np.load(pd)
                return [int(x) for x in z["layers"]], z["probe_id__curves"], z["probe_id__docs"]
        return None

    # --------------------------------------------------------------------------- a_track stages
    def at_json(self, m, stage, required=True):
        p = self.at / m / f"{stage}.json"
        return self.need(p, f"python -m tcelm.analysis.a_track {stage} {m}") if required else load(p)

    def attn_per_doc(self, m):
        p = self.at / m / "attn_per_doc.npz"
        return np.load(p) if p.exists() else None

    def x4_layers(self, m):
        """{layer: [head dicts]} on probe_id from a_track x4, else retention.json; None if neither."""
        d = load(self.at / m / "x4.json")
        if d:
            return d["layers"]["probe_id"], "a_track x4"
        d = load(self.e1 / m / "retention.json")
        if d:
            return {l: e["probe_id"] for l, e in d["layers"].items()}, "retention.json"
        return None, None


def n9_boot(ca, cr, distances, n_boot=500, keys=("mean_distance", "far")) -> dict:
    """95% bootstrap intervals over documents of N9 summaries from raw per-document curves [docs, targets, K]: of the
    curve itself (cr None) or of the paired difference ca - cr (same documents and probes in both)."""
    norm = lambda c: c / c[:, :, :1]
    na, nr = norm(ca), (norm(cr) if cr is not None else None)
    K = na.shape[-1]
    rng = np.random.default_rng(SEED)
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(na), len(na))
        a = n9(np.nanmean(na[idx].reshape(-1, K), 0), distances)
        b = n9(np.nanmean(nr[idx].reshape(-1, K), 0), distances) if nr is not None else None
        for k in keys:
            vals[k].append(a[k] - (b[k] if b else 0.0))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}


def n9(I, distances) -> dict:
    I, dist = np.asarray(I, float), np.asarray(distances, float)
    mid = I[(dist >= 16) & (dist <= 64)].min()
    far = (I[dist == 128][0] + I[dist == 256][0]) / 2
    return {"mean_distance": float((dist * I).sum() / I.sum()), "area": float(I[1:].mean()), "far": float(far),
            "I128": float(I[dist == 128][0]), "I256": float(I[dist == 256][0]),
            "far_uptick": float(max(I[dist == 128][0], I[dist == 256][0]) / max(mid, 1e-12))}


# =========================================================================================== sections
def section_x2(D: Data, arm: str, M: dict) -> list:
    L = ["### X2 at layers 20–28: state vs causal running mean", ""]
    a, seeds = D.n7(arm), {m: D.n7(m, required=False) for m in SEEDS}
    seeds = {m: v for m, v in seeds.items() if v}
    M["x2_n7"] = {"arm": a, "seeds": {m: {l: v[l] for l in LATE if l in v} for m, v in seeds.items()}}
    L += ["**N7 lookahead on residual targets** (`two_timescale.json`, R² on test documents for e_{t+k}, positions "
          "t ≥ 32; increment = [z; m] − m, gap = z − m). Comparison: the baseline seeds "
          f"({', '.join(seeds) or 'none'}), mean (min–max).", ""]
    if a:
        L += ["| Layer | k | Arm increment | Seeds increment | Arm − mean | Arm gap | Seeds gap |", "|---|---|---|---|---|---|---|"]
        for l in LATE:
            for k in N7_K:
                sb = band([s[l]["k"][k]["incr"] for s in seeds.values() if l in s])
                gb = band([s[l]["k"][k]["gap"] for s in seeds.values() if l in s])
                ai, ag = a[l]["k"][k]["incr"], a[l]["k"][k]["gap"]
                L.append(f"| {l} | {k} | {f(ai)} | {fband(sb)} | {f(ai - sb['mean']) if sb else '–'} | {f(ag)} | {fband(gb)} |")
        L += ["", "| Layer | μ_doc variance share, arm | Seeds |", "|---|---|---|"]
        for l in LATE:
            L.append(f"| {l} | {f(a[l]['share'], 3)} | {fband(band([s[l]['share'] for s in seeds.values() if l in s]), 3)} |")
        L.append("")
    xa = D.x2(arm)
    xs = {m: D.x2(m, required=False) for m in SEEDS}
    xs = {m: v for m, v in xs.items() if v}
    M["x2_e1"] = {"arm": xa, "baselines": xs}
    L += ["**E1 X2** (`dynamics.json`, cosine on the L2-normalized PCA-256 target at t + k; gap = F3 − best running-mean "
          "baseline, increment = [s; m] − m, CIs over test documents). Comparison: "
          f"{', '.join(xs) or 'none'}.", ""]
    if xa:
        cols = ["Layer", "k", "Arm gap"] + [f"{m} gap" for m in xs] + ["Arm increment"] + [f"{m} incr." for m in xs]
        L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for l in X2_LAYERS:
            for k in X2_K:
                if l not in xa or k not in xa[l]:
                    continue
                row = [str(l), k, fci(xa[l][k]["gap"])] + [f(xs[m][l][k]["gap"]["est"]) for m in xs]
                row += [fci(xa[l][k]["incr"])] + [f(xs[m][l][k]["incr"]["est"]) for m in xs]
                L.append("| " + " | ".join(row) + " |")
        L.append("")
    return L


def section_x5(D: Data, arm: str, M: dict) -> list:
    L = ["### X5: influence by distance", ""]
    a, r = D.x5(arm), D.x5(REF, required=False)
    others = {m: D.x5(m, required=False) for m in SEEDS[1:]}
    others = {m: v for m, v in others.items() if v}
    M["x5"] = {"arm": a, REF: r, "seeds": others}
    L += [f"N9 summaries of I(k)/I(0) (probe_id, three targets pooled). Comparison: {REF}"
          + (f" and {', '.join(others)}" if others else " (seeds 1–4 have no X5)") + ". ᴬ = attention layer.", ""]
    da, dr = D.x5_docs(arm), D.x5_docs(REF)
    paired = {}
    if da and dr and np.array_equal(da[2], dr[2]):  # same documents (and per-document probe seeds)
        for l in X5_LAYERS:
            ia, ir = da[0].index(l), dr[0].index(l)
            ci_ = n9_boot(da[1][:, ia], dr[1][:, ir], DIST)
            paired[l] = {"mean_distance": [a[l]["mean_distance"] - r[l]["mean_distance"], *ci_["mean_distance"]],
                         "far": [a[l]["far"] - r[l]["far"], *ci_["far"]]}
    elif a and r:
        D.pending.append(f"paired X5 differences need per-document curves of both models (run_stage influence_pt {REF}, "
                         "~50 min, optional)")
    M["x5"]["paired_vs_ref"] = paired
    if a and r:
        L += ["| Layer | Mean distance, arm | " + REF + " | Far I (mean of k = 128, 256), arm | " + REF
              + " | Far uptick, arm | " + REF + " |" + (" Δ mean distance [paired CI] | Δ far I [paired CI] |" if paired else ""),
              "|---|---|---|---|---|---|---|" + ("---|---|" if paired else "")]
        for l in X5_LAYERS:
            ci = a[l].get("mean_distance_ci")
            md = f(a[l]["mean_distance"], 2) + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")
            fc = a[l].get("far_ci")
            fa = f(a[l]["far"], 4) + (f" [{fc[0]:.4f}, {fc[1]:.4f}]" if fc else "")
            L.append(f"| {l}{'ᴬ' if l in ATTN else ''} | {md} | {f(r[l]['mean_distance'], 2)} | {fa} | "
                     f"{f(r[l]['far'], 4)} | {f(a[l]['far_uptick'], 2)} | {f(r[l]['far_uptick'], 2)} |"
                     + (f" {paired[l]['mean_distance'][0]:+.2f} [{paired[l]['mean_distance'][1]:+.2f}, "
                        f"{paired[l]['mean_distance'][2]:+.2f}] | {paired[l]['far'][0]:+.4f} [{paired[l]['far'][1]:+.4f}, "
                        f"{paired[l]['far'][2]:+.4f}] |" if paired else ""))
        # does far influence shift between layer types (roadmap: "away from attention layers")?
        late = [l for l in X5_LAYERS if l >= 15]
        rat = {t: [a[l]["far"] / r[l]["far"] for l in late if (l in ATTN) == (t == "attention") and r[l]["far"] > 0]
               for t in ("attention", "deltanet")}
        M["x5"]["far_ratio_arm_over_ref_layers_15_28"] = {t: float(np.mean(v)) if v else None for t, v in rat.items()}
        L += ["", "Far influence, arm / " + REF + ", mean over layers 15–28: attention layers "
              f"{f(M['x5']['far_ratio_arm_over_ref_layers_15_28']['attention'], 2)}, DeltaNet layers "
              f"{f(M['x5']['far_ratio_arm_over_ref_layers_15_28']['deltanet'], 2)}.", ""]
    return L


def section_attn(D: Data, arm: str, M: dict) -> list:
    L = ["### Attention mass at distance ≥ 128", ""]
    a = D.at_json(arm, "attn")
    seeds = {m: D.at_json(m, "attn", required=False) for m in SEEDS}
    seeds = {m: v for m, v in seeds.items() if v}
    if not seeds:
        D.pending.append(f"baseline attention mass (python -m tcelm.analysis.a_track attn {REF}, and seeds 1–4)")
    M["attn"] = {}
    if not a:
        return L
    pa, pr = D.attn_per_doc(arm), D.attn_per_doc(REF)
    L += ["Mean attention probability on keys ≥ 128 tokens back, over queries t ∈ [128, 512), mean over heads "
          "(`a_track attn`; CIs over documents). Seeds: mean (min–max). Paired Δ: arm − "
          f"{REF} on the same documents. Uniform causal attention would give "
          f"{a['sets']['probe_id']['uniform_far_reference']:.3f}.", ""]
    for s in ("probe_id", "probe_ood"):
        L += [f"**{s}**", "", "| Layer | Arm | Seeds | Paired Δ vs " + REF + " | Arm, excl. sink | Seeds, excl. sink | "
              "Arm sink | Seeds sink |", "|---|---|---|---|---|---|---|---|"]
        M["attn"][s] = {}
        for l in ATTN:
            e = a["sets"][s]["layers"][str(l)]
            sb = {k: band([v["sets"][s]["layers"][str(l)][k]["head_mean"]["est"] for v in seeds.values()])
                  for k in ("far", "far_excl_sink", "sink")}
            pdl = None
            if pa is not None and pr is not None:
                li = list(pa[f"{s}__layers"]).index(l)
                pdl = boot_mean(pa[f"{s}__far"][:, li].mean(1) - pr[f"{s}__far"][:, li].mean(1))
            M["attn"][s][l] = {"arm": {k: e[k]["head_mean"] for k in ("far", "far_excl_sink", "sink", "mean_distance")},
                               "seeds": sb, "paired_delta_vs_ref": pdl}
            L.append(f"| {l} | {fci(e['far']['head_mean'])} | {fband(sb['far'])} | {fci(pdl)} | "
                     f"{f(e['far_excl_sink']['head_mean']['est'])} | {fband(sb['far_excl_sink'])} | "
                     f"{f(e['sink']['head_mean']['est'])} | {fband(sb['sink'])} |")
        L.append("")
    return L


def section_register(D: Data, arm: str, M: dict) -> list:
    L = ["### Register gate and W_out per half-life group", ""]
    g, w = D.at_json(arm, "gate"), D.at_json(arm, "weights")
    M["gate"], M["weights"] = g, w
    if g:
        L += ["Gate g_t = σ(w · RMSNorm(x_t) + b), token mean [CI over documents] by position of the input token "
              "(probe sets: 512 tokens; val sets: first 2,000 documents, first 4,096 tokens). |δ|/|x| = write norm "
              "over the layer-14 state norm.", "",
              "| Set | Mean | " + " | ".join(BINS) + " | q10 / q50 / q90 | |δ|/|x| |", "|---|---|" + "---|" * len(BINS) + "---|---|"]
        for s, e in g["sets"].items():
            q = e["gate"]["quantiles"]
            L.append(f"| {s} | {fci(e['gate']['mean'], 3)} | " + " | ".join(fci(e["gate"]["by_bin"][b], 3) for b in BINS)
                     + f" | {q['0.1']:.3f} / {q['0.5']:.3f} / {q['0.9']:.3f} | {f(e['write_over_state']['mean']['est'], 4)} |")
        L.append("")
    if w:
        share = {s: {gr["half_life"]: gr for gr in e["groups"]} for s, e in (g or {}).get("sets", {}).items()}
        ref_set = "val_fwe_clean" if "val_fwe_clean" in share else next(iter(share), None)
        L += [f"Weights (`a_track weights`): W_out starts at 0, so every norm is learned; |W_in[g]|_F at init ≈ "
              f"{f(w.get('w_in_fro_expected_at_init'), 2)}. "
              + (f"Write share = Σ_t ⟨c_g, δ⟩ / Σ_t |δ|² on {ref_set} (sums to 1); mean |c_g| = mean norm of group g's "
                 "write." if ref_set else "Write share and mean |c_g|: pending (`a_track gate`)."), "",
              "| Half-life | ‖W_out[:, g]‖_F | Share of ‖W_out‖² | ‖W_in[g]‖_F | ‖W_out[:, g] W_in[g]‖₂ | Write share | "
              "Mean |c_g| |", "|---|---|---|---|---|---|---|"]
        for gr in w["groups"]:
            s = share.get(ref_set, {}).get(gr["half_life"]) if ref_set else None
            L.append(f"| {gr['half_life']} | {f(gr['w_out_fro'], 3)} | {f(gr['w_out_share_sq'], 3)} | {f(gr['w_in_fro'], 2)} | "
                     f"{f(gr['end_to_end_spectral'], 3)} | {f(s['additive_share'], 3) if s else '–'} | "
                     f"{f(s['write_norm_mean']['est'], 3) if s else '–'} |")
        L += ["", f"Gate parameters: |w| = {w['gate']['w_norm']:.3f}, b = {w['gate']['bias']:.3f} "
              f"(σ(b) = {w['gate']['sigmoid_bias']:.3f}).", ""]
    return L


def x4_layer_summary(layers: dict, heads=None) -> dict:
    """{layer: {median over heads, max over heads}} of the pooled medians (heads: subset, default all)."""
    out = {}
    for l, hs in layers.items():
        v = [h["n_half_median"] for i, h in enumerate(hs) if heads is None or i in heads]
        out[int(l)] = {"median_over_heads": float(np.median(v)), "max_over_heads": float(np.max(v))}
    return out


def section_protection(D: Data, arm: str, M: dict) -> list:
    L = ["### H6 protection check (prereg §5) and X4", ""]
    d = D.at_json(arm, "x4")
    if not d:
        return L
    p = d["protection"]["probe_id"]
    po = d["protection"].get("probe_ood")
    heads = p["heads"]
    M["protection"] = {"probe_id": {k: v for k, v in p.items()}, "probe_ood_pass": po and po["pass"],
                       "probe_ood_pass_strict": po and po["pass_strict"]}
    verdict = p["verdict"].upper()
    L += [f"**{verdict}** (probe_id, X4's pooled-t0 median): {p['n_layers'] - p['n_layers_failing']} of {p['n_layers']} "
          f"layers pass; minimum constrained-head median {f(p['min_median_pooled'], 1)} tokens (threshold "
          f"{p['threshold']:g}). Strict reading (median at each t0 ≥ {p['threshold']:g}): "
          f"{'pass' if p['pass_strict'] else 'fail'}"
          + ("" if p["readings_agree"] else " — **the two readings disagree; the prereg wording needs an owner reading**")
          + f". probe_ood: {'pass' if po and po['pass'] else 'fail'} / strict {'pass' if po and po['pass_strict'] else 'fail'}.", "",
          "| Layer | " + " | ".join(f"Head {h}: pooled (t0 = 16 / 64 / 128)" for h in heads) + " | Pass | Strict |",
          "|---|" + "---|" * len(heads) + "---|---|"]
    for l, e in p["layers"].items():
        cells = [f"{r['median_pooled']:.0f} ({' / '.join(f'{v:.0f}' for v in r['median_by_t0'].values())})" for r in e["heads"]]
        L.append(f"| {l} | " + " | ".join(cells) + f" | {'yes' if e['pass'] else '**no**'} | {'yes' if e['pass_strict'] else 'no'} |")
    # X4 of all heads, per-layer summaries only (R1 isolation)
    arm_l = d["layers"]["probe_id"]
    free = [h for h in range(len(next(iter(arm_l.values())))) if h not in heads]
    ua, ca = x4_layer_summary(arm_l, free), x4_layer_summary(arm_l, heads)
    dec = {int(l): [hs[h]["decay_only_n_half_median"] for h in heads] for l, hs in arm_l.items()}
    base = {}
    for m in SEEDS:
        bl, src = D.x4_layers(m)
        if bl:
            base[m] = x4_layer_summary(bl)
    if not base:
        D.pending.append(f"baseline X4 (retention.json or a_track x4 for {', '.join(SEEDS)})")
    M["x4"] = {"arm_unconstrained": ua, "arm_constrained": ca, "arm_constrained_decay_only": dec,
               "baselines": base}
    L += ["", "**X4 of all heads** (median key-side half-life n½ per head, probe_id, pooled t0; per-layer summaries). "
          f"Baselines: {', '.join(base) or 'none'} — median over heads, mean (min–max) across seeds; max over heads in "
          "brackets.", "",
          "| Layer | Arm, heads " + ",".join(map(str, free)) + ": median | Arm, constrained: median | Constrained, decay only | "
          "Baseline median over heads | Baseline max over heads |", "|---|---|---|---|---|---|"]
    for l in sorted(ua):
        bm = band([b[l]["median_over_heads"] for b in base.values() if l in b])
        bx = band([b[l]["max_over_heads"] for b in base.values() if l in b])
        L.append(f"| {l} | {f(ua[l]['median_over_heads'], 1)} | {f(ca[l]['median_over_heads'], 1)} | "
                 f"{' / '.join(f'{v:.0f}' for v in dec[l])} | {fband(bm, 1)} | {fband(bx, 1)} |")
    L.append("")
    return L


# =========================================================================================== figures
def fig_h4(M: dict, D: Data, out: Path, arm: str) -> list:
    plt = FS.plt
    files = []
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    at = (M.get("attn") or {}).get("probe_id") or {}
    if at:
        ls = sorted(at)
        sb = [at[l]["seeds"]["far"] for l in ls]
        if all(sb):
            ax[0].fill_between(ls, [b["min"] for b in sb], [b["max"] for b in sb], color=FS.NEUTRAL, alpha=0.25, lw=0)
            ax[0].plot(ls, [b["mean"] for b in sb], color=FS.NEUTRAL, marker="o", label="baseline seeds (mean, range)")
        ax[0].plot(ls, [at[l]["arm"]["far"]["est"] for l in ls], color=FS.SERIES[0], marker="o", label="arm")
        ax[0].set_xticks(ls), ax[0].set_xlabel("attention layer"), ax[0].set_ylabel("mass on keys ≥ 128 back")
        ax[0].set_title("Attention mass at distance ≥ 128 (probe_id)"), ax[0].legend()
    else:
        ax[0].set_axis_off()
    _x2_panel(ax[1], M)
    fig.tight_layout()
    files.append(out / f"a_track_{arm}_1.png")
    fig.savefig(files[-1], dpi=130), plt.close(fig)
    w, g = M.get("weights"), M.get("gate")
    if w or g:
        fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
        if w:
            hl = [gr["half_life"] for gr in w["groups"]]
            x = np.arange(len(hl))
            ax[0].bar(x - 0.2, [gr["w_out_fro"] for gr in w["groups"]], 0.4, color=FS.SERIES[0])
            if g and "val_fwe_clean" in g["sets"]:
                ax2 = ax[0].twinx()
                ax2.bar(x + 0.2, [gr["additive_share"] or 0 for gr in g["sets"]["val_fwe_clean"]["groups"]], 0.4,
                        color=FS.SERIES[1])
                ax2.set_ylabel("write share, val_fwe_clean (orange)"), ax2.grid(False)
                ax2.spines["right"].set_visible(True)
            ax[0].set_xticks(x, [str(h) for h in hl]), ax[0].set_xlabel("EMA half-life (tokens)")
            ax[0].set_ylabel("‖W_out[:, g]‖_F (blue)"), ax[0].set_title("Register groups: W_out norm and write share")
        if g:
            for i, (s, e) in enumerate(g["sets"].items()):
                ys = [(e["gate"]["by_bin"][b] or {}).get("est") for b in BINS]
                xs = [j for j, y in enumerate(ys) if y is not None]
                ax[1].plot(xs, [ys[j] for j in xs], marker="o", color=FS.SERIES[i % len(FS.SERIES)], label=s)
            ax[1].set_xticks(range(len(BINS)), BINS), ax[1].set_xlabel("position of the input token")
            ax[1].set_ylabel("mean gate"), ax[1].set_title("Register gate by position"), ax[1].legend()
        fig.tight_layout()
        files.append(out / f"a_track_{arm}_2.png")
        fig.savefig(files[-1], dpi=130), plt.close(fig)
    return files


def _x2_panel(ax, M):
    """N7 increment of z_t over m_t at layers 20-28, arm vs the seeds as (arm - seed mean) / seed SD, k = 1, 4, 8
    (the raw values differ ~10x between k = 1 and k >= 4; they are in the table)."""
    a = (M.get("x2_n7") or {}).get("arm")
    seeds = (M.get("x2_n7") or {}).get("seeds") or {}
    if not a or len(seeds) < 2:
        ax.set_axis_off()
        return
    ls = [l for l in LATE if l in a]
    for i, k in enumerate(("1", "4", "8")):
        z = []
        for l in ls:
            b = band([s[l]["k"][k]["incr"] for s in seeds.values() if l in s])
            z.append((a[l]["k"][k]["incr"] - b["mean"]) / b["sd"] if b and b["sd"] else np.nan)
        ax.plot(ls, z, marker="o", color=FS.SERIES[i], label=f"k = {k}")
    ax.axhspan(-2, 2, color=FS.NEUTRAL, alpha=0.15, lw=0)
    ax.axhline(0, color=FS.NEUTRAL, lw=0.8)
    ax.set_xticks(ls), ax.set_xlabel("layer"), ax.set_ylabel("(arm − seed mean) / seed SD")
    ax.set_title("X2 (N7): increment of z_t over m_t vs seeds"), ax.legend()


def fig_h6(M: dict, D: Data, out: Path, arm: str) -> list:
    plt = FS.plt
    files = []
    p = (M.get("protection") or {}).get("probe_id")
    if p:
        fig, ax = plt.subplots(figsize=(9.5, 3.4))
        ls = [int(l) for l in p["layers"]]
        for i, h in enumerate(p["heads"]):
            rows = [next(r for r in p["layers"][str(l)]["heads"] if r["head"] == h) for l in ls]
            y = np.array([r["median_pooled"] for r in rows])
            lo = np.array([min(r["median_by_t0"].values()) for r in rows])
            hi = np.array([max(r["median_by_t0"].values()) for r in rows])
            x = np.array(ls) + (i - 0.5) * 0.25
            ax.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="o", color=FS.SERIES[i],
                        capsize=2, label=f"head {h}: pooled median, range over t0")
        base = (M.get("x4") or {}).get("baselines") or {}
        if base:
            mx = [band([b[l]["max_over_heads"] for b in base.values() if l in b]) for l in ls]
            ax.plot(ls, [b["mean"] if b else np.nan for b in mx], color=FS.NEUTRAL, marker=".", label="baseline: longest head")
        ax.axhline(p["threshold"], color=FS.INK2, lw=0.8, ls="--")
        FS.direct_label(ax, ls[-1] + 0.4, p["threshold"], f"{p['threshold']:g}")
        ax.set_yscale("log"), ax.set_xticks(ls), ax.set_xlabel("Gated DeltaNet layer")
        ax.set_ylabel("median key-side n½ (tokens)"), ax.set_title(f"H6 protection check: {p['verdict']}")
        ax.legend(fontsize=7)
        fig.tight_layout()
        files.append(out / f"a_track_{arm}_1.png")
        fig.savefig(files[-1], dpi=130), plt.close(fig)
    if M.get("x2_n7", {}).get("arm") or M.get("x5", {}).get("arm"):
        fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
        _x2_panel(ax[0], M)
        a, r = M["x5"].get("arm"), M["x5"].get(REF)
        if a and r:
            ls = sorted(a)
            ax[1].plot(ls, [r[l]["mean_distance"] for l in ls], color=FS.NEUTRAL, marker=".", label=REF)
            ax[1].plot(ls, [a[l]["mean_distance"] for l in ls], color=FS.SERIES[0], marker=".", label="arm")
            ax[1].set_xlabel("layer"), ax[1].set_ylabel("mean influence distance (tokens)")
            ax[1].set_title("X5: mean influence distance (probe_id)"), ax[1].legend()
        else:
            ax[1].set_axis_off()
        fig.tight_layout()
        files.append(out / f"a_track_{arm}_2.png")
        fig.savefig(files[-1], dpi=130), plt.close(fig)
    return files


# =========================================================================================== main
def build(arm: str, model: str, e1_root, at_root, out) -> dict:
    FS.apply()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    D = Data(e1_root, at_root)
    M = {"arm": arm, "model": model}
    L = [f"## Arm-specific measures: {ARMS[arm]['title']} (`{model}`)", ""]
    if arm == "h4":
        for sec in (section_x2, section_x5, section_attn, section_register):
            L += sec(D, model, M)
        files = fig_h4(M, D, out, arm)
    else:
        for sec in (section_protection, section_x2, section_x5):
            L += sec(D, model, M)
        files = fig_h6(M, D, out, arm)
    if files:
        L += ["Figures: " + ", ".join(f"`{p.name}`" for p in files), ""]
    if D.pending:
        L += ["**Pending inputs:**", ""] + [f"- {p}" for p in D.pending] + [""]
    M["pending"] = D.pending
    (out / "a_track_measures.md").write_text("\n".join(L))
    (out / "a_track_measures.json").write_text(json.dumps(M, indent=1, default=float))
    return M


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("arm", choices=sorted(ARMS))
    ap.add_argument("--model", help="model id (default: the arm's)")
    ap.add_argument("--out", help="output directory (default: the arm's reports directory)")
    ap.add_argument("--e1-root", default="analysis_cache/e1")
    ap.add_argument("--at-root", default="analysis_cache/a_track")
    a = ap.parse_args(argv)
    M = build(a.arm, a.model or ARMS[a.arm]["model"], a.e1_root, a.at_root, a.out or ARMS[a.arm]["out"])
    print(f"{a.arm}: {len(M['pending'])} pending input(s)")
    for p in M["pending"]:
        print("  pending:", p)


if __name__ == "__main__":
    main()
