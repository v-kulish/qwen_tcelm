"""A1 analysis track (TASK_roadmap_2026-12-04 §2.4-2.5): compile N7, N8, N9 and N10 results into
reports/A1_metrics.json and the figures in reports/figures/. Missing inputs are skipped (the script can run while the
queue is still filling them in).

  .venv/bin/python scripts/a1_report.py

Inputs: analysis_cache/e1/<model>/two_timescale.json (N7), anchoring.json (N8), influence.json with sets_by_target
(N9 per-target recompute), reports/A1_x5_summary.json (N9), analysis_cache/n10/<model>/*.json (N10).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as S  # noqa: E402

plt = S.plt
S.apply()
C, N10 = Path("analysis_cache/e1"), Path("analysis_cache/n10")
FIG = Path("reports/figures")
OURS = ["s0_init", "s0_2.5B_d", "s1_2.5B_d", "s2_2.5B_d", "s3_2.5B_d", "s4_2.5B_d", "s0_5B_d", "s0_10B_d"]
N10_MODELS = ["ours_2.5B_d", "ours_10B_d", "smollm2_135m", "smollm2_360m", "smollm2_1.7b", "qwen35_0.8b", "qwen35_2b"]
LABEL = {"ours_2.5B_d": "ours 2.5B tok", "ours_10B_d": "ours 10B tok", "smollm2_135m": "SmolLM2-135M",
         "smollm2_360m": "SmolLM2-360M", "smollm2_1.7b": "SmolLM2-1.7B", "qwen35_0.8b": "Qwen3.5-0.8B",
         "qwen35_2b": "Qwen3.5-2B"}


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    print("wrote", FIG / name)


def main():
    out = {"n7": {}, "n8": {}, "n9": load("reports/A1_x5_summary.json"), "n9_by_target": {}, "n10": {}}
    for m in OURS:
        d = load(C / m / "two_timescale.json")
        if d:
            out["n7"][m] = d["layers"]
        a = load(C / m / "anchoring.json")
        if a:
            out["n8"][m] = a["sets"]
        inf = load(C / m / "influence.json")
        if inf and "sets_by_target" in inf:
            out["n9_by_target"][m] = inf["sets_by_target"]
    for m in N10_MODELS:
        ent = {}
        for k in ("states", "n7_probe_ood", "n7_probe_id", "x5", "n8", "x4", "check"):
            v = load(N10 / m / f"{k}.json")
            if v:
                ent[k] = v
        for k in ("probe_id", "probe_ood"):  # N8 runs one set per stage
            v = load(N10 / m / f"n8_{k}.json")
            if v:
                ent.setdefault("n8", {"model": m, "late_layers": v["late_layers"], "sets": {}})["sets"][k] = v["sets"][k]
        if ent:
            out["n10"][m] = ent
    Path("reports/A1_metrics.json").write_text(json.dumps(out, indent=1, default=str))
    print("models: N7", sorted(out["n7"]), "N8", sorted(out["n8"]), "N10", sorted(out["n10"]))
    figures(out)


def figures(out):
    n7 = out["n7"]
    if n7:
        # variance share of the document context by depth (our models); the 2.5B seeds as a band
        fig, ax = plt.subplots(figsize=(7, 4))
        layers = sorted({int(l) for d in n7.values() for l in d})
        seeds = [m for m in OURS if m.endswith("_2.5B_d") and m in n7]
        if seeds:
            v = np.array([[n7[m][str(l)]["variance_share_context"] for l in layers] for m in seeds])
            ax.fill_between(layers, v.min(0), v.max(0), color=S.SERIES[0], alpha=0.18, lw=0)
            ax.plot(layers, v.mean(0), "-o", c=S.SERIES[0], label=f"2.5B tokens ({len(seeds)} seeds: mean, range)")
        for m, c in (("s0_5B_d", S.SERIES[1]), ("s0_10B_d", S.SERIES[2]), ("s0_init", S.NEUTRAL)):
            if m in n7:
                ax.plot(layers, [n7[m][str(l)]["variance_share_context"] for l in layers], "-o", c=c,
                        label={"s0_5B_d": "5B tokens", "s0_10B_d": "10B tokens", "s0_init": "init (control)"}[m])
        ax.set_xlabel("layer"), ax.set_ylabel("share of variance between documents")
        ax.set_ylim(0, 1), ax.legend(loc="upper left")
        ax.set_title("N7: document-context share of the state variance (oracle decomposition, probe_id)")
        save(fig, "A1_variance_share_by_depth.png")
        # residual autocorrelation by lag (one model, layers as an ordered ramp)
        m = "s0_10B_d" if "s0_10B_d" in n7 else sorted(n7)[0]
        fig, ax = plt.subplots(figsize=(7, 4))
        cols = S.ramp(len(layers))
        for l, c in zip(layers, cols):
            ac = n7[m][str(l)]["residual_autocorr"]
            lags = sorted(int(k) for k in ac)
            ax.plot(lags, [ac[str(k)] for k in lags], "-o", c=c, label=f"layer {l}")
        ax.set_xscale("log", base=2), ax.axhline(0, c=S.AXIS, lw=0.8)
        ax.set_xlabel("lag (tokens)"), ax.set_ylabel("autocorrelation of e = z − μ_doc")
        ax.legend(ncol=2), ax.set_title(f"N7: residual autocorrelation ({m})")
        save(fig, "A1_residual_autocorr.png")
        # eigenvalue split of A1 for z and for e
        for m in ("s0_10B_d", "s0_2.5B_d"):
            if m not in n7:
                continue
            fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
            for ax, name in zip(axs, ("z", "e")):
                nr = [n7[m][str(l)][f"x3_{name}"]["eigen"]["n_real_slow"] for l in layers]
                nc = [n7[m][str(l)][f"x3_{name}"]["eigen"]["n_complex"] for l in layers]
                x = np.arange(len(layers))
                ax.bar(x - 0.2, nr, 0.38, color=S.SERIES[0], label="real (|Im λ| ≤ 0.05)")
                ax.bar(x + 0.2, nc, 0.38, color=S.SERIES[1], label="complex (|Im λ| > 0.05)")
                ax.set_xticks(x, [str(l) for l in layers]), ax.set_xlabel("layer")
                ax.set_title(f"A₁ fitted on {'the state z' if name == 'z' else 'the residual e = z − μ_doc'}")
            axs[0].set_ylabel("eigenvalues (of 256)"), axs[0].legend()
            fig.suptitle(f"N7: eigenvalue populations of A₁ ({m})", color=S.INK)
            save(fig, f"A1_eigen_split_{m}.png")
    n8 = out["n8"]
    if n8:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        perts = ["open16", "open32", "mid16", "mid32"]
        models = [m for m in ("s0_2.5B_d", "s0_10B_d") if m in n8]
        w = 0.8 / max(1, len(models))
        for ax, (key, lab) in zip(axs, (("cos_dist", "cosine distance at layer 28, positions 300-511"),
                                        ("m511_rel_change", "relative change of m₅₁₁ (layer 24)"))):
            for i, m in enumerate(models):
                p = n8[m]["probe_id"]["perturbations"]
                v = [p[q][key]["28"] if key == "cos_dist" else p[q][key] for q in perts]
                mean = np.array([x[0] for x in v])
                err = np.array([[x[0] - x[1], x[2] - x[0]] for x in v]).T
                ax.bar(np.arange(4) + (i - (len(models) - 1) / 2) * w, mean, w * 0.92, yerr=err, color=S.SERIES[i],
                       ecolor=S.INK2, capsize=2, label=m)
            ax.set_xticks(np.arange(4), perts), ax.set_ylabel(lab)
        axs[0].legend()
        fig.suptitle("N8: does replacing the opening move the late states more than replacing the middle? (probe_id)",
                     color=S.INK)
        save(fig, "A1_opening_anchoring.png")
    n10 = out["n10"]
    if n10:
        def per_model(fn, set_name="probe_ood"):
            res = {}
            for m, e in n10.items():
                d = e.get(f"n7_{set_name}")
                if d:
                    res[m] = {float(v["rel_depth"]): fn(v) for v in d["layers"].values()}
            return res

        measures = {
            "variance_share": (lambda v: v["variance_share_context"], "document-context share of variance"),
            "rho_J": (lambda v: v["x3_z"]["rho_J"], "rotational share ρ(A₁ − I)"),
            "complex_share": (lambda v: v["x3_z"]["eigen"]["n_complex"] / 256, "share of complex eigenvalues of A₁"),
            "lookahead_increment": (lambda v: v["lookahead_raw_R2"]["8"]["increment_state_beyond_mean"],
                                    "R² gain of [z; m] over m, target z₍t+8₎"),
        }
        for key, (fn, lab) in measures.items():
            vals = per_model(fn)
            if not vals:
                continue
            fig, ax = plt.subplots(figsize=(7, 4))
            for i, m in enumerate([m for m in N10_MODELS if m in vals]):
                xs = sorted(vals[m])
                ax.plot(xs, [vals[m][x] for x in xs], "-o", c=S.SERIES[N10_MODELS.index(m)], label=LABEL[m])
            ax.set_xlabel("relative depth"), ax.set_ylabel(lab), ax.legend(fontsize=7)
            ax.set_title(f"N10: {lab} across models (probe_ood)")
            save(fig, f"A1_cross_model_{key}.png")
        x5 = {m: e["x5"] for m, e in n10.items() if "x5" in e}
        if x5:
            fig, ax = plt.subplots(figsize=(7, 4))
            for m in [m for m in N10_MODELS if m in x5]:
                n = n10[m].get("states", {}).get("n_layers")
                d = x5[m]["n9"]["probe_ood"]
                xs = sorted(int(l) for l in d)
                ax.plot([l / n for l in xs] if n else xs, [d[str(l)]["mean_distance"] for l in xs], "-o",
                        c=S.SERIES[N10_MODELS.index(m)], label=LABEL[m])
            ax.set_xlabel("relative depth"), ax.set_ylabel("mean influence distance (tokens)"), ax.legend(fontsize=7)
            ax.set_title("N10: X5 mean influence distance across models (probe_ood)")
            save(fig, "A1_cross_model_influence_distance.png")


if __name__ == "__main__":
    main()
