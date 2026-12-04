"""E4 report data (docs/prereg/E4.md): test metrics with bootstrap CIs, paired differences, the G4 verdict, sanity
checks, WiC unsupervised cosine AUROC, and the layer-profile figure.

  .venv/bin/python scripts/e4_report.py   -> reports/E4_metrics.json, reports/figures/E4_layer_profiles.png

- Point estimates at sizes 100 / 1,000: the mean over the 5 resamples (seeds 0-4); full size: one fit.
- CIs: percentile bootstrap over test units, 1,000 resamples, seed 0. Differences (D - S, D^f - S, D - ST) are paired:
  the same draws for both representations; at the small sizes each draw averages the 5 resamples' metrics.
- G4 for s0_10B_d (prereg §5), per layer: A = families with CI(D - S) > 0 at 1,000 (syntax = UPOS); among A, those
  where CI(D^f - S) > 0 and CI(D - ST) is not entirely below 0. G4 passes if some layer has >= 2 such families.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as FS  # noqa: E402

OUT = Path("analysis_cache/e4")
MODELS = ["s0_10B_d", "s0_2.5B_d", "s1_2.5B_d", "s0_init"]
FAMILIES = {"wic": "wic", "syntax": "syntax", "syntax_dep": "syntax", "coref": "coref", "discourse": "discourse",
            "ooc": "ooc"}
GATING = ["wic", "syntax", "coref", "discourse", "ooc"]  # syntax = UPOS (primary target)
METRIC = {"wic": "acc", "coref": "acc", "ooc": "acc", "syntax": "f1", "syntax_dep": "f1", "discourse": "f1"}
LAYERS = [0, 2, 4, 6, 8, 12, 16, 20, 24, 26, 28]
REPS = ["S", "D", "B", "ST", "Df"]
NB = 1000


def f1_draws(y, p, C, idx):
    """Macro-F1 for every bootstrap draw: y, p [n]; idx [NB, n] -> [NB] (classes absent from a draw's y skipped)."""
    out = np.empty(len(idx))
    for i, ii in enumerate(idx):
        yy, pp = y[ii], p[ii]
        cm = np.bincount(yy * C + pp, minlength=C * C).reshape(C, C)
        tp = np.diag(cm).astype(float)
        fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
        present = cm.sum(1) > 0
        out[i] = np.mean((2 * tp / np.maximum(2 * tp + fp + fn, 1))[present])
    return out


def metric_draws(y, P, C, kind, idx):
    """P [R, n] predictions of R resamples -> [NB] metric per draw, averaged over the resamples."""
    if kind == "acc":
        c = (P == y[None]).mean(0)  # per-unit mean correctness over resamples
        return c[idx].mean(1)
    return np.mean([f1_draws(y, p, C, idx) for p in P], 0)


def point(y, P, C, kind):
    return float(metric_draws(y, P, C, kind, np.arange(len(y))[None])[0])


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def load(model, fam):
    j, z = OUT / model / f"probes_{fam}.json", OUT / model / f"probes_{fam}.npz"
    if not j.exists():
        return None, None
    return json.loads(j.read_text())["results"], np.load(z)


def preds(z, tgt, rep, layer, size):
    rs = range(5) if size < 20000 else [0]
    ks = [f"{tgt}|{rep}|{layer}|{size}|{r}" for r in rs]
    return np.stack([z[k].astype(np.int64) for k in ks]) if all(k in z.files for k in ks) else None


def main():
    rng = np.random.default_rng(0)
    res = {"models": {}, "g4": None, "sanity": {}, "wic_cos_auroc": {}}
    for model in MODELS:
        mres = {}
        for tgt, fam in FAMILIES.items():
            r, z = load(model, fam)
            if z is None:
                continue
            y = z[f"{tgt}|y_test"].astype(np.int64)
            C = int(max(y.max(), max(int(z[k].max()) for k in z.files if k.startswith(tgt + "|") and not k.endswith("y_test")))) + 1
            idx = rng.integers(0, len(y), (NB, len(y)))
            ent = {"n_test": int(len(y)), "metric": METRIC[tgt], "scores": {}, "diffs": {}}
            for size in (100, 1000, 20000):
                for layer in LAYERS:
                    draws = {}
                    for rep in REPS:
                        P = preds(z, tgt, rep, layer, size)
                        if P is None:
                            continue
                        d = metric_draws(y, P, C, METRIC[tgt], idx)
                        draws[rep] = d
                        ent["scores"][f"{rep}|{layer}|{size}"] = [point(y, P, C, METRIC[tgt])] + ci(d)
                    for a, b in (("D", "S"), ("Df", "S"), ("D", "ST")):
                        if a in draws and b in draws:
                            dd = draws[a] - draws[b]
                            est = ent["scores"][f"{a}|{layer}|{size}"][0] - ent["scores"][f"{b}|{layer}|{size}"][0]
                            ent["diffs"][f"{a}-{b}|{layer}|{size}"] = [est] + ci(dd)
            sh = {l: r.get(f"{tgt}|S_shuffled|{l}|full|0", {}).get("test") for l in LAYERS}
            prior = np.bincount(y) / len(y)
            if METRIC[tgt] == "acc":  # binary: a label-free predictor lands between the two class shares
                band = [float(prior[prior > 0].min()), float(prior.max())]
            else:  # macro-F1 of prior-matched random predictions = mean class share
                band = [float(np.mean(prior[prior > 0]))] * 2
            ent["shuffled_S_full"] = sh
            ent["chance_band"] = band
            ent["chance"] = float(prior.max()) if METRIC[tgt] == "acc" else band[0]
            mres[tgt] = ent
            print(model, tgt, "done", flush=True)
        res["models"][model] = mres
    # G4 on the primary model
    prim = res["models"].get("s0_10B_d", {})
    if all(t in prim for t in GATING):
        per_layer = {}
        for layer in LAYERS:
            A = [t for t in GATING if prim[t]["diffs"][f"D-S|{layer}|1000"][1] > 0]
            ok = [t for t in A if prim[t]["diffs"][f"Df-S|{layer}|1000"][1] > 0
                  and prim[t]["diffs"][f"D-ST|{layer}|1000"][2] >= 0]
            per_layer[layer] = {"a_D_beats_S": A, "a_b_c": ok, "pass": len(ok) >= 2}
        res["g4"] = {"per_layer": per_layer, "pass": any(v["pass"] for v in per_layer.values()),
                     "passing_layers": [l for l, v in per_layer.items() if v["pass"]]}
    # sanity checks (prereg §4)
    for model, mres in res["models"].items():
        s = {}
        for tgt, ent in mres.items():
            lo, hi = ent["chance_band"]
            out_of_band = {l: v for l, v in ent["shuffled_S_full"].items() if v is not None and not lo - 0.03 <= v <= hi + 0.03}
            s[f"{tgt}_shuffled_within_0.03_of_chance"] = {"band": [lo, hi], "per_layer": ent["shuffled_S_full"],
                                                          "outside": out_of_band, "pass": not out_of_band}
        if "wic" in mres:
            b = {l: mres["wic"]["scores"][f"B|{l}|20000"] for l in LAYERS}
            dev = max(abs(v[0] - 0.5) for v in b.values())
            s["wic_B_at_chance"] = {"per_layer_full": b, "max_abs_dev": dev, "pass": dev <= 0.03,
                                    "note": "WiC pairs share a lemma, not always a token (inflected forms), so B can differ"}
        if "ooc" in mres:
            b = max(mres["ooc"]["scores"][f"B|{l}|20000"][0] for l in LAYERS)
            s["ooc_B_le_0.60"] = {"max": b, "pass": b <= 0.60,
                                  "note": "token identity alone partly separates swapped words from originals"}
        res["sanity"][model] = s
    # WiC unsupervised: AUROC of cos(r1, r2), test split; S centered by E1's R1 mean, D = s - b
    import torch
    from scipy.stats import rankdata

    for model in MODELS:
        fp = OUT / model / "feats.pkl"
        if not fp.exists():
            continue
        F = pickle.load(open(fp, "rb"))["wic"]
        te = F["split"] == "test"
        y = F["y"][te]
        tfs = torch.load(Path("analysis_cache/e1") / model / "transforms.pt", weights_only=False)
        out = {}
        for li, l in enumerate(LAYERS):
            S = F["S"][te][:, :, li].astype(np.float64) - tfs[l]["mean"].numpy()[None, None]
            D = F["S"][te][:, :, li].astype(np.float64) - F["B"][te][:, :, li].astype(np.float64)
            for name, R in (("S", S), ("D", D)):
                n0, n1 = np.linalg.norm(R[:, 0], axis=-1), np.linalg.norm(R[:, 1], axis=-1)
                ok = (n0 > 0) & (n1 > 0)  # D = 0 where the word is the sequence's first token (s = b there)
                c = (R[ok, 0] * R[ok, 1]).sum(-1) / (n0[ok] * n1[ok])
                rk = rankdata(c)
                pos = y[ok] == 1
                out[f"{name}|{l}"] = float((rk[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))
                out[f"{name}|{l}|n_excluded"] = int((~ok).sum())
        res["wic_cos_auroc"][model] = out
    if res["g4"]:
        print("G4:", "PASS" if res["g4"]["pass"] else "FAIL", res["g4"]["passing_layers"])
        for l, v in res["g4"]["per_layer"].items():
            print(" layer", l, v)
    figure(res)
    Path("reports/E4_metrics.json").write_text(json.dumps(res, indent=1))


def figure(res):
    prim = res["models"].get("s0_10B_d", {})
    tg = [t for t in GATING + ["syntax_dep"] if t in prim]
    if not tg:
        return
    FS.apply()
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    cols = {"S": FS.SERIES[0], "D": FS.SERIES[1], "Df": FS.SERIES[2], "ST": FS.SERIES[3], "B": FS.NEUTRAL}
    names = {"wic": "WiC (accuracy)", "syntax": "UPOS (macro-F1)", "syntax_dep": "dependency relation (macro-F1)",
             "coref": "GAP coreference (accuracy)", "discourse": "Discovery markers (macro-F1)",
             "ooc": "out-of-context word (accuracy)"}
    for t in tg:  # E4_probe_by_layer_{family}: S, D, D^f, ST, B at 1,000 examples, with 95% CIs (s0_10B_d)
        fig, ax = FS.plt.subplots(figsize=(6.4, 3.8))
        for rep in ("S", "D", "Df", "ST", "B"):
            v = [prim[t]["scores"].get(f"{rep}|{l}|1000") for l in LAYERS]
            m = np.array([x[0] for x in v]); lo = np.array([x[1] for x in v]); hi = np.array([x[2] for x in v])
            ax.fill_between(LAYERS, lo, hi, color=cols[rep], alpha=0.15, lw=0)
            ax.plot(LAYERS, m, "-o", ms=3.5, c=cols[rep], label={"Df": "Dᶠ"}.get(rep, rep))
        lo_c, hi_c = prim[t]["chance_band"]
        ax.axhspan(lo_c, hi_c, color=FS.AXIS, alpha=0.3, lw=0) if hi_c > lo_c else ax.axhline(lo_c, c=FS.AXIS, ls="--", lw=0.8)
        ax.set_xlabel("layer"), ax.set_ylabel("test score"), ax.legend(ncol=5, fontsize=7)
        ax.set_title(f"E4: {names[t]}, 1,000 training examples (s0_10B_d; grey = chance)")
        fig.tight_layout(); fig.savefig(f"reports/figures/E4_probe_by_layer_{t}.png", dpi=130); FS.plt.close(fig)
    # E4_sample_efficiency: D - S and D^f - S by training size at each family's best S layer (1,000 examples)
    fig, axs = FS.plt.subplots(1, len(GATING), figsize=(3.2 * len(GATING), 3.3), sharey=False)
    for ax, t in zip(axs, [t for t in GATING if t in prim]):
        best = max(LAYERS, key=lambda l: prim[t]["scores"][f"S|{l}|1000"][0])
        for k, (a, b) in enumerate((("D", "S"), ("Df", "S"), ("D", "ST"))):
            v = [prim[t]["diffs"][f"{a}-{b}|{best}|{n}"] for n in (100, 1000, 20000)]
            x = np.arange(3) + (k - 1) * 0.22
            ax.errorbar(x, [e[0] for e in v], yerr=[[e[0] - e[1] for e in v], [e[2] - e[0] for e in v]], fmt="o",
                        ms=4, c=FS.SERIES[k], capsize=2, label={"Df": "Dᶠ"}.get(a, a) + " − " + b)
        ax.axhline(0, c=FS.AXIS, lw=0.8)
        ax.set_xticks(range(3), ["100", "1,000", "full"]), ax.set_title(f"{t} (layer {best})", fontsize=9)
    axs[0].set_ylabel("difference in test score"), axs[0].legend(fontsize=7)
    fig.suptitle("E4: sample efficiency of D vs S (s0_10B_d, paired 95% CIs)", color=FS.INK)
    fig.tight_layout(); fig.savefig("reports/figures/E4_sample_efficiency.png", dpi=130); FS.plt.close(fig)
    # E4_self_share_by_layer (Jacobian add-on), when computed
    js = {m: json.loads((OUT / m / "jacobian_share.json").read_text()) for m in ("s0_10B_d", "s0_2.5B_d")
          if (OUT / m / "jacobian_share.json").exists()}
    if js:
        fig, axs = FS.plt.subplots(1, 2, figsize=(10, 3.6))
        for i, (m, d) in enumerate(js.items()):
            ls = [int(l) for l in d["per_layer"]]
            axs[0].plot(ls, [d["per_layer"][str(l)]["c_mean"] for l in ls], "-o", ms=3.5, c=FS.SERIES[i], label=m)
            axs[1].plot(ls, [d["per_layer"][str(l)]["spearman_c_vs_delta_over_s"] for l in ls], "-o", ms=3.5,
                        c=FS.SERIES[i], label=m)
        axs[0].set_ylabel("self-share c (mean over 2,000 tokens)"), axs[1].set_ylabel("Spearman(c, |δ|/|s|)")
        axs[1].axhline(0, c=FS.AXIS, lw=0.8)
        for ax in axs:
            ax.set_xlabel("layer")
        axs[0].legend()
        fig.suptitle("E4 add-on: how much of a state's sensitivity comes from its own token", color=FS.INK)
        fig.tight_layout(); fig.savefig("reports/figures/E4_self_share_by_layer.png", dpi=130); FS.plt.close(fig)
        res["jacobian_share"] = js
    print("wrote E4 figures")


if __name__ == "__main__":
    main()
