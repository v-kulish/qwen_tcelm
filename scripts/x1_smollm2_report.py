"""X1, reduced (D-062 Q4): do lookahead and influence distance grow with training tokens, or only with model size?
Compiles the reduced cross_model outputs of the SmolLM2-360M intermediate checkpoints (ids smollm2_360m@step-<N>,
analysis_cache/n10/<id>/) against N10's final SmolLM2-135M / 360M / 1.7B. CPU only; reads stored outputs.

  .venv/bin/python scripts/x1_smollm2_report.py [--root analysis_cache/n10] [--out reports]

Outputs: <out>/X1_smollm2_metrics.json, <out>/X1_smollm2_table.md, <out>/figures/X1_smollm2_360m_tokens.png.
Missing inputs are skipped and listed under meta.missing.

Measures (probe_ood, N10's primary set; last layer; computed by the N10 code, so N10's finals are comparable):
- mu_doc share: between-document share of the R4 state variance (N7 (a));
- lookahead gain: R^2 of [z_t; m_t] minus R^2 of m_t for the residual target e_{t+1} (N7 (e), k = 1; ridge fitted on
  the train documents, scored on the test documents);
- mean influence distance: sum_k k I(k) / sum_k I(k) of the normalized mean X5 curve (N9), also on probe_id.
Intervals: 95% percentile bootstrap over documents (2,000 resamples, seed 0), from the per-document values the X1
stages store (all documents for the share; test documents for the gain, with the ridge fits held fixed; the X5
documents for the distance, 3 targets each). Differences are paired: the same resampled documents in both models
(every SmolLM2 model sees the same documents). N10's finals have per-document X5 curves (x5_parts/) but no per-document
N7 values, so their share and gain have no interval; "smollm2_360m@final" (the final 360M through the reduced path)
supplies them for the 360M final and checks the reduced path against N10.
Training tokens: checkpoints step x 1,572,864 (repo README); finals as on the model cards (135M 2T, 360M 4T, 1.7B
11T). The finals went through a long-context stage after the last intermediate checkpoint (RoPE theta 1e4 -> 1e5,
1.3e5 for the 1.7B; 2,048 -> 8,192 positions), so step-2560000 -> final is not a pure token effect. The shaded band in
the figure is the 20% WSD decay of the SmolLM2 paper placed on this run (from step 2.048M; inferred, not published).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "src"))
import figstyle as FS  # noqa: E402

from tcelm.analysis.cross_model import MODELS, X1_GBS_TOKENS, X1_GRID, model_path  # noqa: E402

FS.apply()
plt = FS.plt

GRID_IDS = [f"smollm2_360m@{b}" for b in X1_GRID]
CHECK_ID = "smollm2_360m@final"
FINALS = {"smollm2_135m": 2e12, "smollm2_360m": 4e12, "smollm2_1.7b": 11e12}  # model cards
LABEL = {"smollm2_135m": "SmolLM2-135M final", "smollm2_360m": "SmolLM2-360M final", "smollm2_1.7b": "SmolLM2-1.7B final"}
COLOR = {"smollm2_135m": FS.SERIES[2], "smollm2_360m": FS.SERIES[3], "smollm2_1.7b": FS.SERIES[4]}  # as A1's figures
DECAY = (0.8 * 2_560_000 * X1_GBS_TOKENS, 2_560_000 * X1_GBS_TOKENS)
SETS = ("probe_ood", "probe_id")
B = 2000
MISSING = []


def load_json(p):
    if not p.exists():
        MISSING.append(str(p))
        return None
    return json.loads(p.read_text())


def last(d):
    return d["layers"][max(d["layers"], key=int)]


# ===================================================================================== per-document measures
def share(pd, i):
    b, w = pd["between"][i].sum(), pd["within"][i].sum()
    return float(b / (b + w))


def gain(pd, i):
    return float((pd["sse_mean"][i].sum() - pd["sse_both"][i].sum()) / pd["sst"][i].sum())


def mdist(curves, i, dist):
    """curves [docs, targets, distances] raw E|J|^2 -> N9 mean distance of the normalized mean curve."""
    c = curves[i].reshape(-1, curves.shape[-1]).astype(np.float64)
    I = np.nanmean(c / c[:, :1], 0)
    return float((dist * I).sum() / I.sum())


_IDX = {}


def resamples(n):
    if n not in _IDX:
        _IDX[n] = np.random.default_rng(0).integers(0, n, (B, n))
    return _IDX[n]


def ci(fn, n):
    v = np.array([fn(i) for i in resamples(n)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def n7_per_doc(d: Path):
    """Reduced-path per-document N7 values, summed over positions: {between, within [docs]; sse_* / sst [test docs]}."""
    f = d / "n7_probe_ood_per_doc.npz"
    if not f.exists():
        return None
    z = np.load(f)
    l = [k.split("__")[0] for k in z.files if k.endswith("__between")][0]
    out = {k: z[f"{l}__{k}"].astype(np.float64) for k in ("between", "within")}
    out.update({k: z[f"{l}__{k}"].astype(np.float64).sum(1) for k in ("sse_state", "sse_mean", "sse_both", "sst")})
    return out


def x5_curves(d: Path, x5: dict) -> dict:
    """{set: (doc indices, curves [docs, targets, distances]) at the last layer} from x5_per_doc.npz (X1 path) or
    x5_parts/ (N10 path: [layers, targets, distances] per document, the last layer last)."""
    out = {}
    f = d / "x5_per_doc.npz"
    if f.exists():
        z = np.load(f)
        for s in SETS:
            out[s] = (z[f"{s}__docs"], z[f"{s}__curves"][:, -1])
    elif (d / "x5_parts").exists():
        for s in SETS:
            fs = sorted((d / "x5_parts").glob(f"{s}_*.npy"), key=lambda p: int(p.stem.split("_")[-1]))
            if fs and len(fs) == x5["sets"][s][str(x5["layers"][-1])]["n"] // len(x5["targets"]):
                out[s] = (np.array([int(p.stem.split("_")[-1]) for p in fs]), np.stack([np.load(p)[-1] for p in fs]))
    return out


def rope(mid):
    try:
        c = json.loads((Path(model_path(mid)) / "config.json").read_text())
        return c.get("rope_theta")
    except (AssertionError, FileNotFoundError):
        return None


# ===================================================================================== compile
def entry(root: Path, mid: str, tokens) -> dict:
    d = root / mid
    e = {"model": mid, "train_tokens": tokens, "rope_theta": rope(mid), "repo": MODELS[mid]["repo"],
         "revision": MODELS[mid]["rev"], "branch": MODELS[mid].get("branch", "main")}
    n7 = load_json(d / "n7_probe_ood.json")
    if n7:
        ent = last(n7)
        e["layer"] = int(max(n7["layers"], key=int))
        e["mu_doc_share"] = ent["variance_share_context"]
        e["lookahead_gain_k1"] = ent["lookahead_residual_R2"]["1"]["increment_state_beyond_mean"]
        e["lookahead_k1"] = ent["lookahead_residual_R2"]["1"]
        e["gamma_k1"] = ent["gamma"]["1"]
        e["n_docs_n7"] = n7["n_docs"]
    pd = n7_per_doc(d)
    if pd is not None:
        e["_n7_pd"] = pd
        e["mu_doc_share_ci"] = ci(lambda i: share(pd, i), len(pd["between"]))
        e["lookahead_gain_k1_ci"] = ci(lambda i: gain(pd, i), len(pd["sst"]))
    x5 = load_json(d / "x5.json")
    if x5:
        dist = np.asarray(x5["distances"], float)
        l = str(x5["layers"][-1])
        e["x5_layer"] = int(l)
        for s in SETS:
            e[f"influence_distance_{s}"] = x5["n9"][s][l]["mean_distance"]
        cv = x5_curves(d, x5)
        e["_x5"] = {s: v for s, v in cv.items()}
        e["_dist"] = dist
        for s, (docs, c) in cv.items():
            e[f"influence_distance_{s}_ci"] = ci(lambda i, c=c: mdist(c, i, dist), len(docs))
            e[f"influence_distance_{s}_recomputed"] = mdist(c, slice(None), dist)
    return e


def paired(a: dict, b: dict) -> dict:
    """b - a with paired document bootstrap intervals, where both have per-document values."""
    out = {}
    if "_n7_pd" in a and "_n7_pd" in b:
        pa, pb = a["_n7_pd"], b["_n7_pd"]
        out["mu_doc_share"] = [share(pb, slice(None)) - share(pa, slice(None)),
                               ci(lambda i: share(pb, i) - share(pa, i), len(pa["between"]))]
        out["lookahead_gain_k1"] = [gain(pb, slice(None)) - gain(pa, slice(None)),
                                    ci(lambda i: gain(pb, i) - gain(pa, i), len(pa["sst"]))]
    for s in SETS:
        if s in a.get("_x5", {}) and s in b.get("_x5", {}):
            (da, ca), (db, cb) = a["_x5"][s], b["_x5"][s]
            if np.array_equal(da, db):
                dist = a["_dist"]
                out[f"influence_distance_{s}"] = [mdist(cb, slice(None), dist) - mdist(ca, slice(None), dist),
                                                  ci(lambda i: mdist(cb, i, dist) - mdist(ca, i, dist), len(da))]
    return out


def public(e):
    return {k: v for k, v in e.items() if not k.startswith("_")}


def compile_metrics(root: Path) -> dict:
    ck = {mid: entry(root, mid, MODELS[mid]["train_tokens"]) for mid in GRID_IDS}
    fin = {m: entry(root, m, t) for m, t in FINALS.items()}
    chk = entry(root, CHECK_ID, FINALS["smollm2_360m"]) if (root / CHECK_ID).exists() else None
    first, end = ck[GRID_IDS[0]], ck[GRID_IDS[-1]]
    diffs = {f"{mid} - {GRID_IDS[0]}": paired(first, ck[mid]) for mid in GRID_IDS[1:]}
    ref360 = chk or fin["smollm2_360m"]  # the reduced re-run of the final has per-document N7 values
    diffs[f"final 360M - {GRID_IDS[-1]} (long-context stage)"] = paired(end, ref360)
    diffs["final 360M - final 135M (size)"] = paired(fin["smollm2_135m"], ref360)
    diffs["final 1.7B - final 360M (size)"] = paired(ref360, fin["smollm2_1.7b"])
    check = None
    if chk:
        keys = ("mu_doc_share", "lookahead_gain_k1", "influence_distance_probe_ood", "influence_distance_probe_id")
        check = {k: {"n10": fin["smollm2_360m"].get(k), "reduced_path": chk.get(k)} for k in keys}
        for k, v in check.items():
            if v["n10"] is not None and v["reduced_path"] is not None:
                v["abs_diff"] = abs(v["n10"] - v["reduced_path"])
    return {"checkpoints": {m: public(e) for m, e in ck.items()}, "finals": {m: public(e) for m, e in fin.items()},
            "final_360m_reduced_path": public(chk) if chk else None, "check_reduced_vs_n10_final_360m": check,
            "paired_differences": diffs, "_entries": (ck, fin, chk)}


# ===================================================================================== table and figure
def fmt(v, ci=None, nd=4):
    if v is None:
        return "–"
    s = f"{v:.{nd}f}"
    return f"{s} [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]" if ci else s


def tok(t, short=False):
    if t is None:
        return "–"
    if t < 1e12:
        return f"{t / 1e9:.0f}B"
    return f"{t / 1e12:g}T" if short else f"{t / 1e12:.2f}T"


def theta(t):
    return "–" if t is None else ("%.2g" % t).replace("e+0", "e").replace("e+", "e")


def table(M) -> str:
    ck, fin, chk = M["_entries"]
    head = ("| Model | training tokens | RoPE θ | μ_doc share | lookahead gain, e, k = 1 | mean influence distance, "
            "ood | id |\n|---|---|---|---|---|---|---|\n")
    rows = []

    def row(label, e):
        rows.append(f"| {label} | {tok(e['train_tokens'])} | {theta(e['rope_theta'])} | "
                    f"{fmt(e.get('mu_doc_share'), e.get('mu_doc_share_ci'), 3)} | "
                    f"{fmt(e.get('lookahead_gain_k1'), e.get('lookahead_gain_k1_ci'), 4)} | "
                    f"{fmt(e.get('influence_distance_probe_ood'), e.get('influence_distance_probe_ood_ci'), 2)} | "
                    f"{fmt(e.get('influence_distance_probe_id'), e.get('influence_distance_probe_id_ci'), 2)} |")

    for mid, e in ck.items():
        row(f"SmolLM2-360M {mid.split('@')[1]}", e)
    row("SmolLM2-360M final (N10)", dict(fin["smollm2_360m"], **{k: v for k, v in (chk or {}).items()
                                                                 if k.endswith("_ci") and k.startswith(("mu", "look"))}))
    row("SmolLM2-135M final (N10, size reference)", fin["smollm2_135m"])
    row("SmolLM2-1.7B final (N10, size reference)", fin["smollm2_1.7b"])
    notes = ("\nprobe_ood unless marked; last layer; 95% document-bootstrap intervals in brackets. N10's 135M / 1.7B "
             "finals have no per-document N7 values (no interval); the 360M final's N7 intervals come from its "
             "reduced re-run (smollm2_360m@final).\n")
    lines = ["\nPaired differences (later − earlier; 95% paired document bootstrap):\n",
             "| Comparison | μ_doc share | lookahead gain | influence distance ood | id |", "|---|---|---|---|---|"]
    for name, d in M["paired_differences"].items():
        c = [fmt(*d[k], nd=nd) if k in d else "–" for k, nd in (("mu_doc_share", 3), ("lookahead_gain_k1", 4),
                                                                ("influence_distance_probe_ood", 2),
                                                                ("influence_distance_probe_id", 2))]
        lines.append(f"| {name} | " + " | ".join(c) + " |")
    return head + "\n".join(rows) + notes + "\n".join(lines) + "\n"


def figure(M, path: Path):
    ck, fin, _ = M["_entries"]
    panels = (("mu_doc_share", "μ_doc share of the state variance", "between-document share (R4)"),
              ("lookahead_gain_k1", r"lookahead: $[z_t; m_t]$ over $m_t$, target $e_{t+1}$", "R² gain"),
              ("influence_distance_probe_ood", "mean influence distance (X5)", "Σk·I / ΣI (tokens)"))
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
    c360 = COLOR["smollm2_360m"]
    for ax, (key, title, ylab) in zip(axs, panels):
        ax.axvspan(*DECAY, color=FS.GRID, alpha=0.6, lw=0)
        pts = [(e["train_tokens"], e[key], e.get(f"{key}_ci")) for e in ck.values() if e.get(key) is not None]
        if pts:
            x, y, c = zip(*pts)
            ax.plot(x, y, "-o", c=c360, label="SmolLM2-360M checkpoints (RoPE θ 1e4)")
            for xi, ci_ in zip(x, c):
                if ci_:
                    ax.plot([xi, xi], ci_, c=c360, lw=1.2)
        for m, e in fin.items():
            if e.get(key) is None:
                continue
            ax.plot(e["train_tokens"], e[key], "o", ms=8, mfc=FS.SURFACE, mec=COLOR[m], mew=1.6)
            ci_ = e.get(f"{key}_ci")
            if ci_:
                ax.plot([e["train_tokens"]] * 2, ci_, c=COLOR[m], lw=1.2)
            FS.direct_label(ax, e["train_tokens"], e[key], LABEL[m].replace("SmolLM2-", "").replace(" final", ""),
                            dx=7)
        ax.plot([], [], "o", ms=8, mfc=FS.SURFACE, mec=FS.INK2, mew=1.6,
                label="final releases, by size (after the long-context stage)")
        ax.set_xscale("log")
        ticks = [2.5e11, 5e11, 1e12, 2e12, 4e12, 1.1e13]
        ax.set_xticks(ticks, [tok(t, short=True) for t in ticks]), ax.minorticks_off()
        ax.set_xlim(1.8e11, 2.2e13)
        ax.set_xlabel("training tokens"), ax.set_ylabel(ylab), ax.set_title(title)
    axs[0].text(np.sqrt(DECAY[0] * DECAY[1]), 0.02, "decay\n(inferred)", transform=axs[0].get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7, color=FS.MUTED)
    h, lab = axs[-1].get_legend_handles_labels()
    if h:  # below the panels, clear of the data
        fig.legend(h, lab, loc="lower center", ncol=len(h), fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("X1: SmolLM2-360M across training vs model size (probe_ood, last layer; 95% document-bootstrap "
                 "intervals)", color=FS.INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="analysis_cache/n10")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    out = Path(a.out)
    M = compile_metrics(Path(a.root))
    md = table(M)
    print(md)
    ent = M.pop("_entries")
    M["meta"] = {"generated": time.strftime("%Y-%m-%d %H:%M"), "script": "scripts/x1_smollm2_report.py",
                 "root": a.root, "missing": MISSING, "bootstrap_resamples": B,
                 "notes": ["Training tokens of the checkpoints: step x 1,572,864 (repo README); finals as on the "
                           "model cards (135M 2T, 360M 4T, 1.7B 11T).",
                           "Finals went through a long-context stage after the last intermediate checkpoint (RoPE "
                           "theta 1e4 -> 1e5 / 1.3e5, 2,048 -> 8,192 positions).",
                           f"Decay band: 20% WSD decay (SmolLM2 paper) placed at tokens {DECAY[0]:.3g}-{DECAY[1]:.3g} "
                           "(inferred from the last branch, not published)."]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "X1_smollm2_metrics.json").write_text(json.dumps(M, indent=1, default=float))
    (out / "X1_smollm2_table.md").write_text("# X1 (reduced): SmolLM2-360M across training\n\n" + md)
    M["_entries"] = ent
    figure(M, out / "figures" / "X1_smollm2_360m_tokens.png")
    print("missing inputs:", MISSING or "none")


if __name__ == "__main__":
    main()
