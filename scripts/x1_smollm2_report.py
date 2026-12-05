"""X1, reduced (D-062 Q4; 135M series D-066 Q5): do lookahead and influence distance grow with training tokens, or only
with model size? Compiles the reduced cross_model outputs of the SmolLM2-135M and SmolLM2-360M intermediate checkpoints
(ids smollm2_135m@step-<N>, smollm2_360m@step-<N>; analysis_cache/n10/<id>/) against N10's final SmolLM2-135M / 360M /
1.7B, in one table and one figure against training tokens. CPU only; reads stored outputs.

  .venv/bin/python scripts/x1_smollm2_report.py [--root analysis_cache/n10] [--out reports]

Outputs: <out>/X1_smollm2_metrics.json, <out>/X1_smollm2_table.md, <out>/figures/X1_smollm2_tokens.png.
Missing inputs are skipped and listed under meta.missing (partial outputs: either series, or any id, may be absent).

Measures (probe_ood, N10's primary set; last layer; computed by the N10 code, so N10's finals are comparable):
- mu_doc share: between-document share of the R4 state variance (N7 (a));
- lookahead gain: R^2 of [z_t; m_t] minus R^2 of m_t for the residual target e_{t+1} (N7 (e), k = 1; ridge fitted on
  the train documents, scored on the test documents);
- mean influence distance: sum_k k I(k) / sum_k I(k) of the normalized mean X5 curve (N9), also on probe_id.
Intervals: 95% percentile bootstrap over documents (2,000 resamples, seed 0), from the per-document values the X1
stages store (all documents for the share; test documents for the gain, with the ridge fits held fixed; the X5
documents for the distance, 3 targets each). Differences are paired: the same resampled documents in both models
(every SmolLM2 model sees the same documents). N10's finals have per-document X5 curves (x5_parts/) but no per-document
N7 values, so their share and gain have no interval; "smollm2_135m@final" / "smollm2_360m@final" (the finals through
the reduced path) supply them and check the reduced path against N10.
Training tokens: checkpoints step x global batch (repo READMEs: 1,048,576 tokens for the 135M, 1,572,864 for the
360M), so 135M step-240000 / 480000 / 960000 / 1920000 and 360M step-160000 / 320000 / 640000 / 1280000 have equal
token counts; finals as on the model cards (135M 2T, 360M 4T, 1.7B 11T).
Regimes: every intermediate branch of both series has RoPE theta 1e4 and 2,048 positions; the finals went through a
long-context stage after the last branch (theta 1e5, 1.3e5 for the 1.7B; 8,192 positions). Comparisons are labelled:
same regime (intermediate vs intermediate: trends within a series, and 135M vs 360M at equal tokens), across the
long-context stage (a final vs its series' last branch: not a pure token effect), and finals vs finals. The shaded
bands are the 20% WSD decay of the SmolLM2 paper placed on each run (from 80% of the last branch's step; inferred, not
published): at 2.01T the 135M has finished its decay while the 360M is in its stable phase.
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

from tcelm.analysis.cross_model import MODELS, X1_SERIES, model_path  # noqa: E402

FS.apply()
plt = FS.plt

SERIES = ("smollm2_135m", "smollm2_360m")  # by size
GRID_IDS = {s: [f"{s}@{b}" for b in X1_SERIES[s]["grid"]] for s in SERIES}
CHECK_IDS = {s: f"{s}@final" for s in SERIES}
FINALS = {"smollm2_135m": 2e12, "smollm2_360m": 4e12, "smollm2_1.7b": 11e12}  # model cards
SIZE = {"smollm2_135m": "135M", "smollm2_360m": "360M", "smollm2_1.7b": "1.7B"}
LABEL = {m: f"SmolLM2-{s} final" for m, s in SIZE.items()}
COLOR = {"smollm2_135m": FS.SERIES[2], "smollm2_360m": FS.SERIES[3], "smollm2_1.7b": FS.SERIES[4]}  # as A1's figures
DODGE = {"smollm2_135m": 0.97, "smollm2_360m": 1.03, "smollm2_1.7b": 1.0}  # display only: equal-token points apart
DECAY = {s: (0.8 * int(X1_SERIES[s]["grid"][-1].split("-")[1]) * X1_SERIES[s]["gbs_tokens"],
             int(X1_SERIES[s]["grid"][-1].split("-")[1]) * X1_SERIES[s]["gbs_tokens"]) for s in SERIES}
INTERMEDIATE_REGIME = (10000.0, 2048)  # RoPE theta, positions of every intermediate branch (both series)
REGIMES = {
    "trend": "same regime: intermediate vs intermediate (RoPE θ 1e4, 2,048 positions), within a series",
    "size_matched": "same regime: intermediate vs intermediate (RoPE θ 1e4, 2,048 positions), 135M vs 360M at equal "
                    "training tokens",
    "long_context": "crosses the long-context stage (final release vs the series' last branch; θ 1e4 → 1e5, 2,048 → "
                    "8,192 positions): not a pure token effect",
    "finals": "finals vs finals (both after the long-context stage)"}
GROUP_TITLE = {"trend": "Within each series (same regime: intermediate vs intermediate)",
               "size_matched": "Size at equal training tokens (same regime: intermediate vs intermediate)",
               "long_context": "Across the long-context stage (final release − the series' last branch; not a pure "
                               "token effect)",
               "finals": "Finals by size (both after the long-context stage; mixes size, tokens and that stage)"}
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


def base(mid):
    return mid.split("@")[0]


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
    """(RoPE theta, max positions) from the downloaded config.json; (None, None) if not downloaded."""
    try:
        c = json.loads((Path(model_path(mid)) / "config.json").read_text())
        return c.get("rope_theta"), c.get("max_position_embeddings")
    except (AssertionError, FileNotFoundError):
        return None, None


def lr_phase(mid, tokens):
    """The inferred LR phase of an intermediate checkpoint (WSD: stable, then a 20% decay ending at the last branch)."""
    if tokens is None or "@step-" not in mid:
        return None
    return "decay (inferred)" if tokens > DECAY[base(mid)][0] else "stable"


# ===================================================================================== compile
def entry(root: Path, mid: str, tokens) -> dict:
    d = root / mid
    th, pos = rope(mid)
    e = {"model": mid, "series": base(mid), "stage": "intermediate" if "@step-" in mid else "final",
         "train_tokens": tokens, "lr_phase_inferred": lr_phase(mid, tokens), "rope_theta": th,
         "max_position_embeddings": pos, "repo": MODELS[mid]["repo"], "revision": MODELS[mid]["rev"],
         "branch": MODELS[mid].get("branch", "main")}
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
    """b - a with paired document bootstrap intervals, where both have per-document values on the same documents."""
    out = {}
    if "_n7_pd" in a and "_n7_pd" in b:
        pa, pb = a["_n7_pd"], b["_n7_pd"]
        if len(pa["between"]) == len(pb["between"]) and len(pa["sst"]) == len(pb["sst"]):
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


def regime_mismatches(ck: dict, fin: dict) -> list:
    """Configs that contradict the stage labels: an intermediate branch not at theta 1e4 / 2,048 positions, or a final
    still at it. Only for downloaded configs."""
    bad = []
    for e in list(ck.values()) + list(fin.values()):
        if e["rope_theta"] is None:
            continue
        at = (float(e["rope_theta"]), e["max_position_embeddings"]) == INTERMEDIATE_REGIME
        if at != (e["stage"] == "intermediate"):
            bad.append(f"{e['model']}: RoPE theta {e['rope_theta']}, {e['max_position_embeddings']} positions "
                       f"({e['stage']})")
    return bad


def compile_metrics(root: Path) -> dict:
    ck = {mid: entry(root, mid, MODELS[mid]["train_tokens"]) for s in ("smollm2_360m", "smollm2_135m")
          for mid in GRID_IDS[s]}
    fin = {m: entry(root, m, t) for m, t in FINALS.items()}
    chk = {s: entry(root, CHECK_IDS[s], FINALS[s]) if (root / CHECK_IDS[s]).exists() else None for s in SERIES}
    ref = {s: chk[s] or fin[s] for s in SERIES}  # the reduced re-run of a final has per-document N7 values
    ref["smollm2_1.7b"] = fin["smollm2_1.7b"]
    diffs, group, notes = {}, {}, {}

    def add(name, a, b, g, note=None):
        diffs[name], group[name] = paired(a, b), g
        if note:
            notes[name] = note

    for s in ("smollm2_360m", "smollm2_135m"):  # trends; the 360M names as before the 135M series
        g = GRID_IDS[s]
        for mid in g[1:]:
            add(f"{mid} - {g[0]}", ck[g[0]], ck[mid], "trend")
    by_tok = {ck[m]["train_tokens"]: m for m in GRID_IDS["smollm2_135m"]}
    for m360 in GRID_IDS["smollm2_360m"]:
        t = ck[m360]["train_tokens"]
        if t in by_tok:
            m135 = by_tok[t]
            ph = (ck[m135]["lr_phase_inferred"], ck[m360]["lr_phase_inferred"])
            note = None if ph[0] == ph[1] else f"LR phase differs: 135M {ph[0]}, 360M {ph[1]}"
            add(f"{m360} - {m135} (size at {tok(t)})", ck[m135], ck[m360], "size_matched", note)
    for s in ("smollm2_360m", "smollm2_135m"):
        add(f"final {SIZE[s]} - {GRID_IDS[s][-1]} (long-context stage)", ck[GRID_IDS[s][-1]], ref[s], "long_context")
    add("final 360M - final 135M (size)", ref["smollm2_135m"], ref["smollm2_360m"], "finals")
    add("final 1.7B - final 360M (size)", ref["smollm2_360m"], ref["smollm2_1.7b"], "finals")
    checks = {}
    for s in SERIES:
        if chk[s]:
            keys = ("mu_doc_share", "lookahead_gain_k1", "influence_distance_probe_ood", "influence_distance_probe_id")
            c = {k: {"n10": fin[s].get(k), "reduced_path": chk[s].get(k)} for k in keys}
            for v in c.values():
                if v["n10"] is not None and v["reduced_path"] is not None:
                    v["abs_diff"] = abs(v["n10"] - v["reduced_path"])
            checks[s] = c
    M = {"series": {s: {"repo": X1_SERIES[s]["repo"], "gbs_tokens": X1_SERIES[s]["gbs_tokens"], "grid": GRID_IDS[s],
                        "decay_tokens_inferred": list(DECAY[s])} for s in SERIES},
         "checkpoints": {m: public(e) for m, e in ck.items()}, "finals": {m: public(e) for m, e in fin.items()}}
    for s in ("smollm2_360m", "smollm2_135m"):
        M[f"final_{SIZE[s].lower()}_reduced_path"] = public(chk[s]) if chk[s] else None
        M[f"check_reduced_vs_n10_final_{SIZE[s].lower()}"] = checks.get(s)
    M.update({"paired_differences": diffs, "comparison_regime": {k: REGIMES[g] for k, g in group.items()},
              "comparison_notes": notes, "regime_mismatches": regime_mismatches(ck, fin),
              "_entries": (ck, fin, chk), "_groups": group})
    return M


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


def final_display(fin: dict, chk: dict) -> dict:
    """N10's finals, with the N7 intervals of their reduced re-runs where those exist."""
    out = {}
    for m, e in fin.items():
        c = chk.get(m) or {}
        out[m] = dict(e, **{k: v for k, v in c.items() if k.endswith("_ci") and k.startswith(("mu", "look"))})
    return out


def table(M) -> str:
    ck, fin, chk = M["_entries"]
    head = ("| Model | stage | training tokens | RoPE θ / positions | μ_doc share | lookahead gain, e, k = 1 | "
            "mean influence distance, ood | id |\n|---|---|---|---|---|---|---|---|\n")
    rows = []

    def row(label, e):
        stage = (f"intermediate, {e['lr_phase_inferred']}" if e["stage"] == "intermediate"
                 else "final, after the long-context stage")
        n = e["max_position_embeddings"]
        pos = "–" if e["rope_theta"] is None else f"{theta(e['rope_theta'])} / {'–' if n is None else f'{n:,}'}"
        rows.append(f"| {label} | {stage} | {tok(e['train_tokens'])} | {pos} | "
                    f"{fmt(e.get('mu_doc_share'), e.get('mu_doc_share_ci'), 3)} | "
                    f"{fmt(e.get('lookahead_gain_k1'), e.get('lookahead_gain_k1_ci'), 4)} | "
                    f"{fmt(e.get('influence_distance_probe_ood'), e.get('influence_distance_probe_ood_ci'), 2)} | "
                    f"{fmt(e.get('influence_distance_probe_id'), e.get('influence_distance_probe_id_ci'), 2)} |")

    order = sorted(ck.values(), key=lambda e: (e["train_tokens"], SERIES.index(e["series"])))
    for e in order:
        row(f"SmolLM2-{SIZE[e['series']]} {e['model'].split('@')[1]}", e)
    disp = final_display(fin, chk)
    for m in FINALS:
        ref = " (N10)" if m == "smollm2_1.7b" or not chk.get(m) else " (N10; N7 intervals from the reduced re-run)"
        row(f"SmolLM2-{SIZE[m]} final{ref}", disp[m])
    notes = ("\nprobe_ood unless marked; last layer; 95% document-bootstrap intervals in brackets. Rows in order of "
             "training tokens: the intermediate checkpoints of both series (same regime) at equal token counts sit "
             "next to each other; the finals follow (after the long-context stage, so not on the same footing). "
             "N10's finals have no per-document N7 values; their N7 intervals come from the reduced re-runs "
             "(smollm2_135m@final, smollm2_360m@final) where those exist. LR phase: the 20% WSD decay is inferred, "
             "not published.\n")
    lines = ["\nPaired differences (later / larger − earlier / smaller; 95% paired document bootstrap):\n"]
    groups = M["_groups"]
    for g in ("trend", "size_matched", "long_context", "finals"):
        names = [n for n in M["paired_differences"] if groups[n] == g]
        if not names:
            continue
        lines += [f"\n**{GROUP_TITLE[g]}**\n",
                  "| Comparison | μ_doc share | lookahead gain | influence distance ood | id | note |",
                  "|---|---|---|---|---|---|"]
        for name in names:
            d = M["paired_differences"][name]
            c = [fmt(*d[k], nd=nd) if k in d else "–" for k, nd in (("mu_doc_share", 3), ("lookahead_gain_k1", 4),
                                                                    ("influence_distance_probe_ood", 2),
                                                                    ("influence_distance_probe_id", 2))]
            lines.append(f"| {name} | " + " | ".join(c) + f" | {M['comparison_notes'].get(name, '')} |")
    if M["regime_mismatches"]:
        lines.append("\n**Regime check failed** (config contradicts the stage label): "
                     + "; ".join(M["regime_mismatches"]))
    return head + "\n".join(rows) + notes + "\n".join(lines) + "\n"


def figure(M, path: Path):
    ck, fin, chk = M["_entries"]
    disp = final_display(fin, chk)
    panels = (("mu_doc_share", "μ_doc share of the state variance", "between-document share (R4)"),
              ("lookahead_gain_k1", r"lookahead: $[z_t; m_t]$ over $m_t$, target $e_{t+1}$", "R² gain"),
              ("influence_distance_probe_ood", "mean influence distance (X5)", "Σk·I / ΣI (tokens)"))
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.8))
    for ax, (key, title, ylab) in zip(axs, panels):
        for s in SERIES:
            ax.axvspan(*DECAY[s], color=COLOR[s], alpha=0.10, lw=0)
            c = COLOR[s]
            pts = [(e["train_tokens"] * DODGE[s], e[key], e.get(f"{key}_ci")) for m, e in ck.items()
                   if e["series"] == s and e.get(key) is not None]
            if pts:
                x, y, cis = zip(*pts)
                ax.plot(x, y, "-o", c=c, label=f"SmolLM2-{SIZE[s]} checkpoints (θ 1e4, 2,048 positions)")
                for xi, ci_ in zip(x, cis):
                    if ci_:
                        ax.plot([xi, xi], ci_, c=c, lw=1.2)
                e_last, e_fin = ck[GRID_IDS[s][-1]], disp[s]
                if e_last.get(key) is not None and e_fin.get(key) is not None:  # across the long-context stage
                    ax.plot([e_last["train_tokens"] * DODGE[s], e_fin["train_tokens"] * DODGE[s]],
                            [e_last[key], e_fin[key]], ":", c=c, lw=1.2)
        for m, e in disp.items():
            if e.get(key) is None:
                continue
            xf = e["train_tokens"] * DODGE[m]
            ax.plot(xf, e[key], "o", ms=8, mfc=FS.SURFACE, mec=COLOR[m], mew=1.6)
            ci_ = e.get(f"{key}_ci")
            if ci_:
                ax.plot([xf] * 2, ci_, c=COLOR[m], lw=1.2)
            FS.direct_label(ax, xf, e[key], LABEL[m].replace("SmolLM2-", "").replace(" final", " fin."),
                            dx=7)
        ax.set_xscale("log")
        ticks = [2.5e11, 5e11, 1e12, 2e12, 4e12, 1.1e13]
        ax.set_xticks(ticks, [tok(t, short=True) for t in ticks]), ax.minorticks_off()
        ax.set_xlim(1.8e11, 2.2e13)
        ax.set_xlabel("training tokens"), ax.set_ylabel(ylab), ax.set_title(title)
    for s in SERIES:
        axs[0].text(np.sqrt(DECAY[s][0] * DECAY[s][1]), 0.02, f"{SIZE[s]}\ndecay\n(inferred)",
                    transform=axs[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color=FS.MUTED)
    h, lab = [], []
    for ax in axs:  # the series that have data in any panel
        for hi, li in zip(*ax.get_legend_handles_labels()):
            if li not in lab:
                h.append(hi), lab.append(li)
    h.append(axs[-1].plot([], [], "o", ms=8, mfc=FS.SURFACE, mec=FS.INK2, mew=1.6)[0])
    lab.append("final releases (after the long-context stage: θ 1e5 / 1.3e5, 8,192 positions)")
    h.append(axs[-1].plot([], [], ":", c=FS.INK2, lw=1.2)[0])
    lab.append("last branch → final: across the long-context stage")
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("X1: SmolLM2-135M and -360M across training vs model size (probe_ood, last layer; 95% "
                 "document-bootstrap intervals)\nsolid lines: same regime (intermediate checkpoints); markers at "
                 "equal tokens offset slightly for legibility", color=FS.INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("wrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="analysis_cache/n10")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)
    out = Path(a.out)
    MISSING.clear()
    M = compile_metrics(Path(a.root))
    md = table(M)
    print(md)
    ent, grp = M.pop("_entries"), M.pop("_groups")
    M["meta"] = {"generated": time.strftime("%Y-%m-%d %H:%M"), "script": "scripts/x1_smollm2_report.py",
                 "root": a.root, "missing": MISSING, "bootstrap_resamples": B,
                 "notes": ["Training tokens of the checkpoints: step x global batch (repo READMEs: 1,048,576 for the "
                           "135M, 1,572,864 for the 360M), so the 135M's step-240000 / 480000 / 960000 / 1920000 "
                           "match the 360M's step-160000 / 320000 / 640000 / 1280000 exactly; finals as on the "
                           "model cards (135M 2T, 360M 4T, 1.7B 11T).",
                           "Every intermediate branch of both series: RoPE theta 1e4, 2,048 positions. The finals "
                           "went through a long-context stage after the last branch (theta 1e5 / 1.3e5, 8,192 "
                           "positions): comparisons with them are not pure token or size effects.",
                           "Decay bands: 20% WSD decay (SmolLM2 paper) placed at "
                           + "; ".join(f"{SIZE[s]} {DECAY[s][0]:.3g}-{DECAY[s][1]:.3g} tokens" for s in SERIES)
                           + " (inferred from each series' last branch, not published)."]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "X1_smollm2_metrics.json").write_text(json.dumps(M, indent=1, default=float))
    (out / "X1_smollm2_table.md").write_text("# X1 (reduced): SmolLM2-135M and -360M across training\n\n" + md)
    M["_entries"], M["_groups"] = ent, grp
    figure(M, out / "figures" / "X1_smollm2_tokens.png")
    print("missing inputs:", MISSING or "none")
    if M["regime_mismatches"]:
        print("REGIME CHECK FAILED:", M["regime_mismatches"])


if __name__ == "__main__":
    main()
