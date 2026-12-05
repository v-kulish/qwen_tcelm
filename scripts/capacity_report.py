"""Capacity checks C-1 and C-2 (docs/prereg/A_track.md, amendment of 2026-12-05 20:51) -> a markdown report and two
figures. CPU only: it reads the stage outputs of tcelm.analysis.capacity and applies the amendment's readout rules
(capacity.c1_readout, averaging_share, c2_readout). Missing outputs are listed as pending with the command that makes
them, so it runs on partial outputs.

  .venv/bin/python scripts/capacity_report.py [--cache analysis_cache/capacity] [--out reports/a_track]
  -> <out>/capacity_checks.md, <out>/capacity_c1.png, <out>/capacity_c2.png

R1 isolation (D-061, D-065): committed outputs hold per-layer summaries. Per-head costs stay in analysis_cache (not in
git); the report gives, per layer, the sorted head costs' range and median, their sum, and H4 against seed 0 head by
head as summaries (rank correlation, mean paired difference with a document-bootstrap CI, heads where H4 is lower).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as FS  # noqa: E402

from tcelm.analysis import capacity as C  # noqa: E402

SETS = list(C.SETS)
SHORT = {"val_fwe_clean": "fwe_clean", "val_web_raw": "web_raw"}
PLAN = ([("c1", m) for m in C.C1_MODELS] + [("c1_heads", m) for m in C.C1_HEAD_MODELS]
        + [("c2", m) for m in C.C2_MODELS])
ADDON = [("c1", C.H6)]  # after H6's post-run jobs; not in the 2-h budget
NAME = {C.H4: "H4", C.H6: "H6"}


class Data:
    def __init__(self, root):
        self.root = Path(root)
        self._j, self._z = {}, {}

    def json(self, stage, model):
        k = (stage, model)
        if k not in self._j:
            p = self.root / model / f"{stage}.json"
            self._j[k] = json.loads(p.read_text()) if p.exists() else None
        return self._j[k]

    def npz(self, stage, model):
        k = (stage, model)
        if k not in self._z:
            p = self.root / model / f"{stage}_per_doc.npz"
            self._z[k] = dict(np.load(p)) if p.exists() else None
        return self._z[k]

    def cond(self, stage, model, s, name):
        j = self.json(stage, model)
        return None if j is None else j["sets"].get(s, {}).get("conditions", {}).get(name)


def cmd(stage, model):
    return f"python -m tcelm.analysis.capacity {stage} {model}"


def fmt(x, d=4):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def fci(c, d=4):
    return "–" if c is None else f"{c['cost']:.{d}f} [{c['ci95'][0]:.{d}f}, {c['ci95'][1]:.{d}f}]"


def layers_of(D):
    for st, m in PLAN + ADDON:
        j = D.json(st, m)
        if j:
            return j["spec"]["attn_layers"]
    return [4, 8, 12, 16, 20, 24, 28]


def ablation(D, model, s, L):
    """The layer-level ablation cost record: from c1, else (s0_10B_d) from c2."""
    return D.cond("c1", model, s, f"abl_L{L}") or D.cond("c2", model, s, f"abl_L{L}")


def ablation_arrays(D, model, s, L):
    for st in ("c1", "c2"):
        z = D.npz(st, model)
        if z is not None and f"{s}__abl_L{L}" in z:
            return z
    return None


def boot_ratio(num_docs, den_docs, s):
    idx = C.boot_index(len(den_docs), s)
    return C._ci(num_docs[idx].sum(1), den_docs[idx].sum(1))


# ===================================================================================== C-1
def section_c1(D, layers, arm=C.H4, title="C-1: layer-level mean ablation, H4 against the baseline seeds"):
    L = [f"## {title}", ""]
    costs = {m: {s: {} for s in SETS} for m in (arm,) + C.SEEDS}
    for m in costs:
        for s in SETS:
            for l in layers:
                c = D.cond("c1", m, s, f"abl_L{l}")
                if c:
                    costs[m][s][l] = c["cost"]
    ro = C.c1_readout(costs, arm=arm)
    L += ["Cost = bpb(all 8 heads of the layer replaced by their reference means) − bpb(intact), pooled over bytes, "
          "paired document-bootstrap 95% CI. Seeds: s0–s4_2.5B_d; ↓ = below the seeds' minimum, ↑ = above their "
          "maximum, · = within [min, max].", ""]
    for s in SETS:
        L += [f"**{s}**", "", "| Layer | " + NAME.get(arm, arm) + " | " + " | ".join(m.split("_")[0] for m in C.SEEDS)
              + " | Seeds [min, max] | |", "|---|---|" + "---|" * len(C.SEEDS) + "---|---|"]
        for l in layers:
            a = D.cond("c1", arm, s, f"abl_L{l}")
            sc = [costs[m][s].get(l) for m in C.SEEDS]
            have = [x for x in sc if x is not None]
            rng = f"[{min(have):.4f}, {max(have):.4f}]" + ("" if len(have) == 5 else f" (n={len(have)})") if have else "–"
            mark = ""
            if a and len(have) == 5:
                mark = "↓" if a["cost"] < min(have) else ("↑" if a["cost"] > max(have) else "·")
            L.append(f"| {l} | {fci(a)} | " + " | ".join(fmt(x) for x in sc) + f" | {rng} | {mark} |")
        L.append("")
    if ro["verdict"] == "pending":
        L += [f"**Readout: pending** ({len(ro['missing'])} input(s) missing).", ""]
    else:
        L += [f"**Readout: {ro['verdict']}.** Layers {', '.join(map(str, C.FREED_LAYERS))}: below the seeds' minimum on "
              f"both sets at {ro['n_layers_below_min_both']} (≥ 2 = freed); within [min, max] on both sets at "
              f"{sum(r['within_both'] for r in ro['layers'].values())} of 4 (4 = not freed).", ""]
    checks = []
    for m in (arm,) + C.SEEDS:
        for s in SETS:
            j = D.json("c1", m)
            if j:
                c = [v for k, v in j["sets"][s]["conditions"].items() if k.startswith("check_identity")]
                if c:
                    checks.append(abs(c[0]["cost"]))
    if checks:
        L += [f"Numerical check (the unmodified suffix from layer {layers[-1]}, stacked like the conditions): "
              f"max |cost| {max(checks):.1e} bpb over {len(checks)} model × set runs.", ""]
    return L, ro, costs


def section_heads(D, layers):
    L = ["## C-1: head-level mean ablation (descriptive)", ""]
    have = [m for m in C.C1_HEAD_MODELS if D.json("c1_heads", m)]
    if not have:
        return L + ["Pending (no `c1_heads` output yet).", ""], {}
    j0 = D.json("c1_heads", have[0])
    L += [f"Each of the {len(j0['layers'][SETS[0]][str(layers[0])]['heads'])} heads of each attention layer replaced by "
          f"its reference mean, on the first {j0['spec']['n_head_docs']} documents of each set (the budget cut). Per-head "
          "values stay in `analysis_cache/capacity` (R1 isolation); per layer: the head costs' min / median / max, their "
          "sum, and the layer-level cost on the same documents for comparison.", ""]
    hw = []
    for m in have:
        for s in SETS:
            h = [c["ci_halfwidth"] for c in D.json("c1_heads", m)["sets"][s]["conditions"].values()]
            hw.append(f"{m} {SHORT[s]} {np.median(h):.4f} (max {max(h):.4f})")
    L += ["CI half-width of a head cost (median over the 56 heads): " + "; ".join(hw) + ".", ""]
    for s in SETS:
        L += [f"**{s}**", "", "| Layer | Model | min | median | max | sum of heads | layer cost (same docs) |",
              "|---|---|---|---|---|---|---|"]
        for l in layers:
            for m in have:
                r = D.json("c1_heads", m)["layers"][s][str(l)]
                hs = r["heads_sorted"]
                lay = layer_cost_on_head_docs(D, m, s, l)
                L.append(f"| {l} | {m} | {hs[0]:.4f} | {np.median(hs):.4f} | {hs[-1]:.4f} | {r['heads_sum']:.4f} | "
                         f"{fmt(lay)} |")
        L.append("")
    out = {}
    if C.H4 in have and "s0_2.5B_d" in have:
        L += ["**H4 against seed 0, head by head** (shared init and data order; paired documents): Spearman ρ of the "
              "8 head costs, mean over heads of (H4 − s0) with a document-bootstrap CI, heads where H4's cost is lower.",
              "", "| Layer | " + " | ".join(f"{SHORT[s]}: ρ | mean Δ [CI] | lower" for s in SETS) + " |",
              "|---|" + "---|---|---|" * len(SETS)]
        za, zb = D.npz("c1_heads", C.H4), D.npz("c1_heads", "s0_2.5B_d")
        for l in layers:
            row = [str(l)]
            for s in SETS:
                ca = np.array(D.json("c1_heads", C.H4)["layers"][s][str(l)]["heads"])
                cb = np.array(D.json("c1_heads", "s0_2.5B_d")["layers"][s][str(l)]["heads"])
                rho = spearman(ca, cb)
                H = len(ca)
                by = za[f"{s}__bytes"].sum(1)
                da = np.mean([(za[f"{s}__abl_L{l}_h{h}"] - za[f"{s}__intact"]).sum(1) for h in range(H)], 0) / C.LN2
                db = np.mean([(zb[f"{s}__abl_L{l}_h{h}"] - zb[f"{s}__intact"]).sum(1) for h in range(H)], 0) / C.LN2
                ci = boot_ratio(da - db, by, s)
                out[(l, s)] = {"rho": rho, "mean_diff": float((ca - cb).mean()), "ci": ci, "lower": int((ca < cb).sum())}
                row += [f"{rho:.2f}", f"{(ca - cb).mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]", f"{int((ca < cb).sum())}/{H}"]
            L.append("| " + " | ".join(row) + " |")
        L.append("")
    return L, out


def layer_cost_on_head_docs(D, m, s, l):
    z = D.npz("c1", m)
    jh = D.json("c1_heads", m)
    if z is None or jh is None or f"{s}__abl_L{l}" not in z:
        return None
    nd = jh["sets"][s]["n_docs"]
    return float((z[f"{s}__abl_L{l}"][:nd] - z[f"{s}__intact"][:nd]).sum() / C.LN2 / z[f"{s}__bytes"][:nd].sum())


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ===================================================================================== C-2
def section_c2(D, layers):
    L = ["## C-2: attention replaced by a causal average of the values", ""]
    L += ["Per layer, v_proj, the gate and o_proj kept, the attention output replaced by the uniform causal average or "
          "an EMA (half-life 16 / 64 / 256) of the values within the document, repeated over each KV head's 4 query "
          "heads. Averaging share = 1 − best substitution cost / layer ablation cost (ablation from C-1, or from C-2's "
          "own run for s0_10B_d); CI: document bootstrap with the best variant fixed. † = ablation cost < 0.001 bpb "
          "(unstable; still counts).", ""]
    shares = {}
    for m in C.C2_MODELS:
        j = D.json("c2", m)
        shares[m] = {s: {} for s in SETS}
        if j is None:
            L += [f"**{m}**: pending.", ""]
            continue
        z2 = D.npz("c2", m)
        for s in SETS:
            L += [f"**{m}, {s}**", "", "| Layer | uniform | EMA 16 | EMA 64 | EMA 256 | best | ablation | share [CI] |",
                  "|---|---|---|---|---|---|---|---|"]
            for l in layers:
                sub = {v: D.cond("c2", m, s, f"sub_L{l}_{v}")["cost"] for v, _ in C.VARIANTS}
                ab = ablation(D, m, s, l)
                cells = [fmt(sub[v]) for v, _ in C.VARIANTS]
                if ab is None:
                    best = min(sub, key=sub.get)
                    L.append(f"| {l} | " + " | ".join(cells) + f" | {best} | pending | – |")
                    continue
                sh = C.averaging_share(sub, ab["cost"])
                shares[m][s][l] = sh
                za = ablation_arrays(D, m, s, l)
                ci = share_ci(z2, za, s, l, sh["best_variant"])
                sh["ci"] = ci
                L.append(f"| {l} | " + " | ".join(cells) + f" | {sh['best_variant']} | {ab['cost']:.4f}"
                         f"{' †' if sh['unstable'] else ''} | {fmt(sh['share'], 3)} [{fmt(ci[0], 3)}, {fmt(ci[1], 3)}] |")
            L.append("")
    ro = C.c2_readout(shares, layers)
    if ro["pending_layers"] and len(ro["pending_layers"]) == len(layers):
        L += ["**Readout: pending** (needs the shares of s0_2.5B_d and s0_10B_d on both sets).", ""]
    else:
        al = ro["averaging_layers"]
        L += [f"**Readout: averaging layers (share ≥ {C.SHARE_MIN} for s0_2.5B_d and s0_10B_d on both sets): "
              f"{', '.join(map(str, al)) if al else 'none'}.**"
              + (f" Pending layers: {', '.join(map(str, ro['pending_layers']))}." if ro["pending_layers"] else ""), ""]
    return L, ro, shares


def share_ci(z2, za, s, l, best):
    if z2 is None or za is None:
        return [None, None]
    by = z2[f"{s}__bytes"].sum(1)
    assert np.array_equal(za[f"{s}__bytes"].sum(1), by)
    sub = (z2[f"{s}__sub_L{l}_{best}"] - z2[f"{s}__intact"]).sum(1)
    ab = (za[f"{s}__abl_L{l}"] - za[f"{s}__intact"]).sum(1)
    idx = C.boot_index(len(by), s)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 1 - sub[idx].sum(1) / ab[idx].sum(1)
    return [float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))]


# ===================================================================================== outcome, figures
def section_outcome(c1, c2, h6):
    L = ["## Use of the outcome (amendment, next-round options)", ""]
    v = c1["verdict"]
    if v == "pending" or (c2["pending_layers"] and not c2["averaging_layers"]):
        L += [f"Pending (C-1: {v}; C-2 averaging layers so far: {c2['averaging_layers'] or 'none'}"
              f"{', pending layers ' + ', '.join(map(str, c2['pending_layers'])) if c2['pending_layers'] else ''}).", ""]
    else:
        n_avg = len(c2["averaging_layers"])
        if v == "freed" and n_avg >= 1:
            L += ["C-1 **freed** and ≥ 1 averaging layer: propose an iso-parameter swap (the register in, the averaging "
                  "layer's attention out, the saved parameters into the MLPs).", ""]
        elif v == "not freed" and n_avg == 0:
            L += ["C-1 **not freed** and no averaging layer: close the register line at this scale.", ""]
        elif v == "mixed":
            L += ["C-1 **mixed**: reported; the planner decides with H6.", ""]
        else:
            L += [f"C-1 **{v}** with {n_avg} averaging layer(s): this combination has no pre-registered consequence; "
                  "the planner decides.", ""]
    L += [f"H6 add-on (C-1 layer level with H6 in H4's place, after H6's post-run jobs): "
          f"{h6['verdict'] if h6 else 'pending'}.", ""]
    return L


def figures(D, layers, costs, shares, out):
    plt = FS.plt
    FS.apply()
    files = []
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for i, s in enumerate(SETS):
        a = ax[i]
        sc = [[costs[m][s].get(l) for m in C.SEEDS] for l in layers]
        ok = [j for j, r in enumerate(sc) if all(x is not None for x in r)]
        if ok:
            xs = [layers[j] for j in ok]
            a.fill_between(xs, [min(sc[j]) for j in ok], [max(sc[j]) for j in ok], color=FS.NEUTRAL, alpha=0.25, lw=0,
                           label="seeds: range")
        for m in C.SEEDS:
            pts = [(l, costs[m][s][l]) for l in layers if costs[m][s].get(l) is not None]
            if pts:
                a.plot(*zip(*pts), ls="none", marker=".", color=FS.NEUTRAL, label="seeds" if m == C.SEEDS[0] else None)
        for k, arm in enumerate((C.H4, C.H6)):
            pts = [(l, D.cond("c1", arm, s, f"abl_L{l}")) for l in layers]
            pts = [(l, c) for l, c in pts if c]
            if pts:
                x = np.array([p[0] for p in pts]) + 0.3 * k
                y = np.array([p[1]["cost"] for p in pts])
                lo, hi = np.array([p[1]["ci95"][0] for p in pts]), np.array([p[1]["ci95"][1] for p in pts])
                a.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], marker="o", capsize=2,
                           color=FS.SERIES[k], label=NAME[arm])
        a.set_yscale("symlog", linthresh=1e-3)
        a.set_xticks(layers), a.set_xlabel("attention layer"), a.set_title(f"C-1 layer ablation cost, {SHORT[s]}")
        if i == 0:
            a.set_ylabel("cost (bpb)")
        if a.get_legend_handles_labels()[0]:
            a.legend()
    fig.tight_layout()
    files.append(out / "capacity_c1.png")
    fig.savefig(files[-1], dpi=130), plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    floor, ceil = -1.0, 1.25
    for i, s in enumerate(SETS):
        a = ax[i]
        for k, m in enumerate(C.C2_MODELS):
            pts = [(l, shares.get(m, {}).get(s, {}).get(l)) for l in layers]
            pts = [(l, p) for l, p in pts if p is not None and not np.isnan(p["share"])]
            if not pts:
                continue
            x = np.array([p[0] for p in pts]) + 0.25 * (k - 1)
            y = np.array([min(max(p[1]["share"], floor), ceil) for p in pts])
            a.plot(x, y, color=FS.SERIES[k], lw=1.0, label=m)
            for xx, yy, p in zip(x, y, pts):
                sh = p[1]["share"]
                a.plot([xx], [yy], marker="v" if sh < floor else ("^" if sh > ceil else "o"), color=FS.SERIES[k],
                       mfc="none" if p[1]["unstable"] else FS.SERIES[k])
        a.axhline(C.SHARE_MIN, color=FS.INK2, lw=0.8, ls="--")
        a.set_ylim(floor - 0.05, ceil + 0.05)
        a.set_xticks(layers), a.set_xlabel("attention layer"), a.set_title(f"C-2 averaging share, {SHORT[s]}")
        if i == 0:
            a.set_ylabel("1 − best substitution / ablation")
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
    fig.text(0.01, 0.01, f"hollow: ablation cost < 0.001 (unstable); ▼ / ▲: share below {floor:g} / above {ceil:g} "
             f"(clipped); dashed: {C.SHARE_MIN}",
             fontsize=7, color=FS.MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    files.append(out / "capacity_c2.png")
    fig.savefig(files[-1], dpi=130), plt.close(fig)
    return files


# ===================================================================================== main
def build(cache, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    D = Data(cache)
    layers = layers_of(D)
    pending = [(st, m) for st, m in PLAN if D.json(st, m) is None]
    L = ["# Capacity checks C-1 and C-2", "",
         "Rules: `docs/prereg/A_track.md`, amendment of 2026-12-05 20:51 (committed before running). Code: "
         "`src/tcelm/analysis/capacity.py` (stages), `scripts/capacity_report.py` (this report).", ""]
    spec = next((D.json(st, m)["spec"] for st, m in PLAN + ADDON if D.json(st, m)), None)
    if spec:
        L += [f"Documents: the first {spec['n_docs']} documents of each set (head level: the first "
              f"{spec['n_head_docs']}), truncated at {spec['max_len']} tokens (S-c's window, bytes and bins); reference "
              f"means from documents {spec['ref_docs'][0]}–{spec['ref_docs'][1] - 1}; {spec['n_boot']} paired "
              "document-bootstrap resamples.", ""]
    hw = []
    for st, m in PLAN:
        j = D.json(st, m)
        if j and st != "c1_heads":
            for s in SETS:
                h = [c["ci_halfwidth"] for k, c in j["sets"][s]["conditions"].items() if not k.startswith("check")]
                hw.append(np.median(h))
    if hw:
        L += [f"CI half-width of a layer-level cost (C-1 ablation, C-2 substitution): median {np.median(hw):.4f} bpb "
              f"over {len(hw)} model × set × stage runs.", ""]
    if pending:
        L += ["**Pending outputs:**", ""] + [f"- `{st}` {m}: `{cmd(st, m)}`" for st, m in pending] + [""]
    c1_lines, c1, costs = section_c1(D, layers)
    L += c1_lines
    hl, _ = section_heads(D, layers)
    L += hl
    c2_lines, c2, shares = section_c2(D, layers)
    L += c2_lines
    h6 = None
    if D.json("c1", C.H6):
        h6_lines, h6, _ = section_c1(D, layers, arm=C.H6, title="C-1 add-on: H6 against the baseline seeds")
        L += h6_lines
    L += section_outcome(c1, c2, h6)
    files = figures(D, layers, costs, shares, out)
    L += ["Figures: " + ", ".join(f"`{p.name}`" for p in files), ""]
    (out / "capacity_checks.md").write_text("\n".join(L))
    return {"pending": pending, "c1": c1["verdict"], "c2": c2["averaging_layers"], "files": files}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default=str(C.ROOT))
    ap.add_argument("--out", default="reports/a_track")
    a = ap.parse_args(argv)
    r = build(a.cache, a.out)
    print(f"C-1: {r['c1']}; C-2 averaging layers: {r['c2'] or 'none'}; {len(r['pending'])} pending output(s)")
    for st, m in r["pending"]:
        print("  pending:", cmd(st, m))


if __name__ == "__main__":
    main()
