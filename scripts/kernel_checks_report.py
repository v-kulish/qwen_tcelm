"""Kernel checks report builder (docs/prereg/kernel_checks.md): applies the pre-registered K-1 / K-1b rules to the stage
outputs in analysis_cache/kernel/, summarizes K-2 (and K-3 when present), writes reports/kernel_checks_metrics.json and
reports/figures/kernel_*.png, and prints the markdown tables used in reports/kernel_checks.md.

  .venv/bin/python scripts/kernel_checks_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("analysis_cache/kernel")
SEEDS = [f"s{i}_2.5B_d" for i in range(5)]
SEED0 = ["s0_2.5B_d", "s0_10B_d"]
DEC = [20, 24, 28]
HZ = [1, 2, 4, 8, 16]
RES_K = [1, 4, 8, 16]
INK = {"text": "#1f2328", "muted": "#59636e", "grid": "#d8dee4"}
SERIES = ["#2f6fdf", "#d4632a", "#2e9e6a", "#8a55c8", "#c23d6b"]  # fixed order


def load_k1() -> dict:
    out = {}
    for f in sorted(ROOT.glob("*/k1_L*.json")):
        r = json.loads(f.read_text())
        out.setdefault(r["model"], {})[r["layer"]] = r
    return out


def inc(k1, model, layer, target, key):
    return k1[model][layer]["final"]["increments"][target][key]


def k1_verdicts(k1: dict) -> dict:
    need = [(m, l) for m in SEED0 for l in DEC] + [(m, l) for m in SEEDS for l in (24, 28)]
    missing = [f"{m}@L{l}" for m, l in need if l not in k1.get(m, {})]
    if missing:
        return {"complete": False, "missing": missing}
    shuffle_fail = [f"{m}@L{l}" for m in k1 for l in k1[m] if not k1[m][l]["shuffle_ok"]]
    shallow_rows = {f"{m}@L{l}": (inc(k1, m, l, "raw4", "d_ker"), inc(k1, m, l, "raw8", "d_ker")) for m, l in need}
    shallow = all(a <= 0.005 and b <= 0.005 for a, b in shallow_rows.values())
    tested = {20: ["s0_2.5B_d"], 24: SEEDS, 28: SEEDS}
    nonlin_by_layer = {}
    for L, ms in tested.items():
        nonlin_by_layer[L] = all(inc(k1, m, L, "raw4", "d_ker") >= 0.01
                                 and inc(k1, m, L, "raw4", "d_ker") >= 3 * inc(k1, m, L, "raw4", "d_lin") for m in ms)
    nonlin = any(nonlin_by_layer.values())
    k1v = "nonlinear lookahead" if nonlin else ("shallow, confirmed" if shallow else "inconclusive")
    adds_by = {f"L{L}/k{k}": all(inc(k1, m, L, f"raw{k}", "G") >= 0.01 for m in SEEDS) for L in (24, 28) for k in (4, 8, 16)}
    k1b = "kernel history adds" if any(adds_by.values()) else "no kernel history gain (H4's redundancy reading holds)"
    failing = {k: v for k, v in shallow_rows.items() if not (v[0] <= 0.005 and v[1] <= 0.005)}
    return {"complete": True, "shuffle_fail": shuffle_fail, "k1": k1v, "k1b": k1b, "shallow_rows": shallow_rows,
            "shallow_failing": failing, "nonlinear_by_layer": nonlin_by_layer, "k1b_by": adds_by,
            "not_converged": [f"{m}@L{l}" for m in k1 for l in k1[m] if not k1[m][l]["check"]["converged"]]}


def k1_tables(k1: dict) -> str:
    order = [m for m in SEED0 + SEEDS[1:] + ["s0_init"] if m in k1]
    lines = ["| Model | Layer | σ | D | Δ_lin(1) | Δ_ker(1) | Δ_lin(4) | Δ_ker(4) | Δ_lin(8) | Δ_ker(8) | Δ_ker(16) | "
             "G(4) | G(8) | G(16) | shuffled max | D-change |", "|" + "---|" * 16]
    for m in order:
        for l in sorted(k1[m]):
            r = k1[m][l]
            f = lambda t, k: f"{inc(k1, m, l, t, k):+.4f}"
            sh = max(r["shuffle_control"].values())
            lines.append(f"| {m} | {l} | ×{r['sigma_mult']:g} | {r['final']['D']} | {f('raw1', 'd_lin')} | "
                         f"{f('raw1', 'd_ker')} | {f('raw4', 'd_lin')} | {f('raw4', 'd_ker')} | {f('raw8', 'd_lin')} | "
                         f"{f('raw8', 'd_ker')} | {f('raw16', 'd_ker')} | {f('raw4', 'G')} | {f('raw8', 'G')} | "
                         f"{f('raw16', 'G')} | {sh:+.4f} | {r['check']['max_change']:.4f} |")
    lines += ["", "Block (R2-A) and residual (A1) targets:", "",
              "| Model | Layer | block Δ_lin | block Δ_ker | block G | res Δ_lin(1) | res Δ_ker(1) | res Δ_lin(4) | "
              "res Δ_ker(4) | res Δ_lin(8) | res Δ_ker(8) | Δ_lin(4), γ grid (γ) |", "|" + "---|" * 12]
    for m in order:
        for l in sorted(k1[m]):
            g = k1[m][l]["linear_gamma_grid"]["raw4"]
            f = lambda t, k: f"{inc(k1, m, l, t, k):+.4f}"
            lines.append(f"| {m} | {l} | {f('block', 'd_lin')} | {f('block', 'd_ker')} | {f('block', 'G')} | "
                         f"{f('res1', 'd_lin')} | {f('res1', 'd_ker')} | {f('res4', 'd_lin')} | {f('res4', 'd_ker')} | "
                         f"{f('res8', 'd_lin')} | {f('res8', 'd_ker')} | {g['d_lin']:+.4f} ({g['gamma']}) |")
    return "\n".join(lines)


def k1_figure(k1: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, k in zip(axes, (1, 4, 8)):
        for i, m in enumerate(SEED0):
            if m not in k1:
                continue
            ls = sorted(k1[m])
            for key, style in (("d_lin", "--"), ("d_ker", "-")):
                ax.plot(ls, [inc(k1, m, l, f"raw{k}", key) for l in ls], style, color=SERIES[i], lw=2,
                        marker="o", ms=4, label=f"{m} {'kernel' if key == 'd_ker' else 'linear'}")
        for L in (24, 28):
            v = [inc(k1, m, L, f"raw{k}", "d_ker") for m in SEEDS if m in k1 and L in k1[m]]
            if len(v) > 1:
                ax.plot([L, L], [min(v), max(v)], color=INK["muted"], lw=6, alpha=0.35, solid_capstyle="round")
        ax.axhline(0.005, color=INK["muted"], lw=1, ls=":")
        ax.axhline(0.0, color=INK["grid"], lw=1)
        ax.set_title(f"target z(t+{k})", color=INK["text"], fontsize=10)
        ax.set_xlabel("layer", color=INK["muted"])
        ax.set_xticks([12, 16, 20, 24, 28])
        ax.grid(axis="y", color=INK["grid"], lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("test R² increment", color=INK["muted"])
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("K-1: state increment over the running summary (dashed linear, solid kernel; grey bar = kernel, "
                 "5-seed range; dotted = 0.005; y-scales differ)", fontsize=9, color=INK["muted"])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def k2_tables(k2: dict, ex: dict | None = None) -> tuple[str, dict]:
    lines = ["| Layer | part | floor BW² | T4 / floor | held-out / floor | OOD / floor | T4 mean share | "
             "held-out mean share |", "|" + "---|" * 8]
    depart = {}
    for part in ("full", "slow", "fast"):
        for c in ("t4", "heldout"):
            first = None
            for l in sorted(k2["layers"], key=int):
                if k2["layers"][l]["parts"][part][c]["ratio_to_floor"] > 3:
                    first = int(l)
                    break
            depart[f"{part}/{c}"] = first
    for l in sorted(k2["layers"], key=int):
        for part in ("full", "slow", "fast"):
            e = k2["layers"][l]["parts"][part]
            lines.append(f"| {l} | {part} | {e['floor']['bw2']:.4g} | {e['t4']['ratio_to_floor']:.2f} | "
                         f"{e['heldout']['ratio_to_floor']:.2f} | {e['ood']['ratio_to_floor']:.2f} | "
                         f"{e['t4']['mean_share']:.2f} | {e['heldout']['mean_share']:.2f} |")
    if ex:
        ci = lambda v, d=3: f"[{v[0]:+.{d}f}, {v[1]:+.{d}f}]"
        lines += ["", "Excess over the split-half floor, BW²(gold, X) − floor, within each bootstrap replicate "
                  "(amendment 2; percentile 95% CI; share = replicates with excess ≤ 0):", "",
                  "| Layer | part | T4 excess CI | T4 share ≤ 0 | held-out excess CI | held-out share ≤ 0 | "
                  "OOD ratio CI |", "|" + "---|" * 7]
        for l in sorted(ex["layers"], key=int):
            for part in ("full", "slow", "fast"):
                e = ex["layers"][l][part]
                lines.append(f"| {l} | {part} | {ci(e['t4']['excess_ci'])} | {e['t4']['share_excess_le0']:.2f} | "
                             f"{ci(e['heldout']['excess_ci'])} | {e['heldout']['share_excess_le0']:.2f} | "
                             f"[{e['ood']['ratio_ci'][0]:.2f}, {e['ood']['ratio_ci'][1]:.2f}] |")
    return "\n".join(lines), depart


def k2_figure(k2: dict, path: Path, ex: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    ls = sorted(k2["layers"], key=int)
    x = [int(l) for l in ls]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, part in zip(axes, ("full", "slow", "fast")):
        for i, (c, lab) in enumerate((("t4", "T4 (own samples)"), ("heldout", "held-out generator"),
                                      ("ood", "gold OOD"))):
            y = [k2["layers"][l]["parts"][part][c]["ratio_to_floor"] for l in ls]
            ax.plot(x, y, color=SERIES[i], lw=2, marker="o", ms=4, label=lab)
            if ex:
                # the within-replicate ratio is pulled toward 1 by the duplicate bias; the excess CI is not
                fl = [k2["layers"][l]["parts"][part]["floor"]["bw2"] for l in ls]
                lo = [1 + ex["layers"][l][part][c]["excess_ci"][0] / f for l, f in zip(ls, fl)]
                hi = [1 + ex["layers"][l][part][c]["excess_ci"][1] / f for l, f in zip(ls, fl)]
                ax.fill_between(x, lo, hi, color=SERIES[i], alpha=0.18, lw=0)
        ax.axhline(3, color=INK["muted"], lw=1, ls=":")
        ax.axhline(1, color=INK["grid"], lw=1)
        ax.set_yscale("log")
        ax.set_yticks([0.8, 1, 1.5, 2, 3, 4, 5])
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(x)
        ax.set_title(f"{part} part", color=INK["text"], fontsize=10)
        ax.set_xlabel("layer", color=INK["muted"])
        ax.grid(axis="y", color=INK["grid"], lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("BW² vs gold / split-half floor", color=INK["muted"])
    axes[-1].legend(fontsize=8, frameon=False)
    fig.suptitle("K-2: departure from human text (s0_10B_d states, whitened PCA-256; dotted = 3 × floor; "
                 "bands = 1 + bootstrap 95% CI of the excess over the floor / floor)",
                 fontsize=9, color=INK["muted"])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


ATTN_INTO = [4, 8, 12, 16, 20, 24, 28]  # [GDN, GDN, GDN, GatedAttn] x 7: the step into these layers is a GatedAttn block


def k3_tables(dep: dict | None, tr: dict | None) -> str:
    out = []
    if dep:
        ms = [m for m in ("s0_2.5B_d", "s0_10B_d") if m in dep]
        out += ["| step | block | " + " | ".join(f"{m} BW² | {m} mean share | {m} floor (into)" for m in ms) + " |",
                "|" + "---|" * (2 + 3 * len(ms))]
        for l in range(28):
            row = [f"{l}→{l + 1}", "attn" if l + 1 in ATTN_INTO else "GDN"]
            for m in ms:
                a = dep[m]["adjacent"][f"{l}-{l + 1}"]
                row += [f"{a['bw2']:.2f}", f"{a['mean_share']:.2f}", f"{dep[m]['floor'][str(l + 1)]['bw2']:.2f}"]
            out.append("| " + " | ".join(row) + " |")
    if tr:
        out += ["", "| group | layer | pair | BW² | mean term | Bures term | mean share | floors (each model) |",
                "|" + "---|" * 8]
        for g in ("trunk", "decayed"):
            for l, e in tr.get(g, {}).items():
                fl = ", ".join(f"{m.replace('s0_', '')} {v['bw2']:.2f}" for m, v in e["floor"].items())
                for k, v in e.items():
                    if k == "floor":
                        continue
                    a, b = (x.replace("s0_", "") for x in k.split("|"))
                    out.append(f"| {g} | {l} | {a} → {b} | {v['bw2']:.2f} | {v['mean']:.2f} | {v['bures']:.2f} | "
                               f"{v['mean_share']:.2f} | {fl} |")
    return "\n".join(out)


def k3_figure(dep: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    x = list(range(1, 29))
    for ax in axes:
        for L in ATTN_INTO:
            ax.axvspan(L - 0.5, L + 0.5, color=INK["grid"], alpha=0.5, lw=0)
    for i, m in enumerate(("s0_2.5B_d", "s0_10B_d")):
        if m not in dep:
            continue
        adj = [dep[m]["adjacent"][f"{l - 1}-{l}"] for l in x]
        axes[0].plot(x, [a["bw2"] for a in adj], color=SERIES[i], lw=2, marker="o", ms=3.5, label=f"{m} adjacent")
        axes[0].plot(x, [dep[m]["floor"][str(l)]["bw2"] for l in x], color=SERIES[i], lw=1, ls="--",
                     label=f"{m} split-half floor")
        axes[1].plot(x, [a["mean_share"] for a in adj], color=SERIES[i], lw=2, marker="o", ms=3.5, label=m)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("BW² (layer l−1 → l)", color=INK["muted"])
    axes[1].set_ylabel("mean term / BW²", color=INK["muted"])
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("into layer l (grey = GatedAttn block)", color=INK["muted"])
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28])
        ax.grid(axis="y", color=INK["grid"], lw=0.6)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    axes[1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("K-3: BW² between adjacent layers (RMS-normalized states, raw 1,024-d basis, probe_id)",
                 fontsize=9, color=INK["muted"])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    figs = Path("reports/figures")
    figs.mkdir(parents=True, exist_ok=True)
    metrics = {}
    k1 = load_k1()
    if k1:
        v = k1_verdicts(k1)
        metrics["k1"] = {"verdicts": v, "runs": {m: {str(l): {key: r[key] for key in
                                                              ("sigma_med", "sigma_mult", "final", "check",
                                                               "shuffle_control", "shuffle_ok", "linear_gamma_grid")}
                                                         for l, r in ls.items()} for m, ls in k1.items()}}
        for m in metrics["k1"]["runs"].values():
            for r in m.values():
                r["check"] = {k: r["check"][k] for k in ("max_change", "converged")}
        print(json.dumps({k: v[k] for k in v if k not in ("shallow_rows",)}, indent=1))
        print(k1_tables(k1))
        k1_figure(k1, figs / "kernel_k1_increments.png")
    k2p = ROOT / "k2" / "k2.json"
    if k2p.exists():
        k2 = json.loads(k2p.read_text())
        exp_ = ROOT / "k2" / "k2_excess.json"
        ex = json.loads(exp_.read_text()) if exp_.exists() else None
        tab, depart = k2_tables(k2, ex)
        metrics["k2"] = {"departure_layer_3x_floor": depart, "layers": k2["layers"], "design": k2["design"]}
        if ex:
            metrics["k2"]["excess_amendment2"] = ex["layers"]
            metrics["k2"]["excess_draws_match_k2_ci"] = all(
                np.allclose(ex["layers"][l][part][c]["bw2_ci"], k2["layers"][l]["parts"][part][c]["ci"]["bw2"],
                            rtol=1e-9, atol=1e-9)
                for l in ex["layers"] for part in ("full", "slow", "fast") for c in ("t4", "heldout", "ood"))
            print("excess draws match k2 CIs:", metrics["k2"]["excess_draws_match_k2_ci"])
        print(tab)
        print(json.dumps(depart))
        k2_figure(k2, figs / "kernel_k2_bw_ratio.png", ex)
    k3 = {}
    for f in ("k3_depth.json", "k3_train.json"):
        if (ROOT / f).exists():
            metrics[f[:-5]] = k3[f[:-5]] = json.loads((ROOT / f).read_text())
    if k3:
        print(k3_tables(k3.get("k3_depth"), k3.get("k3_train")))
        if "k3_depth" in k3:
            k3_figure(k3["k3_depth"], figs / "kernel_k3_depth.png")
    Path("reports/kernel_checks_metrics.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    sys.exit(main())
