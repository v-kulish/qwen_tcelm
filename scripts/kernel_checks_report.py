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


# ===================================================================================== amendment 3
K1P_SEEDS = [f"s{i}_2.5B_d" for i in range(5)]
FAMS = ("rff", "mlp")


def load_k1p() -> dict:
    out = {}
    for f in sorted(ROOT.glob("*/k1p_L*.json")):
        r = json.loads(f.read_text())
        out.setdefault(r["model"], {})[r["layer"]] = r
    return out


def k1p_verdict(kp: dict) -> dict:
    """Amendment 3 rule (k = 4, 8 = res4, res8; decision layers 20 / 24 / 28)."""
    need = [(m, l) for m in SEED0 for l in DEC] + [(m, l) for m in K1P_SEEDS for l in (24, 28)]
    missing = [f"{m}@L{l}" for m, l in need if l not in kp.get(m, {})]
    if missing:
        return {"complete": False, "missing": missing}
    inc = lambda m, l, t, f: kp[m][l]["increments"][t][f"d_{f}"]
    shallow_fail = {}
    for m, l in sorted(set(need)):
        for t in ("res4", "res8"):
            for f in FAMS:
                v, lin = inc(m, l, t, f), inc(m, l, t, "lin")
                if not (v <= 0.005 and v <= 1.5 * lin):
                    shallow_fail[f"{m}@L{l}/{t}/{f}"] = {"inc": v, "d_lin": lin, "bound": min(0.005, 1.5 * lin)}
    tested = {20: ["s0_2.5B_d"], 24: K1P_SEEDS, 28: K1P_SEEDS}
    look = {f"L{L}/{t}/{f}": all(inc(m, L, t, f) >= 0.005 and inc(m, L, t, f) >= 3 * inc(m, L, t, "lin") for m in ms)
            for L, ms in tested.items() for t in ("res4", "res8") for f in FAMS}
    v = ("nonlinear lookahead" if any(look.values()) else
         "shallow, confirmed for nonlinear readouts" if not shallow_fail else "inconclusive")
    shuffle_fail = [f"{m}@L{l}" for m in kp for l in kp[m] if not kp[m][l]["shuffle_ok"]]
    noise = {}
    for L in (24, 28):
        for t in ("res1", "res4", "res8", "block"):
            for f in ("lin",) + FAMS:
                vals = [inc(m, L, t, f) for m in K1P_SEEDS]
                noise[f"L{L}/{t}/{f}"] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                                          "min": min(vals), "max": max(vals)}
    spread = {}
    for m in kp:
        for l in kp[m]:
            for t in ("res4", "res8"):
                rs = kp[m][l]["mlp"]["restarts"][t]
                spread[f"{m}@L{l}/{t}"] = {k: max(q["test_r2"] for q in v) - min(q["test_r2"] for q in v)
                                           for k, v in rs.items()}
    return {"complete": True, "verdict": v, "shuffle_fail": shuffle_fail, "shallow_failing": shallow_fail,
            "lookahead_by": look, "seed_noise": noise, "mlp_restart_range": spread}


def k1p_tables(kp: dict) -> str:
    order = [m for m in SEED0 + K1P_SEEDS[1:] + ["s0_init"] if m in kp]
    L = ["| Model | Layer | γ_lin (4 / 8) | γ_ker (4 / 8) | Δ_lin(4) | Δ_rff(4) | Δ_mlp(4) | Δ_lin(8) | Δ_rff(8) | "
         "Δ_mlp(8) | Δ_lin(1) | Δ_rff(1) | Δ_mlp(1) | block lin / rff / mlp | shuffled max rff / mlp |", "|" + "---|" * 15]
    for m in order:
        for l in sorted(kp[m]):
            r = kp[m][l]
            i = r["increments"]
            gl, gk = r["linear"]["gamma"], r["rff"]["gamma"]
            f = lambda t, k: f"{i[t][k]:+.4f}"
            sc = r["shuffle_control"]
            L.append(f"| {m} | {l} | {gl['res4']} / {gl['res8']} | {gk['res4']} / {gk['res8']} | {f('res4', 'd_lin')} | "
                     f"{f('res4', 'd_rff')} | {f('res4', 'd_mlp')} | {f('res8', 'd_lin')} | {f('res8', 'd_rff')} | "
                     f"{f('res8', 'd_mlp')} | {f('res1', 'd_lin')} | {f('res1', 'd_rff')} | {f('res1', 'd_mlp')} | "
                     f"{f('block', 'd_lin')} / {f('block', 'd_rff')} / {f('block', 'd_mlp')} | "
                     f"{max(sc['rff'].values()):+.4f} / {max(sc['mlp'].values()):+.4f} |")
    L += ["", "Absolute test R² of the readouts (history-only / full), residual targets:", "",
          "| Model | Layer | target | ridge m / [z; m] | RFF μφ / [φ; μφ] | MLP m / [z; m] |", "|" + "---|" * 6]
    for m in order:
        for l in sorted(kp[m]):
            r = kp[m][l]
            for t in ("res4", "res8"):
                a, b_, c = r["linear"]["r2"][t], r["rff"]["r2"][t], r["mlp"]["r2"][t]
                L.append(f"| {m} | {l} | {t} | {a['m']:.4f} / {a['zm']:.4f} | {b_['mphi']:.4f} / {b_['phimphi']:.4f} | "
                         f"{c['m']:.4f} / {c['zm']:.4f} |")
    return "\n".join(L)


def load_k1p_lin() -> dict:
    """Amendment 4: K-1''s linear pass at every gamma (k1p_lin_L<l>.json)."""
    out = {}
    for f in sorted(ROOT.glob("*/k1p_lin_L*.json")):
        r = json.loads(f.read_text())
        out.setdefault(r["model"], {})[r["layer"]] = r
    return out


def k1p_matched(kp: dict, kl: dict) -> dict:
    """Amendment 4 (post hoc, descriptive): each nonlinear increment against Delta_lin at the same gamma (the RFF at
    gamma_ker, the MLP at gamma_lin), with the rule's bounds read at matched gamma. The verdict stays the rule's."""
    rows, same, fails = [], [], {}
    for m in kp:
        for l in sorted(kp[m]):
            if l not in kl.get(m, {}):
                continue
            r, bg = kp[m][l], kl[m][l]["by_gamma_test"]
            dl = lambda g, t: bg[str(g)][t]["zm"] - bg[str(g)][t]["m"]
            for t in ("res4", "res8"):
                gl, gk = r["linear"]["gamma"][t], r["rff"]["gamma"][t]
                same.append(abs(dl(gl, t) - r["increments"][t]["d_lin"]))
                row = {"model": m, "layer": l, "target": t, "gamma_lin": gl, "gamma_ker": gk,
                       "d_lin_at_gamma_lin": dl(gl, t), "d_lin_at_gamma_ker": dl(gk, t),
                       "d_rff": r["increments"][t]["d_rff"], "d_mlp": r["increments"][t]["d_mlp"],
                       "d_lin_by_gamma": {g: dl(g, t) for g in bg}}
                if m != "s0_init":
                    for f, ref in (("rff", row["d_lin_at_gamma_ker"]), ("mlp", row["d_lin_at_gamma_lin"])):
                        v = row[f"d_{f}"]
                        if not (v <= 0.005 and v <= 1.5 * ref):
                            fails[f"{m}@L{l}/{t}/{f}"] = {"inc": v, "d_lin_matched": ref, "bound": min(0.005, 1.5 * ref)}
                rows.append(row)
    return {"rows": rows, "max_abs_diff_vs_k1p_d_lin": max(same) if same else None,
            "shallow_bounds_failing_at_matched_gamma": fails}


def k1p_matched_table(M: dict) -> str:
    L = ["| Model | Layer | target | γ_lin / γ_ker | Δ_lin at γ_lin | Δ_lin at γ_ker | Δ_rff (at γ_ker) | Δ_mlp (at γ_lin) | "
         "Δ_lin at γ = 0.5 / 0.8 / 0.9 / 0.95 |", "|" + "---|" * 9]
    for r in M["rows"]:
        g = r["d_lin_by_gamma"]
        L.append(f"| {r['model']} | {r['layer']} | {r['target']} | {r['gamma_lin']} / {r['gamma_ker']} | "
                 f"{r['d_lin_at_gamma_lin']:+.5f} | {r['d_lin_at_gamma_ker']:+.5f} | {r['d_rff']:+.5f} | {r['d_mlp']:+.5f} | "
                 + " / ".join(f"{g[k]:+.5f}" for k in ("0.5", "0.8", "0.9", "0.95")) + " |")
    return "\n".join(L)


def k1p_figure(kp: dict, path: Path, kl: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kl = kl or {}

    def val(m, L, t, fam):
        if fam != "lin_ker":
            return kp[m][L]["increments"][t][f"d_{fam}"]
        if L not in kl.get(m, {}):
            return None
        g = kl[m][L]["by_gamma_test"][str(kp[m][L]["rff"]["gamma"][t])][t]
        return g["zm"] - g["m"]

    fams = [("lin", "linear ridge", 0, "o"), ("rff", "RFF (kernel)", 1, "o"), ("mlp", "MLP", 2, "o")]
    off = {"lin": -0.6, "rff": 0.0, "mlp": 0.6}
    if kl:
        fams.insert(1, ("lin_ker", "linear at the RFF's γ (amd. 4)", 0, "o"))
        off = {"lin": -0.75, "lin_ker": -0.25, "rff": 0.25, "mlp": 0.75}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, t in zip(axes, ("res1", "res4", "res8")):
        for fam, lab, ci, mk in fams:
            xs, ys, lo, hi = [], [], [], []
            for L in (20, 24, 28):
                ms = ["s0_2.5B_d"] if L == 20 else K1P_SEEDS
                v = [val(m, L, t, fam) for m in ms if m in kp and L in kp[m]]
                v = [x for x in v if x is not None]
                if v:
                    xs.append(L + off[fam])
                    ys.append(float(np.mean(v)))
                    lo.append(min(v))
                    hi.append(max(v))
            hollow = fam == "lin_ker"
            ax.errorbar(xs, ys, yerr=[np.subtract(ys, lo), np.subtract(hi, ys)], fmt=mk, color=SERIES[ci], ms=5,
                        capsize=3, lw=1.5, label=lab, mfc="white" if hollow else SERIES[ci], mew=1.5)
        if t != "res1":
            ax.axhline(0.005, color=INK["muted"], lw=1, ls=":")
        ax.axhline(0, color=INK["grid"], lw=1)
        ax.set_xticks([20, 24, 28])
        ax.set_title(f"residual target e(t+{t[3:]})", color=INK["text"], fontsize=10)
        ax.set_xlabel("layer (2.5B: seed 0 at 20; 5-seed mean and range at 24, 28)", color=INK["muted"], fontsize=8)
        ax.grid(axis="y", color=INK["grid"], lw=0.6)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("test R² increment of the state", color=INK["muted"])
    axes[1].legend(fontsize=7, frameon=False)
    fig.suptitle("K-1′: increment of z_t over the history, in A1's setting (γ on N7's grid; dotted = 0.005)",
                 fontsize=9, color=INK["muted"])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def depth_profiles() -> dict:
    """Every K-3 depth profile: k3_depth.json (s0_2.5B_d, s0_10B_d) and amendment 3's k3_depth_<model>.json."""
    out = {}
    if (ROOT / "k3_depth.json").exists():
        d = json.loads((ROOT / "k3_depth.json").read_text())
        for m in ("s0_2.5B_d", "s0_10B_d"):
            if m in d:
                e = dict(d[m])
                e["mean_norm_share"] = {l: max(0.0, 1 - v / 1024) ** 0.5 for l, v in e["trace_cov"].items()}
                out[m] = e
    for f in sorted(ROOT.glob("k3_depth_*.json")):
        e = json.loads(f.read_text())
        out[e["model"]] = e
    return out


MID = list(range(13, 27))  # steps into layers 13..26


def fingerprint_summary(P: dict) -> dict:
    res = {"final_step": {}, "exceed_2p5B": {}, "diff_1B": {}}
    for m, e in P.items():
        a = e["adjacent"]["27-28"]
        mid = float(np.median([e["adjacent"][f"{l - 1}-{l}"]["bw2"] for l in MID]))
        res["final_step"][m] = {"bw2": a["bw2"], "mean": a["mean"], "bures": a["bures"], "mean_share": a["mean_share"],
                                "ratio_to_mid_median": a["bw2"] / mid, "mid_median": mid,
                                "norm_share_L28": e["mean_norm_share"]["28"]}
    seeds = [m for m in K1P_SEEDS if m in P]
    if len(seeds) == 5:
        for arm in ("a1_h4_2.5B_d", "a2_h6_2.5B_d"):
            if arm not in P:
                continue
            ex = []
            for l in range(1, 29):
                k = f"{l - 1}-{l}"
                for key in ("bw2", "mean_share"):
                    band = [P[s]["adjacent"][k][key] for s in seeds]
                    v = P[arm]["adjacent"][k][key]
                    if v < min(band) or v > max(band):
                        ex.append({"step": k, "measure": key, "arm": v, "band": [min(band), max(band)]})
            res["exceed_2p5B"][arm] = ex
    if "s0_1.0B_s" in P:
        base = P["s0_1.0B_s"]
        for arm in ("hs_s1_1.0B_s", "hs_s2_1.0B_s"):
            if arm not in P:
                continue
            rows = []
            for l in range(1, 29):
                k = f"{l - 1}-{l}"
                d = P[arm]["adjacent"][k]["bw2"] - base["adjacent"][k]["bw2"]
                fl = base["floor"][str(l)]["bw2"]
                rows.append({"step": k, "diff": d, "floor": fl, "diff_over_floor": d / fl,
                             "mean_share_arm": P[arm]["adjacent"][k]["mean_share"],
                             "mean_share_base": base["adjacent"][k]["mean_share"]})
            res["diff_1B"][arm] = rows
    return res


def fingerprint_tables(P: dict, S: dict) -> str:
    order = [m for m in ("s0_1.0B_s", "hs_s1_1.0B_s", "hs_s2_1.0B_s", "s0_2.5B_d", "s1_2.5B_d", "s2_2.5B_d",
                         "s3_2.5B_d", "s4_2.5B_d", "a1_h4_2.5B_d", "a2_h6_2.5B_d", "s0_10B_d") if m in P]
    L = ["| Model | final step BW² | mean term | Bures term | mean share | ÷ median middle step | mean-direction norm share "
         "(L28) |", "|" + "---|" * 7]
    for m in order:
        f = S["final_step"][m]
        L.append(f"| {m} | {f['bw2']:.2f} | {f['mean']:.2f} | {f['bures']:.2f} | {f['mean_share']:.2f} | "
                 f"{f['ratio_to_mid_median']:.1f} | {f['norm_share_L28']:.3f} |")
    for arm, ex in S["exceed_2p5B"].items():
        L += ["", f"{arm}: steps outside the five-seed [min, max] ({len(ex)} of 56 step-measures):", ""]
        L += [f"- {e['step']} {e['measure']}: {e['arm']:.3f} (band {e['band'][0]:.3f} … {e['band'][1]:.3f})" for e in ex]
    for arm, rows in S["diff_1B"].items():
        big = [r for r in rows if abs(r["diff_over_floor"]) > 1]
        L += ["", f"{arm} vs s0_1.0B_s: steps with |ΔBW²| > the baseline's floor ({len(big)} of 28):", ""]
        L += [f"- {r['step']}: {r['diff']:+.2f} ({r['diff_over_floor']:+.1f} × floor); mean share "
              f"{r['mean_share_arm']:.2f} vs {r['mean_share_base']:.2f}" for r in big]
    return "\n".join(L)


def fingerprint_figure(P: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = list(range(1, 29))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    panels = [("2.5B tokens (decayed)", ["a1_h4_2.5B_d", "a2_h6_2.5B_d"], K1P_SEEDS),
              ("1B tokens (stable phase, one seed each)", ["hs_s1_1.0B_s", "hs_s2_1.0B_s"], ["s0_1.0B_s"])]
    lab = {"a1_h4_2.5B_d": "H4 (register)", "a2_h6_2.5B_d": "H6 (slow heads)", "hs_s1_1.0B_s": "S1 (output bias)",
           "hs_s2_1.0B_s": "S2 (mimetic init)", "s0_1.0B_s": "seed 0"}
    for col, (title, arms, base) in enumerate(panels):
        for row, key in enumerate(("bw2", "mean_share")):
            ax = axes[row, col]
            for L in ATTN_INTO:
                ax.axvspan(L - 0.5, L + 0.5, color=INK["grid"], alpha=0.5, lw=0)
            bs = [m for m in base if m in P]
            if len(bs) > 1:
                band = np.array([[P[m]["adjacent"][f"{l - 1}-{l}"][key] for l in x] for m in bs])
                ax.fill_between(x, band.min(0), band.max(0), color=INK["muted"], alpha=0.25, lw=0,
                                label=f"{len(bs)} baseline seeds (range)")
            elif bs:
                ax.plot(x, [P[bs[0]]["adjacent"][f"{l - 1}-{l}"][key] for l in x], color=INK["muted"], lw=2,
                        label=lab.get(bs[0], bs[0]))
            for i, a in enumerate(arms):
                if a in P:  # one fixed colour per arm across panels
                    ax.plot(x, [P[a]["adjacent"][f"{l - 1}-{l}"][key] for l in x], color=SERIES[2 * col + i], lw=1.8,
                            marker="o", ms=3, label=lab[a])
            if key == "bw2":
                ax.set_yscale("log")
                ax.set_title(title, color=INK["text"], fontsize=10)
            else:
                ax.set_ylim(0, 1)
                ax.set_xlabel("into layer l (grey = GatedAttn block)", color=INK["muted"])
            ax.set_ylabel("adjacent BW²" if key == "bw2" else "mean term / BW²", color=INK["muted"])
            ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28])
            ax.grid(axis="y", color=INK["grid"], lw=0.6)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle("K-3 fingerprints: adjacent-layer BW² of RMS-normalized states (probe_id)", fontsize=9,
                 color=INK["muted"])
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
    kp = load_k1p()
    if kp:
        v = k1p_verdict(kp)
        metrics["k1p"] = {"verdict": v, "runs": {m: {str(l): {k: r[k] for k in ("sigma", "sigma_mult", "increments",
                                                                                "shuffle_control", "shuffle_ok")}
                                                     | {"linear": {k: r["linear"][k] for k in ("gamma", "r2", "d_lin")},
                                                        "rff": {k: r["rff"][k] for k in ("gamma", "r2", "d_rff")},
                                                        "mlp": {k: r["mlp"][k] for k in ("r2", "d_mlp", "restarts")}}
                                                     for l, r in ls.items()} for m, ls in kp.items()}}
        print(json.dumps({k: v[k] for k in v if k not in ("seed_noise", "mlp_restart_range")}, indent=1)[:3000])
        print(k1p_tables(kp))
        kl = load_k1p_lin()
        if kl:
            M = k1p_matched(kp, kl)
            metrics["k1p"]["matched_gamma_amendment4"] = M
            print("amendment 4: max |Δ_lin(γ_lin) − K-1′ Δ_lin| =", M["max_abs_diff_vs_k1p_d_lin"])
            print("amendment 4: bounds failing at matched γ:", json.dumps(M["shallow_bounds_failing_at_matched_gamma"], indent=1))
            print(k1p_matched_table(M))
        k1p_figure(kp, figs / "kernel_k1p_increments.png", kl)
    P = depth_profiles()
    if any(m not in ("s0_2.5B_d", "s0_10B_d") for m in P):
        S = fingerprint_summary(P)
        metrics["k3_fingerprints"] = {"summary": S, "profiles": {m: e for m, e in P.items()
                                                                if m not in ("s0_2.5B_d", "s0_10B_d")}}
        print(fingerprint_tables(P, S))
        fingerprint_figure(P, figs / "kernel_k3_fingerprints.png")
    Path("reports/kernel_checks_metrics.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    sys.exit(main())
