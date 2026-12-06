"""Token-equivalent (TE) readout (owner, 2026-12-04; dated amendments in docs/prereg/E2_screen.md and A_track.md).
Descriptive only: it changes no verdict.

  .venv/bin/python scripts/te_readout.py <arm> <arm trunk metrics.jsonl> [<arm decayed docval json>]
  .venv/bin/python scripts/te_readout.py --all     (every arm in ARMS whose trunk reached step 1,907, and every
  head-start screen in SCREENS at step 1,000 with its decision; run by e2_fetch.sh)
  -> reports/<arm>/te_readout.json, reports/<arm>/te_<arm>.png, and reports/te_summary.md (rebuilt from every arm)

TE = (baseline tokens needed to reach the arm's loss) / (tokens the arm has trained on); > 1 = ahead.
- Trunk: evals every 250 steps (val_fwe_small, val_web_raw_small; bpb). Baseline = mean over the seeds with an eval at
  that step (seed 0's 10B run to step 7,630, i.e. the stable LR; seeds 1-2 trunks to 3,815; seeds 3-4 to 1,907), linear in
  log(tokens) between points; first crossing. Noise band: each baseline seed's TE vs the mean of the other seeds
  (leave-one-out), at every trunk step <= 1,907.
- Decayed: per-document bpb (val_fwe_clean, val_web_raw) vs the decayed baselines at 2.5B (5 seeds), 5B (3), 10B (1),
  linear in log(tokens). Worse than the 2.5B baseline: extrapolated with the 2.5B -> 5B slope (flagged). A
  leave-one-out band over the 5 seeds at 2.5B is reported too.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as FS  # noqa: E402

TPS = 256 * 4096
TRUNK_SETS = ["val_fwe_small", "val_web_raw_small"]
DEC_SETS = ["val_fwe_clean", "val_web_raw"]
SEED_TRUNKS = {0: ("reports/baseline_s0/run/metrics.jsonl", 7630), 1: ("reports/baseline_s1/trunk/metrics.jsonl", 3815),
               2: ("reports/baseline_s2/trunk/metrics.jsonl", 3815), 3: ("reports/baseline_s3/trunk/metrics.jsonl", 1907),
               4: ("reports/baseline_s4/trunk/metrics.jsonl", 1907)}
DEC_POINTS = {"2p5B": (2384, [0, 1, 2, 3, 4]), "5B": (4769, [0, 1, 2]), "10B": (9537, [0])}
# Every screened arm: (trunk metrics as fetched by scripts/e2_fetch.sh, decayed per-document bpb). Add new arms here.
ARMS = {"h1_run3": ("reports/e2/e2_r3_main_lref/metrics.jsonl", "reports/eval/e2/docval_e2r3.json"),
        "h2_run4": ("reports/e2/e2_r4_main_low/metrics.jsonl", "reports/eval/e2/docval_e2r4.json"),
        "h3_r2a": ("reports/e2/e2_h3_r2a_ctrl/metrics.jsonl", "reports/eval/e2/docval_e2h3.json"),
        "h4_a1": ("reports/a_track/a1_ctx_register/metrics.jsonl", "reports/eval/a_track/docval_ah4.json"),
        "h6_a2": ("reports/a_track/a2_slow_heads/metrics.jsonl", "reports/eval/a_track/docval_ah6.json")}
# Head-start screens (docs/prereg/headstart_screens.md, D-071): trunk to step 1,000, no decay. Decision (owner): TE on
# val_fwe_small at step 1,000 > 1.019 (the seeds' leave-one-out band edge at step 1,000, as written) = qualifies.
SCREENS = {"hs_s1": "reports/headstart/hs_s1_output_bias/metrics.jsonl",
           "hs_s2": "reports/headstart/hs_s2_mimetic/metrics.jsonl"}
SCREEN_STEP, SCREEN_TE = 1000, 1.019


def trunk_evals(path: str, max_step: int = 10 ** 9) -> dict:
    """{set: {step: bpb}} from a metrics.jsonl (last value per step wins: resumed runs)."""
    out = {s: {} for s in TRUNK_SETS}
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        if "step" not in r or r["step"] > max_step:
            continue
        for s in TRUNK_SETS:
            if f"val/{s}/bpb" in r:
                out[s][r["step"]] = r[f"val/{s}/bpb"]
    return out


def mean_curve(seed_evals: dict, seeds, s: str):
    steps = sorted({st for k in seeds for st in seed_evals[k][s]})
    vals, ns = [], []
    for st in steps:
        v = [seed_evals[k][s][st] for k in seeds if st in seed_evals[k][s]]
        vals.append(float(np.mean(v))); ns.append(len(v))
    return np.array(steps, dtype=float) * TPS, np.array(vals), ns


def invert(tokens, vals, target):
    """Tokens at which the baseline curve (linear in log tokens) first reaches `target`; (tokens, flag)."""
    x = np.log(tokens)
    if target > vals[0]:
        return None, "worse than the first baseline point"
    for i in range(len(vals) - 1):
        y0, y1 = vals[i], vals[i + 1]
        if (y0 - target) * (y1 - target) <= 0 and y0 != y1:
            return float(math.exp(x[i] + (target - y0) / (y1 - y0) * (x[i + 1] - x[i]))), ""
    return None, "better than every baseline point"


def main():
    if sys.argv[1] == "--all":
        for arm, (trunk_path, dec_path) in ARMS.items():
            if Path(trunk_path).exists() and 1907 in trunk_evals(trunk_path, 1907)["val_fwe_small"]:
                readout(arm, trunk_path, dec_path if Path(dec_path).exists() else None)
            else:
                print(f"{arm}: trunk not finished, skipped")
        for arm, trunk_path in SCREENS.items():
            if Path(trunk_path).exists() and SCREEN_STEP in trunk_evals(trunk_path)["val_fwe_small"]:
                readout(arm, trunk_path, None)
            else:
                print(f"{arm}: screen not at step {SCREEN_STEP}, skipped")
        return
    readout(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None)


def readout(arm, trunk_path, dec_path):
    seed_ev = {k: trunk_evals(p, m) for k, (p, m) in SEED_TRUNKS.items()}
    arm_ev = trunk_evals(trunk_path, 1907)
    res = {"arm": arm, "trunk_metrics": trunk_path, "decayed_docval": dec_path, "tokens_per_step": TPS, "trunk": {},
           "decayed": {}, "descriptive_only": True}
    for s in TRUNK_SETS:
        bt, bv, bn = mean_curve(seed_ev, list(seed_ev), s)
        nmap = dict(zip((bt / TPS).astype(int), bn))
        pts = []
        for st in sorted(arm_ev[s]):
            tok = st * TPS
            tau, flag = invert(bt, bv, arm_ev[s][st])
            te = tau / tok if tau else None
            band = []
            for k in seed_ev:  # leave-one-out band at this step
                if st in seed_ev[k][s]:
                    lt, lv, _ = mean_curve(seed_ev, [j for j in seed_ev if j != k], s)
                    t2, _ = invert(lt, lv, seed_ev[k][s][st])
                    if t2:
                        band.append(t2 / tok)
            pts.append({"step": st, "tokens": tok, "arm_bpb": arm_ev[s][st], "baseline_bpb_mean": float(np.interp(st, bt / TPS, bv)),
                        "n_seeds_at_step": int(nmap.get(st, 0)), "te": te, "pct_tokens": None if te is None else 100 * (te - 1),
                        "band": [min(band), max(band)] if band else None, "band_n": len(band), "flag": flag})
        res["trunk"][s] = pts
    if dec_path:
        arm_d = json.loads(Path(dec_path).read_text())["sets"]
        base = {lab: {k: json.loads(Path(f"reports/eval/s{k}/h100/docval_{lab}.json").read_text())["sets"] for k in seeds}
                for lab, (_, seeds) in DEC_POINTS.items()}
        for s in DEC_SETS:
            def curve(excl=None):
                tk, vs = [], []
                for lab, (step, seeds) in DEC_POINTS.items():
                    v = [base[lab][k][s]["bpb"] for k in seeds if k != excl]
                    if v:
                        tk.append(step * TPS); vs.append(float(np.mean(v)))
                return np.array(tk, dtype=float), np.array(vs)

            def te_dec(target, excl=None):
                tk, vs = curve(excl)
                tau, flag = invert(tk, vs, target)
                if tau is None and target > vs[0]:  # behind the 2.5B baseline: the 2.5B -> 5B slope
                    x = np.log(tk)
                    tau = float(math.exp(x[0] + (target - vs[0]) / (vs[1] - vs[0]) * (x[1] - x[0])))
                    flag = "extrapolated below 2.5B (2.5B -> 5B slope)"
                return (tau / (2384 * TPS) if tau else None), flag

            te, flag = te_dec(arm_d[s]["bpb"])
            loo = [te_dec(base["2p5B"][k][s]["bpb"], excl=k)[0] for k in range(5)]
            res["decayed"][s] = {"tokens": 2384 * TPS, "arm_bpb": arm_d[s]["bpb"], "te": te,
                                 "pct_tokens": None if te is None else 100 * (te - 1), "flag": flag,
                                 "band_loo_5_seeds": [min(x for x in loo if x), max(x for x in loo if x)],
                                 "baseline_points": {lab: float(np.mean([base[lab][k][s]["bpb"] for k in seeds]))
                                                     for lab, (_, seeds) in DEC_POINTS.items()}}
    res["shape"] = shape(res["trunk"]["val_fwe_small"])
    if arm in SCREENS:
        p = {x["step"]: x for x in res["trunk"]["val_fwe_small"]}.get(SCREEN_STEP)
        res["screen_decision"] = {
            "rule": f"TE on val_fwe_small at step {SCREEN_STEP} > {SCREEN_TE} (owner; D-071)",
            "te": None if p is None else p["te"], "band_at_step": None if p is None else p["band"],
            "qualifies": None if p is None or p["te"] is None else bool(p["te"] > SCREEN_TE)}
    out = Path("reports") / arm
    out.mkdir(parents=True, exist_ok=True)
    (out / "te_readout.json").write_text(json.dumps(res, indent=1))
    figure(res, out / f"te_{arm}.png")
    summary()
    print(json.dumps({"arm": arm, "shape": res["shape"],
                      "trunk_te": {s: [(p["step"], None if p["te"] is None else round(p["te"], 3),
                                        None if not p["band"] else [round(b, 3) for b in p["band"]]) for p in pts]
                                   for s, pts in res["trunk"].items()},
                      "decayed_te": {s: (None if d["te"] is None else round(d["te"], 3), d["flag"]) for s, d in res["decayed"].items()}},
                     indent=1))


def shape(pts) -> str:
    """One descriptive line on the trunk curve (val_fwe_small); not a gate."""
    p = [x for x in pts if x["te"] is not None and x["band"]]
    if len(p) < 3:
        return "too few points"
    te = np.array([x["te"] for x in p]); lo = np.array([x["band"][0] for x in p]); hi = np.array([x["band"][1] for x in p])
    early, late = te[:2].mean(), te[-2:].mean()
    lt = np.log([x["tokens"] for x in p])
    change = np.polyfit(lt, te, 1)[0] * (lt[-1] - lt[0])  # fitted TE change over the trunk
    trend = "rising" if change > 0.01 else "falling" if change < -0.01 else "flat"
    nums = f"TE {te[0]:.3f} at step {p[0]['step']:,} → {te[-1]:.3f} at {p[-1]['step']:,}"
    if (te < lo).all():
        return f"below the band at every point, {trend} ({nums}): cost"
    if early > hi[:2].mean() and late < early and late <= hi[-2:].mean():
        return f"starts high and shrinks toward 1 ({nums}): head start"
    if late > hi[-2:].mean() and early <= hi[:2].mean():
        return f"rises late above the band ({nums}): late bloomer"
    if late >= early and late > hi[-2:].mean():
        return f"{trend}, above the band ({nums}): durable"
    if late < lo[-2:].mean():
        return f"ends below the band, {trend} ({nums}): cost"
    return f"inside the band, {trend} ({nums}): no clear effect at trunk resolution"


def figure(res, path):
    """Two panels (one per validation family): trunk TE with the leave-one-out band, decayed point with its 2.5B band."""
    FS.apply()
    fig, axes = FS.plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, ts, ds in zip(axes, TRUNK_SETS, DEC_SETS):
        pts = [p for p in res["trunk"][ts] if p["te"] is not None]
        bp = [p for p in pts if p["band"]]
        ax.fill_between([p["tokens"] for p in bp], [p["band"][0] for p in bp], [p["band"][1] for p in bp],
                        color=FS.NEUTRAL, alpha=0.3, lw=0, label="baseline seeds, leave-one-out range")
        ax.plot([p["tokens"] for p in pts], [p["te"] for p in pts], "-o", ms=4, lw=2, c=FS.SERIES[0],
                label=f"{res['arm']}, trunk")
        d = res["decayed"].get(ds)
        if d and d["te"] is not None:
            lo, hi = d["band_loo_5_seeds"]
            ax.plot([d["tokens"]] * 2, [lo, hi], c=FS.NEUTRAL, lw=6, alpha=0.5, solid_capstyle="butt")
            ax.plot([d["tokens"]], [d["te"]], marker="D", ms=8, c=FS.SERIES[0], mfc="none", mew=2, ls="none",
                    label=f"{res['arm']}, decayed 2.5B" + (" (extrapolated)" if d["flag"] else ""))
        ax.axhline(1.0, c=FS.AXIS, lw=0.9)
        ax.set_xscale("log"), ax.set_xlabel("tokens trained")
        ax.set_title(f"trunk {ts} · decayed {ds}", fontsize=9)
    axes[0].set_ylabel("token equivalent (TE)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"TE readout, {res['arm']} (descriptive; > 1 = ahead of the baseline mean)", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(path, dpi=130); FS.plt.close(fig)


def summary():
    rows = []
    for f in sorted(Path("reports").glob("*/te_readout.json")):
        r = json.loads(f.read_text())
        tr = {p["step"]: p for p in r["trunk"]["val_fwe_small"]}
        g = lambda st: "—" if st not in tr or tr[st]["te"] is None else f"{tr[st]['te']:.3f}"
        dec = r["decayed"]
        d = lambda s: "—" if s not in dec or dec[s]["te"] is None else (f"{dec[s]['te']:.3f} ({dec[s]['pct_tokens']:+.0f}%)"
                                                                         + ("*" if dec[s]["flag"] else ""))
        rows.append(f"| {r['arm']} | {g(500)} | {g(1000)} | {g(1500)} | {g(1907)} | {d('val_fwe_clean')} | "
                    f"{d('val_web_raw')} | {r['shape']} |")
    head = ["# Token-equivalent (TE) readout: running summary", "",
            "Descriptive only (dated prereg amendments of 2026-12-04 20:15); verdicts follow the single-seed policy (D-057).",
            "TE > 1 = the arm reaches its loss with fewer tokens than the baseline. Trunk columns: `val_fwe_small`; decayed:",
            "per-document bpb, % = tokens saved (+) or lost (−); * = extrapolated below the 2.5B baseline.", "",
            "| Arm | Trunk TE @500 | @1,000 | @1,500 | @1,907 | Decayed `val_fwe_clean` | Decayed `val_web_raw` | Trunk shape |",
            "|---|---|---|---|---|---|---|---|"]
    scr = []
    for f in sorted(Path("reports").glob("*/te_readout.json")):
        r = json.loads(f.read_text())
        if "screen_decision" in r:
            d = r["screen_decision"]
            b = "—" if not d["band_at_step"] else f"[{d['band_at_step'][0]:.3f}, {d['band_at_step'][1]:.3f}]"
            te = "—" if d["te"] is None else f"{d['te']:.3f}"
            q = {True: "**qualifies**", False: "does not qualify", None: "—"}[d["qualifies"]]
            scr.append(f"| {r['arm']} | {te} | {b} | {q} |")
    if scr:
        rows += ["", f"## Head-start screens (decision: TE on `val_fwe_small` at step {SCREEN_STEP:,} > {SCREEN_TE})", "",
                 "| Screen | TE @1,000 | Seeds' leave-one-out band @1,000 | Decision |", "|---|---|---|---|"] + scr
    Path("reports/te_summary.md").write_text("\n".join(head + rows) + "\n")


if __name__ == "__main__":
    main()
