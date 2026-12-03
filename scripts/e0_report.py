"""E0 report tables and statistics (TASK_P6_E1 §4) from the H100 evaluation outputs and run records.
  python scripts/e0_report.py            -> reports/E0_tables.md (markdown tables) and reports/E0_stats.json
Uses whatever seeds exist; missing results show as "—". All numbers are H100 evaluations (reports/eval/s<k>/h100/).
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import chi2

E = Path("reports/eval")
SETS = ["val_fwe", "val_fwe_clean", "val_cosmo", "val_web_raw"]
TASKS = [("hellaswag", "HellaSwag"), ("arc_easy", "ARC-E"), ("arc_challenge", "ARC-C"), ("piqa", "PIQA"),
         ("winogrande", "WinoG"), ("openbookqa", "OBQA"), ("lambada_openai", "LAMBADA"), ("sciq", "SciQ")]
SIZES = [("2p5B", "2.5B", [0, 1, 2, 3, 4]), ("5B", "5B", [0, 1, 2]), ("10B", "10B", [0])]


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def metrics(seed, size):
    """Flat dict of all E0 metrics for one decayed model (None if missing)."""
    d = load(E / f"s{seed}" / "h100" / f"docval_{size}.json")
    b = load(E / f"s{seed}" / "h100" / f"bench_{size}.json")
    if not d and not b:
        return None
    m = {}
    for s in SETS:
        v = (d or {}).get("sets", {}).get(s)
        m[f"{s}/loss"] = v["loss"] if v else None
        m[f"{s}/bpb"] = v["bpb"] if v else None
    vals = []
    for t, _ in TASKS:
        v = ((b or {}).get("tasks", {}).get(t) or {})
        m[f"bench/{t}"] = v.get("value")
        m[f"bench/{t}/stderr"] = v.get("stderr")
        vals.append(v.get("value"))
    m["bench/mean"] = sum(vals) / len(vals) if all(x is not None for x in vals) else None
    return m


def spread(xs):
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return None
    a = np.array(xs, float)
    out = {"n": n, "mean": float(a.mean()), "range": [float(a.min()), float(a.max())]}
    if n >= 2:
        sd = float(a.std(ddof=1))
        lo = sd * math.sqrt((n - 1) / chi2.ppf(0.975, n - 1))
        hi = sd * math.sqrt((n - 1) / chi2.ppf(0.025, n - 1))
        out.update(sd=sd, sd_ci95=[lo, hi])
    return out


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def main():
    M = {(k, s): metrics(k, s) for s, _, seeds in SIZES for k in seeds}
    stats = {"noise_floor": {}, "precision": {}, "g0": {}, "sweep_vs_noise": {}}
    lines = ["## Main table (H100 evaluation; per-document protocol)", ""]
    head = "| Seed | Model | " + " | ".join(f"{s} bpb (nats)" for s in SETS) + " | " + \
           " | ".join(n for _, n in TASKS) + " | Mean |"
    lines += [head, "|---" * (3 + len(SETS) + len(TASKS)) + "|"]
    for s, lab, seeds in SIZES:
        for k in seeds:
            m = M[(k, s)]
            if m is None:
                lines.append(f"| {k} | {lab} | " + " | ".join("—" for _ in SETS + TASKS) + " | — |")
                continue
            cells = [f"{fmt(m[f'{x}/bpb'])} ({fmt(m[f'{x}/loss'])})" for x in SETS]
            cells += [fmt(m[f"bench/{t}"], 3) for t, _ in TASKS] + [fmt(m["bench/mean"], 3)]
            lines.append(f"| {k} | {lab} | " + " | ".join(cells) + " |")
    # ---- noise floor
    keys = [f"{x}/bpb" for x in SETS] + [f"{x}/loss" for x in SETS] + [f"bench/{t}" for t, _ in TASKS] + ["bench/mean"]
    lines += ["", "## Noise floor (seed spread)", "",
              "| Metric | 2.5B mean | 2.5B sd [95% CI] | 2.5B range | 5B mean | 5B sd [95% CI] | 5B range |",
              "|---|---|---|---|---|---|---|"]
    for key in keys:
        row = [key]
        for s, _, seeds in SIZES[:2]:
            sp = spread([(M[(k, s)] or {}).get(key) for k in seeds])
            stats["noise_floor"].setdefault(s, {})[key] = sp
            if sp is None:
                row += ["—", "—", "—"]
            else:
                sd = (f"{sp['sd']:.4f} [{sp['sd_ci95'][0]:.4f}, {sp['sd_ci95'][1]:.4f}] (n={sp['n']})"
                      if "sd" in sp else f"— (n={sp['n']})")
                row += [f"{sp['mean']:.4f}", sd, f"{sp['range'][0]:.4f}–{sp['range'][1]:.4f}"]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "10B: only seed 0 exists; the 5B spread is the working estimate for 10B."]
    # ---- precision: seed spread vs each benchmark's own standard error
    lines += ["", "## Precision of each benchmark (2.5B)", "",
              "| Benchmark | seed sd | mean stderr | sd / stderr | resolves 2x seed spread? |", "|---|---|---|---|---|"]
    for t, n in TASKS:
        sp = stats["noise_floor"].get("2p5B", {}).get(f"bench/{t}")
        se = [(M[(k, "2p5B")] or {}).get(f"bench/{t}/stderr") for k in range(5)]
        se = [x for x in se if x is not None]
        if not sp or "sd" not in sp or not se:
            lines.append(f"| {n} | — | — | — | — |")
            continue
        mse = float(np.mean(se))
        # a difference of 2 * sd between two models is resolvable when it exceeds the 95% CI of a difference due to the
        # finite test set alone (1.96 * sqrt(2) * stderr)
        ok = 2 * sp["sd"] > 1.96 * math.sqrt(2) * mse
        stats["precision"][t] = {"seed_sd": sp["sd"], "stderr": mse, "ratio": sp["sd"] / mse, "resolves_2sd": ok}
        lines.append(f"| {n} | {sp['sd']:.4f} | {mse:.4f} | {sp['sd'] / mse:.2f} | {'yes' if ok else 'no'} |")
    # ---- sweep vs noise (in-training packed val_fwe_small, the sweep's protocol)
    fin = []
    for k in range(5):
        p = Path(f"reports/baseline_s{k}/branch_d2p5B/metrics.jsonl")
        if p.exists():
            v = [r for r in map(json.loads, open(p)) if "val/val_fwe_small/loss" in r]
            if v:
                fin.append(v[-1]["val/val_fwe_small/loss"])
    sp = spread(fin)
    stats["sweep_vs_noise"] = {"sweep_gap_8e-3_vs_4e-3": 0.004, "seed_spread_2p5B_val_fwe_small_packed": sp}
    lines += ["", "## LR sweep gap vs seed noise", "",
              f"Sweep (1B tokens): 8e-3 beat 4e-3 by 0.004 in final val_fwe (packed, val_fwe_small). Seed spread of the "
              f"same metric at 2.5B: " + (f"sd {sp['sd']:.4f} (n={sp['n']}, 95% CI {sp['sd_ci95'][0]:.4f}–"
                                          f"{sp['sd_ci95'][1]:.4f})" if sp and "sd" in sp else "not available yet") + "."]
    # ---- G0 (amended)
    g0 = {}
    mono = {}
    for k in (0, 1, 2):
        a, b = M.get((k, "2p5B")), M.get((k, "5B"))
        if a and b:
            mono[f"s{k}_2.5B->5B"] = all(b[f"{x}/loss"] < a[f"{x}/loss"] for x in SETS)
    a, b = M.get((0, "5B")), M.get((0, "10B"))
    if a and b:
        mono["s0_5B->10B"] = all(b[f"{x}/loss"] < a[f"{x}/loss"] for x in SETS)
    g0["b_monotonic"] = mono
    sd5 = (stats["noise_floor"].get("5B", {}).get("val_fwe_clean/bpb") or {}).get("sd")
    gains = [M[(k, "2p5B")]["val_fwe_clean/bpb"] - M[(k, "5B")]["val_fwe_clean/bpb"] for k in (0, 1, 2)
             if M.get((k, "2p5B")) and M.get((k, "5B"))]
    g510 = (M[(0, "5B")]["val_fwe_clean/bpb"] - M[(0, "10B")]["val_fwe_clean/bpb"]) if a and b else None
    g0["c"] = {"sd_5B_val_fwe_clean_bpb": sd5, "mean_gain_2.5B_5B": float(np.mean(gains)) if gains else None,
               "gain_5B_10B_s0": g510,
               "pass": (sd5 is not None and gains and g510 is not None and sd5 < 0.25 * np.mean(gains)
                        and sd5 < 0.25 * g510) if sd5 is not None else None}
    stats["g0"] = g0
    lines += ["", "## G0 (amended) inputs", "", "```", json.dumps(g0, indent=1), "```"]
    lines += packed_tables(stats) + stability_tables(stats)
    Path("reports/E0_tables.md").write_text("\n".join(lines) + "\n")
    Path("reports/E0_stats.json").write_text(json.dumps(stats, indent=1))
    print("\n".join(lines))


def packed_tables(stats):
    """Packed protocol per decayed model: packed bpb, ECE (val_fwe_small), loss of the rarest / most frequent token
    deciles (val_fwe), and val_long (4k windows of books) loss by position."""
    out = ["", "## Packed protocol (H100)", "",
           "| Seed | Model | val_fwe packed bpb | ECE | loss, rarest decile | loss, most frequent decile | val_long mean | "
           "val_long pos 0–64 | pos 1,024–1,088 | pos 4,032–4,096 |", "|---" * 10 + "|"]
    stats["packed"] = {}
    for s, lab, seeds in SIZES:
        for k in seeds:
            d = load(E / f"s{k}" / "h100" / f"packed_{s}.json")
            if not d:
                continue
            dec = d["freq_deciles_val_fwe"]["buckets"]
            bins = {b["pos_start"]: b["loss"] for b in d["val_long_4k"]["bins64"]}
            row = {"bpb": d["sets"]["val_fwe"]["bpb"], "ece": d["ece_val_fwe_small"]["ece"], "dec0": dec[0]["loss"],
                   "dec9": dec[-1]["loss"], "long": d["val_long_4k"]["mean_loss"], "p0": bins.get(0),
                   "p1024": bins.get(1024), "plast": bins.get(max(bins))}
            stats["packed"][f"s{k}_{s}"] = row
            out.append(f"| {k} | {lab} | " + " | ".join(fmt(row[x]) for x in ("bpb", "ece", "dec0", "dec9", "long", "p0",
                                                                                "p1024", "plast")) + " |")
    return out


def stability_tables(stats):
    """Training stability per run record (reports/baseline_s<k>/): max gradient norm after warmup and after step 1,000,
    loss spikes (a step whose loss exceeds the median of the previous 50 by more than 0.3), throughput."""
    out = ["", "## Training stability and throughput (H100 run records)", "",
           "| Run | Steps | Max grad norm after warmup (step) | Max grad norm after step 1,000 | Loss spikes > 0.3 | "
           "Median tok/s | Median MFU |", "|---|---|---|---|---|---|---|"]
    stats["stability"] = {}
    for d in sorted(Path("reports").glob("baseline_s*/*")):
        f = d / "metrics.jsonl"
        if not f.exists():
            continue
        recs = []
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "loss" in r and "event" not in r and "grad_norm" in r:
                recs.append(r)
        if not recs:
            continue
        recs = sorted({r["step"]: r for r in recs}.values(), key=lambda r: r["step"])
        post = [r for r in recs if r["step"] > 500]
        late = [r for r in recs if r["step"] > 1000]
        mx = max(post, key=lambda r: r["grad_norm"]) if post else None
        losses = [r["loss"] for r in recs]
        spikes = [recs[i]["step"] for i in range(50, len(recs))
                  if losses[i] > float(np.median(losses[i - 50:i])) + 0.3]
        tps = float(np.median([r["tokens_per_s"] for r in recs if "tokens_per_s" in r]))
        mfu = float(np.median([r["mfu"] for r in recs if "mfu" in r]))
        name = f"{d.parent.name}/{d.name}"
        row = {"steps": [recs[0]["step"], recs[-1]["step"]], "max_gn_post_warmup": mx and [mx["grad_norm"], mx["step"]],
               "max_gn_after_1000": max((r["grad_norm"] for r in late), default=None), "spikes": spikes,
               "tok_s": tps, "mfu": mfu}
        stats["stability"][name] = row
        out.append(f"| {name} | {recs[0]['step']}–{recs[-1]['step']} | "
                   + (f"{mx['grad_norm']:.2f} ({mx['step']})" if mx else "—") + f" | {fmt(row['max_gn_after_1000'], 2)} | "
                   + (f"{len(spikes)} ({', '.join(map(str, spikes[:5]))})" if spikes else "0") + f" | {tps:,.0f} | {mfu:.3f} |")
    return out


if __name__ == "__main__":
    main()
