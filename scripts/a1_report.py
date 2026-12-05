"""A1 analysis track (docs/TASK_roadmap_2026-12-04.md §2.4-2.5): compile the N7, N8, N9 and N10 outputs into
reports/A1_metrics.json and the figures reports/figures/A1_*.png. CPU only: it reads the stored analysis outputs and
recomputes nothing that needs a model. Missing inputs are skipped and listed under meta.missing.

  .venv/bin/python scripts/a1_report.py

Inputs
- N7: analysis_cache/e1/<model>/two_timescale.json (tcelm.analysis.two_timescale, incl. the S-d source probe)
- N8: analysis_cache/e1/<model>/anchoring.json (tcelm.analysis.anchoring)
- N9: analysis_cache/e1/<model>/influence.json (stored X5 curves, probe_id and probe_ood) and influence_pt.json
  (per-target curves, s0_10B_d)
- N10: analysis_cache/n10/<model>/{states,docs,n7_<set>,x5,n8_<set>,x4,check}.json (tcelm.analysis.cross_model);
  revision and license from data/external/download_log.jsonl, architecture from the pinned config.json in the HF cache

Derived quantities
- Decorrelation length of the residual e = z - mu_doc: the lag at which its autocorrelation first falls below 1/e
  (tau_1e) and below 0.1 (tau_01), interpolated linearly in log2(lag) between the stored lags 1, 2, 4, ..., 64
  (linearly in lag between lag 0, value 1, and lag 1). None if it never falls below.
- N9 summaries of a normalized mean influence curve I(k)/I(0) on the grid k in {0, 1, 2, 4, ..., 256}, as
  scripts/a1_x5_summary.py and cross_model.n9_summary: mean distance sum_k k I / sum_k I; area = mean of I over k >= 1;
  plateau = |I - 0.5| < 0.1 at >= 2 consecutive grid points; far uptick = max(I(128), I(256)) / min I(16..64).
  Added here: the uptick at k = 128 and at k = 256 separately (uptick_k128, uptick_k256). On a per-target curve the
  source position is target - k, so k = 256 reaches the document's first token only for target 256.
- N8: opening / middle ratios for the same span length (open16 / mid16, open32 / mid32) of the means over documents;
  attention mass from positions 300-511 onto 0-31 relative to uniform causal attention (mean over t of 32 / (t + 1)).
  The stored N8 intervals are the 2.5 / 97.5 percentiles of per-document values (spread, not a CI of the mean); the
  opening - middle differences get a rough unpaired standard error from that spread, (p97.5 - p2.5) / 3.92 / sqrt(n)
  per arm (normal approximation; a paired test would need per-document values, which were not stored).
- R1 isolation (roadmap N8): per-head attention masses and per-head DeltaNet half-lives are R1 ground-truth quantities
  for our models, so only per-layer summaries (mean / max over heads, median over heads) go into the JSON, for every
  model alike.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as FS  # noqa: E402

FS.apply()
plt = FS.plt

E1 = Path("analysis_cache/e1")
N10 = Path("analysis_cache/n10")
FIG = Path("reports/figures")
OUT = Path("reports/A1_metrics.json")
HF = Path.home() / ".cache/huggingface/hub"

N7_MODELS = ["s0_init", "s0_2.5B_d", "s1_2.5B_d", "s2_2.5B_d", "s3_2.5B_d", "s4_2.5B_d", "s0_5B_d", "s0_10B_d"]
SEEDS = ["s0_2.5B_d", "s1_2.5B_d", "s2_2.5B_d", "s3_2.5B_d", "s4_2.5B_d"]
N8_MODELS = ["s0_2.5B_d", "s0_10B_d"]
N9_MODELS = ["s0_init", "s0_2.0B_s", "s0_2.5B_d", "s0_4.0B_s", "s0_5B_d", "s0_8.0B_s", "s0_10B_d"]
N9_STABLE, N9_DECAYED = ["s0_2.0B_s", "s0_4.0B_s", "s0_8.0B_s"], ["s0_2.5B_d", "s0_5B_d", "s0_10B_d"]
N10_MODELS = ["ours_2.5B_d", "ours_10B_d", "smollm2_135m", "smollm2_360m", "smollm2_1.7b", "qwen35_0.8b", "qwen35_2b"]
N10_E1 = {"ours_2.5B_d": "s0_2.5B_d", "ours_10B_d": "s0_10B_d"}
REPO = {"smollm2_135m": "HuggingFaceTB/SmolLM2-135M", "smollm2_360m": "HuggingFaceTB/SmolLM2-360M",
        "smollm2_1.7b": "HuggingFaceTB/SmolLM2-1.7B", "qwen35_0.8b": "Qwen/Qwen3.5-0.8B-Base",
        "qwen35_2b": "Qwen/Qwen3.5-2B-Base"}
LABEL = {"ours_2.5B_d": "ours, 2.5B tokens", "ours_10B_d": "ours, 10B tokens", "smollm2_135m": "SmolLM2-135M",
         "smollm2_360m": "SmolLM2-360M", "smollm2_1.7b": "SmolLM2-1.7B", "qwen35_0.8b": "Qwen3.5-0.8B-Base",
         "qwen35_2b": "Qwen3.5-2B-Base"}
SHORT = {"ours_2.5B_d": "ours\n2.5B tok", "ours_10B_d": "ours\n10B tok", "smollm2_135m": "SmolLM2\n135M",
         "smollm2_360m": "SmolLM2\n360M", "smollm2_1.7b": "SmolLM2\n1.7B", "qwen35_0.8b": "Qwen3.5\n0.8B",
         "qwen35_2b": "Qwen3.5\n2B"}
COLOR = {m: FS.SERIES[i] for i, m in enumerate(N10_MODELS)}
SETS = ("probe_id", "probe_ood")
GRID = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
UNIFORM_0_31 = float(np.mean([32 / (t + 1) for t in range(300, 512)]))
MISSING = []


# ===================================================================================== helpers
def load(p, expected=True):
    p = Path(p)
    if not p.exists():
        if expected:
            MISSING.append(str(p))
        return None
    return json.loads(p.read_text())


def prov(d):
    g = (d or {}).get("provenance", {}).get("git", {})
    return {"commit": g.get("commit"), "dirty": g.get("dirty")}


def crossing(ac: dict, thr: float):
    """First lag where the autocorrelation falls below thr (log2-lag interpolation; lag 0 has value 1)."""
    prev_l, prev_v = 0, 1.0
    for lag in sorted(int(k) for k in ac):
        v = ac[str(lag)]
        if v < thr:
            if prev_l == 0:
                return float((prev_v - thr) / (prev_v - v) * lag)
            x0, x1 = math.log2(prev_l), math.log2(lag)
            return float(2 ** (x0 + (prev_v - thr) / (prev_v - v) * (x1 - x0)))
        prev_l, prev_v = lag, v
    return None


def n9(curve, dist=GRID):
    I, d = np.asarray(curve, float), np.asarray(dist, float)
    near = np.abs(I - 0.5) < 0.1
    mid = max(I[(d >= 16) & (d <= 64)].min(), 1e-12)
    return {"mean_distance": float((d * I).sum() / I.sum()), "area": float(I[1:].mean()),
            "plateau": bool(any(near[i] and near[i + 1] for i in range(len(near) - 1))),
            "far_uptick_ratio": float(max(I[d == 128][0], I[d == 256][0]) / mid),
            "uptick_k128": float(I[d == 128][0] / mid), "uptick_k256": float(I[d == 256][0] / mid),
            "I_at": {str(int(k)): float(v) for k, v in zip(d, I)}}


def flat(ent: dict) -> dict:
    """Named scalars of one N7 layer entry (E1 path or N10 path)."""
    f = {"vs": ent["variance_share_context"]}
    f.update({f"ac{k}": v for k, v in ent["residual_autocorr"].items()})
    f["tau_1e"], f["tau_01"] = crossing(ent["residual_autocorr"], 1 / math.e), crossing(ent["residual_autocorr"], 0.1)
    for n in ("z", "e"):
        x = ent[f"x3_{n}"]
        eg = x["eigen"]
        f[f"{n}_rhoJ"], f[f"{n}_rhoA1"] = x["rho_J"], x["rho_A1"]
        f.update({f"{n}_mk{k}": v for k, v in x["markov"].items()})
        f[f"{n}_nreal"], f[f"{n}_ncplx"] = eg["n_real_slow"], eg["n_complex"]
        for kind, key in (("real", "abs_real"), ("cplx", "abs_complex")):
            if eg[key]:
                f[f"{n}_min{kind}"], f[f"{n}_med{kind}"], f[f"{n}_max{kind}"] = eg[key]
    for tname, key in (("res", "lookahead_residual_R2"), ("raw", "lookahead_raw_R2")):
        for k, v in ent.get(key, {}).items():
            f[f"{tname}_k{k}_state"], f[f"{tname}_k{k}_mean"] = v["from_state"], v["from_running_mean"]
            f[f"{tname}_k{k}_both"], f[f"{tname}_k{k}_inc"] = v["from_state_and_mean"], v["increment_state_beyond_mean"]
    for k, g in ent.get("gamma", {}).items():
        f[f"res_k{k}_gamma"] = g
    sp = ent.get("source_probe")
    if sp:
        f["sd_mu"] = sp["mu_doc"]
        for name in ("m_t", "e_t", "z_t"):
            f.update({f"sd_{name[0]}{p}": v for p, v in sp[name].items()})
    return f


def band(rows: list) -> dict:
    keys = set.intersection(*[set(r) for r in rows])
    return {k: [float(min(r[k] for r in rows)), float(max(r[k] for r in rows))]
            for k in sorted(keys) if all(r[k] is not None for r in rows)}


def n8_summary(entry: dict) -> dict:
    P = entry["perturbations"]
    out = {"n_docs": entry["n_docs"], "perturbations": P, "open_over_mid": {}}
    for span in ("16", "32"):
        o, m = P[f"open{span}"], P[f"mid{span}"]
        r = {f"cos_dist_L{l}": o["cos_dist"][l][0] / m["cos_dist"][l][0] for l in o["cos_dist"]}
        for key in ("m511_rel_change", "absdnll_mean", "dnll_mean"):
            r[key] = o[key][0] / m[key][0]
        out["open_over_mid"][span] = r
        # rough scale only: unpaired SE from the stored per-document 95% ranges (normal approximation); the
        # outputs keep no per-document values, so no paired test is possible
        se = lambda q: (q[2] - q[1]) / 3.92 / math.sqrt(entry["n_docs"])
        pairs = [(f"cos_dist_L{l}", o["cos_dist"][l], m["cos_dist"][l]) for l in o["cos_dist"]]
        pairs += [(k, o[k], m[k]) for k in ("m511_rel_change", "absdnll_mean", "dnll_mean")]
        out.setdefault("open_minus_mid_approx", {})[span] = {
            k: {"diff": a[0] - b[0], "se_unpaired_approx": math.hypot(se(a), se(b)),
                "z_approx": (a[0] - b[0]) / max(math.hypot(se(a), se(b)), 1e-12)} for k, a, b in pairs}
    att = entry["attention_mass_300_511_on_0_31"]
    allh = np.concatenate([np.ravel(h) for h in att.values()])
    out["attention_0_31"] = {
        "uniform_baseline": UNIFORM_0_31,
        "per_layer": {l: {"mean_over_heads": float(np.mean(h)), "max_head": float(np.max(h)), "n_heads": len(h),
                          "mean_rel_uniform": float(np.mean(h)) / UNIFORM_0_31,
                          "max_rel_uniform": float(np.max(h)) / UNIFORM_0_31} for l, h in att.items()},
        "all_heads": {"n": int(len(allh)), "mean_rel_uniform": float(allh.mean()) / UNIFORM_0_31,
                      "max_rel_uniform": float(allh.max()) / UNIFORM_0_31,
                      "share_above_2x_uniform": float((allh > 2 * UNIFORM_0_31).mean())}}
    return out


def x4_summary(d: dict) -> dict:
    if d.get("skipped"):
        return {"skipped": d["skipped"]}
    out = {"t0": d["t0"], "n_docs": d["n_docs"], "kernel_check": d["kernel_check"], "layers": {}}
    for l, v in d["layers"].items():
        out["layers"][l] = {}
        for s, heads in v.items():
            nh = [h["n_half_median"] for h in heads]
            nd = [h["decay_only_n_half_median"] for h in heads]
            out["layers"][l][s] = {"n_heads": len(heads), "n_half_median_over_heads": float(np.median(nh)),
                                   "decay_only_n_half_median_over_heads": float(np.median(nd)),
                                   "censored_share_mean": float(np.mean([h["censored_share"] for h in heads]))}
    return out


def hf_meta(mid: str) -> dict:
    if mid in N10_E1:
        return {"source": f"ours ({N10_E1[mid]}, exported Qwen3_5ForCausalLM, same HF code path)", "license": "own"}
    meta = {"repo": REPO[mid]}
    log = Path("data/external/download_log.jsonl")
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if r.get("item") == "n10_model" and r.get("repo") == REPO[mid]:
                meta.update({"revision": r["revision"], "license": r["license"], "bytes": r["bytes"],
                             "downloaded": r["date"]})
    cfgs = sorted((HF / f"models--{REPO[mid].replace('/', '--')}" / "snapshots").glob("*/config.json"))
    if cfgs:
        c = json.loads(cfgs[0].read_text())
        t = c.get("text_config", c)
        lt = t.get("layer_types") or ["full_attention"] * t["num_hidden_layers"]
        meta.update({"architectures": c.get("architectures"), "num_hidden_layers": t["num_hidden_layers"],
                     "hidden_size": t["hidden_size"], "num_attention_heads": t["num_attention_heads"],
                     "num_key_value_heads": t.get("num_key_value_heads"), "vocab_size": t["vocab_size"],
                     "layer_types": {k: lt.count(k) for k in sorted(set(lt))}, "config_snapshot": cfgs[0].parent.name})
    return meta


# ===================================================================================== compile
def compile_metrics() -> dict:
    out = {"meta": {}, "n7": {"models": {}, "seed_band_2.5B": {}}, "n8": {}, "n9": {"models": {}},
           "n9_by_target": {}, "n10": {"models": {}}, "checks": {}}
    inputs = {}
    # ---- N7
    for m in N7_MODELS:
        d = load(E1 / m / "two_timescale.json")
        if not d:
            continue
        inputs[f"n7/{m}"] = prov(d)
        lay = {l: dict(v, derived={"tau_1e": crossing(v["residual_autocorr"], 1 / math.e),
                                   "tau_01": crossing(v["residual_autocorr"], 0.1)}) for l, v in d["layers"].items()}
        out["n7"]["models"][m] = {"n_docs": d["n_docs"], "set": "probe_id", "layers": lay}
    have = [m for m in SEEDS if m in out["n7"]["models"]]
    if have:
        for l in out["n7"]["models"][have[0]]["layers"]:
            out["n7"]["seed_band_2.5B"][l] = band([flat(out["n7"]["models"][m]["layers"][l]) for m in have])
        out["n7"]["seed_band_2.5B"]["_seeds"] = have
    # ---- N8
    for m in N8_MODELS:
        d = load(E1 / m / "anchoring.json")
        if d:
            inputs[f"n8/{m}"] = prov(d)
            out["n8"][m] = {s: n8_summary(v) for s, v in d["sets"].items()}
    # ---- N9 (pooled curves of every stored X5 run, both sets) and per-target curves
    for m in N9_MODELS:
        d = load(E1 / m / "influence.json")
        if not d:
            continue
        inputs[f"n9/{m}"] = prov(d)
        out["n9"]["models"][m] = {s: {l: dict(n9(e["normalized_mean"], d["distances"]), n=e["n"],
                                             half_distance_old=e["half_influence_distance"])
                                      for l, e in d["sets"][s].items()} for s in SETS}
    summ = {}
    for s in SETS:
        for l in ("20", "24", "26", "28"):
            st = [out["n9"]["models"][m][s][l]["mean_distance"] for m in N9_STABLE if m in out["n9"]["models"]]
            dc = [out["n9"]["models"][m][s][l]["mean_distance"] for m in N9_DECAYED if m in out["n9"]["models"]]
            if st and dc:
                summ.setdefault(s, {})[l] = {"stable_mean_distance_range": [min(st), max(st)],
                                             "decayed_mean_distance_range": [min(dc), max(dc)]}
    out["n9"]["stable_vs_decayed"] = summ
    pt = load(E1 / "s0_10B_d" / "influence_pt.json")
    if pt:
        inputs["n9_by_target/s0_10B_d"] = prov(pt)
        out["n9_by_target"]["s0_10B_d"] = {
            "targets": pt["targets"], "R": pt["R"], "bf16_vs_fp32": pt["bf16_vs_fp32"],
            "sets": {s: {l: {t: dict(n9(c["normalized_mean"], pt["distances"]), n=c["n"]) for t, c in v.items()}
                         for l, v in pt["sets_by_target"][s].items()} for s in SETS},
            "pooled": {s: {l: n9(e["normalized_mean"], pt["distances"]) for l, e in pt["sets"][s].items()} for s in SETS}}
        if "s0_10B_d" in out["n9"]["models"]:  # same documents and probe seeds as influence.json: a rerun check
            out["checks"]["n9_influence_pt_vs_influence_s0_10B_d"] = {
                s: {l: [out["n9"]["models"]["s0_10B_d"][s][l]["mean_distance"],
                        out["n9_by_target"]["s0_10B_d"]["pooled"][s][l]["mean_distance"]]
                    for l in ("12", "20", "24", "28")} for s in SETS}
    # ---- N10
    for m in N10_MODELS:
        ent = {"meta": hf_meta(m)}
        st, dc = load(N10 / m / "states.json"), load(N10 / m / "docs.json")
        if st:
            ent["meta"].update({"n_layers": st["n_layers"], "d": st["d"], "layers": st["layers"]})
        if dc:
            ent["meta"]["docs"] = dc
        for s in SETS:
            d = load(N10 / m / f"n7_{s}.json")
            if d:
                inputs[f"n10/{m}/n7_{s}"] = prov(d)
                ent.setdefault("n7", {})[s] = {"n_docs": d["n_docs"], "layers": {
                    l: dict(v, derived={"tau_1e": crossing(v["residual_autocorr"], 1 / math.e),
                                        "tau_01": crossing(v["residual_autocorr"], 0.1)})
                    for l, v in d["layers"].items()}}
        x = load(N10 / m / "x5.json")
        if x:
            inputs[f"n10/{m}/x5"] = prov(x)
            n = (st or {}).get("n_layers")
            ent["x5"] = {s: {l: dict(n9(x["sets"][s][l]["normalized_mean"], x["distances"]), n=x["sets"][s][l]["n"],
                                     rel_depth=(int(l) / n if n else None)) for l in x["sets"][s]} for s in SETS}
            ent["x5_by_target"] = {s: {l: {t: n9(c["normalized_mean"], x["distances"]) for t, c in v.items()}
                                       for l, v in x["sets_by_target"][s].items()} for s in SETS}
        for s in SETS:
            d = load(N10 / m / f"n8_{s}.json")
            if d:
                inputs[f"n10/{m}/n8_{s}"] = prov(d)
                ent.setdefault("n8", {"late_layers": d["late_layers"], "m511_layer": d["m511_layer"]})[s] = \
                    n8_summary(d["sets"][s])
        x4 = load(N10 / m / "x4.json", expected=m.startswith(("qwen", "ours_10B")))
        if x4:
            inputs[f"n10/{m}/x4"] = prov(x4)
            ent["x4"] = x4_summary(x4)
        ck = load(N10 / m / "check.json", expected=False)
        if ck:
            ent["check"] = {k: ck[k] for k in ("docs", "nll_mean_hf", "nll_mean_ours", "ok")}
            ent["check"]["min_cos"] = min(v["cos_mean"] for v in ck["layers"].values())
        out["n10"]["models"][m] = ent
    # ---- checks: the HF path (N10) against the E1 path for our models (same documents for our tokenizer)
    for m, e1 in N10_E1.items():
        a = out["n7"]["models"].get(e1, {}).get("layers", {})
        b = out["n10"]["models"].get(m, {}).get("n7", {}).get("probe_id", {}).get("layers", {})
        keys = ("vs", "ac1", "ac8", "z_rhoJ", "z_rhoA1", "z_mk8", "e_mk8", "z_ncplx", "res_k1_inc")
        out["checks"].setdefault("n7_hf_vs_e1_path", {})[m] = {
            l: {k: [flat(a[l])[k], flat(b[l])[k]] for k in keys} for l in ("24", "28") if l in a and l in b}
        e1x = out["n9"]["models"].get(e1)
        hx = out["n10"]["models"].get(m, {}).get("x5")
        if e1x and hx:
            out["checks"].setdefault("x5_hf_vs_e1_path_mean_distance", {})[m] = {
                s: {l: [e1x[s][l]["mean_distance"], hx[s][l]["mean_distance"]] for l in hx[s]} for s in SETS}
        a8, b8 = out["n8"].get(e1), out["n10"]["models"].get(m, {}).get("n8")
        if a8 and b8:
            out["checks"].setdefault("n8_hf_vs_e1_path", {})[m] = {
                s: {p: {"m511": [a8[s]["perturbations"][p]["m511_rel_change"][0],
                                 b8[s]["perturbations"][p]["m511_rel_change"][0]],
                        "cos_L28": [a8[s]["perturbations"][p]["cos_dist"]["28"][0],
                                    b8[s]["perturbations"][p]["cos_dist"]["28"][0]]}
                    for p in ("open16", "mid16")} for s in SETS}
    out["meta"] = {"generated": time.strftime("%Y-%m-%d %H:%M"), "script": "scripts/a1_report.py", "inputs": inputs,
                   "missing": MISSING, "uniform_attention_0_31": UNIFORM_0_31,
                   "notes": ["N7 on the E1 path: probe_id, 2,000 documents x 512 positions, R4 coordinates (whitened "
                             "PCA-256), split train 1,200 / val 300 / test 500.",
                             "N10 on the HF path: per-model R4 fit; probe_ood split 60/15/25 (seeded); Qwen3.5 "
                             "re-tokenized (1,969 / 971 documents kept).",
                             "dirty=True provenance flags on N10 outputs come from one untracked report file "
                             "(git status --porcelain counts untracked files); no analysis source changed between "
                             "the provenance commits."]}
    return out


# ===================================================================================== figures
def save(fig, name, rect=None):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    print("wrote", FIG / name)


def fig_variance_share(M):
    n7 = M["n7"]["models"]
    if not n7:
        return
    layers = sorted(int(l) for l in next(iter(n7.values()))["layers"])
    fig, ax = plt.subplots(figsize=(7, 4))
    seeds = [m for m in SEEDS if m in n7]
    v = np.array([[n7[m]["layers"][str(l)]["variance_share_context"] for l in layers] for m in seeds])
    ax.fill_between(layers, v.min(0), v.max(0), color=FS.SERIES[0], alpha=0.18, lw=0)
    ax.plot(layers, v.mean(0), "-o", c=FS.SERIES[0], label=f"2.5B tokens: {len(seeds)} seeds, mean and range")
    for m, c, lab in (("s0_5B_d", FS.SERIES[1], "5B tokens (seed 0)"), ("s0_10B_d", FS.SERIES[2], "10B tokens (seed 0)"),
                      ("s0_init", FS.NEUTRAL, "untrained (control)")):
        if m in n7:
            ax.plot(layers, [n7[m]["layers"][str(l)]["variance_share_context"] for l in layers], "-o", c=c, label=lab)
    ax.set_xticks(layers)
    ax.set_xlabel("layer"), ax.set_ylabel("between-document share of variance (R4)")
    ax.set_ylim(0, None), ax.legend(loc="upper left")
    ax.set_title("N7: share of μ_doc in the state variance by depth (probe_id, 2,000 documents)")
    save(fig, "A1_variance_share_by_depth.png")


def fig_autocorr(M):
    n7 = M["n7"]["models"]
    if "s0_10B_d" not in n7:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    m = "s0_10B_d"
    layers = sorted(int(l) for l in n7[m]["layers"])
    lags = sorted(int(k) for k in n7[m]["layers"]["4"]["residual_autocorr"])
    for l, c in zip(layers, FS.ramp(len(layers))):
        ac = n7[m]["layers"][str(l)]["residual_autocorr"]
        axs[0].plot(lags, [ac[str(k)] for k in lags], "-o", c=c, label=f"layer {l}")
    axs[0].set_title("all depths, s0_10B_d")
    ax = axs[1]
    seeds = [s for s in SEEDS if s in n7]
    v = np.array([[n7[s]["layers"]["24"]["residual_autocorr"][str(k)] for k in lags] for s in seeds])
    ax.fill_between(lags, v.min(0), v.max(0), color=FS.SERIES[0], alpha=0.18, lw=0)
    ax.plot(lags, v.mean(0), "-o", c=FS.SERIES[0], label=f"2.5B tokens ({len(seeds)} seeds, mean and range)")
    for s, c, lab in (("s0_10B_d", FS.SERIES[2], "10B tokens"), ("s0_init", FS.NEUTRAL, "untrained")):
        ac = n7[s]["layers"]["24"]["residual_autocorr"]
        ax.plot(lags, [ac[str(k)] for k in lags], "-o", c=c, label=lab)
    r1 = n7["s0_10B_d"]["layers"]["24"]["residual_autocorr"]["1"]
    ax.plot(lags, [r1 ** k for k in lags], "--", c=FS.INK2, lw=1.1, label="single exponential from lag 1 (ρ₁ᵏ), 10B")
    ax.set_title("layer 24: seeds, scale, control")
    for a in axs:
        a.set_xscale("log", base=2), a.set_xticks(lags, [str(k) for k in lags]), a.axhline(0, c=FS.AXIS, lw=0.8)
        a.axhline(1 / math.e, c=FS.AXIS, lw=0.8, ls=":")
        a.set_xlabel("lag (tokens)"), a.legend(ncol=1 if a is ax else 2)
    axs[0].set_ylabel("autocorrelation of e = z − μ_doc")
    fig.suptitle("N7: residual autocorrelation (probe_id, R4; dotted line at 1/e)", color=FS.INK)
    save(fig, "A1_residual_autocorr.png")


def fig_eigen(M):
    n7 = M["n7"]["models"]
    for m in ("s0_2.5B_d", "s0_10B_d"):
        if m not in n7:
            continue
        L = n7[m]["layers"]
        layers = sorted(int(l) for l in L)
        x = np.arange(len(layers))
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        ax = axs[0]
        spec = [("z", "real", FS.SERIES[0], -0.3), ("e", "real", FS.SERIES[0], -0.1), ("z", "complex", FS.SERIES[1], 0.1),
                ("e", "complex", FS.SERIES[1], 0.3)]
        for n, kind, c, off in spec:
            key = "n_real_slow" if kind == "real" else "n_complex"
            vals = [L[str(l)][f"x3_{n}"]["eigen"][key] for l in layers]
            lab = f"{kind} ({'|Im λ| ≤ 0.05' if kind == 'real' else '|Im λ| > 0.05'}), fit on {'z' if n == 'z' else 'e'}"
            if n == "z":
                ax.bar(x + off, vals, 0.19, color=c, label=lab)
            else:
                ax.bar(x + off, vals, 0.19, facecolor="none", edgecolor=c, hatch="////", lw=0.8, label=lab)
        ax.set_xticks(x, [str(l) for l in layers]), ax.set_xlabel("layer"), ax.set_ylabel("eigenvalues of A₁ (of 256)")
        ax.legend(fontsize=7), ax.set_title("counts")
        ax = axs[1]
        for n, ls in (("z", "-"), ("e", "--")):
            ax.plot(layers, [L[str(l)][f"x3_{n}"]["eigen"]["abs_real"][2] for l in layers], ls, marker="o",
                    c=FS.SERIES[0], label=f"real: max |λ|, fit on {n}")
            ax.plot(layers, [L[str(l)][f"x3_{n}"]["eigen"]["abs_real"][1] for l in layers], ls, marker="s", ms=3.5,
                    c=FS.SERIES[2], label=f"real: median |λ|, fit on {n}")
            ax.plot(layers, [L[str(l)][f"x3_{n}"]["eigen"]["abs_complex"][1] for l in layers], ls, marker="o",
                    c=FS.SERIES[1], label=f"complex: median |λ|, fit on {n}")
        ax.axhline(0.9, c=FS.AXIS, lw=0.9, ls=":")
        ax.set_xticks(layers), ax.set_xlabel("layer"), ax.set_ylabel("|λ|"), ax.set_ylim(0, 1)
        ax.legend(fontsize=7, ncol=2, loc="lower right"), ax.set_title("moduli (dotted: persistent, |λ| = 0.9)")
        fig.suptitle(f"N7: eigenvalues of A₁ on the state z (solid) and on the residual e = z − μ_doc (hatched / dashed),"
                     f" {m}", color=FS.INK, fontsize=10)
        save(fig, f"A1_eigen_split_{m}.png")


def fig_anchoring(M):
    n8 = M["n8"]
    if not n8:
        return
    combos = [(m, s) for s in SETS for m in N8_MODELS if m in n8]
    measures = [("cos_dist_L28", "cosine distance, layer 28"), ("m511_rel_change", "change of m₅₁₁ (layer 24)"),
                ("absdnll_mean", "|ΔNLL| per token")]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, span in zip(axs[:2], ("16", "32")):
        x = np.arange(len(combos))
        for i, (key, lab) in enumerate(measures):
            ax.bar(x + (i - 1) * 0.26, [n8[m][s]["open_over_mid"][span][key] for m, s in combos], 0.24,
                   color=FS.SERIES[i], label=lab)
        ax.axhline(1, c=FS.INK2, lw=0.9, ls="--")
        ax.set_xticks(x, [f"{m.replace('s0_', '').replace('_d', '')}\n{s}" for m, s in combos])
        ax.set_ylabel(f"opening / middle (spans of {span} tokens)"), ax.set_title(f"positions 0–{int(span) - 1} vs "
                                                                                    f"200–{199 + int(span)}")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8)
    ax = axs[2]
    for i, (m, s) in enumerate(combos):
        att = n8[m][s]["attention_0_31"]["per_layer"]
        ls = sorted(int(l) for l in att)
        ax.plot(ls, [att[str(l)]["mean_rel_uniform"] for l in ls], "-o" if s == "probe_id" else "--o",
                c=FS.SERIES[N8_MODELS.index(m) + 3], label=f"{m}, {s}")
    ax.axhline(1, c=FS.INK2, lw=0.9, ls="--")
    ax.set_xticks(ls), ax.set_xlabel("attention layer"), ax.set_ylabel("attention mass on 0–31 / uniform")
    ax.set_title("attention from 300–511 onto 0–31 (head mean)"), ax.legend(fontsize=7)
    fig.suptitle("N8: late-state change (positions 300–511) from replacing the opening vs an equal span in the middle "
                 "(means over 500 / 300 documents)", color=FS.INK, fontsize=10)
    save(fig, "A1_opening_anchoring.png", rect=(0, 0.07, 1, 1))


def log_plain(ax):
    """Log y axis with plain tick labels (0.5, 1, 2, 10 rather than powers of ten)."""
    from matplotlib.ticker import FuncFormatter

    ax.set_yscale("log")
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(FuncFormatter(
        lambda v, _: f"{v:g}" if v > 0 and round(v / 10 ** math.floor(math.log10(v))) in (2, 5) else ""))


def per_depth(M, fn, s="probe_ood"):
    res = {}
    for m, e in M["n10"]["models"].items():
        d = e.get("n7", {}).get(s)
        if d:
            res[m] = {float(v["rel_depth"]): fn(v) for v in d["layers"].values()}
    return res


def lines(ax, vals, logy=False):
    for m in [m for m in N10_MODELS if m in vals]:
        xs = sorted(vals[m])
        ax.plot(xs, [vals[m][x] for x in xs], "-o", c=COLOR[m], label=LABEL[m])
    ax.set_xlabel("relative depth")
    if logy:
        log_plain(ax)


def fig_cross_model(M):
    mods = M["n10"]["models"]
    if not mods:
        return
    # variance share
    fig, ax = plt.subplots(figsize=(7, 4))
    lines(ax, per_depth(M, lambda v: v["variance_share_context"]))
    ax.set_ylabel("between-document share of variance (R4)"), ax.set_ylim(0, None), ax.legend(fontsize=7)
    ax.set_title("N10: share of μ_doc in the state variance (probe_ood)")
    save(fig, "A1_cross_model_variance_share.png")
    # rho
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, lab in ((axs[0], "rho_J", "ρ(A₁ − I)"), (axs[1], "rho_A1", "ρ(A₁)")):
        lines(ax, per_depth(M, lambda v, k=key: v["x3_z"][k]))
        ax.set_ylabel(lab), ax.set_ylim(0, 0.7)
        ax.axhline(0.6, c=FS.AXIS, ls=":", lw=0.9) if key == "rho_A1" else None
    axs[0].legend(fontsize=7), fig.suptitle("N10: rotational share of the fitted linear dynamics on z (probe_ood; "
                                            "dotted: EJ §5 'rotational' bar for ρ(A₁))", color=FS.INK, fontsize=10)
    save(fig, "A1_cross_model_rho.png")
    # eigen split: complex share and the largest real modulus on z vs e at the last layer
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    lines(axs[0], per_depth(M, lambda v: v["x3_z"]["eigen"]["n_complex"] / 256))
    axs[0].set_ylabel("share of complex eigenvalues of A₁ (z)"), axs[0].set_ylim(0, None), axs[0].legend(fontsize=7)
    ax = axs[1]
    ms = [m for m in N10_MODELS if m in mods and "n7" in mods[m]]
    for i, m in enumerate(ms):
        L = mods[m]["n7"]["probe_ood"]["layers"]
        last = L[max(L, key=int)]
        zv, ev = last["x3_z"]["eigen"]["abs_real"][2], last["x3_e"]["eigen"]["abs_real"][2]
        ax.plot([i, i], [ev, zv], c=COLOR[m], lw=1.4)
        ax.plot(i, zv, "o", c=COLOR[m]), ax.plot(i, ev, "o", mfc=FS.SURFACE, mec=COLOR[m])
    ax.plot([], [], "o", c=FS.INK2, label="fit on z"), ax.plot([], [], "o", mfc=FS.SURFACE, mec=FS.INK2, label="fit on e")
    ax.axhline(0.9, c=FS.AXIS, ls=":", lw=0.9)
    ax.set_xticks(range(len(ms)), [SHORT[m] for m in ms], fontsize=7)
    ax.set_ylabel("largest |λ| among real eigenvalues, last layer"), ax.legend(fontsize=7)
    fig.suptitle("N10: eigenvalue populations of A₁ (probe_ood)", color=FS.INK)
    save(fig, "A1_cross_model_eigen_split.png")
    # Markov inconsistency at k = 8, z vs e
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, r in zip(axs, (0.75, 1.0)):
        for i, m in enumerate(ms):
            L = [v for v in mods[m]["n7"]["probe_ood"]["layers"].values() if abs(v["rel_depth"] - r) < 1e-6][0]
            zv, ev = L["x3_z"]["markov"]["8"], L["x3_e"]["markov"]["8"]
            ax.plot([i, i], [zv, ev], c=COLOR[m], lw=1.4), ax.plot(i, zv, "o", c=COLOR[m])
            ax.plot(i, ev, "o", mfc=FS.SURFACE, mec=COLOR[m])
        ax.set_xticks(range(len(ms)), [SHORT[m] for m in ms], fontsize=7)
        ax.set_title(f"relative depth {r}")
    axs[0].plot([], [], "o", c=FS.INK2, label="fit on z"), axs[0].plot([], [], "o", mfc=FS.SURFACE, mec=FS.INK2,
                                                                       label="fit on e")
    axs[0].set_ylabel("‖A₈ − A₁⁸‖ / ‖A₈‖"), axs[0].legend(fontsize=7)
    fig.suptitle("N10: departure from first-order Markov at k = 8 (probe_ood; 0 = Markov)", color=FS.INK)
    save(fig, "A1_cross_model_markov.png")
    # lookahead
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    lines(axs[0], per_depth(M, lambda v: v["lookahead_residual_R2"]["1"]["increment_state_beyond_mean"]))
    axs[0].set_ylabel("R² gain of [z_t; m_t] over m_t, target e_{t+1}"), axs[0].set_ylim(0, None)
    lines(axs[1], per_depth(M, lambda v: v["lookahead_raw_R2"]["8"]["increment_state_beyond_mean"]))
    axs[1].set_ylabel("R² gain of [z_t; m_t] over m_t, target z_{t+8}"), axs[1].axhline(0, c=FS.AXIS, lw=0.8)
    axs[0].legend(fontsize=7)
    fig.suptitle("N10: lookahead the current state adds to the running mean (ridge, test documents, probe_ood)",
                 color=FS.INK)
    save(fig, "A1_cross_model_lookahead.png")
    # X5 mean influence distance
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, s in zip(axs, ("probe_ood", "probe_id")):
        vals = {m: {e["x5"][s][l]["rel_depth"]: e["x5"][s][l]["mean_distance"] for l in e["x5"][s]}
                for m, e in mods.items() if "x5" in e}
        lines(ax, vals, logy=True)
        ax.set_title(s)
    axs[0].set_ylabel("mean influence distance Σk·I / ΣI (tokens)"), axs[0].legend(fontsize=7)
    fig.suptitle("N10: X5 mean influence distance (k ≤ 256; 32 / 64 documents × 3 targets)", color=FS.INK)
    save(fig, "A1_cross_model_influence_distance.png")
    # far uptick by target, last layer
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    xm = [m for m in N10_MODELS if m in mods and "x5_by_target" in mods[m]]
    for ax, s in zip(axs, ("probe_ood", "probe_id")):
        for j, (t, c) in enumerate(zip(("256", "384", "511"), FS.SERIES[:3])):
            v = []
            for m in xm:
                bt = mods[m]["x5_by_target"][s]
                v.append(bt[max(bt, key=int)][t]["uptick_k256"])
            ax.bar(np.arange(len(xm)) + (j - 1) * 0.26, v, 0.24, color=c,
                   label=f"target {t}: k = 256 is position {int(t) - 256}")
        ax.axhline(1, c=FS.INK2, lw=0.9, ls="--"), log_plain(ax), ax.set_title(s)
        ax.set_xticks(range(len(xm)), [SHORT[m] for m in xm], fontsize=7)
    axs[0].set_ylabel("I(k = 256) / min I(16–64), last layer"), axs[0].legend(fontsize=7)
    fig.suptitle("N9/N10: the far-distance uptick by target position", color=FS.INK)
    save(fig, "A1_cross_model_far_uptick.png")
    # N8 anchoring: opening / middle
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    am = [m for m in N10_MODELS if m in mods and "n8" in mods[m]]
    for ax, s in zip(axs, ("probe_ood", "probe_id")):
        for j, (key, lab) in enumerate((("cos_last", "cosine distance, last layer"), ("m511_rel_change",
                                                                                      "change of m₅₁₁ (depth 0.86)"),
                                        ("absdnll_mean", "|ΔNLL| per token"))):
            v = []
            for m in am:
                r = mods[m]["n8"][s]["open_over_mid"]["16"]
                v.append(r[f"cos_dist_L{mods[m]['n8']['late_layers'][-1]}"] if key == "cos_last" else r[key])
            ax.bar(np.arange(len(am)) + (j - 1) * 0.26, v, 0.24, color=FS.SERIES[j], label=lab)
        ax.axhline(1, c=FS.INK2, lw=0.9, ls="--"), ax.set_title(s)
        ax.set_xticks(range(len(am)), [SHORT[m] for m in am], fontsize=7)
    axs[0].set_ylabel("opening / middle (16-token spans)"), axs[0].legend(fontsize=7)
    fig.suptitle("N10: replacing positions 0–15 vs 200–215, effect at positions 300–511", color=FS.INK)
    save(fig, "A1_cross_model_anchoring.png")
    # attention mass onto the opening
    fig, ax = plt.subplots(figsize=(9, 4))
    vals = {}
    for m in am:
        n = mods[m]["meta"]["n_layers"]
        att = mods[m]["n8"]["probe_ood"]["attention_0_31"]["per_layer"]
        vals[m] = {int(l) / n: v["mean_rel_uniform"] for l, v in att.items()}
    lines(ax, vals, logy=True)
    ax.axhline(1, c=FS.INK2, lw=0.9, ls="--")
    ax.set_ylabel("attention mass on 0–31 / uniform (head mean)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("N10: attention from 300–511 onto positions 0–31, attention layers (probe_ood)")
    save(fig, "A1_cross_model_attention_opening.png")
    # X4 retention (hybrids)
    hy = [m for m in N10_MODELS if m in mods and "x4" in mods[m] and "layers" in mods[m]["x4"]]
    if hy:
        fig, ax = plt.subplots(figsize=(9.5, 4))
        for m in hy:
            n = mods[m]["meta"]["n_layers"]
            L = mods[m]["x4"]["layers"]
            ls = sorted(int(l) for l in L)
            ax.plot([l / n for l in ls], [L[str(l)]["probe_ood"]["n_half_median_over_heads"] for l in ls], "-o",
                    c=COLOR[m], label=f"{LABEL[m]}: n½")
            ax.plot([l / n for l in ls], [L[str(l)]["probe_ood"]["decay_only_n_half_median_over_heads"] for l in ls],
                    ":", marker="o", mfc=FS.SURFACE, c=COLOR[m], label=f"{LABEL[m]}: decay only")
        log_plain(ax), ax.set_xlabel("relative depth"), ax.set_ylabel("key-side half-life (tokens; head median)")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1)), ax.set_title("N10: X4 DeltaNet retention, Gated DeltaNet layers (probe_ood)")
        save(fig, "A1_cross_model_retention.png")


def main():
    M = compile_metrics()
    OUT.write_text(json.dumps(M, indent=1, default=str))
    print("wrote", OUT, "| missing inputs:", MISSING or "none")
    fig_variance_share(M)
    fig_autocorr(M)
    fig_eigen(M)
    fig_anchoring(M)
    fig_cross_model(M)


if __name__ == "__main__":
    main()
