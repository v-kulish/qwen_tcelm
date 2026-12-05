"""E1 report data: reports/E1_metrics.json, the G1 verdict on the predefined grid, and figures (reports/E1_figs/).
  python scripts/e1_report.py
Reads the per-model outputs in analysis_cache/e1/<model>/ (core.json, post.json, formatting.json, probes.json,
controls.json) and analysis_cache/e1/pairs/. Works with partial results (missing pieces are skipped / None).

G1 (TASK_P6_E1 §10), per (layer, representation in R1, R2-k, R3, R4), on s0_2.5B_d AND s0_10B_d:
 (a) erank >= 0.25 dim on probe_id and probe_ood
 (b) mean cross-seed linear CKA >= 0.7 at 2.5B (10 pairs) and 5B (3 pairs); or: the held-out Procrustes residual
     between seeds <= 0.5 (both scales) and the checkpoint-to-checkpoint residuals s0_4.0B_s -> s0_8.0B_s ->
     s0_10B_d each <= 0.1 (our reading of "changes by <= 0.1 between s0_4.0B_s, s0_8.0B_s and s0_10B_d"; only seed 0
     has stable-phase checkpoints)
 (c) held-out OLS R^2 of |v_t| on the artifact features < 0.5 and eta^2 of velocity by token type < 0.5
 (d) F2 mAP context gain over the embedding-only probe > 0 with the CI excluding 0, and F3 gain over the copy
     baseline > 0 with the CI excluding 0 for at least two horizons k >= 4 (input: the target layer itself). Probes use
     the standardized layer state; invertible representations (R1, R3) give the same linear probes, so (d) is
     evaluated per layer (a limitation for the dimension-reducing R2-k / R4, stated in the report).
"""
import itertools
import json
import re
from pathlib import Path

import numpy as np

CACHE = Path("analysis_cache/e1")
E1_ID = re.compile(r"s\d+_")  # E1 model ids (not "pairs", not the A-track arms that share the cache)
OUT = Path("reports")
FIGS = OUT / "E1_figs"
GATE_REPS = ["R1", "R2-128", "R2-256", "R2-512", "R3", "R4"]
DIMS = {"R1": 1024, "R2-128": 128, "R2-256": 256, "R2-512": 512, "R3": 1024, "R4": 256, "R0": 1024, "R5": 256}
ATTN = {4, 8, 12, 16, 20, 24, 28}
N25_PLANNED = 10  # 5 seeds at 2.5B; set to 3 if the owner cuts s3/s4 (TASK add-ons §1.3)


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def collect():
    models = {}
    for d in sorted(p for p in CACHE.iterdir() if p.is_dir() and E1_ID.match(p.name)) if CACHE.exists() else []:
        m = {k: load(d / f"{k}.json") for k in ("core", "post", "formatting", "probes", "controls")}
        for v in m.values():
            if isinstance(v, dict):
                v.pop("provenance", None)
        if any(m.values()):
            models[d.name] = m
    pairs = {}
    for p in sorted((CACHE / "pairs").glob("*.json")) if (CACHE / "pairs").exists() else []:
        r = load(p)
        if r:
            r.pop("provenance", None)
            pairs[p.stem] = r
    return models, pairs


def pair(pairs, a, b):
    return (pairs.get(f"{a}__{b}") or pairs.get(f"{b}__{a}") or {}).get("result")


def mean_cross_seed(pairs, seeds, l, rep, metric):
    """Mean over the seed pairs computed so far (n returned; the verdict marks rows with fewer pairs than planned as
    provisional, TASK add-ons §1.3: 10 pairs at 2.5B with 5 seeds, 3 if s3/s4 are cut; 3 pairs at 5B)."""
    vals = []
    for a, b in itertools.combinations(seeds, 2):
        r = pair(pairs, a, b)
        if r is not None and str(l) in r:
            vals.append(r[str(l)][rep][metric])
    return (float(np.mean(vals)) if vals else None), len(vals)


def g1(models, pairs, tl):
    s25 = [f"s{k}_2.5B_d" for k in range(5)]
    s5 = [f"s{k}_5B_d" for k in range(3)]
    grid = {}
    for l in tl:
        for rep in GATE_REPS:
            row = {}
            for m in ("s0_2.5B_d", "s0_10B_d"):
                c, p, pr = (models.get(m) or {}).get("core"), (models.get(m) or {}).get("post"), \
                    (models.get(m) or {}).get("probes")
                a = c and c["layers"][str(l)][rep]
                crit_a = None if not a else (a["probe_id"]["erank"] >= 0.25 * DIMS[rep]
                                             and a["probe_ood"]["erank"] >= 0.25 * DIMS[rep])
                vrep = rep if rep in ("R1", "R3", "R4") else ("R2-256" if rep.startswith("R2") else rep)
                crit_c = None
                if p and c:
                    r2 = p["velocity"][str(l)][vrep]["norm"]["ols_r2_heldout"]
                    eta = c["layers"][str(l)]["eta2"][vrep]["velocity_by_type"]
                    crit_c = {"ols_r2": r2, "eta2_type": eta, "pass": r2 < 0.5 and eta < 0.5,
                              "rep_used": vrep}
                crit_d = None
                if pr:
                    f2 = (pr["f2"].get(str(l)) or {}).get("context_gain_map")
                    f3 = ((pr["f3"].get(str(l)) or {}).get("inself") or (pr["f3"].get(str(l)) or {}).get("in28") or {})
                    k4 = [k for k, v in f3.items() if int(k) >= 4 and v["gain"]["lo"] > 0]
                    crit_d = {"f2_gain": f2, "f3_k_ge4_positive": k4,
                              "pass": bool(f2 and f2["lo"] > 0 and len(k4) >= 2)}
                row[m] = {"a": crit_a, "c": crit_c, "d": crit_d}
            cka25, n25 = mean_cross_seed(pairs, s25, l, rep, "cka")
            cka5, n5 = mean_cross_seed(pairs, s5, l, rep, "cka")
            pro25, _ = mean_cross_seed(pairs, s25, l, rep, "residual_heldout")
            pro5, _ = mean_cross_seed(pairs, s5, l, rep, "residual_heldout")
            ck = [pair(pairs, "s0_4.0B_s", "s0_8.0B_s"), pair(pairs, "s0_8.0B_s", "s0_10B_d")]
            ck = [c[str(l)][rep]["residual_heldout"] if c and str(l) in c else None for c in ck]
            b_cka = None if cka25 is None or cka5 is None else (cka25 >= 0.7 and cka5 >= 0.7)
            b_pro = None if pro25 is None or pro5 is None or None in ck else (
                pro25 <= 0.5 and pro5 <= 0.5 and all(x <= 0.1 for x in ck))
            row["b"] = {"mean_cka_2.5B": cka25, "n_pairs_2.5B": n25, "mean_cka_5B": cka5, "n_pairs_5B": n5,
                        "procrustes_2.5B": pro25, "procrustes_5B": pro5, "procrustes_checkpoints": ck,
                        "pass": None if b_cka is None and b_pro is None else bool(b_cka or b_pro),
                        "complete": n25 >= N25_PLANNED and n5 >= 3}
            ok = [row["b"]["pass"]] + [row[m][k] if k == "a" else (row[m][k] or {}).get("pass") if row[m][k] else None
                                        for m in ("s0_2.5B_d", "s0_10B_d") for k in ("a", "c", "d")]
            row["all_pass"] = None if any(x is None for x in ok) else all(ok)
            grid[f"{l}/{rep}"] = row
    passing = [k for k, v in grid.items() if v["all_pass"]]
    undecided = [k for k, v in grid.items() if v["all_pass"] is None]
    provisional = any(not v["b"]["complete"] for v in grid.values())
    return {"grid": grid, "passing": passing, "undecided": undecided, "provisional": provisional,
            "pairs_planned": {"2.5B": N25_PLANNED, "5B": 3},
            "verdict": ("PASS" if passing else ("INCOMPLETE" if undecided else "FAIL"))
                       + (" (provisional: fewer seed pairs than planned)" if provisional and not undecided else "")}


def figures(models, pairs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(parents=True, exist_ok=True)
    L = list(range(29))
    for m, d in models.items():
        c = d.get("core")
        if not c:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        for rep in ("R0", "R1", "R3", "R2-256", "R4"):
            ax[0].plot(L, [c["layers"][str(l)][rep]["probe_id"]["erank_frac"] for l in L], label=rep)
            ax[1].plot(L, [c["layers"][str(l)][rep]["probe_id"]["pr_frac"] for l in L], label=rep)
        ax[0].set_title(f"effective rank / dim ({m})"), ax[1].set_title("participation ratio / dim")
        for a in ax:
            a.set_xlabel("layer"), a.legend(fontsize=7)
            for x in ATTN:
                a.axvline(x, color="grey", lw=0.3)
        fig.tight_layout(), fig.savefig(FIGS / f"erank_by_layer_{m}.png", dpi=120), plt.close(fig)
    for m, d in models.items():
        p = d.get("post")
        if not p:
            continue
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for rep in ("R1", "R3", "R2-256", "R4"):
            ax.plot(L, [p["velocity"][str(l)][rep]["norm"]["ols_r2_heldout"] for l in L], label=f"OLS {rep}")
        ax.axhline(0.5, color="r", lw=0.5), ax.set_xlabel("layer"), ax.set_title(f"velocity artifact R^2 ({m})")
        ax.legend(fontsize=7), fig.tight_layout(), fig.savefig(FIGS / f"velocity_R2_by_layer_{m}.png", dpi=120)
        plt.close(fig)
    for m, d in models.items():
        pr = d.get("probes")
        if not pr:
            continue
        ls = sorted(int(x) for x in pr["f2"])
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(ls, [pr["f2"][str(l)]["test"]["map"] for l in ls], label="F2 mAP")
        ax.axhline(pr["baselines"]["f2_unigram_map"], color="grey", lw=0.5, label="unigram")
        ax.set_xlabel("layer"), ax.set_title(f"F2 bag-of-words probe ({m})"), ax.legend(fontsize=7)
        fig.tight_layout(), fig.savefig(FIGS / f"probe_F2_by_layer_{m}.png", dpi=120), plt.close(fig)
        tls = sorted(int(x) for x in pr["f3"])
        ks = sorted({int(k) for t in pr["f3"].values() for v in t.values() for k in v})
        if tls and ks:
            H = np.array([[((pr["f3"][str(t)].get("inself") or pr["f3"][str(t)].get("in28") or {}).get(str(k)) or
                            {"gain": {"est": np.nan}})["gain"]["est"] for k in ks] for t in tls])
            fig, ax = plt.subplots(figsize=(4.5, 4))
            im = ax.imshow(H, aspect="auto", cmap="viridis")
            ax.set_xticks(range(len(ks)), ks), ax.set_yticks(range(len(tls)), tls)
            ax.set_xlabel("horizon k"), ax.set_ylabel("target layer"), ax.set_title(f"F3 gain over copy ({m})")
            fig.colorbar(im), fig.tight_layout(), fig.savefig(FIGS / f"F3_gain_heatmap_{m}.png", dpi=120)
            plt.close(fig)
    hm = {k: v for k, v in pairs.items() if k.startswith("heatmap_")}
    for k, v in hm.items():
        fig, ax = plt.subplots(figsize=(4.5, 4))
        im = ax.imshow(np.array(v["result"]["cka"]), cmap="magma", vmin=0, vmax=1)
        ax.set_xlabel(v["b"]), ax.set_ylabel(v["a"]), ax.set_title("layer x layer CKA")
        fig.colorbar(im), fig.tight_layout(), fig.savefig(FIGS / "cka_layer_heatmap_s0_s1.png", dpi=120), plt.close(fig)
    s25 = [f"s{k}_2.5B_d" for k in range(5)]
    curves = {}
    for a, b in itertools.combinations(s25, 2):
        r = pair(pairs, a, b)
        if r:
            curves[f"{a}~{b}"] = [r[str(l)]["R1"]["cka"] for l in L]
    if curves:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for k, v in curves.items():
            ax.plot(L, v, lw=0.8)
        ax.axhline(0.7, color="r", lw=0.5), ax.set_xlabel("layer"), ax.set_title("cross-seed CKA at 2.5B (R1)")
        fig.tight_layout(), fig.savefig(FIGS / "cka_seeds_2.5B.png", dpi=120), plt.close(fig)


def main():
    import yaml

    cfg = yaml.safe_load(open("configs/e1.yaml"))
    models, pairs = collect()
    verdict = g1(models, pairs, cfg["probes"]["f3_target_layers"])
    metrics = {"models": models, "pairs": pairs, "g1": verdict}
    # full eigenvalue spectra go to a compressed side file (they were ~95% of the JSON); the JSON keeps the top 32
    spectra = {}
    for m, parts in models.items():
        for l, reps in ((parts.get("core") or {}).get("layers") or {}).items():
            for rep, v in reps.items():
                if isinstance(v, dict) and isinstance(v.get("eigvals_probe_id"), list):
                    ev = v["eigvals_probe_id"]
                    spectra[f"{m}/{l}/{rep}"] = np.asarray(ev, dtype=np.float32)
                    v["eigvals_probe_id"] = {"top32": ev[:32], "n": len(ev), "full": f"E1_spectra.npz:{m}/{l}/{rep}"}
    np.savez_compressed(OUT / "E1_spectra.npz", **spectra)
    (OUT / "E1_metrics.json").write_text(json.dumps(metrics))
    try:
        figures(models, pairs)
    except Exception as e:  # noqa: BLE001 (figures are best effort; the metrics are the record)
        print("figures failed:", e)
    print(f"models: {sorted(models)}; pairs: {len(pairs)}; G1: {verdict['verdict']}; passing: {verdict['passing'][:10]}"
          f"; undecided: {len(verdict['undecided'])}")


if __name__ == "__main__":
    main()
