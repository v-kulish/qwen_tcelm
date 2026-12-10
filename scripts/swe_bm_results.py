"""Bm_128k s0 screen: the registered outputs (docs/prereg/swe_Bm.md §2-§4, §6) from the fetched evaluation records.

  .venv/bin/python scripts/swe_bm_results.py          -> reports/swe/bm/results.json, tables on stdout

- Verdict (§2, Stage 1's rule): Δ = Bm − mean(A s0, s1, s2) on docval val / val_sv; T = 0.00275 / 0.00312.
- Docval on the 15 language and genre subsets, packed val, val_small at the trunk end and decayed, scored bytes.
- Byte TE at the decayed endpoint, the Stage-1 report's §5 method: A's curve between A s0's screen_25 point and the
  control (bytes ratio from A's stream), linear in log bytes; A s1 / A s2 get the control's gain on their own endpoint;
  the arms read the same documents (bytes = A s0's at screen_25). Checked against B128's and B64's published values.
- Benchmarks (primary metric per task; core18 / corenl12 means), gated minimal pairs, calibrated k = 0 label tasks.
- Stability on the trunk after warmup (`scripts/swe_seed_noise.py` definitions) and training time (sum of logged step
  times over unique steps; preemption restarts excluded).
Descriptive apart from §2 and the benchmark rule (`scripts/swe_bench_rule.py`, run separately).
"""
from __future__ import annotations

import glob
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from swe_seed_noise import load, spikes_and_clips  # noqa: E402

E = ROOT / "reports" / "eval" / "swe"
R = ROOT / "reports" / "swe" / "runs"
ARMS = {"A s0": "swe_A128_s0_d25", "A s1": "swe_A128_s1_d25", "A s2": "swe_A128_s2_d25", "control": "swe_A128_s0_ec_d",
        "B128": "swe_B128_s0_d25", "B64": "swe_B64_s0_d25", "Bm": "swe_Bm128_s0_d25"}
TRUNKS = {"A s0": "swe_A128_s0", "A s1": "swe_A128_s1", "A s2": "swe_A128_s2", "B128": "swe_B128_s0",
          "B64": "swe_B64_s0", "Bm": "swe_Bm128_s0"}
A3 = ["A s0", "A s1", "A s2"]
T = {"val": 0.00275, "val_sv": 0.00312}
SUBSETS = ["val_da", "val_nb", "val_nn", "val_is", "val_de", "val_en", "val_sv_old", "val_genre_web", "val_genre_news",
           "val_genre_blog_forum", "val_genre_admin_legal", "val_genre_reference", "val_genre_academic",
           "val_genre_fiction", "val_genre_unk"]
NAMES = {"swe_hellaswag": "HellaSwag-sv", "swe_goldenswag": "GoldenSwag", "swe_arc": "ARC-sv", "swe_mmlu": "MMLU-sv",
         "swe_belebele": "Belebele", "swe_winogrande": "Winogrande-sv", "swe_scala": "ScaLA (L)",
         "swe_swerec": "SweRec (L)", "swe_skolprov": "Skolprov", "swe_swedish_facts": "Swedish facts",
         "swe_gerlangmod": "GerLangMod", "swe_swenli": "SweNLI (L)", "swe_swesat_synonyms": "SweSAT synonyms",
         "swe_dalaj_ged": "DaLAJ (L)", "swe_swefaq": "SweFAQ", "swe_argumentation": "Argumentation (L)",
         "swe_swewic": "SweWiC (L)", "swe_swewinogender": "SweWinogender", "swe_swesat10_ord": "SweSAT10 ord (extra)",
         "swe_hp_mek": "HP-mek (extra)"}
LABEL = ["swe_argumentation", "swe_dalaj_ged", "swe_scala", "swe_swenli", "swe_swerec", "swe_swewic"]


def jload(p):
    return json.loads(Path(p).read_text())


def docval(run):
    d = jload(E / run / "docval.json")["sets"]
    d.update(jload(E / run / "docval_sub.json")["sets"])
    return d


def last_val(run, key="val/val_small/bpb"):
    v = load(R / run)["val"]
    s = max(k for k in v if key in v[k])
    return s, v[s][key]


def bench_file(run, kind):
    for p in [E / run / "bench" / f"{run}_{kind}.json", ROOT / "runs/_swe_bench/stage1" / f"{run}_{kind}.json",
              ROOT / "runs/_swe_bench/h100" / f"{run}_{kind}.json"]:
        if p.exists():
            return p
    raise FileNotFoundError(f"{run} {kind}")


def mp_file(run, s):
    for p in [E / "minimal_pairs" / f"{run}_{s}.json", ROOT / "runs/_swe_bench/h100" / f"{run}_{s}.json"]:
        if p.exists():
            return p
    return None


def main():
    from tcelm.analysis.te_bytes import StreamBytes
    from tcelm.eval.swe_bench import TASKS

    out = {}
    # docval, verdict, subsets
    dv = {a: docval(r) for a, r in ARMS.items()}
    rows = {}
    for s in ["val", "val_sv"] + SUBSETS:
        v = {a: dv[a][s]["bpb"] for a in ARMS}
        mA, sA = st.mean(v[a] for a in A3), st.stdev(v[a] for a in A3)
        rows[s] = {"bpb": v, "mean_A": mA, "sd_A": sA, "Bm_minus_A": v["Bm"] - mA, "Bm_minus_B128": v["Bm"] - v["B128"],
                   "Bm_minus_B64": v["Bm"] - v["B64"], "B128_minus_A": v["B128"] - mA, "B64_minus_A": v["B64"] - mA,
                   "Bm_minus_control": v["Bm"] - v["control"], "tokens": {a: dv[a][s]["tokens"] for a in ARMS},
                   "bytes": {a: dv[a][s]["bytes"] for a in ARMS},
                   "tokenizer_check_Bm": dv["Bm"][s].get("tokenizer_check")}
    out["docval"] = rows
    d = {s: rows[s]["Bm_minus_A"] for s in T}
    cand = any(d[s] <= -T[s] for s in T) and all(d[s] < T[s] for s in T)
    neg = any(d[s] >= T[s] for s in T)
    out["verdict"] = {"delta": d, "T": T, "verdict": "candidate" if cand else "negative" if neg else "neutral"}
    out["packed_val"] = {a: jload(E / r / "packed.json")["sets"]["val"]["bpb"] for a, r in ARMS.items()}
    out["loadercheck_Bm"] = jload(E / ARMS["Bm"] / "loadercheck.json")["vs_trainer_last_val"]
    out["val_small"] = {a: {"trunk_end": last_val(TRUNKS[a]) if a in TRUNKS else None, "decayed": last_val(ARMS[a])}
                        for a in ARMS}

    # byte TE at the decayed endpoint
    sbA = StreamBytes(ROOT / "data/swe/data/tokenized/A_128k/10B/train")
    tok = {r: max(json.loads(l)["tokens"] for l in open(R / r / "metrics.jsonl") if '"tokens"' in l and '"loss"' in l)
           for r in ("swe_A128_s0_d25", "swe_A128_s0_ec_d")}
    b0, b1 = (float(sbA.bytes_at(tok[r])) for r in ("swe_A128_s0_d25", "swe_A128_s0_ec_d"))
    ratio = b1 / b0
    te = {"A_s0_bytes": b0, "control_bytes": b1, "ratio": ratio, "sets": {}}
    for s in ["val_small", "val", "val_sv"]:
        get = (lambda a: out["val_small"][a]["decayed"][1]) if s == "val_small" else (lambda a: rows[s]["bpb"][a])
        gain = get("control") - get("A s0")
        res = {}
        for arm in ["B128", "B64", "Bm"]:
            per = {ref: math.exp((get(arm) - get(ref)) / gain * math.log(ratio)) for ref in A3}
            res[arm] = {"per_seed": per, "mean": float(np.mean(list(per.values())))}
        te["sets"][s] = {"gain_control": gain, "arms": res}
    out["te_decayed"] = te

    # benchmarks
    bench = {}
    for k in ("k0", "k5"):
        tab = {}
        for a, r in ARMS.items():
            tasks = jload(bench_file(r, k))["tasks"]
            tab[a] = {t: tasks[t]["all"][f"{TASKS[t]['primary']},none"] for t in TASKS if t in tasks}
        core = [t for t in TASKS if TASKS[t]["group"] == "core"]
        nl = [t for t in core if t not in LABEL]
        for a in ARMS:
            tab[a]["mean_core18"] = float(np.mean([tab[a][t] for t in core]))
            tab[a]["mean_corenl12"] = float(np.mean([tab[a][t] for t in nl]))
        bench[k] = tab
    out["bench"] = bench
    cal = {}
    for a, r in ARMS.items():
        c = jload(bench_file(r, "k0_calibrated"))["tasks"]
        cal[a] = {t: [c[t]["acc_raw"], c[t]["acc_calibrated"], c[t].get("check_raw_equals_registered")] for t in LABEL}
        cal[a]["mean6_calibrated"] = float(np.mean([cal[a][t][1] for t in LABEL]))
    out["calibrated_k0"] = cal
    mp = {}
    for s in ["swe_blimp", "swe_blimp_end-eos", "swe_blimp_end-period", "swe_blimp_gated", "dalaj_pairs",
              "dalaj_pairs_end-eos", "dalaj_pairs_gated"]:
        mp[s] = {}
        for a, r in ARMS.items():
            p = mp_file(r, s)
            if p:
                j = jload(p)
                mp[s][a] = {"acc": (j.get("overall") or j["all"])["acc"],
                            "cats": {c: v["acc"] for c, v in (j.get("categories") or {}).items()}}
    out["minimal_pairs"] = mp

    # stability and time
    stab, times = {}, {}
    for a, r in TRUNKS.items():
        tr = load(R / r)["train"]
        lo, hi = 500, max(tr)
        x = spikes_and_clips(tr, lo, hi, 1.0)
        x.pop("spike_steps", None) if a != "Bm" else None
        stab[a] = x
        dec = load(R / ARMS[a])["train"]
        steps_t = [tr[s]["step_time"] for s in tr if "step_time" in tr[s]]
        steps_d = [dec[s]["step_time"] for s in dec if "step_time" in dec[s]]
        times[a] = {"trunk_h": sum(steps_t) / 3600, "decay_h": sum(steps_d) / 3600,
                    "total_h": (sum(steps_t) + sum(steps_d)) / 3600, "median_step_s": float(np.median(steps_t)),
                    "trunk_steps": len(steps_t), "decay_steps": len(steps_d)}
    out["stability"] = stab
    out["time"] = times
    p = ROOT / "reports" / "swe" / "bm" / "results.json"
    p.write_text(json.dumps(out, indent=1))

    # print
    print("VERDICT", out["verdict"])
    print("\n| set | " + " | ".join(ARMS) + " | mean A | SD A | Bm − A | Bm − B128 | Bm − B64 |")
    for s, x in rows.items():
        print(f"| {s} | " + " | ".join(f"{x['bpb'][a]:.5f}" for a in ARMS) +
              f" | {x['mean_A']:.5f} | {x['sd_A']:.5f} | {x['Bm_minus_A']:+.5f} | {x['Bm_minus_B128']:+.5f} | "
              f"{x['Bm_minus_B64']:+.5f} |")
    print("\npacked", {a: round(v, 5) for a, v in out["packed_val"].items()})
    print("loader", out["loadercheck_Bm"]["max_abs_diff"])
    print("val_small", {a: (v["trunk_end"], v["decayed"]) for a, v in out["val_small"].items()})
    print("\nTE decayed ratio", ratio, {s: {a: (round(v["mean"], 3), {r: round(z, 3) for r, z in v["per_seed"].items()})
                                           for a, v in x["arms"].items()} for s, x in te["sets"].items()})
    for k in ("k0", "k5"):
        print(f"\n{k} | Task | " + " | ".join(ARMS) + " | mean A | Bm − A | Bm − B128 |")
        for t in list(TASKS) + ["mean_core18", "mean_corenl12"]:
            v = {a: bench[k][a][t] for a in ARMS}
            mA = st.mean(v[a] for a in A3)
            f = ".4f" if t.startswith("mean") else ".3f"
            print(f"| {NAMES.get(t, t)} | " + " | ".join(format(v[a], f) for a in ARMS) +
                  f" | {format(mA, f)} | {v['Bm'] - mA:+{f}} | {v['Bm'] - v['B128']:+{f}} |")
    print("\ncalibrated", {a: (round(c["mean6_calibrated"], 4), all(c[t][2] for t in LABEL)) for a, c in cal.items()})
    for t in LABEL:
        print(f"| {NAMES[t]} | " + " | ".join(f"{cal[a][t][0]:.3f} → {cal[a][t][1]:.3f}" for a in ARMS) + " |")
    print("\nminimal pairs")
    for s, x in mp.items():
        accs = [x[a]["acc"] for a in A3 if a in x]
        print(f"| {s} | " + " | ".join(f"{x[a]['acc']:.3f}" if a in x else "–" for a in ARMS) +
              (f" | {st.mean(accs):.3f} | {st.stdev(accs):.3f}" if len(accs) == 3 else "") + " |",
              {a: {c: round(v, 3) for c, v in x[a]["cats"].items()} for a in ("Bm",) if a in x})
    print("\nstability", {a: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()
                              if k in ("steps", "loss_spike_steps", "clip_events", "grad_norm_p99", "grad_norm_max")}
                          for a, x in stab.items()})
    print("time", {a: {k: round(v, 2) for k, v in x.items()} for a, x in times.items()})


if __name__ == "__main__":
    main()
