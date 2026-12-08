"""Why is swe A's seed spread 3.5-4 x TCELM's? Diagnostics from the training logs only (the planner's answers
2026-12-08 eve §4; descriptive, CPU).

  .venv/bin/python scripts/swe_seed_noise.py [--a2 PATH_TO_A_s2_metrics.jsonl] [--out reports/swe/seed_noise.json]

1. Constant-LR noise: the spread between seeds of the in-training validation bpb along the trunk (`val_small` for swe
   A s0 / s1 / s2; `val_fwe_small` and `val_web_raw_small` for TCELM seeds 0-4), at the logged steps (every 250). The
   two trunks are almost the same length (1,891 and 1,907 steps), so steps match fractions of the trunk. Also the
   seed-to-seed SD of the per-step training loss (the seeds of each family read the same batches, so the batch's own
   difficulty cancels in the difference).
2. Spikes and clipping per run (trunk and decay apart; steps after warmup): clipping events (grad norm > grad_clip),
   grad-norm percentiles, and loss spikes: ce above its local trend (centred rolling median, 51 steps) by more than
   3 robust SDs (1.4826 x the rolling median absolute residual, 201 steps).
3. The settings: optimizer and schedule fields of the resolved configs, and the parameter split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

R = Path("reports/swe/runs")
SWE = {"A s0": (R / "swe_A128_s0", R / "swe_A128_s0_d25"), "A s1": (R / "swe_A128_s1", R / "swe_A128_s1_d25"),
       "A s2": (R / "swe_A128_s2", R / "swe_A128_s2_d25"), "B s0": (R / "swe_B128_s0", R / "swe_B128_s0_d25")}
TC = {f"TCELM s{i}": (Path(f"runs/baseline_s{i}"), Path(f"runs/baseline_s{i}_d2p5B")) for i in range(5)}
TC["TCELM s0"] = (Path("runs/baseline_s0"), Path("reports/baseline_s0/branch_d2p5B"))
TRUNK_END = {"swe": 1891, "tc": 1907}


def load(path: Path) -> dict:
    """step -> first record with a loss (training) and step -> validation record, from metrics.jsonl."""
    tr, va = {}, {}
    f = path / "metrics.jsonl" if path.is_dir() else path
    if not f.exists():
        return {"train": tr, "val": va}
    for line in f.read_text().splitlines():
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "step" not in j or "event" in j:
            continue
        if "ce" in j and "grad_norm" in j:
            tr.setdefault(int(j["step"]), j)
        if any(k.startswith("val/") for k in j):
            va.setdefault(int(j["step"]), {}).update({k: v for k, v in j.items() if k.startswith("val/")})
    return {"train": tr, "val": va}


def rolling(x: np.ndarray, w: int, fn) -> np.ndarray:
    h = w // 2
    return np.array([fn(x[max(0, i - h):i + h + 1]) for i in range(len(x))])


def spikes_and_clips(tr: dict, lo: int, hi: int, clip: float) -> dict:
    st = np.array(sorted(s for s in tr if lo < s <= hi))
    if len(st) < 60:
        return {"steps": int(len(st))}
    ce = np.array([tr[s]["ce"] for s in st])
    gn = np.array([tr[s]["grad_norm"] for s in st])
    trend = rolling(ce, 51, np.median)
    res = ce - trend
    rsd = 1.4826 * rolling(np.abs(res), 201, np.median)
    spk = res > 3 * np.maximum(rsd, 1e-9)
    episodes = int(np.sum(spk[1:] & ~spk[:-1]) + spk[0])
    spike_steps = [int(x) for x in st[spk]]
    return {"steps": int(len(st)), "clip_events": int((gn > clip).sum()), "clip_frac": float((gn > clip).mean()),
            "grad_norm_p50": float(np.percentile(gn, 50)), "grad_norm_p90": float(np.percentile(gn, 90)),
            "grad_norm_p99": float(np.percentile(gn, 99)), "grad_norm_max": float(gn.max()),
            "grad_norm_max_step": int(st[gn.argmax()]), "loss_spike_steps": int(spk.sum()), "loss_spike_episodes": episodes,
            "largest_spikes": [[int(st[i]), float(res[i]), float(res[i] / max(rsd[i], 1e-9))]
                               for i in np.argsort(-res / np.maximum(rsd, 1e-9))[:5]], "spike_steps": spike_steps}


def cfg_of(run_dir: Path) -> dict:
    p = run_dir / "config.resolved.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a2", default="", help="A s2 trunk metrics.jsonl if newer than reports/swe/runs/swe_A128_s2/")
    ap.add_argument("--out", default="reports/swe/seed_noise.json")
    a = ap.parse_args()
    logs = {}
    for name, (trunk, decay) in {**SWE, **TC}.items():
        t = load(Path(a.a2) if (name == "A s2" and a.a2) else trunk)
        d = load(decay)
        logs[name] = {"trunk": t, "decay": d, "cfg": cfg_of(trunk)}
    out = {"val_spread": {}, "train_loss_seed_sd": {}, "spikes": {}, "settings": {}}

    # 1a. validation bpb spread between seeds along the trunk
    fams = {"swe A (val_small)": (["A s0", "A s1", "A s2"], "val/val_small/bpb", "swe"),
            "TCELM (val_fwe_small)": ([f"TCELM s{i}" for i in range(5)], "val/val_fwe_small/bpb", "tc"),
            "TCELM (val_web_raw_small)": ([f"TCELM s{i}" for i in range(5)], "val/val_web_raw_small/bpb", "tc")}
    for fam, (names, key, kind) in fams.items():
        rows = []
        for s in range(250, TRUNK_END[kind] + 1, 250):
            vals = {n: logs[n]["trunk"]["val"].get(s, {}).get(key) for n in names}
            v = [x for x in vals.values() if x is not None]
            if len(v) >= 2:
                rows.append({"step": s, "n": len(v), "sd": float(np.std(v, ddof=1)), "range": float(max(v) - min(v)),
                             "mean": float(np.mean(v)), "values": vals})
        out["val_spread"][fam] = rows

    # 1b. per-step training-loss SD between seeds (same batches within a family), in step windows
    for fam, (names, kind) in {"swe A": (["A s0", "A s1", "A s2"], "swe"),
                               "TCELM": ([f"TCELM s{i}" for i in range(5)], "tc")}.items():
        res = {}
        for lo, hi in [(500, 1000), (1000, 1500), (1500, TRUNK_END[kind])]:
            sds = []
            for s in range(lo + 1, hi + 1):
                v = [logs[n]["trunk"]["train"][s]["ce"] for n in names if s in logs[n]["trunk"]["train"]]
                if len(v) == len(names) or (len(v) >= 2 and fam == "swe A"):
                    sds.append(np.std(v, ddof=1))
            res[f"{lo}-{hi}"] = {"mean_sd": float(np.mean(sds)) if sds else None, "steps": len(sds),
                                 "seeds": len(names)}
        out["train_loss_seed_sd"][fam] = res

    # 2. spikes, clipping and grad-norm percentiles
    for name, L in logs.items():
        c = L["cfg"].get("train", {})
        clip, warm = float(c.get("grad_clip", 1.0)), int(c.get("warmup_steps", 0))
        kind = "swe" if name.startswith(("A", "B")) else "tc"
        te = 2099 if name == "B s0" else TRUNK_END[kind]
        out["spikes"][name] = {"trunk": spikes_and_clips(L["trunk"]["train"], warm, te, clip),
                               "decay": spikes_and_clips(L["decay"]["train"], te, 10 ** 9, clip),
                               "grad_clip": clip, "warmup": warm}

    # 2b. are the trunk's loss spikes the data's (the same step in every seed of a family) or the seed's?
    out["shared_spikes"] = {}
    for fam, names in {"swe A": ["A s0", "A s1", "A s2"], "TCELM": [f"TCELM s{i}" for i in range(5)]}.items():
        hi = min(max(logs[n]["trunk"]["train"]) for n in names)  # steps every seed has logged (A s2 may be partial)
        sets = {n: {x for x in out["spikes"][n]["trunk"].get("spike_steps", []) if x <= hi} for n in names}
        near = lambda x, S: any(abs(x - y) <= 1 for y in S)  # noqa: E731
        per = {n: {"spikes": len(S), "in_every_other_seed": sum(all(near(x, sets[m]) for m in names if m != n) for x in S),
                   "in_no_other_seed": sum(not any(near(x, sets[m]) for m in names if m != n) for x in S)}
               for n, S in sets.items()}
        out["shared_spikes"][fam] = {"up_to_step": int(hi), "per_seed": per}

    # 3. settings
    keys = ["peak_lr", "min_lr", "warmup_steps", "beta1", "beta2", "eps", "weight_decay", "grad_clip", "z_loss",
            "decay_shape", "decay_frac"]
    for name in ("A s0", "B s0", "TCELM s0"):
        c = logs[name]["cfg"]
        m, d, t = c.get("model", {}), c.get("data", {}), c.get("train", {})
        out["settings"][name] = {**{k: t.get(k) for k in keys},
                                 "seq_len": d.get("seq_len"), "global_batch_seqs": d.get("global_batch_seqs"),
                                 "vocab_size": m.get("vocab_size"), "d_model": m.get("d_model"),
                                 "n_layers": m.get("n_layers"), "tie_embeddings": m.get("tie_embeddings")}
        envs = sorted((SWE.get(name) or TC.get(name))[0].glob("env_step*.json"))
        if envs:
            acc = json.loads(envs[0].read_text()).get("accounting", {})
            out["settings"][name]["total_params"] = acc.get("total_params")
            out["settings"][name]["embedding_params"] = acc.get("embedding_params")
    Path(a.out).write_text(json.dumps(out, indent=1))

    # summary
    print("## 1a. validation bpb SD between seeds along the trunk")
    for fam, rows in out["val_spread"].items():
        print(fam, " ".join(f"{r['step']}:{r['sd']:.4f}(n{r['n']})" for r in rows))
    print("## 1b. per-step training-loss SD between seeds")
    for fam, r in out["train_loss_seed_sd"].items():
        print(fam, {k: (round(v["mean_sd"], 4) if v["mean_sd"] is not None else None, v["steps"]) for k, v in r.items()})
    print("## 2. trunk (after warmup) | decay")
    for name, r in out["spikes"].items():
        t, d = r["trunk"], r["decay"]
        f = lambda x: (f"clip {x.get('clip_events')}/{x.get('steps')} gn p50 {x.get('grad_norm_p50', float('nan')):.3f} "  # noqa: E731
                       f"p99 {x.get('grad_norm_p99', float('nan')):.3f} max {x.get('grad_norm_max', float('nan')):.2f} "
                       f"spikes {x.get('loss_spike_steps')} ({x.get('loss_spike_episodes')} ep.)") if "clip_events" in x \
            else f"{x.get('steps')} steps"
        print(f"{name:9s} | {f(t)} | {f(d)}")
    print("## 2b. trunk spikes shared across seeds (same step +-1)")
    for fam, r in out["shared_spikes"].items():
        print(fam, "to step", r["up_to_step"], r["per_seed"])
    print("## 3. settings")
    for name, s in out["settings"].items():
        print(name, s)


if __name__ == "__main__":
    main()
