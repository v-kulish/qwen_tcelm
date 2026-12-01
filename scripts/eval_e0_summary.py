"""Markdown tables from the E0 evaluation JSONs (scripts/eval_e0.sh) for reports/E0_baseline.md.
  python scripts/eval_e0_summary.py [--seeds 0 1 2]    prints markdown; missing results show as "—"
"""
import argparse
import json
import math
from pathlib import Path

E = Path("reports/eval")
SETS = ["val_fwe", "val_cosmo", "val_web_raw"]
TASKS = [("hellaswag", "HellaSwag"), ("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge"), ("piqa", "PIQA"),
         ("winogrande", "WinoGrande"), ("openbookqa", "OpenBookQA"), ("lambada_openai", "LAMBADA"), ("sciq", "SciQ")]
SIZES = [("2p5B", "2.5B"), ("5B", "5B"), ("10B", "10B")]
REFS = [("smollm2_135m", "SmolLM2-135M"), ("smollm2_360m", "SmolLM2-360M")]


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def models(seeds):
    out = [(f"seed {s}, {lab}", E / f"s{s}", key) for s in seeds for key, lab in SIZES]
    return out, [(lab, E / "ref", key) for key, lab in REFS]


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else None
    return m, sd


def loss_table(kind, ours, refs):
    ref_kind = "docval" if kind == "docval" else None
    rows = ["| Model | " + " | ".join(f"{s} loss (bpb)" for s in SETS) + " |", "|---" * (1 + len(SETS)) + "|"]
    for lab, d, key in ours + ([(lab, d, key) for lab, d, key in refs] if ref_kind else []):
        r = load(d / f"{kind}_{key}.json")
        cells = []
        for s in SETS:
            v = (r or {}).get("sets", {}).get(s)
            cells.append(f"{v['loss']:.4f} ({v['bpb']:.4f})" if v else "—")
        rows.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def bench_table(ours, refs):
    head = "| Model | " + " | ".join(f"{n} ({'acc' if t in ('winogrande', 'lambada_openai') else 'acc_norm'})"
                                    for t, n in TASKS) + " | mean |"
    rows = [head, "|---" * (2 + len(TASKS)) + "|"]
    for lab, d, key in ours + refs:
        r = load(d / f"bench_{key}.json")
        vals = [((r or {}).get("tasks", {}).get(t) or {}).get("value") for t, _ in TASKS]
        cells = [f"{v:.3f}" if v is not None else "—" for v in vals]
        m = sum(vals) / len(vals) if all(v is not None for v in vals) else None
        rows.append(f"| {lab} | " + " | ".join(cells) + f" | {m:.3f} |" if m is not None else
                    f"| {lab} | " + " | ".join(cells) + " | — |")
    errs = []
    for t, n in TASKS:  # stderr of one model (10B, first seed) as the per-task resolution
        r = load(ours[-1][1] / "bench_10B.json") if ours else None
        se = ((r or {}).get("tasks", {}).get(t) or {}).get("stderr")
        errs.append(f"{n} ±{se:.3f}" if se else f"{n} —")
    return "\n".join(rows) + "\n\nStandard error (10B): " + ", ".join(errs)


def packed_extras(ours):
    out = []
    rows = ["| Model | " + " | ".join(f"d{i}" for i in range(10)) + " |", "|---" * 11 + "|"]
    for lab, d, key in ours:
        r = load(d / f"packed_{key}.json")
        b = (r or {}).get("freq_deciles_val_fwe", {}).get("buckets")
        rows.append(f"| {lab} | " + (" | ".join(f"{x['loss']:.3f}" for x in b) if b else " | ".join("—" * 10)) + " |")
    out.append("**Loss by training-frequency decile of the target token** (val_fwe, d0 = rarest):\n\n" + "\n".join(rows))
    rows = ["| Model | ECE (15 bins) | top-1 accuracy | val_long mean | pos 0–63 | 64–127 | 256–319 | 1024–1087 | "
            "2048–2111 | 4032–4095 |", "|---" * 10 + "|"]
    for lab, d, key in ours:
        r = load(d / f"packed_{key}.json") or {}
        e, lg = r.get("ece_val_fwe_small"), r.get("val_long_4k")
        cells = [f"{e['ece']:.4f}" if e else "—", f"{e['accuracy']:.3f}" if e else "—",
                 f"{lg['mean_loss']:.3f}" if lg else "—"]
        for i in (0, 1, 4, 16, 32, 63):
            cells.append(f"{lg['bins64'][i]['loss']:.3f}" if lg else "—")
        rows.append(f"| {lab} | " + " | ".join(cells) + " |")
    out.append("**Calibration (val_fwe_small) and val_long loss by position in the 4096-token window:**\n\n"
               + "\n".join(rows))
    return "\n\n".join(out)


def seed_spread(seeds):
    if len(seeds) < 2:
        return ""
    rows = ["| Size | val_fwe loss mean ± sd | bpb mean ± sd | bench mean ± sd |", "|---|---|---|---|"]
    for key, lab in SIZES:
        L = [((load(E / f"s{s}" / f"docval_{key}.json") or {}).get("sets", {}).get("val_fwe") or {}) for s in seeds]
        lm, ls = mean_sd([x.get("loss") for x in L])
        bm, bs = mean_sd([x.get("bpb") for x in L])
        f = lambda m, s: "—" if m is None else (f"{m:.4f} ± {s:.4f}" if s is not None else f"{m:.4f}")  # noqa: E731
        rows.append(f"| {lab} | {f(lm, ls)} | {f(bm, bs)} | — |")
    return "**Seed spread (per-document protocol):**\n\n" + "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = ap.parse_args()
    ours, refs = models(a.seeds)
    parts = [
        "**Per-document validation loss, full-size sets** (each document from its first token, 4096-token windows; "
        "nats/token, bits per byte in parentheses; comparable across models sharing the tokenizer):\n\n"
        + loss_table("docval", ours, refs),
        "**Packed validation loss, full-size sets** (training protocol: 4096-token packed windows with document "
        "masking):\n\n" + loss_table("packed", ours, refs),
        "**Benchmarks** (lm-evaluation-harness, zero-shot, full task sets):\n\n" + bench_table(ours, refs),
        packed_extras(ours),
        seed_spread(a.seeds),
    ]
    print("\n\n".join(p for p in parts if p))


if __name__ == "__main__":
    main()
