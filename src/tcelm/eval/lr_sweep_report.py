"""Summarize the P4 LR sweep into reports/lr_sweep.md and pick the peak LR (lowest final full val_fwe loss)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def collect(lrs):
    rows = []
    for lr in lrs:
        d = Path(f"runs/sweep_lr{lr}")
        ev = d / "eval_final.json"
        if not ev.exists():
            continue
        e = json.loads(ev.read_text())["sets"]["val_fwe"]
        m = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines()]
        gn = [r["grad_norm"] for r in m]
        rows.append({"lr": lr, "lr_f": float(lr), "val_fwe_loss": e["loss"], "val_fwe_bpb": e["bpb"],
                     "train_ce_final": m[-1]["ce"], "max_grad_norm": max(gn),
                     "spikes": sum(1 for a, b in zip(m, m[1:]) if b["ce"] > a["ce"] + 0.5),
                     "tokens_per_s": sorted(r["tokens_per_s"] for r in m)[len(m) // 2]})
    return sorted(rows, key=lambda r: r["lr_f"])


def next_point(rows):
    if len(rows) < 2:
        return ""
    best = min(rows, key=lambda r: r["val_fwe_loss"])
    if best is rows[0]:
        return f"{best['lr_f'] / 2:.0e}".replace("e-0", "e-")
    if best is rows[-1]:
        return f"{best['lr_f'] * 2:.0e}".replace("e-0", "e-")
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lrs", nargs="+", required=True)
    ap.add_argument("--print-next", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows = collect(a.lrs)
    if a.print_next:
        print(next_point(rows))
        return
    best = min(rows, key=lambda r: r["val_fwe_loss"])
    lines = ["# LR sweep (P4)", "", "1B tokens per point (954 steps, WSD: 500 warmup, decay over the final 20%), seed 0,",
             "same data order as the main run. Selection: lowest final **full** `val_fwe` loss (packed protocol).", "",
             "| peak LR | val_fwe loss | val_fwe bpb | final train CE | max grad norm | loss spikes | tok/s |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = " **(best)**" if r is best else ""
        lines.append(f"| {r['lr']}{mark} | {r['val_fwe_loss']:.4f} | {r['val_fwe_bpb']:.4f} | {r['train_ce_final']:.4f} | "
                     f"{r['max_grad_norm']:.2f} | {r['spikes']} | {r['tokens_per_s']:,.0f} |")
    edge = next_point(rows)
    lines += ["", f"**Chosen peak LR: {best['lr']}**" + (f" (best is at the edge; next point {edge} required)" if edge else ""),
              "", "Set `train.peak_lr` in `configs/train/baseline.yaml` to this value before P5."]
    Path("reports/lr_sweep.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
