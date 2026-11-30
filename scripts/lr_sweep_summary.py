"""Summarize the P4 LR sweep from runs' metrics.jsonl files (copied to reports/lr_sweep/runs/<run>/).
  python scripts/lr_sweep_summary.py [reports/lr_sweep/runs] [--json reports/lr_sweep/summary.json]
Prints a markdown table: final validation loss per set (the TASK criterion is final val_fwe), validation at
intermediate steps, stability (loss spikes and grad-norm peaks after warmup), throughput and wall time."""
import argparse
import json
import statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", default="reports/lr_sweep/runs")
ap.add_argument("--json")
a = ap.parse_args()

SETS = [("fwe", "val_fwe_small"), ("cosmo", "val_cosmo_small"), ("web_raw", "val_web_raw_small")]
rows = []
for d in sorted(Path(a.root).iterdir()):
    mf = d / "metrics.jsonl"
    if not mf.exists():
        continue
    recs = [json.loads(l) for l in mf.read_text().splitlines() if l.strip()]
    train = [r for r in recs if "loss" in r]
    vals = {r["step"]: r for r in recs if any(k.startswith("val/") for k in r)}
    cfg = (d / "config.resolved.yaml").read_text() if (d / "config.resolved.yaml").exists() else ""
    peak = next((float(l.split(":")[1]) for l in cfg.splitlines() if l.strip().startswith("peak_lr:")), None)
    warm = next((int(l.split(":")[1]) for l in cfg.splitlines() if l.strip().startswith("warmup_steps:")), 0)
    total = next((int(l.split(":")[1].split("#")[0]) for l in cfg.splitlines()
                  if l.strip().startswith("total_steps:")), None)
    last_step = max(vals) if vals else None
    spikes = [r["step"] for i, r in enumerate(train) if i >= 5 and r["step"] > warm // 10 and
              r["loss"] > st.mean(x["loss"] for x in train[i - 5:i]) + 0.15]
    post = [r for r in train if r["step"] > warm]
    rows.append({
        "run": d.name, "peak_lr": peak, "steps": train[-1]["step"] if train else 0, "total_steps": total,
        "done": (d / "DONE").exists(),
        "final_step": last_step,
        "final": {s: vals[last_step].get(f"val/{k}/loss") for s, k in SETS} if last_step else {},
        "final_bpb_fwe": vals[last_step].get("val/val_fwe_small/bpb") if last_step else None,
        "val_fwe_by_step": {s: v.get("val/val_fwe_small/loss") for s, v in sorted(vals.items())},
        "spike_steps": spikes,
        "max_gn_after_warmup": max((r["grad_norm"] for r in post), default=None),
        "final_train_loss_mean10": st.mean(r["loss"] for r in train[-10:]) if train else None,
        "median_tok_s": st.median(r["tokens_per_s"] for r in train[10:]) if len(train) > 10 else None,
        "wall_h": (train[-1]["time"] - train[0]["time"]) / 3600 if train else None,
    })

rows.sort(key=lambda r: r["peak_lr"] or 0)
done = [r for r in rows if r["done"] and r["final"].get("fwe") is not None]
best = min(done, key=lambda r: r["final"]["fwe"]) if done else None
print("| Peak LR | final val_fwe (bpb) | val_cosmo | val_web_raw | val_fwe @250 / 500 / 750 | train loss (last 10) |"
      " loss spikes | max grad norm after warmup | tokens/s | wall |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    f = r["final"]
    mark = " **(best)**" if best is r else ""
    by = r["val_fwe_by_step"]
    mid = " / ".join(f"{by[s]:.3f}" if by.get(s) is not None else "—" for s in (250, 500, 750))
    fin = (f"**{f['fwe']:.3f}** ({r['final_bpb_fwe']:.3f})" if r["done"] else f"(running, step {r['steps']})")
    print(f"| {r['peak_lr']:g}{mark} | {fin} | {f.get('cosmo') or float('nan'):.3f} | "
          f"{f.get('web_raw') or float('nan'):.3f} | {mid} | {r['final_train_loss_mean10']:.3f} | "
          f"{', '.join(map(str, r['spike_steps'])) or 'none'} | {r['max_gn_after_warmup'] or float('nan'):.2f} | "
          f"{r['median_tok_s'] / 1e3:.1f}k | {r['wall_h']:.2f} h |")
if best:
    lrs = sorted(r["peak_lr"] for r in rows)
    edge = best["peak_lr"] in (lrs[0], lrs[-1])
    print(f"\nBest: peak LR {best['peak_lr']:g} (final val_fwe {best['final']['fwe']:.4f})." +
          (" It is at the EDGE of the range: TASK P4 asks for one more point beyond it." if edge else
           " It is inside the range: no extra point needed."))
if a.json:
    Path(a.json).write_text(json.dumps({"runs": rows, "best": best and best["run"]}, indent=1))
