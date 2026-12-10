"""Readout of H100 job 4 (per-token losses on A's shared spike batches; scripts/swe_spike_token_losses.py), CPU.

  .venv/bin/python scripts/swe_spike_losses_readout.py [runs/_post/spike_token_losses.json]
  -> reports/swe/spike_token_losses.json (numbers, document ordinals and source names only)

Per batch (12 spike batches, their b +- 2 controls that spiked in no A seed): the mean NLL of A s0's decayed export, the
top document's share of the batch's summed NLL, and the top documents' sources (from A's doc_meta; ordinals are the
10B list's). Spike against control: means of those, and the large `swedish_pd` pieces (>= 100k tokens in the batch)
with their mean NLL.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from swe_spike_sources import stream_dir  # noqa: E402


def main():
    src_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "_post" / "spike_token_losses.json"
    d = json.loads(src_path.read_text())
    meta = np.load(stream_dir("A_128k/10B") / "doc_meta.npz")
    names = meta["source_names"].tolist()
    src = meta["source"]
    rows = {}
    for b in d["spike"] + d["control"]:
        x = d["batches"][str(b)]
        top = [{**t, "source": names[src[t["ord"]]]} for t in x["top_docs"]]
        rows[b] = {"kind": x["kind"], "mean_nll": x["mean_nll"], "top_doc_share": x["top_doc_share"],
                   "top1pct_token_nll_share": x["top1pct_token_nll_share"], "top_docs": top,
                   "large_pd": [{"tokens": t["tokens"], "mean_nll": t["mean_nll"], "share": t["share_of_batch_nll"]}
                                for t in top if t["source"] == "swedish_pd" and t["tokens"] >= 100_000]}
    summ = {}
    for kind in ("spike", "control"):
        R = [r for r in rows.values() if r["kind"] == kind]
        pd = [p for r in R for p in r["large_pd"]]
        summ[kind] = {"batches": len(R), "mean_nll": float(np.mean([r["mean_nll"] for r in R])),
                      "top_doc_share": float(np.mean([r["top_doc_share"] for r in R])),
                      "top1pct_token_nll_share": float(np.mean([r["top1pct_token_nll_share"] for r in R])),
                      "top_doc_is_swedish_pd": sum(r["top_docs"][0]["source"] == "swedish_pd" for r in R),
                      "batches_with_large_pd": sum(bool(r["large_pd"]) for r in R),
                      "large_pd_pieces": [{k: round(v, 4) if isinstance(v, float) else v for k, v in p.items()}
                                          for p in pd]}
    out = {"source": str(src_path.relative_to(ROOT)), "model": d["model"], "gpu_seconds": d["seconds"],
           "summary": summ, "batches": {str(b): r for b, r in rows.items()}}
    p = ROOT / "reports" / "swe" / "spike_token_losses.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
