"""Per-token losses on the swe spike batches (the planner's task 2026-12-09 evening §5 step 5; optional H100 job 4).

  python scripts/swe_spike_token_losses.py --batches reports/swe/spike_batches.json --model <A s0 decayed export> \
      --out runs/_spike_losses/token_losses.json [--max-batches 12]

For each listed A batch (0-based; tokens [b 2^20, (b + 1) 2^20] of the A_128k stream) and its control batches (the
batches two steps before and after, which spiked in no A seed): every document piece inside the batch is scored on its
own from its first in-batch token, in 4,096-token windows (the per-document protocol; float32 log-softmax), with A s0's
decayed export. Per document: tokens, mean NLL, the max token NLL, the share of the batch's summed NLL. Per batch:
mean NLL, the top document's share of the summed NLL, the NLL excess of the worst 1% of tokens. A model trained past
the spike cannot reproduce the spike's loss itself; what it shows is which documents in a spike batch are anomalous
(very high or very low per-token loss) compared with the control batches. Output: numbers and document ordinals only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TPS = 2 ** 20
T = 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", required=True, help='JSON {"spike": [b, ...]} (0-based A batches)')
    ap.add_argument("--model", required=True)
    ap.add_argument("--stream", default="data/swe/data/tokenized/A_128k/10B/train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-batches", type=int, default=12)
    ap.add_argument("--rows", type=int, default=4, help="windows per forward")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM

    from tcelm.data.loader import TokenStream

    t0 = time.time()
    spike = json.load(open(a.batches))["spike"][:a.max_batches]
    allspk = set(json.load(open(a.batches)).get("all_spike_batches", spike))
    ctrl = sorted({c for b in spike for c in (b - 2, b + 2) if c not in allspk and all(abs(c - x) > 1 for x in allspk)})
    ts = TokenStream(ROOT / a.stream)
    di = np.load(ROOT / a.stream / "doc_index.npy")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    out = {"model": a.model, "spike": spike, "control": ctrl, "batches": {}}
    for b in spike + ctrl:
        lo, hi = b * TPS, (b + 1) * TPS + 1
        d0 = int(np.searchsorted(di, lo, "right") - 1)
        d1 = int(np.searchsorted(di, hi, "left"))
        pieces = []
        for o in range(d0, d1):
            s = max(int(di[o]), lo)
            e = min(int(di[o + 1]) if o + 1 < len(di) else hi, hi)
            if e - s >= 2:
                pieces.append((o, s, e))
        wins = [(o, w, min(e, w + T)) for o, s, e in pieces for w in range(s, e - 1, T)]
        wins.sort(key=lambda x: x[1] - x[2])
        per_doc, toks_all = {}, []
        with torch.no_grad():
            for i in range(0, len(wins), a.rows):
                chunk = wins[i:i + a.rows]
                L = max(e - s for _, s, e in chunk)
                ids = torch.zeros((len(chunk), L), dtype=torch.long)
                for k, (_, s, e) in enumerate(chunk):
                    ids[k, :e - s] = torch.from_numpy(ts.read(s, e - s).astype(np.int64))
                logits = model(input_ids=ids.cuda()).logits
                tgt = ids[:, 1:].cuda()
                # float32 log-softmax one row at a time: a whole chunk at 128k vocabulary needs > 30 GiB (job 4's OOM)
                nll = torch.stack([-torch.log_softmax(logits[k, :-1].float(), -1).gather(-1, tgt[k, :, None])[:, 0]
                                   for k in range(len(chunk))])
                del logits
                for k, (o, s, e) in enumerate(chunk):
                    v = nll[k, :e - s - 1].cpu().numpy()
                    d = per_doc.setdefault(o, {"tokens": 0, "nll": 0.0, "max": 0.0})
                    d["tokens"] += len(v)
                    d["nll"] += float(v.sum())
                    d["max"] = max(d["max"], float(v.max()))
                    toks_all.append(v)
        allv = np.concatenate(toks_all)
        tot = float(allv.sum())
        q99 = np.quantile(allv, 0.99)
        docs = sorted(({"ord": o, "tokens": d["tokens"], "mean_nll": d["nll"] / d["tokens"], "max_nll": d["max"],
                        "share_of_batch_nll": d["nll"] / tot} for o, d in per_doc.items()),
                      key=lambda r: -r["share_of_batch_nll"])
        out["batches"][str(b)] = {"kind": "spike" if b in spike else "control", "tokens": int(allv.size),
                                  "mean_nll": float(allv.mean()), "top_doc_share": docs[0]["share_of_batch_nll"],
                                  "top1pct_token_nll_share": float(allv[allv >= q99].sum() / tot),
                                  "docs_mean_nll_gt_6": sum(1 for r in docs if r["mean_nll"] > 6),
                                  "docs_mean_nll_lt_0.5": sum(1 for r in docs if r["mean_nll"] < 0.5 and r["tokens"] > 200),
                                  "top_docs": docs[:5]}
        print(b, out["batches"][str(b)]["kind"], round(out["batches"][str(b)]["mean_nll"], 4),
              round(out["batches"][str(b)]["top_doc_share"], 4), flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
