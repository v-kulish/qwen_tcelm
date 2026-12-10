"""Bm s0's trunk spikes against the spike report's findings (reports/swe/spike_sources.md; CPU, descriptive).

  .venv/bin/python scripts/swe_spike_bm.py      -> reports/swe/spike_bm.json

Spikes as in scripts/swe_seed_noise.py (trunk steps after warmup, up to 1,912); spike step s is 0-based batch s - 1 of
Bm's stream. Per batch: the share of its tokens from `swedish_pd` documents (sources from A's doc_meta; document
ordinals are the 10B list's, the same in every stream), and the share from documents A reads in a batch that spiked
in all three A seeds (any seed, too). Null: every non-spike trunk batch (not within one batch of a spike).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from swe_spike_sources import RUNS, TPS, WARMUP, batch_docs, stream_dir  # noqa: E402
from swe_seed_noise import load, spikes_and_clips  # noqa: E402


def main():
    spk = {}
    for name in ("A s0", "A s1", "A s2", "Bm s0"):
        mdir, stream, te = RUNS[name]
        spk[name] = [s - 1 for s in spikes_and_clips(load(mdir)["train"], WARMUP, te, 1.0)["spike_steps"]]
    near = lambda b, S: any(abs(b - x) <= 1 for x in S)
    A = ["A s0", "A s1", "A s2"]
    a_any = set().union(*[set(spk[n]) for n in A])
    a_all = {b for b in spk["A s0"] if all(near(b, spk[n]) for n in A)}
    metaA = np.load(stream_dir("A_128k/10B") / "doc_meta.npz")
    names = metaA["source_names"].tolist()
    pd = names.index("swedish_pd")
    is_pd = metaA["source"] == pd
    a_batch = (np.load(stream_dir("A_128k/10B") / "doc_index.npy") // TPS).astype(np.int64)
    di = np.load(stream_dir("Bm_128k/10B_screen25") / "doc_index.npy")
    te = RUNS["Bm s0"][2]

    def shares(b):
        o, t = batch_docs(di, b)
        tot = t.sum()
        return (float(t[is_pd[o]].sum() / tot), float(t[np.isin(a_batch[o], list(a_all))].sum() / tot),
                float(t[np.isin(a_batch[o], list(a_any))].sum() / tot))

    S = set(spk["Bm s0"])
    sp = {b: shares(b) for b in sorted(S)}
    rest = [b for b in range(WARMUP, te) if b not in S and not near(b, S)]
    nu = {b: shares(b) for b in rest}
    bins = [(0, 0), (0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 1.0)]
    tab = []
    for lo, hi in bins:
        inb = (lambda x: x == 0) if hi == 0 else (lambda x, lo=lo, hi=hi: lo < x <= hi)
        n_s = sum(inb(v[0]) for v in sp.values())
        n_n = sum(inb(v[0]) for v in nu.values())
        tab.append({"pd_share": "0" if hi == 0 else f"({lo}, {hi}]", "spike_batches": n_s, "other_batches": n_n,
                    "spike_rate": n_s / max(1, n_s + n_n)})
    out = {"spike_batches": sorted(S), "n_spikes": len(S), "trunk_batches": te - WARMUP,
           "pd_share_bins": tab,
           "spikes_with_pd_gt_10pct": int(sum(v[0] > 0.10 for v in sp.values())),
           "null_frac_pd_gt_10pct": float(np.mean([v[0] > 0.10 for v in nu.values()])),
           "A_all_share": {"spike_mean": float(np.mean([v[1] for v in sp.values()])),
                           "null_mean": float(np.mean([v[1] for v in nu.values()]))},
           "A_any_share": {"spike_mean": float(np.mean([v[2] for v in sp.values()])),
                           "null_mean": float(np.mean([v[2] for v in nu.values()]))},
           "per_spike": {int(b): {"pd": v[0], "A_all": v[1], "A_any": v[2]} for b, v in sp.items()}}
    p = ROOT / "reports" / "swe" / "spike_bm.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_spike"}, indent=1))


if __name__ == "__main__":
    main()
