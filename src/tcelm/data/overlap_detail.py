"""Per-document 13-gram overlap distribution for the validation samples used in the manifest audit
(same seeded 1% samples). Writes reports/ngram_overlap.json.

  python -m tcelm.data.overlap_detail [--workers 8]
"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tcelm.data.prepare import _scan_shard, rng_for, sample_val_ngrams
from tcelm.utils import atomic_write_json, load_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/smollm_10b.yaml")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    man = json.loads(Path(cfg["paths"]["manifest"]).read_text())
    vdir, tdir = Path(cfg["paths"]["val"]), Path(cfg["paths"]["train"])
    n = cfg["val"]["ngram_n"]
    samples = {}
    for name in ["val_fwe", "val_cosmo", "val_web_raw", "val_long"]:
        frac = cfg["val"]["ngram_sample_frac"] if name != "val_long" else 0.05
        samples[name] = sample_val_ngrams(vdir / f"{name}.bin", vdir / f"{name}.idx.npz", frac, n,
                                          rng_for(cfg["data_seed"], f"ngram/{name}"))
    allh = np.unique(np.concatenate([h for h, _ in samples.values()]))
    with get_context("spawn").Pool(a.workers) as pool:
        found = np.unique(np.concatenate(list(pool.imap_unordered(
            _scan_shard, [(str(tdir / m["file"]), n, allh) for m in man["train"]["shards"]]))))
    out = {}
    for name, (h, doc) in samples.items():
        hit = np.isin(h, found)
        docs = np.unique(doc)
        fr = np.array([hit[doc == d].mean() for d in docs])
        out[name] = {"n_docs": int(len(docs)), "ngram_hit_rate": float(hit.mean()),
                     "doc_frac_quantiles": {q: float(np.quantile(fr, q)) for q in (0.5, 0.9, 0.99)},
                     "docs_over_10pct": float((fr > 0.1).mean()), "docs_over_50pct": float((fr > 0.5).mean()),
                     "docs_over_90pct": float((fr > 0.9).mean()),
                     "share_of_hits_from_docs_over_50pct": float(sum(hit[doc == d].sum() for d in docs[fr > 0.5])
                                                                  / max(1, hit.sum()))}
    atomic_write_json("reports/ngram_overlap.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
