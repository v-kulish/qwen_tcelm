"""E7 phase A data report numbers (TASK_spark_queue_E4_E7_R1 §4.2; docs/prereg/E7.md): candidate counts per type and split,
the proposal model's (V0) log-probability distribution per type, how often a negative outscores its gold under V0, and
5 decoded examples per type (test split, seeded).

  .venv/bin/python scripts/e7_phaseA_report.py   -> reports/E7_phaseA_metrics.json and reports/E7_phaseA_examples.md
"""
import json
from pathlib import Path

import numpy as np

D = Path("data/e7")
TYPES = ["gold", "t1", "t2", "t3", "t4", "t5", "t6", "heldout"]


def main():
    res = {"pool": json.loads((D / "pool_stats.json").read_text()),
           "checks": json.loads((D / "candidates_checks.json").read_text()), "splits": {}}
    for split in ("val", "test", "ood"):
        z = np.load(D / f"logprob_{split}.npz")
        own, kind, lp = z["owner"], z["kind"].astype(str), z["logprob"].astype(np.float64)
        gold = {o: v for o, k, v in zip(own, kind, lp) if k == "gold"}
        ent = {"contexts": len(gold), "t4_equal_gold_dropped": int(z["n_t4_equal_gold_dropped"]), "types": {}}
        for t in TYPES:
            m = kind == t
            if not m.any():
                continue
            v = lp[m]
            above = np.array([lp_ > gold[o] for o, lp_ in zip(own[m], v)]) if t != "gold" else None
            ent["types"][t] = {"count": int(m.sum()), "mean": float(v.mean()),
                               "quantiles": {q: float(np.quantile(v, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                               "share_above_gold": float(above.mean()) if above is not None else None}
        res["splits"][split] = ent
    Path("reports/E7_phaseA_metrics.json").write_text(json.dumps(res, indent=1))
    # examples: 5 contexts of the test split, each type's block next to the context's last 40 tokens
    from transformers import AutoTokenizer

    man = json.loads(Path("data/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(man["tokenizer"]["name"], revision=man["tokenizer"]["revision"])
    pool = np.load(D / "pool.npz")
    toks, sp = pool["tokens"].astype(np.int64), pool["split"]
    c = dict(np.load(D / "candidates.npz"))
    t4 = {}
    for f in sorted(D.glob("t4_test_*.npz")):
        z = dict(np.load(f))
        t4.update({int(i): (z["t4"][j], z["heldout"][j]) for j, i in enumerate(z["idx"])})
    rng = np.random.default_rng(20261204)
    test = np.flatnonzero(sp == "test")
    picks = [i for i in rng.permutation(test) if c["has_t6"][i] and i in t4][:5]
    clean = lambda ids: tok.decode([int(x) for x in ids]).replace("\n", " ⏎ ").replace("|", "\\|")
    lines = ["# E7 phase A: candidate examples (test split, 5 seeded contexts)", "",
             "Each block is 16 tokens after the context's 256 tokens; the context's last 40 tokens are shown. ⏎ = newline.", ""]
    for n, i in enumerate(picks, 1):
        lines += [f"## Example {n} (pool row {int(i)})", "", f"**Context (…last 40 tokens):** {clean(toks[i, 216:256])}", "",
                  "| Type | Block |", "|---|---|"]
        rows = [("gold", c["gold"][i]), ("T1 random", c["t1"][i]), ("T2 in-batch similar", c["t2"][i]),
                ("T3 similar document", c["t3"][i]), ("T4 proposal sample 1", t4[i][0][0]), ("T4 proposal sample 2", t4[i][0][1]),
                ("T5 same document, ~200 tokens later", c["t5"][i]), ("T6 one-token swap", c["t6"][i]),
                ("held-out generator sample 1", t4[i][1][0])]
        lines += [f"| {name} | {clean(b) if (np.asarray(b) >= 0).all() else '(excluded)'} |" for name, b in rows]
        lines.append("")
    Path("reports/E7_phaseA_examples.md").write_text("\n".join(lines))
    for split, ent in res["splits"].items():
        print(split, ent["contexts"], {t: (round(v["mean"], 1), None if v["share_above_gold"] is None else round(v["share_above_gold"], 3))
                                       for t, v in ent["types"].items()})


if __name__ == "__main__":
    main()
