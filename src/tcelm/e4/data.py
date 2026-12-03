"""E4 data: the five task families as token sequences, unit positions, labels and splits (docs/prereg/E4.md §2;
DECISIONS D-047). CPU only.

  python -m tcelm.e4.data          -> analysis_cache/e4/data.pkl (+ data_summary.json)

Every example is one or two token sequences (raw text tokenized with the SmolLM2 tokenizer at the manifest revision,
truncated to 512 tokens) and, per unit, the positions whose representations the probe uses:
  word units: the LAST subword token of the word (character-offset alignment); the subword span is kept too
  pair units (WiC, GAP): two word positions (WiC: one in each sentence; GAP: pronoun and candidate in one text)
  discourse: the token span of the second sentence (mean representation)
Splits: WiC train -> train/val (90/10 by pair), validation -> test; UD train / dev / test (train capped at 20,000
words, test at 10,000); GAP development / validation / test; Discovery validation -> train/val (90/10), test -> test,
top-20 markers of the validation split (train capped at 20,000, test at 5,000); out-of-context from the probe_id eval
half (documents split 60/15/25 by the existing probe split).
"""
from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path

import numpy as np

X = Path("data/external/e4")
OUT = Path("analysis_cache/e4")
MAXLEN = 512


def tokenizer():
    from transformers import AutoTokenizer

    man = json.loads(Path("data/manifest.json").read_text())
    return AutoTokenizer.from_pretrained(man["tokenizer"]["name"], revision=man["tokenizer"]["revision"])


def enc(tok, text):
    e = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    return e["input_ids"][:MAXLEN], e["offset_mapping"][:MAXLEN]


def tok_at(offsets, char_end_exclusive):
    """Index of the token covering the last character of a span (None if truncated away)."""
    c = char_end_exclusive - 1
    for i, (a, b) in enumerate(offsets):
        if a <= c < b:
            return i
    return None


def tok_span(offsets, a, b):
    return [i for i, (x, y) in enumerate(offsets) if x < b and y > a]


def wic(tok):
    import pyarrow.parquet as pq

    out = []
    rng = np.random.default_rng(1)
    for split_file, base in (("train", "train"), ("validation", "test")):
        t = pq.read_table(X / "wic" / f"{split_file}.parquet").to_pylist()
        for r in t:
            ids1, o1 = enc(tok, r["sentence1"])
            ids2, o2 = enc(tok, r["sentence2"])
            p1, p2 = tok_at(o1, r["end1"]), tok_at(o2, r["end2"])
            if p1 is None or p2 is None:
                continue
            split = base if base == "test" else ("val" if rng.random() < 0.1 else "train")
            out.append({"seqs": [ids1, ids2], "units": [(0, p1), (1, p2)], "label": int(r["label"]), "split": split,
                        "kind": "pair"})
    return out


def ud(tok):
    out = []
    for split_file, split, cap in (("train", "train", 20000), ("dev", "val", 5000), ("test", "test", 10000)):
        n = 0
        sent = None
        for line in open(X / "ud_ewt" / f"en_ewt-ud-{split_file}.conllu", encoding="utf8"):
            line = line.rstrip("\n")
            if line.startswith("# text = "):
                sent = {"text": line[9:], "words": []}
            elif line and not line.startswith("#") and sent is not None:
                c = line.split("\t")
                if "-" in c[0] or "." in c[0]:
                    continue
                sent["words"].append((c[1], c[3], c[7].split(":")[0]))
            elif not line and sent is not None:
                ids, off = enc(tok, sent["text"])
                pos, units, labels = 0, [], []
                for form, upos, dep in sent["words"]:
                    a = sent["text"].find(form, pos)
                    if a < 0:
                        units = None
                        break
                    pos = a + len(form)
                    p = tok_at(off, pos)
                    if p is not None:
                        units.append((0, p, tok_span(off, a, pos)))
                        labels.append((upos, dep))
                if units:
                    for u, (upos, dep) in zip(units, labels):
                        if n < cap:
                            out.append({"seqs": [ids], "units": [u[:2]], "span": u[2], "label": upos, "label2": dep,
                                        "split": split, "kind": "word", "family": "syntax"})
                            n += 1
                sent = None
    return out


def gap(tok):
    out = []
    for split_file, split in (("development", "train"), ("validation", "val"), ("test", "test")):
        with open(X / "gap" / f"gap-{split_file}.tsv", encoding="utf8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                ids, off = enc(tok, r["Text"])
                pp = tok_at(off, int(r["Pronoun-offset"]) + len(r["Pronoun"]))
                for c in ("A", "B"):
                    pc = tok_at(off, int(r[f"{c}-offset"]) + len(r[c]))
                    if pp is None or pc is None:
                        continue
                    out.append({"seqs": [ids], "units": [(0, pp), (0, pc)], "label": int(r[f"{c}-coref"] == "TRUE"),
                                "split": split, "kind": "pair"})
    return out


def discovery(tok):
    import pyarrow.parquet as pq

    val = pq.read_table(X / "discovery" / "validation.parquet").to_pylist()
    test = pq.read_table(X / "discovery" / "test.parquet").to_pylist()
    counts = {}
    for r in val:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    top = sorted(counts, key=lambda k: -counts[k])[:20]
    rng = np.random.default_rng(2)
    out = []
    for rows, base, cap in ((val, "train", 20000 / 0.9), (test, "test", 5000)):
        rows = [r for r in rows if r["label"] in top]
        rows = [rows[i] for i in rng.permutation(len(rows))[: int(cap)]]
        for r in rows:
            s1 = r["sentence1"]
            text = s1 + " " + r["sentence2"]
            ids, off = enc(tok, text)
            span = tok_span(off, len(s1) + 1, len(text))
            if not span:
                continue
            split = base if base == "test" else ("val" if rng.random() < 0.1 else "train")
            out.append({"seqs": [ids], "units": [(0, span[-1])], "span": span, "label": top.index(r["label"]),
                        "split": split, "kind": "span"})
    return out, top


def out_of_context(tok):
    from tcelm.analysis import extract as XX

    ps = XX.probe_sets(XX.load_cfg())
    toks = ps["pid_tokens"]
    ev = np.flatnonzero(ps["pid_fit_eval"] == "eval")
    split_of = {"train": "train", "val": "val", "test": "test"}
    counts = np.load("data/unigram_counts.npz")
    cnt = counts[counts.files[0]] if "counts" not in counts.files else counts["counts"]
    vocab = np.arange(len(cnt))
    words = np.array([(lambda s: len(s) > 3 and s.startswith(" ") and s[1:].isalpha())(tok.decode([int(v)])) for v in vocab])
    logf = np.log1p(cnt.astype(np.float64))
    dec_edges = np.quantile(logf[words], np.linspace(0, 1, 11)[1:-1])
    decile = np.digitize(logf, dec_edges)
    by_dec = {d: vocab[words & (decile == d)] for d in range(10)}
    rng = np.random.default_rng(3)
    out = []
    for i in ev:
        doc = toks[i].astype(np.int64)
        cand = [t for t in range(64, 448) if words[doc[t]]]
        for t in rng.choice(cand, size=min(12, len(cand)), replace=False) if cand else []:
            seq = doc.copy()
            label = int(rng.random() < 0.5)
            if label:
                pool = by_dec[decile[doc[t]]]
                new = pool[rng.integers(len(pool))]
                while new == doc[t]:
                    new = pool[rng.integers(len(pool))]
                seq[t] = new
            out.append({"seqs": [seq.tolist()], "units": [(0, int(t))], "label": label,
                        "split": split_of.get(str(ps["pid_probe_split"][i]), "train"), "kind": "word", "doc": int(i)})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    fam = {"wic": wic(tok), "syntax": ud(tok), "coref": gap(tok)}
    fam["discourse"], top = discovery(tok)
    fam["ooc"] = out_of_context(tok)
    with open(OUT / "data.pkl", "wb") as f:
        pickle.dump(fam, f)
    summ = {k: {s: sum(1 for e in v if e["split"] == s) for s in ("train", "val", "test")} for k, v in fam.items()}
    summ["discourse_markers_top20"] = top
    summ["labels"] = {k: sorted({str(e["label"]) for e in v})[:40] for k, v in fam.items()}
    (OUT / "data_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "labels"}, indent=1))


if __name__ == "__main__":
    main()
