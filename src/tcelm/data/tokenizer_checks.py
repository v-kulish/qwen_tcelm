"""Tokenizer checks (TASK section 2) -> reports/tokenizer_checks.json

  python -m tcelm.data.tokenizer_checks [--n-docs 1000]

- vocabulary size == 49,152 and the special-token ids (EOS/<|endoftext|>, <|im_start|>, <|im_end|>)
- number splitting (single digits vs multi-digit chunks)
- round trip decode(encode(x)) == x on n random documents from the downloaded sources
- no BOS is added by the tokenizer (we append exactly one EOS per document ourselves)
- bytes per token on each validation set (fertility), if data/manifest.json exists
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np

from tcelm.utils import atomic_write_json, load_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/smollm_10b.yaml")
    ap.add_argument("--n-docs", type=int, default=1000)
    ap.add_argument("--out", default="reports/tokenizer_checks.json")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq

    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"]["name"], revision=cfg["tokenizer"]["revision"])
    res = {"tokenizer": cfg["tokenizer"], "class": type(tok).__name__, "len": len(tok), "vocab_size": tok.vocab_size}
    res["vocab_ok"] = len(tok) == 49152
    res["special_ids"] = {t: tok.convert_tokens_to_ids(t) for t in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]}
    res["eos_token"], res["eos_id"] = tok.eos_token, tok.eos_token_id
    res["adds_bos"] = tok("hello", add_special_tokens=True)["input_ids"] != tok("hello", add_special_tokens=False)["input_ids"]
    res["max_id_fits_uint16"] = len(tok) - 1 < 65536
    samples = ["2024", "12345", "3.14159", "1,000,000", "x = 42 + 7", "In 1999 there were 365 days."]
    res["number_splitting"] = {s: [tok.decode([i]) for i in tok(s, add_special_tokens=False)["input_ids"]] for s in samples}
    res["numbers_single_digit"] = all(
        len(p.strip()) <= 1 or not any(c.isdigit() for c in p)
        for parts in res["number_splitting"].values() for p in parts)

    # round trip on random documents from every downloaded source
    raw = Path(cfg["paths"]["raw"])
    files = sorted(raw.rglob("*.parquet"))
    rng = np.random.default_rng([cfg["data_seed"], zlib.crc32(b"tokcheck")])
    per_file = -(-a.n_docs // max(1, len(files))) + 20  # oversample, then trim to exactly n (seeded)
    texts, origin = [], []
    for f in files:
        pf = pq.ParquetFile(f)
        rg = int(rng.integers(pf.num_row_groups))
        col = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
        for i in rng.choice(len(col), size=min(per_file, len(col)), replace=False):
            texts.append(col[int(i)])
            origin.append(f.parent.name + "/" + f.name)
    keep = np.sort(rng.permutation(len(texts))[:a.n_docs])
    texts, origin = [texts[i] for i in keep], [origin[i] for i in keep]
    bad = []
    for t, o in zip(texts, origin):
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if tok.decode(ids, clean_up_tokenization_spaces=False) != t:
            bad.append(o)
    res["round_trip"] = {"n_docs": len(texts), "n_failed": len(bad), "failed_sources": bad[:20],
                         "sources": sorted(set(origin))}
    man = Path(cfg["paths"]["manifest"])
    if man.exists():
        res["fertility_bytes_per_token"] = json.loads(man.read_text()).get("fertility_bytes_per_token")
    atomic_write_json(a.out, res)
    print(json.dumps({k: v for k, v in res.items() if k != "number_splitting"}, indent=1))
    print(json.dumps(res["number_splitting"]))


if __name__ == "__main__":
    main()
