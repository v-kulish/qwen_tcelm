"""Tokenizer adapter check (swe integration §1.3): on the first N documents of each release tokenizer's frozen val set,
the evaluation-time encodings equal the offline (packed) tokens, and the byte accounting matches docval.

  .venv/bin/python scripts/swe_tokenizer_check.py [--docs 10000] [--tokenizers A_128k ...] [--workers 6]

Per tokenizer, per document d (text from val.texts.parquet, packed tokens from val.bin):
- docval path: tcelm.eval.run.tokenizer_check (load_tokenizer -> the adapter): tokens(text) + [EOS] == packed, and
  sum(token_bytes[packed]) == doc_nbytes[d];
- lm-eval path: the adapter's PreTrainedTokenizerFast (what HFLM gets): encode(text) and the batched, padded
  __call__ give the same ids as the packed document (without its EOS);
- decode(encode(text)) == text.
-> reports/swe/tokenizer_check.json
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["A_128k", "A_64k", "Acap_128k", "B_128k", "B_64k", "Bcap_128k"]


def check(name: str, n_docs: int, set_name: str = "val") -> dict:
    import pyarrow.parquet as pq
    import torch

    from tcelm.data.loader import ValStream
    from tcelm.eval.run import load_tokenizer, token_bytes, tokenizer_check
    from tcelm.tokenizer import swellm_root

    t0 = time.time()
    vdir = swellm_root() / "frozen" / "eval" / name
    spec = f"swe:{name}"
    vs = ValStream(vdir, set_name)
    tok = load_tokenizer(spec)
    tb = token_bytes(spec, tok)
    res = {"tokenizer": name, "set": set_name, "kind": tok.kind, "vocab_size": tok.vocab_size, "val_docs": len(vs.doc_starts),
           "dtype": str(vs.dtype), "provenance": tok.provenance()}
    res["docval"] = tokenizer_check(vs, vdir, set_name, tok, tb, n_docs)
    # lm-eval path: the HF tokenizer object HFLM receives
    hf = tok.hf_tokenizer()
    texts = pq.read_table(vdir / f"{set_name}.texts.parquet", columns=["text"]).column("text").to_pylist()[:n_docs]
    ends = np.append(vs.doc_starts[1:], vs.n_tokens)
    enc_ok = call_ok = rt_ok = 0
    first_bad = None
    B = 16
    for a in range(0, len(texts), B):
        batch = texts[a:a + B]
        hf.padding_side = "right"
        enc = hf(batch, padding="longest", return_tensors="pt")
        for k, text in enumerate(batch):
            d = a + k
            packed = vs.read(int(vs.doc_starts[d]), int(ends[d] - vs.doc_starts[d])).astype(np.int64)[:-1].tolist()
            e = hf.encode(text, add_special_tokens=False)
            row = enc["input_ids"][k][enc["attention_mask"][k].bool()].tolist()
            enc_ok += e == packed
            call_ok += row == packed
            rt = hf.decode(e) == text
            rt_ok += rt
            if first_bad is None and not (e == packed and row == packed and rt):
                first_bad = d
    res["lm_eval_path"] = {"docs": len(texts), "encode_match": enc_ok, "batched_call_match": call_ok,
                           "decode_round_trip": rt_ok, "first_mismatch_doc": first_bad}
    # docval byte table = the adapter's table = exact ByteLevel lengths; markers / EOS count 0
    res["token_bytes"] = {"specials_zero": bool(tb[0] == 0 and (not tok.case_markers or (tb[34] == 0 and tb[35] == 0))),
                          "total_bytes_checked": int(sum(int(vs.doc_nbytes[d]) for d in range(len(texts))))}
    res["pass"] = (res["docval"]["token_match"] == res["docval"]["docs"] == len(texts)
                   and res["docval"]["bytes_match"] == len(texts) and enc_ok == call_ok == rt_ok == len(texts)
                   and res["token_bytes"]["specials_zero"])
    res["seconds"] = round(time.time() - t0, 1)
    del torch
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=10000)
    ap.add_argument("--tokenizers", nargs="+", default=NAMES)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sets", nargs="+", default=["val"], help="eval sets (default val, as before)")
    ap.add_argument("--out", default="reports/swe/tokenizer_check.json")
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [(t, s) for t in a.tokenizers for s in a.sets]
        results = list(ex.map(check, [j[0] for j in jobs], [a.docs] * len(jobs), [j[1] for j in jobs]))
    out = {"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "docs_per_tokenizer": a.docs, "results": results,
           "all_pass": all(r["pass"] for r in results)}
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    for r in results:
        print(f"{r['tokenizer']:10s} {r['set']:8s} {'PASS' if r['pass'] else 'FAIL'} docval {r['docval']} lm-eval {r['lm_eval_path']} "
              f"{r['seconds']} s")
    print(f"ALL PASS: {out['all_pass']} -> {p}")


if __name__ == "__main__":
    main()
