"""Minimal-pair benchmarks scored by summed log-probability (swe Stage-1 prereg amendment 2, §4: swe_blimp; DaLAJ pairs).

  python -m tcelm.eval.minimal_pairs --model <export_dir> --set swe_blimp --out OUT.json [--per-item OUT.jsonl.gz]
  python -m tcelm.eval.minimal_pairs --model <export_dir> --set dalaj_pairs --out OUT.json

Scoring (comparable across tokenizers):
- each sentence is scored as [EOS] + tokens(sentence): EOS is the streams' document separator, so the sentence starts
  as a document does; the tokens are the stream's own encoding (tcelm.tokenizer adapter for swe exports);
- every token of the sentence is scored; log-probabilities come from float32 log-softmax of the logits and are summed
  in float64 (the summed log-probability of the string);
- a pair is correct when the well-formed sentence has the higher sum; an exact tie counts 0.5;
- secondary: the per-byte mean (sum / UTF-8 bytes of the sentence), for the resumption phenomena.
Batches hold sentences of equal token length only, so nothing is padded (no attention mask is needed).
Termination (--end, 2026-12-08 post hoc): without a scored end, a sentence whose tokens are a prefix of the other's always
has the higher sum (adding a token can only lower it). A morphology-aware tokenizer splits agreement endings into their
own tokens ("stolt | a" against "stolt"), so the ill-formed sentence is often a token prefix of the well-formed one and
the registered scoring cannot credit the agreement. --end eos scores the end-of-document token as well (the
probability of the complete sentence); --end period appends "." first.
Model: the export's HF weights in BF16 (the HF path, as the swe benchmarks).

swe_blimp (Sjons, Heinat & Kurfali, LREC 2026; data/swe_bench/swe_blimp/swe_blimp_v1.csv, evaluation only, no licence
stated in the repository): read = overall accuracy over the phenomena other than RESUMPTION 2 and EMBEDDED V3 OBJ. (below
chance for every model in the paper; reported apart, never read for arm differences), the two category means
(agreement and definiteness; word order and dependencies) and each phenomenon (descriptive).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

BLIMP_CSV = Path("data/swe_bench/swe_blimp/swe_blimp_v1.csv")
BLIMP_EXCLUDED = ("RESUMPTION 2", "EMBEDDED V3 OBJ.")
BLIMP_RESUMPTION = ("NO RESUMPTION", "RESUMPTION 1", "RESUMPTION 2")


def blimp_category(phenomenon: str) -> str:
    """Agreement and definiteness (article-noun and adjective-noun agreement, double definiteness), else word order and
    dependencies (argument structure, ellipsis, particle-object order, resumption, V2 / V3)."""
    p = phenomenon.upper()
    return "agreement_definiteness" if ("AGR." in p or p.startswith("DOUBLE DEF")) else "order_dependencies"


def load_blimp(path: Path = BLIMP_CSV) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    return [{"id": f"swe_blimp:{i}", "group": r["phenomenon"], "good": r["sentence_good"], "bad": r["sentence_bad"]}
            for i, r in enumerate(rows)]


def _apply_correction(s: str, start: int, stop: int, corr: str) -> str:
    """Replace the error span by its correction. For an insertion (empty span) the inserted word gets its spaces, and
    inserted punctuation attaches to the word on its left ("byrå där" + "," -> "byrå, där", not "byrå ,där")."""
    left, right = s[:start], s[stop:]
    if start == stop and corr:
        if corr[0].isalnum():
            if left and not left[-1].isspace():
                left += " "
        else:
            left = left.rstrip(" ")
        if right and right[0].isalnum() and corr[-1] != " ":
            corr += " "
    return left + corr + right


def load_dalaj_pairs(raw: Path | None = None) -> list[dict]:
    """DaLAJ-GED (Superlim 2) erroneous sentences paired with their corrected form (error span replaced by the
    correction), as 2602.03484 built them; rows without a span or a correction are skipped."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    import swe_bench_build as B  # noqa: E402

    rows = B.parquet(B._sl2(Path(raw) if raw else B.DEFAULT_RAW, "dalaj-ged-superlim"))
    items = []
    for i, r in enumerate(rows):
        m = r.get("meta") or {}
        sp, cp = m.get("error_span") or {}, m.get("confusion_pair") or {}
        if r["label"] != 1 or sp.get("start") is None or cp.get("correction") is None:
            continue
        s = r["sentence"]
        good = B.one_line(_apply_correction(s, sp["start"], sp["stop"], cp["correction"]))
        bad = B.one_line(s)
        if good != bad:
            items.append({"id": f"dalaj-pairs:{i}", "group": "dalaj", "good": good, "bad": bad})
    return items


def score_items(items: list[dict], sum_logprobs) -> list[dict]:
    """sum_logprobs(list[str]) -> list of (summed log-probability, n tokens). Adds per-item scores and correctness."""
    sents = sorted({s for it in items for s in (it["good"], it["bad"])})
    vals = dict(zip(sents, sum_logprobs(sents)))
    out = []
    for it in items:
        (lg, ng), (lb, nb) = vals[it["good"]], vals[it["bad"]]
        bg, bb = len(it["good"].encode("utf-8")), len(it["bad"].encode("utf-8"))
        r = dict(it, lp_good=lg, lp_bad=lb, ntok_good=ng, ntok_bad=nb, bytes_good=bg, bytes_bad=bb)
        r["correct"] = 1.0 if lg > lb else (0.5 if lg == lb else 0.0)
        r["correct_per_byte"] = 1.0 if lg / bg > lb / bb else (0.5 if lg / bg == lb / bb else 0.0)
        out.append(r)
    return out


def _acc(rows, key="correct") -> dict:
    n = len(rows)
    if not n:
        return {"n": 0, "acc": None, "se": None}
    p = float(np.mean([r[key] for r in rows]))
    return {"n": n, "acc": p, "se": math.sqrt(p * (1 - p) / n)}


def summarize(rows: list[dict], set_name: str) -> dict:
    res = {"all": _acc(rows), "groups": {}}
    for g in sorted({r["group"] for r in rows}):
        res["groups"][g] = _acc([r for r in rows if r["group"] == g])
    if set_name == "swe_blimp":
        read = [r for r in rows if r["group"] not in BLIMP_EXCLUDED]
        res["overall"] = _acc(read)  # the read score: excludes the two below-chance phenomena
        res["categories"] = {c: _acc([r for r in read if blimp_category(r["group"]) == c])
                             for c in ("agreement_definiteness", "order_dependencies")}
        res["excluded"] = {g: res["groups"].get(g) for g in BLIMP_EXCLUDED}
        res["resumption_per_byte"] = {g: _acc([r for r in rows if r["group"] == g], "correct_per_byte")
                                      for g in BLIMP_RESUMPTION}
        res["n_phenomena"] = len(res["groups"])
    return res


def hf_scorer(model_dir: str, batch_size: int = 128, end: str = "none"):
    """Summed log-probabilities from the export's HF weights, with the export's own tokenizer (swe adapter or HF).
    end: "none" (the registered scoring: the sentence's own tokens), "eos" (the end-of-document token appended and
    scored: the probability of the sentence as a complete string), or "period" ("." appended, then the end token)."""
    import torch
    from transformers import AutoModelForCausalLM

    from tcelm.eval.run import bench_tokenizer_spec

    spec = bench_tokenizer_spec(argparse.Namespace(model=model_dir, tokenizer=""))
    if spec:
        from tcelm.tokenizer import get_tokenizer

        tok = get_tokenizer(spec)
        encode, eos = tok.encode, tok.eos_id
    else:
        from transformers import AutoTokenizer

        hf = AutoTokenizer.from_pretrained(model_dir)
        encode, eos = (lambda s: hf.encode(s, add_special_tokens=False)), hf.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()

    @torch.no_grad()
    def sum_logprobs(sents: list[str]) -> list[tuple[float, int]]:
        tail = {"none": lambda s: encode(s), "eos": lambda s: encode(s) + [eos],
                "period": lambda s: encode(s + ".") + [eos]}[end]
        ids = [[eos] + tail(s) for s in sents]
        out = [None] * len(sents)
        by_len = {}
        for i, x in enumerate(ids):
            by_len.setdefault(len(x), []).append(i)
        for L, idx in sorted(by_len.items()):
            for k in range(0, len(idx), batch_size):
                b = idx[k:k + batch_size]
                x = torch.tensor([ids[i] for i in b], device="cuda")
                logits = model(input_ids=x).logits[:, :-1].float()
                lp = torch.log_softmax(logits, -1).gather(-1, x[:, 1:, None])[..., 0].double().sum(1)
                for j, i in enumerate(b):
                    out[i] = (float(lp[j]), L - 1)
        return out

    return sum_logprobs, spec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", required=True, choices=["swe_blimp", "dalaj_pairs"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-item", default="")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--raw", default="", help="dalaj_pairs: swe_llm raw data root (default: the builder's)")
    ap.add_argument("--end", default="none", choices=["none", "eos", "period"],
                    help="sentence termination scored after the sentence (default none = the registered scoring)")
    a = ap.parse_args(argv)
    t0 = time.time()
    items = load_blimp() if a.set == "swe_blimp" else load_dalaj_pairs(Path(a.raw) if a.raw else None)
    fn, spec = hf_scorer(a.model, a.batch_size, a.end)
    rows = score_items(items, fn)
    res = {"model": a.model, "set": a.set, "tokenizer": spec, "end": a.end, "pairs": len(rows), **summarize(rows, a.set)}
    if a.per_item:
        Path(a.per_item).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(a.per_item, "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        res["per_item"] = a.per_item
    from tcelm.utils import env_fingerprint

    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = {**env_fingerprint(), "argv": sys.argv, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"wrote {a.out}: overall {res.get('overall', res['all'])}")


if __name__ == "__main__":
    main()
