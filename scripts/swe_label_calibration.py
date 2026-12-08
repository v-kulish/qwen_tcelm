"""Calibrated k = 0 scores for the swe label-word tasks (prereg amendment 2 §4, optional and descriptive; the planner's
answers 2026-12-08 eve §3c: yes, in Spark idle time).

  .venv/bin/python scripts/swe_label_calibration.py --model <export> --items <run>_k0.items.jsonl.gz --out OUT.json

Contextual calibration (Zhao et al., 2021, arXiv:2102.09690):
- per task, the label distribution under three content-free inputs ("N/A", "", "[MASK]") put into the task's own
  template (the builder's: scripts/swe_bench_build.py), each normalized over the task's fixed choices, then averaged:
  p_cf(c);
- an item's calibrated prediction is argmax_c [ll_c(x) - log p_cf(c)], with ll_c(x) the item's per-choice
  log-likelihood from the registered benchmark run (the per-item file). With W = diag(p_cf)^-1 this is Zhao's rule.
- The content-free log-likelihoods come from the same path as the benchmark (lm-eval's HFLM, the export's tokenizer
  adapter, BF16 weights, float32 log-softmax), " " + choice after the query, as lm-eval scores the task.
- Check: the uncalibrated accuracy recomputed from the per-item file must equal the registered one.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CF = ("N/A", "", "[MASK]")
ACCEPT = "Mening: {s}\nÄr meningen grammatiskt korrekt?\nSvar:"  # swe_bench_build.T_ACCEPT
TASKS = {  # task: (content-free query for a content-free text x, the fixed choices in the builder's order)
    "swe_scala": (lambda x: ACCEPT.format(s=x), ["ja", "nej"]),
    "swe_dalaj_ged": (lambda x: ACCEPT.format(s=x), ["ja", "nej"]),
    "swe_swerec": (lambda x: f"Recension: {x}\nÄr recensionen positiv, neutral eller negativ?\nSvar:",
                   ["positiv", "neutral", "negativ"]),
    "swe_swenli": (lambda x: f"{x}\nFråga: {x} Ja, nej eller kanske?\nSvar:", ["ja", "kanske", "nej"]),
    "swe_argumentation": (lambda x: f"Ämne: {x}\nMening: {x}\nÄr meningen för eller emot {x}, eller ingetdera?\nSvar:",
                          ["för", "emot", "ingetdera"]),
    "swe_swewic": (lambda x: f"Mening 1: {x}\nMening 2: {x}\nFråga: Har ordet \"{x}\" samma betydelse i båda "
                             f"meningarna?\nSvar:", ["ja", "nej"]),
}


def check_templates():
    """The templates above must be the builder's (they are copied to avoid running the builder)."""
    import swe_bench_build as B

    assert B.T_ACCEPT == ACCEPT
    src = Path(B.__file__).read_text()
    for frag in ("Är recensionen positiv, neutral eller negativ?\\nSvar:", "Fråga: {h} Ja, nej eller kanske?\\nSvar:",
                 "Är meningen för eller emot {t}, eller ingetdera?\\nSvar:", "samma betydelse i båda meningarna?"):
        assert frag in src, frag


def calibrate(items: list[dict], cf_ll: dict) -> dict:
    """items: per-item records of one task (ll per choice, gold); cf_ll: content-free input -> ll per choice."""
    p = []
    for ll in cf_ll.values():
        x = np.array(ll) - max(ll)
        p.append(np.exp(x) / np.exp(x).sum())
    p_cf = np.mean(p, 0)
    ll = np.array([it["ll"] for it in items])
    gold = np.array([it["gold"] for it in items])
    raw = float((ll.argmax(1) == gold).mean())
    cal = float(((ll - np.log(p_cf)).argmax(1) == gold).mean())
    n = len(items)
    return {"n": n, "acc_raw": raw, "acc_calibrated": cal, "se": math.sqrt(cal * (1 - cal) / n),
            "p_cf": p_cf.tolist(), "pred_share_raw": np.bincount(ll.argmax(1), minlength=ll.shape[1]).tolist(),
            "pred_share_calibrated": np.bincount((ll - np.log(p_cf)).argmax(1), minlength=ll.shape[1]).tolist(),
            "gold_share": np.bincount(gold, minlength=ll.shape[1]).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True, help="the registered k = 0 benchmark run's per-item file")
    ap.add_argument("--registered", default="", help="its aggregate JSON (for the uncalibrated check)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", default="16")
    a = ap.parse_args()
    check_templates()
    by_task = {}
    with gzip.open(a.items, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["task"] in TASKS:
                by_task.setdefault(r["task"], []).append(r)
    from lm_eval.api.instance import Instance
    from lm_eval.models.huggingface import HFLM

    from tcelm.eval.run import bench_tokenizer_spec
    from tcelm.tokenizer import get_tokenizer

    spec = bench_tokenizer_spec(argparse.Namespace(model=a.model, tokenizer=""))
    lm = HFLM(pretrained=a.model, dtype="bfloat16", tokenizer=get_tokenizer(spec).hf_tokenizer(), backend="causal",
              batch_size=a.batch_size, softmax_dtype="float32")
    reqs, keys = [], []
    for t, (q, choices) in TASKS.items():
        for x in CF:
            for c in choices:
                reqs.append(Instance("loglikelihood", {}, (q(x), " " + c), len(reqs)))
                keys.append((t, x, c))
    lls = [r[0] for r in lm.loglikelihood(reqs)]
    cf = {}
    for (t, x, c), v in zip(keys, lls):
        cf.setdefault(t, {}).setdefault(x, []).append(float(v))
    res = {"model": a.model, "items": a.items, "tokenizer": spec, "content_free": list(CF), "tasks": {}}
    reg = json.loads(Path(a.registered).read_text())["tasks"] if a.registered else {}
    for t, items in by_task.items():
        r = calibrate(items, cf[t])
        if t in reg:
            r["acc_registered"] = reg[t]["all"]["acc,none"]
            r["check_raw_equals_registered"] = abs(r["acc_raw"] - r["acc_registered"]) < 1e-12
        res["tasks"][t] = r
    from tcelm.utils import env_fingerprint

    res["provenance"] = env_fingerprint()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for t, r in res["tasks"].items():
        print(f"{t}: raw {r['acc_raw']:.4f} calibrated {r['acc_calibrated']:.4f} (n {r['n']}) p_cf "
              f"{[round(x, 3) for x in r['p_cf']]} check {r.get('check_raw_equals_registered')}")


if __name__ == "__main__":
    main()
