"""Robustness in bits (the planner's addendum 2026-12-09 evening §2.4; optional H100 job 7).

  python scripts/swe_robust_bpb.py --models runs/swe_A128_s0_d25 runs/swe_A128_s1_d25 ... --out runs/_robust_bpb/robust_bpb.json

Per model (its latest decayed export and the tokenizer its tcelm_export.json names, loaded through tcelm.tokenizer):
the per-document bits per byte (docval's protocol: each document from its first token, 4,096-token windows, tokens
2..L of each window scored, their exact UTF-8 bytes; float32 log-softmax) on 1,000 `val_sv` documents (the first
1,000 of the robustness test's default_rng(0) pick of 2,000), clean and under three perturbations from
scripts/swe_tok_robustness.py with the same seeds: ocr3 (3% character confusions), old (pre-1906 spelling) and
sar_space (särskrivning, 20% of compounds). Readout: Δbpb = perturbed − clean per model; A's three seeds give the
noise band. Each perturbed text is its own byte count, so Δbpb also carries the change in bytes (small: OCR swaps
change a few lengths, särskrivning adds spaces).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
T = 4096
VARIANTS = ["clean", "ocr3", "old", "sar_space"]


def texts_for(n: int) -> dict[str, list[str]]:
    import swe_tok_robustness as R

    PRE, ISW, G = R._swellm()
    docs = R.load_texts(2000)["val_sv"][:n]
    out = {}
    for var in VARIANTS:
        vi = R.VARIANTS.index(var)
        out[var] = ["".join(p for _, p in R.perturb(d, var, [vi, k], PRE, ISW, G)) for k, d in enumerate(docs)]
    return out


def score(model, ids_list: list[list[int]], tb: np.ndarray, rows: int = 4) -> tuple[float, int]:
    wins = []
    for ids in ids_list:
        for w in range(0, len(ids) - 1, T):
            wins.append(ids[w:w + T])
    wins.sort(key=len, reverse=True)
    nll, nbytes = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(wins), rows):
            chunk = wins[i:i + rows]
            L = max(len(x) for x in chunk)
            x = torch.zeros((len(chunk), L), dtype=torch.long)
            for k, w in enumerate(chunk):
                x[k, :len(w)] = torch.tensor(w)
            logits = model(input_ids=x.cuda()).logits
            tgt = x[:, 1:].cuda()
            # float32 log-softmax one row at a time: a whole chunk at 128k vocabulary needs > 30 GiB (job 7's OOM)
            g = torch.stack([-torch.log_softmax(logits[k, :-1].float(), -1).gather(-1, tgt[k, :, None])[:, 0]
                             for k in range(len(chunk))])
            del logits
            for k, w in enumerate(chunk):
                nll += float(g[k, :len(w) - 1].sum())
                nbytes += int(tb[np.asarray(w[1:])].sum())
    return nll / math.log(2) / nbytes, nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="run directories (latest decayed export)")
    ap.add_argument("--docs", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM

    from tcelm.tokenizer import get_tokenizer

    t0 = time.time()
    texts = texts_for(a.docs)
    res = {"docs": a.docs, "variants": VARIANTS, "models": {}}
    outp = Path(a.out)
    if outp.exists():
        res = json.loads(outp.read_text())
    for run in a.models:
        name = Path(run).name
        if name in res["models"]:
            continue
        exp = sorted((ROOT / run / "exports").glob("*_decayed_step*"), key=lambda p: int(str(p).rsplit("step", 1)[1]))[-1]
        spec = json.loads((exp / "tcelm_export.json").read_text())["tokenizer"]
        tok = get_tokenizer(spec)
        tb = tok.token_bytes()
        model = AutoModelForCausalLM.from_pretrained(exp, dtype=torch.bfloat16).cuda().eval()
        r = {"export": str(exp), "tokenizer": spec, "encoder": type(tok.inner).__name__}
        for var in VARIANTS:
            ids = tok.encode_batch(texts[var])
            bpb, nb = score(model, ids, tb)
            r[var] = {"bpb": bpb, "scored_bytes": nb, "tokens": sum(len(x) for x in ids)}
        for var in VARIANTS[1:]:
            r[var]["delta_bpb"] = r[var]["bpb"] - r["clean"]["bpb"]
        res["models"][name] = r
        print(name, {v: round(r[v]["bpb"], 5) for v in VARIANTS}, flush=True)
        del model
        torch.cuda.empty_cache()
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1))
    res["seconds"] = round(time.time() - t0, 1)
    outp.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
