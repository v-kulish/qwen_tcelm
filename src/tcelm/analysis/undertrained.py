"""Undertrained-token use (swe Stage-1 prereg §4): how much of `val` falls on tokens the screen saw fewer than 100 times.

  python -m tcelm.analysis.undertrained counts <run>            CPU: the stream's token counts up to the run's last
                                                                 step, and the share of `val` targets below 100
  python -m tcelm.analysis.undertrained bpb <run> <export_dir>  GPU: bpb on those targets and on the rest (per-document
                                                                 protocol, as docval)

Counts: training reads the packed stream in order (sequence i = tokens [i T, i T + T]), so the tokens seen up to step s
are the stream's first s x global-batch tokens; the count is the number of times each id occurs among them (as a
target). Targets in `val`: every token except each document's first (docval's protocol also leaves each 4,096-token
window's first token unscored; the bpb stage follows docval exactly). Output: analysis_cache/swe_undertrained/<run>.json
(+ the counts as .npy).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path("analysis_cache/swe_undertrained")
THRESHOLDS = (1, 10, 100, 1000)
LN2 = math.log(2)


def run_cfg(run: str):
    from tcelm.config import load_config

    return load_config(f"runs/{run}/config.resolved.yaml")


def last_step(run: str) -> int:
    return int(json.loads(Path(f"runs/{run}/DONE").read_text())["step"])


def stream_counts(train_dir: str, n_tokens: int, vocab: int, chunk: int = 100_000_000) -> np.ndarray:
    from tcelm.data.loader import TokenStream

    st = TokenStream(train_dir)
    c = np.zeros(vocab, dtype=np.int64)
    for s in range(0, n_tokens, chunk):
        c += np.bincount(st.read(s, min(chunk, n_tokens - s)), minlength=vocab)[:vocab]
    return c


def stage_counts(run: str) -> dict:
    t0 = time.time()
    cfg = run_cfg(run)
    step = last_step(run)
    n = int(json.loads(Path(f"runs/{run}/DONE").read_text())["tokens"])
    vocab = int(cfg.model.vocab_size)
    OUT.mkdir(parents=True, exist_ok=True)
    cpath = OUT / f"{run}_counts.npy"
    if cpath.exists():
        c = np.load(cpath)
    else:
        c = stream_counts(cfg.data.train_dir, n + 1, vocab)
        np.save(cpath, c)
    from tcelm.data.loader import ValStream

    vs = ValStream(cfg.data.val_dir, "val")
    toks = vs.read(0, vs.n_tokens).astype(np.int64)
    first = np.zeros(vs.n_tokens, dtype=bool)
    first[np.asarray(vs.doc_starts, dtype=np.int64)[:-1] if len(vs.doc_starts) and vs.doc_starts[-1] == vs.n_tokens
          else np.asarray(vs.doc_starts, dtype=np.int64)] = True
    tgt = toks[~first]
    cv = c[tgt]
    res = {"run": run, "step": step, "train_tokens": n, "vocab": vocab, "train_dir": cfg.data.train_dir,
           "val_targets": int(len(tgt)), "types_seen": int((c > 0).sum()),
           "share_val_targets_below": {str(t): float((cv < t).mean()) for t in THRESHOLDS},
           "types_below_in_vocab": {str(t): int((c < t).sum()) for t in THRESHOLDS},
           "types_below_in_val": {str(t): int(len(np.unique(tgt[cv < t]))) for t in THRESHOLDS},
           "seconds": round(time.time() - t0, 1)}
    return res


def stage_bpb(run: str, export: str) -> dict:
    """bpb on val targets by training-count band (< 100, 100-999, >= 1,000), docval's per-document windows."""
    import torch

    from tcelm.data.loader import ValStream
    from tcelm.eval.run import _doc_windows, load_model
    from tcelm.model.loss import token_logprobs
    from tcelm.model.model import set_compile
    from tcelm.tokenizer import get_tokenizer

    t0 = time.time()
    c = np.load(OUT / f"{run}_counts.npy")
    model, cfg = load_model(export)
    set_compile(False)
    tb = get_tokenizer(cfg.data.tokenizer).token_bytes()
    vs = ValStream(cfg.data.val_dir, "val")
    wins = list(_doc_windows(vs, 4096, 0))
    bands = {"lt100": (0, 100), "100_999": (100, 1000), "ge1000": (1000, None)}
    acc = {k: [0.0, 0, 0] for k in bands}  # nll, tokens, bytes
    i = 0
    with torch.no_grad():
        while i < len(wins):
            batch, ntok = [], 0
            while i < len(wins) and ntok + (wins[i][2] - wins[i][1]) <= 65536:
                batch.append(wins[i]); ntok += wins[i][2] - wins[i][1]; i += 1
            if not batch:
                batch = [wins[i]]; i += 1
            ids = np.concatenate([vs.read(s, e - s).astype(np.int64) for _, s, e in batch])
            lens = [e - s for _, s, e in batch]
            lab = np.concatenate([np.append(vs.read(s + 1, e - s - 1).astype(np.int64), -100) for _, s, e in batch])
            cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device="cuda")
            ids_t, lab_t = torch.from_numpy(ids).cuda(), torch.from_numpy(lab).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model(ids_t, cu, max_seqlen=max(lens)).hidden
            nll, _, _ = token_logprobs(h, model.output_weight, lab_t.clamp(min=0), bias=model.logit_bias())
            nll = nll.double().cpu().numpy()
            m = lab != -100
            cl = c[np.clip(lab, 0, None)]
            for k, (lo, hi) in bands.items():
                mk = m & (cl >= lo) & ((cl < hi) if hi else True)
                acc[k][0] += float(nll[mk].sum()); acc[k][1] += int(mk.sum()); acc[k][2] += int(tb[lab[mk]].sum())
    res = {"run": run, "export": export, "bands": {}, "seconds": 0}
    tot_n, tot_b = sum(v[1] for v in acc.values()), sum(v[2] for v in acc.values())
    for k, (s, n, b) in acc.items():
        res["bands"][k] = {"tokens": n, "bytes": b, "share_targets": n / tot_n, "share_bytes": b / tot_b,
                           "bpb": s / LN2 / b if b else None, "loss": s / n if n else None}
    res["all_bpb"] = sum(v[0] for v in acc.values()) / LN2 / tot_b
    res["seconds"] = round(time.time() - t0, 1)
    return res


if __name__ == "__main__":
    from tcelm.utils import env_fingerprint

    st, run = sys.argv[1], sys.argv[2]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{run}_{st}.json"
    r = stage_counts(run) if st == "counts" else stage_bpb(run, sys.argv[3])
    r["provenance"] = env_fingerprint()
    out.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "provenance"}, indent=1))
