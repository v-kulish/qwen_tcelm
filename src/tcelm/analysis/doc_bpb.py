"""Per-document bpb with per-position bins, and the S-b memory ablation (master plan v2, 2026-12-04, §5).

  python -m tcelm.analysis.doc_bpb sb <model>          S-b: DeltaNet decay forced to zero (state reset every token) in
                                                       layers 1-3 vs the control layers 5, 15, 17 -> analysis_cache/sb/
  python -m tcelm.analysis.doc_bpb sc <model> [<export_dir>]
                                                       S-c: per-position bpb on val_fwe_clean and val_web_raw (full sets)
                                                       -> analysis_cache/sc/<model>.json

Protocol (as `tcelm.eval.run.run_docval_internal`, the E0 per-document protocol): each document is its own sequence from
position 0, windows of 4,096 tokens, NLL of every next token, bits/byte = sum NLL / ln 2 / UTF-8 bytes of the predicted
tokens. Position bins use the predicted token's position in its document: [0, 32), [32, 128), [128, 512), [512, end).
S-b ablation: in the chosen Gated DeltaNet layers (1-based, as X4), the kernel's log-decay g is replaced by -30 at every
token (alpha = exp(-30) ~ 1e-13), so the state holds only the current token's write. Pass rule: layers 1-3 cost
< 0.005 bpb on val_fwe_clean and < 1/5 of the control ablation's cost (S-b uses the first 4,000 documents).
"""
from __future__ import annotations

import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis import extract as X

BINS = [0, 32, 128, 512]
LN2 = math.log(2)


def tok_bytes() -> np.ndarray:
    from transformers import AutoTokenizer

    from tcelm.eval.export_hf import TOKENIZER

    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    b = np.array([len(tok.convert_tokens_to_string([t]).encode("utf-8")) for t in
                  tok.convert_ids_to_tokens(list(range(len(tok))))], dtype=np.int64)
    b[0] = 0
    return b


@torch.no_grad()
def per_doc_bpb(model, set_name: str, max_docs: int = 0, batch_tokens: int = 65536, tb=None) -> dict:
    from tcelm.data.loader import ValStream
    from tcelm.eval.run import _doc_windows
    from tcelm.model.loss import token_logprobs

    tb = tok_bytes() if tb is None else tb
    vs = ValStream(X.load_cfg()["data"]["val_dir"], set_name)
    starts = np.concatenate([vs.doc_starts, [vs.n_tokens]])
    wins = list(_doc_windows(vs, 4096, max_docs))
    nb = len(BINS)
    tot, n, nbytes = np.zeros(nb), np.zeros(nb, dtype=np.int64), np.zeros(nb, dtype=np.int64)
    ndocs = int(min(max_docs, len(starts) - 1) if max_docs else len(starts) - 1)
    doc_nll, doc_bytes = np.zeros(ndocs), np.zeros(ndocs, dtype=np.int64)  # per document (paired comparisons)
    i = 0
    while i < len(wins):
        batch, ntok = [], 0
        while i < len(wins) and ntok + (wins[i][2] - wins[i][1]) <= batch_tokens:
            batch.append(wins[i]); ntok += wins[i][2] - wins[i][1]; i += 1
        if not batch:
            batch = [wins[i]]; i += 1
        ids = np.concatenate([vs.read(s, e - s).astype(np.int64) for _, s, e in batch])
        lens = [e - s for _, s, e in batch]
        cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device="cuda")
        lab = np.concatenate([np.append(vs.read(s + 1, e - s - 1).astype(np.int64), -100) for _, s, e in batch])
        # position of the predicted token in its document
        pos = np.concatenate([np.arange(s - starts[d] + 1, e - starts[d] + 1) for d, s, e in batch])
        ids_t, lab_t = torch.from_numpy(ids).cuda(), torch.from_numpy(lab).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(ids_t, cu, max_seqlen=max(lens)).hidden
        nll, _, _ = token_logprobs(h, model.output_weight, lab_t.clamp(min=0), bias=model.logit_bias())
        nll = nll.double().cpu().numpy()
        m = lab != -100
        b = np.searchsorted(BINS, pos, side="right") - 1
        for k in range(nb):
            mk = m & (b == k)
            tot[k] += nll[mk].sum(); n[k] += int(mk.sum()); nbytes[k] += int(tb[lab[mk]].sum())
        dd = np.concatenate([np.full(e - s, d) for d, s, e in batch])
        np.add.at(doc_nll, dd[m], nll[m]); np.add.at(doc_bytes, dd[m], tb[lab[m]])
    labels = [f"[{BINS[k]}, {BINS[k + 1] if k + 1 < nb else 'end'})" for k in range(nb)]
    per_doc_bpb.last = {"nll": doc_nll, "bytes": doc_bytes}  # read by stage_sc (saved as npz)
    return {"set": set_name, "docs": ndocs,
            "loss": float(tot.sum() / n.sum()), "bpb": float(tot.sum() / LN2 / nbytes.sum()),
            "tokens": int(n.sum()), "bytes": int(nbytes.sum()),
            "bins": {labels[k]: {"bpb": float(tot[k] / LN2 / max(1, nbytes[k])), "loss": float(tot[k] / max(1, n[k])),
                                 "tokens": int(n[k]), "bytes": int(nbytes[k])} for k in range(nb)}}


@contextmanager
def zero_decay(model, layers_1based):
    """Force alpha = 0 (g = -30) in the chosen Gated DeltaNet layers (1-based) for the duration."""
    from tcelm.model.model import GatedDeltaNet

    saved = []
    for li in layers_1based:
        mixer = model.layers[li - 1].mixer
        assert isinstance(mixer, GatedDeltaNet), f"layer {li} is not a Gated DeltaNet layer"
        orig = mixer.gdr

        def wrapped(q, k, v, g, beta, cu, *a, _orig=orig, **kw):
            return _orig(q, k, v, torch.full_like(g, -30.0), beta, cu, *a, **kw)

        mixer.gdr = wrapped
        saved.append((mixer, orig))
    try:
        yield
    finally:
        for mixer, orig in saved:
            mixer.gdr = orig


def stage_sb(model_id: str, max_docs: int = 4000) -> dict:
    t0 = time.time()
    model = X.load_model(X.load_cfg(), model_id)
    tb = tok_bytes()
    res = {"model": model_id, "set": "val_fwe_clean", "max_docs": max_docs, "conditions": {}}
    for name, layers in (("baseline", []), ("zero_decay_L1-3", [1, 2, 3]), ("zero_decay_L5_15_17", [5, 15, 17])):
        with zero_decay(model, layers):
            r = per_doc_bpb(model, "val_fwe_clean", max_docs, tb=tb)
        res["conditions"][name] = r
        print(model_id, name, round(r["bpb"], 5), flush=True)
    b = res["conditions"]["baseline"]["bpb"]
    c13 = res["conditions"]["zero_decay_L1-3"]["bpb"] - b
    cc = res["conditions"]["zero_decay_L5_15_17"]["bpb"] - b
    res["cost_L1-3"], res["cost_control"] = c13, cc
    res["pass"] = bool(c13 < 0.005 and c13 < cc / 5)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def stage_sc(model_id: str, export: str | None = None) -> dict:
    t0 = time.time()
    if export:  # an E2 / H-arm export not in configs/e1.yaml
        from tcelm.eval.run import load_model
        from tcelm.model.model import set_compile

        model, _ = load_model(export)
        set_compile(False)
    else:
        model = X.load_model(X.load_cfg(), model_id)
    tb = tok_bytes()
    res = {"model": model_id, "export": export, "sets": {}}
    arrays = {}
    for s in ("val_fwe_clean", "val_web_raw"):
        res["sets"][s] = per_doc_bpb(model, s, 0, tb=tb)
        arrays[f"{s}__nll"], arrays[f"{s}__bytes"] = per_doc_bpb.last["nll"], per_doc_bpb.last["bytes"]
        print(model_id, s, round(res["sets"][s]["bpb"], 5), {k: round(v["bpb"], 4) for k, v in res["sets"][s]["bins"].items()},
              flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    Path("analysis_cache/sc").mkdir(parents=True, exist_ok=True)
    np.savez(Path("analysis_cache/sc") / f"{model_id}_per_doc.npz", **arrays)  # per-document NLL and bytes (paired deltas)
    return res


def paired_delta(arm: str, ref: str = "s0_2.5B_d", n_boot: int = 1000) -> dict:
    """Arm - reference bpb on paired documents (per-document totals from stage_sc), with a document bootstrap CI."""
    a, r = np.load(f"analysis_cache/sc/{arm}_per_doc.npz"), np.load(f"analysis_cache/sc/{ref}_per_doc.npz")
    rng = np.random.default_rng(0)
    out = {}
    for s in ("val_fwe_clean", "val_web_raw"):
        na, nr, by = a[f"{s}__nll"], r[f"{s}__nll"], r[f"{s}__bytes"]
        assert (a[f"{s}__bytes"] == by).all()
        d = (na.sum() - nr.sum()) / LN2 / by.sum()
        idx = rng.integers(0, len(by), (n_boot, len(by)))
        bs = ((na[idx].sum(1) - nr[idx].sum(1)) / LN2 / by[idx].sum(1))
        out[s] = {"delta_bpb": float(d), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


if __name__ == "__main__":
    from tcelm.utils import env_fingerprint

    st, m = sys.argv[1], sys.argv[2]
    out = Path(f"analysis_cache/{st}") / f"{m}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"skip {out}"); sys.exit(0)
    r = stage_sb(m) if st == "sb" else stage_sc(m, sys.argv[3] if len(sys.argv) > 3 else None)
    r["provenance"] = env_fingerprint()
    out.write_text(json.dumps(r, indent=1))
