"""Byte-equivalent TE (swe integration §1.4): compare arms trained on different tokenizations of the same documents.

Under data parity every arm reads the same documents in the same order, but tokenizers cut them into different numbers
of tokens, so "tokens trained" is not comparable across arms. TE_bytes at an arm's evaluation point =
    (training bytes the reference arm needs to reach the arm's bpb) / (training bytes the arm has read),
with the reference curve (mean over its seeds) linear in log(bytes) between its evaluation points, first crossing
(as scripts/te_readout.py does in tokens). > 1 = ahead. bpb is per byte of the same validation texts for every
tokenizer (swe_llm D-054: the val documents are shared), so curves are directly comparable. The token-based readout
(scripts/te_readout.py) stays for same-tokenizer comparisons.

Training bytes at a step: the loader reads the stream in order (sequence i = tokens [i*T, (i+1)*T)), so after `tokens`
tokens the arm has read the stream prefix of that length; its bytes come from the stream's own per-document UTF-8 sizes
(doc_meta.npz `n_bytes`, doc_index.npy starts), linear inside the document being read.

  python -m tcelm.analysis.te_bytes --ref A=<metrics.jsonl>[,<metrics.jsonl>...]@<train_dir> \
      --arm B=<metrics.jsonl>@<train_dir> [--arm ...] --sets val_small val_sv_small --out reports/swe/te_bytes.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


class StreamBytes:
    def __init__(self, train_dir: str | Path):
        d = Path(train_dir)
        self.starts = np.load(d / "doc_index.npy").astype(np.int64)
        self.n_bytes = np.load(d / "doc_meta.npz")["n_bytes"].astype(np.int64)
        assert len(self.starts) == len(self.n_bytes), (len(self.starts), len(self.n_bytes))
        sm = d / "stream_meta.json"
        n_tok = json.loads((d.parent / "manifest.json").read_text())["train"]["n_tokens"] if (
            d.parent / "manifest.json").exists() else None
        self.ends = np.append(self.starts[1:], n_tok if n_tok else self.starts[-1] + 1)
        self.cum = np.concatenate([[0], np.cumsum(self.n_bytes)])
        self.dir = d
        self.meta = json.loads(sm.read_text()) if sm.exists() else {}

    def bytes_at(self, tokens) -> np.ndarray:
        """Training bytes after reading the first `tokens` tokens of the stream (array-valued)."""
        t = np.asarray(tokens, dtype=np.int64)
        j = np.clip(np.searchsorted(self.starts, t, side="right") - 1, 0, len(self.starts) - 1)
        frac = np.clip((t - self.starts[j]) / np.maximum(1, self.ends[j] - self.starts[j]), 0.0, 1.0)
        return self.cum[j] + frac * self.n_bytes[j]


def eval_curve(metrics: str | Path, set_name: str, tokens_per_step: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(tokens, bpb) at each in-training evaluation of `set_name` (last value per step wins: resumed runs). Tokens come
    from the training rows (`tokens`), else step x tokens_per_step."""
    tok_at, ev = {}, {}
    for line in open(metrics):
        if not line.strip():
            continue
        r = json.loads(line)
        if "step" not in r:
            continue
        if "tokens" in r and "loss" in r:
            tok_at[int(r["step"])] = int(r["tokens"])
        k = f"val/{set_name}/bpb"
        if k in r:
            ev[int(r["step"])] = float(r[k])
    steps = sorted(ev)
    toks = [tok_at.get(s, s * tokens_per_step if tokens_per_step else None) for s in steps]
    if any(t is None for t in toks):
        raise ValueError(f"{metrics}: no token count for some evaluation steps (give tokens_per_step)")
    return np.array(toks, dtype=np.int64), np.array([ev[s] for s in steps])


def invert(x_bytes: np.ndarray, vals: np.ndarray, target: float):
    """Bytes at which the curve (linear in log bytes) first reaches `target`; (bytes or None, flag)."""
    x = np.log(x_bytes)
    if target > vals[0]:
        return None, "worse than the first reference point"
    for i in range(len(vals) - 1):
        y0, y1 = vals[i], vals[i + 1]
        if (y0 - target) * (y1 - target) <= 0 and y0 != y1:
            return float(math.exp(x[i] + (target - y0) / (y1 - y0) * (x[i + 1] - x[i]))), ""
    return None, "better than the last reference point"


def ref_mean(curves: list) -> tuple[np.ndarray, np.ndarray]:
    """Mean over seeds at the byte positions every seed has (same stream -> same bytes per step)."""
    common = set(curves[0][0].tolist())
    for b, _ in curves[1:]:
        common &= set(b.tolist())
    xs = np.array(sorted(common))
    return xs, np.array([np.mean([v[list(b).index(x)] for b, v in curves]) for x in xs])


def te_bytes(ref_curves: list, arm_bytes: np.ndarray, arm_bpb: np.ndarray) -> list:
    xs, ys = ref_mean(ref_curves)
    out = []
    for b, v in zip(arm_bytes, arm_bpb):
        need, flag = invert(xs, ys, v)
        out.append({"bytes": float(b), "bpb": float(v), "ref_bytes": need,
                    "te_bytes": None if need is None else need / float(b), "flag": flag})
    return out


def loo_band(ref_curves: list) -> list:
    """Each reference seed's TE_bytes against the mean of the others, at its own evaluation points."""
    rows = []
    for k in range(len(ref_curves)):
        others = [c for j, c in enumerate(ref_curves) if j != k]
        if not others:
            continue
        rows.append(te_bytes(others, *ref_curves[k]))
    return rows


def _parse(spec: str):
    name, rest = spec.split("=", 1)
    paths, train_dir = rest.rsplit("@", 1)
    return name, paths.split(","), train_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="name=metrics[,metrics...]@train_dir (the reference arm's seeds)")
    ap.add_argument("--arm", action="append", default=[], help="name=metrics@train_dir")
    ap.add_argument("--sets", nargs="+", default=["val_small"])
    ap.add_argument("--out", default="reports/swe/te_bytes.json")
    a = ap.parse_args()
    rname, rpaths, rdir = _parse(a.ref)
    rsb = StreamBytes(rdir)
    res = {"reference": {"name": rname, "seeds": rpaths, "train_dir": rdir}, "sets": {}}
    for s in a.sets:
        refc = []
        for p in rpaths:
            t, v = eval_curve(p, s)
            refc.append((rsb.bytes_at(t), v))
        band = loo_band(refc)
        res["sets"][s] = {"loo_band": band, "arms": {}}
        for spec in a.arm:
            name, paths, tdir = _parse(spec)
            t, v = eval_curve(paths[0], s)
            res["sets"][s]["arms"][name] = te_bytes(refc, StreamBytes(tdir).bytes_at(t), v)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
