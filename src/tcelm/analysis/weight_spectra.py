"""Weight-spectrum audit (the planner's addendum 2026-12-09 evening §1; shared with the Prelude study's P9b): WeightWatcher's
power-law fit of every weight matrix's eigenvalue spectrum and its correlation-trap count, from a model's weights or
from precomputed eigenvalues. Additive; nothing else imports it.

Runs in the separate analysis environment (WeightWatcher and its dependencies stay out of the shared training venv):
  ~/envs/tcelm_ww/bin/python -m tcelm.analysis.weight_spectra --model <export dir | model.safetensors> --out OUT.json \
      [--save-esd ESD.npz]                     # with PYTHONPATH=<repo>/src
  ~/envs/tcelm_ww/bin/python -m tcelm.analysis.weight_spectra --esd ESD.npz [--meta ESD_meta.json] --out OUT.json

One fit path for both inputs: the eigenvalues are computed here (or read), then handed to WeightWatcher's own
`apply_mp_fit(random=True)` and `apply_powerlaw` with the parameters `WeightWatcher.analyze` builds from its defaults
(`randomize=True`, no plots), so a model and a .npz of its eigenvalues give the same numbers.
- Matrices: every 2-D weight with min(N, M) >= 50 (WeightWatcher's min_evals); 1-D weights (norms, biases, gates),
  the DeltaNet depthwise conv1d (3-D, kernel 4) and the DeltaNet gate projections in_proj_a / in_proj_b (M = 8; a fit
  on 8 eigenvalues says nothing; WeightWatcher 0.7.7's own analyze() fits them with a small-N warning) are listed as
  skipped.
- Checked against WeightWatcher's own analyze() on swe A s0's export: the same alpha to 1.7e-13 on all 175 matrices
  both analyze (scripts in reports/weights/README.md). The embedding is analyzed once (the LM head is
  tied in these models; an untied head is analyzed too).
- Eigenvalues: W oriented N x M with N >= M, the M eigenvalues of W^T W in float64 (= squared singular values,
  WeightWatcher's own convention: not normalized by N), from the weights cast to float32.
- Correlation traps: the same matrix with all its elements permuted (numpy default_rng(0), one generator used in
  matrix order), its spectrum fitted with WeightWatcher's Marchenko-Pastur fit; traps = its eigenvalues above the
  fitted bulk edge plus the Tracy-Widom margin (WeightWatcher's `rand_num_spikes` / `num_traps`).
- Per matrix: alpha, xmin, xmax, D (KS distance), sigma, num_pl_spikes, warning, num_traps, N, M, lambda_max, and
  the matrix type (q, k, v, o; DeltaNet qkv, z, out; gate, up, down; embed).
The .npz layout is the Prelude study's: key -> eigenvalues and key + "__rand" -> the permuted matrix's, with a meta
JSON giving per key {"N", "M", "shape"}.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

WW_VERSION = "0.7.7"
DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": "bf16", "F64": np.float64}


def read_safetensors(path: Path) -> dict:
    """name -> float32 array (bf16 widened exactly), without torch."""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        for k, v in header.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            dt = DTYPES[v["dtype"]]
            if dt == "bf16":
                arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=dt).astype(np.float32)
            out[k] = arr.reshape(v["shape"])
    return out


def matrix_type(name: str) -> str:
    for pat, t in [(r"embed_tokens", "embed"), (r"lm_head", "lm_head"), (r"self_attn\.q_proj", "q"),
                   (r"self_attn\.k_proj", "k"), (r"self_attn\.v_proj", "v"), (r"self_attn\.o_proj", "o"),
                   (r"linear_attn\.in_proj_qkv", "dn_qkv"), (r"linear_attn\.in_proj_z", "dn_z"),
                   (r"linear_attn\.out_proj", "dn_out"), (r"linear_attn\.in_proj_a", "dn_a"),
                   (r"linear_attn\.in_proj_b", "dn_b"), (r"mlp\.gate_proj", "gate"), (r"mlp\.up_proj", "up"),
                   (r"mlp\.down_proj", "down")]:
        if re.search(pat, name):
            return t
    return "other"


def layer_of(name: str) -> int:
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def spectra(W: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int, int]:
    W = W.astype(np.float64)
    if W.shape[0] < W.shape[1]:
        W = W.T
    N, M = W.shape
    ev = np.sort(np.linalg.eigvalsh(W.T @ W))
    R = rng.permutation(W.ravel()).reshape(N, M)
    rv = np.sort(np.linalg.eigvalsh(R.T @ R))
    return np.clip(ev, 0, None), np.clip(rv, 0, None), N, M


def from_weights(path: Path, min_evals: int = 50) -> tuple[dict, dict, dict]:
    p = Path(path)
    st = p if p.suffix == ".safetensors" else p / "model.safetensors"
    w = read_safetensors(st)
    rng = np.random.default_rng(0)
    esd, meta, skipped = {}, {}, {}
    for k in sorted(w, key=lambda k: (layer_of(k), k)):
        a = w[k]
        if a.ndim != 2 or min(a.shape) < min_evals:
            skipped[k] = list(a.shape)
            continue
        ev, rv, N, M = spectra(a, rng)
        esd[k], esd[k + "__rand"] = ev, rv
        meta[k] = {"N": N, "M": M, "shape": list(a.shape), "var": float(a.var())}
    return esd, meta, skipped


class _Layer:
    """The fields WeightWatcher's apply_mp_fit / apply_powerlaw read, and add_column."""

    def __init__(self, i, name, evals, rand_evals, N, M):
        self.layer_id = self.plot_id = i
        self.name = self.longname = name
        self.the_type = "dense"
        self.evals, self.rand_evals, self.N, self.M, self.rf = evals, rand_evals, N, M, 1
        self.cols = {}

    def add_column(self, k, v):
        self.cols[k] = v


def ww_params():
    import weightwatcher as ww
    from weightwatcher.constants import DEFAULT_PARAMS, PLOT, RANDOMIZE, SAVEFIG

    if ww.__version__ != WW_VERSION:
        raise SystemExit(f"weightwatcher {ww.__version__}, expected {WW_VERSION} (the pinned analysis environment)")
    params = DEFAULT_PARAMS.copy()
    params[RANDOMIZE], params[PLOT], params[SAVEFIG] = True, False, False
    watcher = ww.WeightWatcher()
    assert ww.WeightWatcher.valid_params(params)
    return watcher, watcher.normalize_params(params)


def fit(esd: dict, meta: dict) -> list[dict]:
    import logging

    logging.getLogger("weightwatcher").setLevel(logging.ERROR)
    watcher, params = ww_params()
    rows = []
    keys = [k for k in esd if not k.endswith("__rand")]
    for i, k in enumerate(keys):
        m = meta[k]
        ev = np.asarray(esd[k], dtype=np.float64)
        rv = np.asarray(esd.get(k + "__rand"), dtype=np.float64) if k + "__rand" in esd else None
        L = _Layer(i, k, ev, rv, int(m["N"]), int(m["M"]))
        if rv is not None:
            watcher.apply_mp_fit(L, random=True, params=params)
        watcher.apply_powerlaw(L, params=params)
        c = L.cols
        rows.append({"name": k, "type": matrix_type(k) if "." in k else k.split("_", 1)[-1], "layer": layer_of(k)
                     if "." in k else (int(k[1:].split("_")[0]) if re.match(r"L\d+_", k) else -1),
                     "N": int(m["N"]), "M": int(m["M"]), "lambda_max": float(ev.max()),
                     **{x: (float(c[x]) if isinstance(c.get(x), (int, float, np.floating, np.integer)) else c.get(x))
                        for x in ("alpha", "xmin", "xmax", "D", "sigma", "num_pl_spikes", "warning", "status",
                                  "num_traps", "rand_bulk_max")}})
    return rows


def summarize(rows: list[dict]) -> dict:
    a = np.array([r["alpha"] for r in rows if r["alpha"] is not None and np.isfinite(r["alpha"]) and r["alpha"] > 0])
    traps = sum(int(r["num_traps"]) for r in rows if r.get("num_traps") is not None and r["num_traps"] >= 0)
    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    return {"matrices": len(rows), "alpha_median": float(np.median(a)) if len(a) else None,
            "share_alpha_lt_2": float((a < 2).mean()) if len(a) else None,
            "share_alpha_gt_6": float((a > 6).mean()) if len(a) else None, "traps_total": traps,
            "matrices_with_traps": sum(1 for r in rows if (r.get("num_traps") or 0) > 0),
            "by_type": {t: {"n": len(v), "alpha_median": float(np.median([x["alpha"] for x in v])),
                            "share_alpha_lt_2": float(np.mean([x["alpha"] < 2 for x in v])),
                            "traps": int(sum(max(0, int(x["num_traps"] or 0)) for x in v))} for t, v in by_type.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="an export directory (model.safetensors) or a .safetensors file")
    ap.add_argument("--esd", default="", help="precomputed eigenvalues (.npz, the Prelude layout)")
    ap.add_argument("--meta", default="", help="the .npz's meta JSON (default: <esd stem>_meta.json)")
    ap.add_argument("--save-esd", default="", help="with --model: also write the eigenvalues (.npz + _meta.json)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    skipped = {}
    if a.model:
        esd, meta, skipped = from_weights(Path(a.model))
        if a.save_esd:
            np.savez(a.save_esd, **esd)
            Path(a.save_esd).with_name(Path(a.save_esd).stem + "_meta.json").write_text(json.dumps(meta, indent=1))
    elif a.esd:
        z = np.load(a.esd)
        esd = {k: z[k] for k in z.files}
        mp = Path(a.meta) if a.meta else Path(a.esd).with_name(Path(a.esd).stem + "_meta.json")
        meta = json.loads(mp.read_text())
    else:
        raise SystemExit("--model or --esd")
    rows = fit(esd, meta)
    import weightwatcher as ww

    res = {"input": a.model or a.esd, "weightwatcher": ww.__version__, "settings": {
        "fit": "WeightWatcher defaults via analyze's parameters: power_law, fix_fingers None, xmin by KS search, "
               "pl_package default, randomize True (traps), rescale True, min_evals 50",
        "eigenvalues": "W^T W of W oriented N >= M, float64 from float32 weights, not normalized",
        "permutation": "numpy default_rng(0), one generator in matrix order (model input)"},
        "skipped": skipped, "summary": summarize(rows), "matrices": rows, "seconds": round(time.time() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    s = res["summary"]
    print(f"{res['input']}: {s['matrices']} matrices, alpha median {s['alpha_median']}, share < 2 {s['share_alpha_lt_2']}, "
          f"traps {s['traps_total']} ({res['seconds']} s)")


if __name__ == "__main__":
    sys.exit(main())
