"""Collapse-alarm calibration for the E2 dynamics monitor (E1 recommendation item 7; reports/e2_prep.md).

The monitor's collapse alarms (erank, participation ratio, anisotropy of the projected states s = P(h^src)) are
measured on the BASELINE models with the monitor's own code (tcelm.e2.monitor.collapse_metrics) and its fixed monitor
batch (first 64 packed sequences of val_fwe_small), so alarm thresholds can be set on the same definitions.
P (k = 256) is taken three ways, since E2's learned projection lies somewhere between them:
  random_init  the E2 initialisation of P (normal, std 0.02, bias-free), i.e. what the monitor sees at step 0
  random_orth  a random orthonormal projection (scale-free version of the above)
  pca256       the top-256 principal directions of h on the monitor batch (uncentered projection, like P)
Anisotropy is averaged over 10 pair seeds (4,096 random cross-document pairs each, as in the monitor).

  python scripts/e2_alarm_calibration.py [--layers 22 24 26] [--models ...]  -> reports/e2_alarm_calibration.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis import extract as X
from tcelm.config import load_config
from tcelm.e2.monitor import collapse_metrics, monitor_batch
from tcelm.utils import env_fingerprint

K = 256


def projections(d: int, h: torch.Tensor, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    w_init = (0.02 * torch.randn(K, d, generator=g)).to(h.device)
    q, _ = torch.linalg.qr(torch.randn(d, K, generator=g, dtype=torch.float64))
    w_orth = q.T.float().to(h.device)
    hc = h - h.mean(0)
    cov = (hc.T.double() @ hc.double()) / (h.shape[0] - 1)
    _, U = torch.linalg.eigh(cov.cpu())
    w_pca = U[:, -K:].T.float().to(h.device)
    return {"random_init": w_init, "random_orth": w_orth, "pca256": w_pca}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[22, 24, 26])
    ap.add_argument("--models", nargs="+", default=["s0_init", "s0_2.0B_s", "s0_2.5B_d", "s1_2.5B_d", "s2_2.5B_d",
                                                     "s0_5B_d", "s0_10B_d"])
    ap.add_argument("--out", default="reports/e2_alarm_calibration.json")
    a = ap.parse_args()
    t0 = time.time()
    e1 = X.load_cfg()
    tc = load_config("configs/train/baseline.yaml")
    b = monitor_batch(tc.data.val_dir, seq_len=tc.data.seq_len).to("cuda")
    res = {"layers": a.layers, "k": K, "monitor_batch": "val_fwe_small, first 64 packed 4096-token sequences",
           "models": {}}
    for m in a.models:
        model = X.load_model(e1, m)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(b.input_ids, b.cu_seqlens, max_seqlen=b.max_seqlen, return_hidden_layers=list(a.layers))
        res["models"][m] = {}
        for l in a.layers:
            h = out.hidden_layers[l].float()
            row = {}
            for name, W in projections(h.shape[1], h).items():
                with torch.no_grad():
                    s = h @ W.T
                ms = [collapse_metrics(s, b.cu_seqlens, seed)[0] for seed in range(10)]
                row[name] = {"erank": ms[0]["erank"], "pr": ms[0]["pr"],
                             "anisotropy": float(np.mean([x["anisotropy"] for x in ms])),
                             "anisotropy_sd_over_pair_seeds": float(np.std([x["anisotropy"] for x in ms]))}
            res["models"][m][str(l)] = row
            print(m, l, {n: {k: round(v, 3) for k, v in r.items()} for n, r in row.items()}, flush=True)
        del model, out
        torch.cuda.empty_cache()
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = env_fingerprint()
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
