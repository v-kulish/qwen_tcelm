"""Per-model metrics from the core-pass caches (TASK_P6_E1 §7.2-7.3, 7.5): anisotropy (probe_id and probe_ood),
within- vs across-document similarity, self-similarity, displacement statistics, velocity-artifact regressions and
curvature. Writes <cache>/<model>/post.json.

  python -m tcelm.analysis.post <model_id> [--dir DIR]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis import context as C
from tcelm.analysis import extract as X
from tcelm.analysis import velocity as V
from tcelm.analysis.core import model_dir
from tcelm.utils import atomic_write_json, env_fingerprint


def run(cfg: dict, model_id: str, d: Path | None = None) -> dict:
    t0 = time.time()
    d = d or model_dir(cfg, model_id)
    tfs = torch.load(d / "transforms.pt", weights_only=False)
    anchors = torch.load(d / "anchors.pt")
    anchors_ood = torch.load(d / "anchors_ood.pt")
    ss = torch.load(d / "selfsim.pt")
    doc_sums = torch.load(d / "doc_sums.pt")
    scal = dict(np.load(d / "scalars.npz"))
    ps = X.probe_sets(cfg)
    eval_idx = np.flatnonzero(ps["pid_fit_eval"] == "eval")[: doc_sums.shape[0]]
    L = ps["pid_tokens"].shape[1]
    res = {"model": model_id}
    res["anisotropy_probe_id"] = C.anisotropy(cfg, tfs, anchors, "probe_id")
    res["anisotropy_probe_ood"] = C.anisotropy(cfg, tfs, anchors_ood, "probe_ood")
    res["within_across_doc"] = C.within_across(cfg, tfs, anchors, doc_sums, L - 1)
    res["selfsim"] = C.self_similarity(cfg, tfs, ss, res["anisotropy_probe_id"])
    res["displacement"] = C.displacement(cfg, scal)
    res["velocity"] = V.regress(cfg, scal, ps["pid_tokens"][eval_idx])
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = env_fingerprint()
    atomic_write_json(d / "post.json", res)
    print(f"[{model_id}] post done ({res['seconds']}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_id")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--config", default="configs/e1.yaml")
    a = ap.parse_args()
    from tcelm.utils import limit_gpu_memory

    limit_gpu_memory()
    run(X.load_cfg(a.config), a.model_id, Path(a.dir) if a.dir else None)


if __name__ == "__main__":
    main()
