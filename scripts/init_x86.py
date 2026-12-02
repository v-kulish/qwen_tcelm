"""Step-0 parameters built on the training architecture (x86_64 cloud VM). CPU normal sampling differs at the ulp level
between x86_64 (AVX-512) and aarch64 (the Spark), so seeds are bit-reproducible per architecture only (D-035).
  python scripts/init_x86.py <out_json> [--export-seed0 <dir>]
Writes the init-parameter fingerprints of seeds 0-4 and, with --export-seed0, a BF16 HF export of seed 0's step-0
parameters (E1's s0_init)."""
import json
import platform
import sys

import torch

sys.path.insert(0, "src")
from tcelm.config import load_config  # noqa: E402
from tcelm.model.model import TCELM  # noqa: E402
from tcelm.utils import model_fingerprint  # noqa: E402

out, exp = sys.argv[1], (sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--export-seed0" else None)
cfg = load_config("configs/train/baseline.yaml")
res = {"machine": platform.machine(), "torch": torch.__version__, "init_param_fingerprint": {}}
for k in range(5):
    torch.manual_seed(k)
    m = TCELM(cfg.model, init_seed=k)
    res["init_param_fingerprint"][k] = model_fingerprint(m)
    print(k, res["init_param_fingerprint"][k][:16], flush=True)
    if k == 0 and exp:
        from tcelm.eval.export_hf import export_state_dict

        export_state_dict(cfg.model, {n: v.detach() for n, v in m.state_dict().items()}, exp,
                          meta={"step": 0, "phase": "init", "run": "baseline_s0", "init_seed": 0,
                                "init_param_fingerprint_fp32": res["init_param_fingerprint"][0],
                                "machine": platform.machine()})
json.dump(res, open(out, "w"), indent=1)
