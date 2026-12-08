import os

import pytest
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# FP32 Triton dots default to TF32; tests that check FP32 tolerances need IEEE fp32 (training uses BF16).
os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
# Tests train synthetic runs from the working tree: the trainer's dirty-tree guard (audit item 8, D-085) is for real runs.
os.environ.setdefault("TCELM_ALLOW_DIRTY", "1")


def pytest_collection_modifyitems(config, items):
    has_gpu = torch.cuda.is_available()
    for item in items:
        if "gpu" in item.keywords and not has_gpu:
            item.add_marker(pytest.mark.skip(reason="no CUDA device"))


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def record(name: str, **kv):
    """Append a result line to reports/test_results.jsonl (acceptance test log)."""
    import json
    import time
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "reports" / "test_results.jsonl"
    p.parent.mkdir(exist_ok=True)
    dev = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    with open(p, "a") as f:
        f.write(json.dumps({"test": name, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "device": dev, **kv},
                           default=float) + "\n")
