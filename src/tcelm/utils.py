"""Small shared helpers: YAML/JSON IO, hashing, environment capture."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | os.PathLike) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def atomic_write_json(path: str | os.PathLike, obj: Any, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent, default=_json_default)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _json_default(o):
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_info(repo_root: str | os.PathLike = ".") -> dict:
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=repo_root, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def container_digest() -> str | None:
    """Image digest injected at build/launch time (scripts/launch.sh sets TCELM_IMAGE_DIGEST)."""
    return os.environ.get("TCELM_IMAGE_DIGEST")


def library_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}
    for mod in ["torch", "triton", "fla", "transformers", "flash_attn", "lm_eval", "numpy", "tokenizers"]:
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            out[mod] = None
    try:
        import torch

        out["cuda"] = torch.version.cuda
        out["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            out["device_name"] = torch.cuda.get_device_name()
            out["device_capability"] = list(torch.cuda.get_device_capability())
            out["device_count"] = torch.cuda.device_count()
    except Exception:
        pass
    return out


def nvidia_smi_q() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "-q"], stderr=subprocess.STDOUT, timeout=30).decode()
    except Exception as e:  # pragma: no cover
        return f"nvidia-smi unavailable: {e}"
