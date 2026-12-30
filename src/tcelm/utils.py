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


def stream_dtype(data_dir: str | os.PathLike):
    """Token dtype of the .bin files in a train or val directory: uint16 (the reference format) unless
    <dir>/stream_meta.json says otherwise (swellm: uint32 for vocabularies > 65,536 tokens)."""
    import numpy as np

    p = Path(data_dir) / "stream_meta.json"
    dt = np.dtype(json.loads(p.read_text()).get("dtype", "uint16")) if p.exists() else np.dtype(np.uint16)
    if dt not in (np.dtype(np.uint16), np.dtype(np.uint32)):
        raise ValueError(f"unsupported token dtype {dt} in {p}")
    return dt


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


def tensor_fingerprint(named) -> str:
    """Exact fingerprint of named tensors (any device): for each tensor, its raw bits viewed as integers, summed
    plainly and with position weights (int64 arithmetic, wrapping), plus shape and dtype; sha256 of all of that.
    Any changed bit changes the result; integer arithmetic makes it identical on CPU and GPU."""
    import torch

    ints = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    h = hashlib.sha256()
    for name, t in named:
        t = t.detach().contiguous().reshape(-1)
        b = t.view(ints[t.element_size()]).to(torch.int64)
        w = torch.arange(b.numel(), device=b.device, dtype=torch.int64) % 65521 + 1
        s = torch.stack([b.sum(), (b * w).sum()]).cpu().tolist()
        h.update(f"{name}|{tuple(t.shape)}|{t.dtype}|{s[0]}|{s[1]};".encode())
    return h.hexdigest()


def model_fingerprint(model) -> str:
    raw = model.module if hasattr(model, "module") else model
    return tensor_fingerprint(sorted(raw.state_dict().items()))


def optimizer_fingerprint(optimizer) -> str:
    sd = optimizer.state_dict()["state"]
    return tensor_fingerprint((f"{k}.{n}", v) for k in sorted(sd) for n, v in sorted(sd[k].items())
                              if hasattr(v, "view"))


def env_fingerprint() -> dict:
    """Git commit and software/hardware environment, recorded in every eval and analysis output (TASK_P6_E1 §2.2-2.3)."""
    out = {"git": git_info(Path(__file__).resolve().parents[2]), "container_digest": container_digest(),
           "libraries": library_versions(), "hostname": platform.node()}
    try:
        out["driver"] = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                                stderr=subprocess.DEVNULL, timeout=20).decode().split()[0]
    except Exception:
        out["driver"] = None
    try:
        import torch

        out["torch_build"] = {"version": torch.__version__, "git_version": torch.version.git_version,
                              "cuda": torch.version.cuda}
    except Exception:
        pass
    return out


def nvidia_smi_q() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "-q"], stderr=subprocess.STDOUT, timeout=30).decode()
    except Exception as e:  # pragma: no cover
        return f"nvidia-smi unavailable: {e}"


# DGX Spark (GB10): the GPU allocates from the same 128 GB as the OS and the desktop, and that memory is pinned,
# so the kernel cannot reclaim it. A job that overshoots does not get a clean CUDA OOM: the whole machine stalls
# (seen 2026-11-29, DECISIONS D-024). Cap PyTorch's caching allocator so an overshoot raises OutOfMemoryError.
UNIFIED_MEMORY_GPUS = ("GB10",)
DEFAULT_UNIFIED_FRACTION = 0.75  # ~91 of 121.7 GiB; training at micro 8 peaks at ~56 GB


def limit_gpu_memory(device: int | None = None) -> float | None:
    """Apply TCELM_GPU_MEM_FRACTION (default 0.75 on unified-memory GPUs, no cap elsewhere; 0 or 1 disables).
    Returns the fraction applied, or None."""
    import torch

    if not torch.cuda.is_available():
        return None
    dev = (0 if os.environ.get("TCELM_SHARE_DEVICE") == "1" else int(os.environ.get("LOCAL_RANK", 0))) if device is None else device
    env = os.environ.get("TCELM_GPU_MEM_FRACTION")
    if env is not None:
        frac = float(env)
    elif any(n in torch.cuda.get_device_name(dev) for n in UNIFIED_MEMORY_GPUS):
        frac = DEFAULT_UNIFIED_FRACTION
    else:
        return None
    if not 0 < frac < 1:
        return None
    torch.cuda.set_per_process_memory_fraction(frac, dev)
    return frac
