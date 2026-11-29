"""Full training checkpoints (model + optimizer + schedule position + RNG + data position).

Layout: runs/<run>/checkpoints/step_XXXXXX/{model.pt, optim.pt, state.json, rng.pt}
  - written to a .tmp dir then renamed (atomic); a `COMPLETE` marker is written last
  - rolling: keep the last `keep` non-milestone checkpoints; milestones and the final step are permanent
  - hardware independent: the global step and the global sequence offset fully define the data
    position, so a checkpoint resumes on any world size / micro-batch split (T8)
"""
from __future__ import annotations

import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.utils import atomic_write_json


def ckpt_dir(run_dir: Path, step: int) -> Path:
    return run_dir / "checkpoints" / f"step_{step:06d}"


def rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if torch.cuda.is_available() and "cuda" in st:
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except Exception:  # different device count on the new machine: CUDA RNG is not used by training
            pass


def save_checkpoint(run_dir: Path, step: int, model, optimizer, state: dict, extra: dict | None = None,
                    milestone: bool = False) -> Path:
    d = ckpt_dir(run_dir, step)
    tmp = d.with_name(d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    t0 = time.time()
    raw = model.module if hasattr(model, "module") else model
    torch.save(raw.state_dict(), tmp / "model.pt")
    torch.save(optimizer.state_dict(), tmp / "optim.pt")
    torch.save(rng_state(), tmp / "rng.pt")
    if extra:
        torch.save(extra, tmp / "extra.pt")
    st = dict(state)
    st.update({"step": step, "milestone": milestone, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    atomic_write_json(tmp / "state.json", st)
    (tmp / "COMPLETE").write_text("ok")
    if d.exists():
        shutil.rmtree(d)
    os.replace(tmp, d)
    st["save_seconds"] = round(time.time() - t0, 2)
    return d


def list_checkpoints(run_dir: Path) -> list[Path]:
    root = run_dir / "checkpoints"
    if not root.exists():
        return []
    return sorted(p for p in root.glob("step_*") if p.is_dir() and not p.name.endswith(".tmp")
                  and (p / "COMPLETE").exists())


def prune_checkpoints(run_dir: Path, keep: int) -> None:
    rolling = [p for p in list_checkpoints(run_dir)
               if not json.loads((p / "state.json").read_text()).get("milestone", False)]
    for p in rolling[:-keep] if keep > 0 else []:
        shutil.rmtree(p)


def latest_checkpoint(run_dir: Path) -> Path | None:
    c = list_checkpoints(run_dir)
    return c[-1] if c else None


def load_checkpoint(path: Path, model, optimizer=None, map_location="cpu", restore_rng: bool = True) -> dict:
    path = Path(path)
    if not (path / "COMPLETE").exists():
        raise FileNotFoundError(f"incomplete checkpoint {path}")
    raw = model.module if hasattr(model, "module") else model
    sd = torch.load(path / "model.pt", map_location=map_location, weights_only=True)
    raw.load_state_dict(sd)
    if optimizer is not None:
        optimizer.load_state_dict(torch.load(path / "optim.pt", map_location=map_location, weights_only=False))
    if restore_rng and (path / "rng.pt").exists():
        set_rng_state(torch.load(path / "rng.pt", weights_only=False))
    st = json.loads((path / "state.json").read_text())
    if (path / "extra.pt").exists():
        st["_extra"] = torch.load(path / "extra.pt", map_location=map_location, weights_only=False)
    return st
