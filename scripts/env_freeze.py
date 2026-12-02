"""Environment freeze (TASK_P6_E1 §2.3): writes, for the venv running this script,
  <out>/requirements.lock.<arch>  `pip freeze`-style pins (name==version, or the direct URL for VCS/local installs)
  <out>/env.<arch>.json           Python, CUDA, driver, Triton, PyTorch build string, fla version and commit, and
                                  for every installed distribution a sha256 of its RECORD file (RECORD lists the
                                  sha256 of every installed file, so it fingerprints the installed content)
pip has no archive hashes for already-installed packages, hence the RECORD fingerprint instead of --hash pins.
  python scripts/env_freeze.py [--out env]
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="env")
    a = ap.parse_args()
    arch = platform.machine()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dists, pins = {}, []
    for d in sorted(metadata.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
        name = d.metadata["Name"]
        if not name:
            continue
        rec = d.read_text("RECORD")
        direct = d.read_text("direct_url.json")
        info = {"version": d.version, "record_sha256": hashlib.sha256(rec.encode()).hexdigest() if rec else None,
                "installer": (d.read_text("INSTALLER") or "").strip() or None}
        if direct:
            info["direct_url"] = json.loads(direct)
        dists[name] = info
        du = info.get("direct_url", {})
        if du.get("vcs_info"):
            pins.append(f"{name} @ {du['vcs_info'].get('vcs', 'git')}+{du['url']}@{du['vcs_info'].get('commit_id')}")
        else:
            pins.append(f"{name}=={d.version}")
    exe = Path(sys.executable)
    try:  # repo-relative (no home directory in the published record)
        exe = exe.relative_to(Path(__file__).resolve().parents[1])
    except ValueError:
        pass
    env = {"arch": arch, "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": sys.version,
           "executable": str(exe), "platform": platform.platform()}
    try:
        import torch
        env["torch"] = {"version": torch.__version__, "git_version": torch.version.git_version,
                        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                        "config": torch.__config__.show()}
    except Exception as e:  # noqa: BLE001
        env["torch"] = f"unavailable: {e}"
    for mod in ("triton", "fla", "transformers", "lm_eval", "numpy"):
        try:
            env[mod] = getattr(__import__(mod), "__version__", "unknown")
        except Exception:  # noqa: BLE001
            env[mod] = None
    fla = dists.get("flash-linear-attention") or dists.get("fla") or {}
    env["fla_source"] = fla.get("direct_url", "PyPI wheel " + str(fla.get("version")))
    try:
        env["driver"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                                timeout=20).decode().strip()
    except Exception:  # noqa: BLE001
        env["driver"] = None
    env["distributions"] = dists
    (out / f"requirements.lock.{arch}").write_text(
        f"# pip freeze of {exe} ({arch}), {env['written_at']}; see env.{arch}.json for file fingerprints\n"
        + "\n".join(pins) + "\n")
    (out / f"env.{arch}.json").write_text(json.dumps(env, indent=1))
    print(f"wrote {out}/requirements.lock.{arch} ({len(pins)} distributions) and {out}/env.{arch}.json")


if __name__ == "__main__":
    main()
