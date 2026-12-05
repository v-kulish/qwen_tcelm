"""X1, reduced (D-062 Q4; 135M series D-066 Q5): SmolLM2 intermediate checkpoints for tcelm.analysis.cross_model's ids
"smollm2_360m@step-<N>" and "smollm2_135m@step-<N>". Pinned commits from cross_model.X1_SERIES (X1_BRANCHES for the
360M, X1_135M_BRANCHES for the 135M); weights + config + tokenizer only (as scripts/download_n10.py), into the HF cache;
one line per checkpoint in data/external/download_log.jsonl (item "x1_model"). A checkpoint already downloaded and
logged is skipped. Each is 0.72 GB (360M) or 0.27 GB (135M), BF16 safetensors.

  .venv/bin/python scripts/download_x1.py                          the 360M reduced grid, cross_model.X1_GRID (6 x 0.72 GB)
  .venv/bin/python scripts/download_x1.py step-160000              named 360M branches only
  .venv/bin/python scripts/download_x1.py --only 135m              the 135M reduced grid, cross_model.X1_135M_GRID (5 x 0.27 GB)
  .venv/bin/python scripts/download_x1.py --only 135m step-240000  named 135M branches only

Without --only, the 360M series (the behavior before the 135M series was added). The "@final" ids are N10's final
releases (scripts/download_n10.py).
License: the branch's model-card license if it has one, else the repository's (main-branch card, Apache-2.0); the
source is recorded as license_source.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tcelm.analysis.cross_model import MODELS, X1_SERIES  # noqa: E402

PATTERNS = ["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE", "README.md"]
LOG = Path("data/external/download_log.jsonl")
SERIES = {"360m": "smollm2_360m", "135m": "smollm2_135m"}


def logged() -> set:
    if not LOG.exists():
        return set()
    out = set()
    for line in LOG.read_text().splitlines():
        r = json.loads(line)
        if r.get("item") == "x1_model":
            out.add(r["revision"])
    return out


def card_license(info):
    return (info.card_data or {}).get("license") if info.card_data else None


def main(branches, base="smollm2_360m"):
    ser = X1_SERIES[base]
    repo = ser["repo"]
    unknown = [b for b in branches if b not in ser["branches"]]
    if unknown:
        sys.exit(f"not a branch of {repo}: {unknown} (known: {list(ser['branches'])})")
    api = HfApi()
    repo_license = card_license(api.model_info(repo))
    done = logged()
    for b in branches:
        rev = ser["branches"][b]
        t0 = time.time()
        path = snapshot_download(repo, revision=rev, allow_patterns=PATTERNS)
        if rev in done:
            print(f"{b}: already downloaded and logged ({path})")
            continue
        info = api.model_info(repo, revision=rev)
        lic = card_license(info)
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
        rec = {"item": "x1_model", "repo": repo, "revision": rev, "branch": b,
               "train_tokens": MODELS[f"{base}@{b}"]["train_tokens"],
               "license": lic or repo_license, "license_source": "branch card" if lic else "repository card (main)",
               "path": path, "bytes": size, "seconds": round(time.time() - t0, 1), "date": time.strftime("%F %T")}
        with LOG.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


def parse(argv=None):
    """-> (branches, N10 base id): the named branches, else the series' reduced grid."""
    ap = argparse.ArgumentParser(description="Download the X1 intermediate checkpoints (pinned).")
    ap.add_argument("branches", nargs="*", help="branch names (default: the series' reduced grid)")
    ap.add_argument("--only", choices=sorted(SERIES), default="360m",
                    help="which series (default 360m, the behavior before the 135M series)")
    a = ap.parse_args(argv)
    base = SERIES[a.only]
    return a.branches or list(X1_SERIES[base]["grid"]), base


if __name__ == "__main__":
    main(*parse())
