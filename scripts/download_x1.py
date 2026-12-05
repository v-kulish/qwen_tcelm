"""X1, reduced (D-062 Q4): SmolLM2-360M intermediate checkpoints for tcelm.analysis.cross_model's ids
"smollm2_360m@step-<N>". Pinned commits from cross_model.X1_BRANCHES; weights + config + tokenizer only (as
scripts/download_n10.py), into the HF cache; one line per checkpoint in data/external/download_log.jsonl (item
"x1_model"). A checkpoint already downloaded and logged is skipped. Each is 0.72 GB (BF16 safetensors).

  .venv/bin/python scripts/download_x1.py                  the reduced grid, cross_model.X1_GRID (6 x 0.72 GB)
  .venv/bin/python scripts/download_x1.py step-160000      named branches only

License: the branch's model-card license if it has one, else the repository's (main-branch card, Apache-2.0); the
source is recorded as license_source.
"""
import json
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tcelm.analysis.cross_model import X1_BRANCHES, X1_GRID, X1_REPO, MODELS  # noqa: E402

PATTERNS = ["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE", "README.md"]
LOG = Path("data/external/download_log.jsonl")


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


def main(branches):
    api = HfApi()
    repo_license = card_license(api.model_info(X1_REPO))
    done = logged()
    for b in branches:
        rev = X1_BRANCHES[b]
        t0 = time.time()
        path = snapshot_download(X1_REPO, revision=rev, allow_patterns=PATTERNS)
        if rev in done:
            print(f"{b}: already downloaded and logged ({path})")
            continue
        info = api.model_info(X1_REPO, revision=rev)
        lic = card_license(info)
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
        rec = {"item": "x1_model", "repo": X1_REPO, "revision": rev, "branch": b,
               "train_tokens": MODELS[f"smollm2_360m@{b}"]["train_tokens"],
               "license": lic or repo_license, "license_source": "branch card" if lic else "repository card (main)",
               "path": path, "bytes": size, "seconds": round(time.time() - t0, 1), "date": time.strftime("%F %T")}
        with LOG.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or X1_GRID)
