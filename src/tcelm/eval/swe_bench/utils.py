"""Dataset loader for the swe_bench lm-eval YAMLs (`custom_dataset: !function utils.load`).

lm-eval imports this file by path (not as part of the tcelm package), so it is self-contained. The data directory is
$TCELM_SWE_BENCH_DIR or <repo>/data/swe_bench, resolved from this file's location: the tasks work from any working
directory. Build the data first with scripts/swe_bench_build.py.
"""
import json
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]


def _data_dir() -> Path:
    return Path(os.environ.get("TCELM_SWE_BENCH_DIR") or _REPO / "data" / "swe_bench")


def _read(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(task: str, **_ignored):
    """DatasetDict {"test", "fewshot"} for one task. lm-eval also passes the YAML metadata (version) as kwargs."""
    import datasets

    d = _data_dir() / task
    if not (d / "test.jsonl").exists():
        raise FileNotFoundError(f"{d}/test.jsonl missing: run `.venv/bin/python scripts/swe_bench_build.py` first "
                                f"(or set TCELM_SWE_BENCH_DIR)")
    return datasets.DatasetDict({s: datasets.Dataset.from_list(_read(d / f"{s}.jsonl")) for s in ("test", "fewshot")})
