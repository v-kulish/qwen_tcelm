"""Swedish benchmark tasks for lm-eval (swe_bench): task registry shared by the builder, the YAMLs and the comparison.

Data: scripts/swe_bench_build.py writes data/swe_bench/<task>/{test,fewshot}.jsonl (+ MANIFEST.json) from the public
upstream copies in ~/swe_llm/data/raw/decontam. data/ is gitignored; benchmark data is never committed.

Run (from any working directory; the loader finds the data from this file's location, or $TCELM_SWE_BENCH_DIR):
  python -m tcelm.eval.run bench --model EXPORT --tasks swe_bench --include-path src/tcelm/eval/swe_bench --out OUT
  (bench-internal takes the same flags; --num-fewshot K draws K examples from <task>/fewshot.jsonl)

Path choice: the YAMLs load the JSONL through `custom_dataset: !function utils.load` (utils.py next to the YAMLs),
which resolves data/swe_bench from the repo root of this file, so no YAML carries a relative or absolute data path.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]

# name -> group ("core" = the swe_bench group; "extra" = swe_bench_extra) and the primary metric used by
# scripts/swe_bench_compare.py: acc for label-word classification and equal-length/partial-scoring tasks, acc_norm
# (lm-eval: log-likelihood / characters of the choice) where the choices are option texts of different lengths.
TASKS: dict[str, dict] = {
    "swe_hellaswag": {"group": "core", "primary": "acc_norm"},
    "swe_goldenswag": {"group": "core", "primary": "acc_norm"},
    "swe_arc": {"group": "core", "primary": "acc_norm"},
    "swe_mmlu": {"group": "core", "primary": "acc_norm"},
    "swe_belebele": {"group": "core", "primary": "acc_norm"},
    "swe_winogrande": {"group": "core", "primary": "acc"},
    "swe_scala": {"group": "core", "primary": "acc"},
    "swe_swerec": {"group": "core", "primary": "acc"},
    "swe_skolprov": {"group": "core", "primary": "acc_norm"},
    "swe_swedish_facts": {"group": "core", "primary": "acc_norm"},
    "swe_gerlangmod": {"group": "core", "primary": "acc"},
    "swe_swenli": {"group": "core", "primary": "acc"},
    "swe_swesat_synonyms": {"group": "core", "primary": "acc_norm"},
    "swe_dalaj_ged": {"group": "core", "primary": "acc"},
    "swe_swefaq": {"group": "core", "primary": "acc_norm"},
    "swe_argumentation": {"group": "core", "primary": "acc"},
    "swe_swewic": {"group": "core", "primary": "acc"},
    "swe_swewinogender": {"group": "core", "primary": "acc"},
    "swe_swesat10_ord": {"group": "extra", "primary": "acc_norm"},
    "swe_hp_mek": {"group": "extra", "primary": "acc_norm"},
}
GROUPS = {"swe_bench": [t for t, m in TASKS.items() if m["group"] == "core"],
          "swe_bench_extra": [t for t, m in TASKS.items() if m["group"] == "extra"]}
TASK_DIR = Path(__file__).resolve().parent


def data_dir() -> Path:
    """data/swe_bench of this checkout, or $TCELM_SWE_BENCH_DIR (tests build into a temporary directory)."""
    return Path(os.environ.get("TCELM_SWE_BENCH_DIR") or REPO / "data" / "swe_bench")
