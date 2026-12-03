#!/usr/bin/env bash
# One-off check of the R1 forward tool (condition gate, counter, attention output), then reset its counter and rescan.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python scripts/r1_build_reader.py
cd r1_reader
../.venv/bin/python - <<'PY'
import os
from forward_tool import forward
try:
    forward("subject_B", "hello")
    raise SystemExit("condition A was not refused")
except PermissionError as e:
    print("condition A refused:", e)
os.environ["R1_CONDITION"] = "B"
o = forward("subject_B", " the cat sat on the mat. the cat sat")
a = o["attentions"][3]
print("tokens", len(o["tokens"]), "attention layers", sorted(o["attentions"]), "shape", a.shape, "row sum", float(a[0, 5].sum()))
assert abs(float(a[0, 5].sum()) - 1) < 1e-3 and len(o["attentions"]) == 7
PY
cat .forward_count
rm -f .forward_count forward_log.jsonl
cd .. && .venv/bin/python scripts/r1_build_reader.py
