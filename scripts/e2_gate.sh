#!/usr/bin/env bash
# Queue wrapper for the E2 screen gates: `@cmd gate_run4 scripts/e2_gate.sh run4`. run_job exports PYTHON (the VM's
# venv); gpu_vm.sh set-queue requires every @cmd entry to start with a repo script.
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-.venv/bin/python}" scripts/e2_gate.py "$@"
