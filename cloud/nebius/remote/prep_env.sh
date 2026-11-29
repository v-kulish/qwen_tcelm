#!/usr/bin/env bash
# Runs ON the CPU prep VM: builds the shared venv (same pins as the DGX Spark) and the data.
#   DATA_MODE=rebuild : deterministic rebuild from the Hub (pinned revisions + data_seed), then the stream
#                       hash must equal the reference manifest committed in git (data/manifest.json).
#   DATA_MODE=upload  : data is rsynced from the owner's machine by prep.sh; only verification runs here.
set -euo pipefail
DATA_MODE=${DATA_MODE:-rebuild}
cd /mnt/tcelm/repo
if [[ ! -x /mnt/tcelm/venv/bin/python ]]; then
  python3 -m venv /mnt/tcelm/venv
  /mnt/tcelm/venv/bin/pip install -q --upgrade pip
  /mnt/tcelm/venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cu130 torch==2.14.0
  /mnt/tcelm/venv/bin/pip install -q -r requirements.lock
fi
/mnt/tcelm/venv/bin/pip install -q -e .
PY=/mnt/tcelm/venv/bin/python
export HF_HOME=/mnt/tcelm/cache/hf
$PY -c "import torch, fla, transformers; print('torch', torch.__version__, 'fla', fla.__version__)"
if [[ $DATA_MODE == rebuild ]]; then
  cp data/manifest.json data/manifest.reference.json
  mkdir -p /scratch/raw /scratch/work data
  ln -sfn /scratch/raw data/raw; ln -sfn /scratch/work data/work
  $PY -m tcelm.data.download --workers 8
  $PY -m tcelm.data.prepare tokenize --workers 8
  $PY -m tcelm.data.prepare build --workers 16
  REF=$(jq -r .train.stream_sha256 data/manifest.reference.json); NEW=$(jq -r .train.stream_sha256 data/manifest.json)
  if [[ $REF != "$NEW" ]]; then
    echo "STREAM HASH MISMATCH: reference $REF, rebuilt $NEW -> do not train; use DATA_MODE=upload"; exit 2
  fi
  echo "rebuilt stream matches the reference: $NEW"
  rm -f data/raw data/work
fi
$PY -m tcelm.data.verify
# pre-cache the tokenizer used by HF exports
$PY -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('HuggingFaceTB/SmolLM2-360M', revision='f8027fd0eaeea54caa13c31d31b9fdc459c38b49')"
echo PREP_OK
