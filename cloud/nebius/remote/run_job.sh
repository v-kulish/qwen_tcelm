#!/usr/bin/env bash
# Runs ON the GPU VM under systemd (tcelm-job.service), on every boot. Idempotent:
#   DONE marker present        -> exit 0 (nothing to do)
#   checkpoints exist          -> resume the latest (--resume auto)
#   JOB_RESUME_FROM set        -> start from that checkpoint (decay branches)
#   otherwise                  -> fresh run
# JOB_KIND=preflight runs scripts/cloud_preflight.sh instead (once).
set -euo pipefail
ROOT=${TCELM_ROOT:-/mnt/tcelm}                      # overridable for local testing
source "${TCELM_JOB_ENV:-/etc/tcelm/job.env}"
cd "$ROOT/repo"
export PYTHON=${TCELM_PYTHON:-$ROOT/venv/bin/python}
export HF_HOME=${HF_HOME:-$ROOT/cache/hf}
export TRITON_CACHE_DIR=/var/tmp/tcelm/triton TORCHINDUCTOR_CACHE_DIR=/var/tmp/tcelm/inductor
export TCELM_IMAGE_DIGEST="nebius:$(. /etc/os-release; echo "$ID$VERSION_ID")+venv:requirements.lock"
mkdir -p runs/_logs /var/tmp/tcelm
if [[ ${JOB_KIND:-train} == preflight ]]; then
  M=runs/_preflight_$(hostname)
  [[ -f $M.DONE ]] && { echo "preflight already done: $M.DONE"; exit 0; }
  scripts/cloud_preflight.sh && touch "$M.DONE"
  exit 0
fi
RUN=runs/$JOB_RUN
if [[ -f $RUN/DONE ]]; then echo "job $JOB_RUN already finished"; exit 0; fi
RESUME=()
if compgen -G "$RUN/checkpoints/step_*/COMPLETE" >/dev/null; then RESUME=(--resume auto)
elif [[ -n ${JOB_RESUME_FROM:-} ]]; then RESUME=(--resume "$JOB_RESUME_FROM"); fi
echo "[run_job] $(date -Is) host=$(hostname) job=$JOB_RUN config=$JOB_CONFIG resume=${RESUME[*]:-fresh}"
nvidia-smi -L
# shellcheck disable=SC2086
exec scripts/launch.sh "$JOB_CONFIG" "${RESUME[@]}" run.name="$JOB_RUN" $JOB_ARGS
