#!/usr/bin/env bash
# Runs ON the GPU VM under systemd (tcelm-job.service), on every boot. Idempotent:
#   DONE marker present        -> exit 0 (nothing to do)
#   checkpoints exist          -> resume the latest (--resume auto)
#   JOB_RESUME_FROM set        -> start from that checkpoint (decay branches)
#   otherwise                  -> fresh run
# JOB_KIND=preflight runs scripts/cloud_preflight.sh instead (once).
# JOB_KIND=queue runs the jobs listed in JOB_QUEUE (a file in the repo; one "<config> <run> [--resume-from <ckpt>]
# [overrides...]" per line, '#' comments) one after another, each with the rules above (--resume-from plays the
# role of JOB_RESUME_FROM: used only while the run has no checkpoint of its own, e.g. a decay branch starting from
# its parent's milestone); JOB_RUN names the queue. Progress markers:
# runs/_queues/<JOB_RUN>.current (run in progress) and runs/_queues/<JOB_RUN>.DONE (all jobs finished).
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
resume_args(){ # <run> -> RESUME array: auto if checkpoints exist, else JOB_RESUME_FROM, else fresh
  RESUME=()
  if compgen -G "runs/$1/checkpoints/step_*/COMPLETE" >/dev/null; then RESUME=(--resume auto)
  elif [[ -n ${JOB_RESUME_FROM:-} ]]; then RESUME=(--resume "$JOB_RESUME_FROM"); fi
}
if [[ ${JOB_KIND:-train} == queue ]]; then
  Q=runs/_queues/$JOB_RUN; mkdir -p runs/_queues
  [[ -f $Q.DONE ]] && { echo "queue $JOB_RUN already finished"; exit 0; }
  [[ -f ${JOB_QUEUE:?JOB_QUEUE not set} ]] || { echo "no queue file $JOB_QUEUE" >&2; exit 1; }
  # On SIGTERM (preemption) bash runs this trap only after the foreground job has exited; the trainer gets the
  # same SIGTERM from systemd (control group), writes its stop checkpoint and exits 75.
  STOP=0; trap 'STOP=1' TERM
  while read -r cfg run extra; do
    [[ -z $cfg || $cfg == \#* ]] && continue
    [[ -f runs/$run/DONE ]] && { echo "[run_job] queue $JOB_RUN: $run already finished"; continue; }
    echo "$run" > "$Q.current"
    JOB_RESUME_FROM=""
    if [[ " $extra " =~ [[:space:]]--resume-from[[:space:]]+([^[:space:]]+) ]]; then
      JOB_RESUME_FROM=${BASH_REMATCH[1]}
      extra=$(sed -E 's/(^|[[:space:]])--resume-from[[:space:]]+[^[:space:]]+//' <<< "$extra")
    fi
    resume_args "$run"
    echo "[run_job] $(date -Is) host=$(hostname) queue=$JOB_RUN job=$run config=$cfg resume=${RESUME[*]:-fresh}"
    nvidia-smi -L
    rc=0
    # shellcheck disable=SC2086
    scripts/launch.sh "$cfg" "${RESUME[@]}" run.name="$run" $JOB_ARGS $extra < /dev/null || rc=$?
    if [[ $rc -eq 75 || $STOP -eq 1 ]]; then echo "[run_job] $run stopped (preemption); resumes on next boot"; exit 75; fi
    [[ $rc -eq 0 && -f runs/$run/DONE ]] || { echo "[run_job] $run failed (exit $rc)" >&2; exit $(( rc == 0 ? 1 : rc )); }
  done < "$JOB_QUEUE"
  rm -f "$Q.current"; date -Is > "$Q.DONE"
  echo "[run_job] $(date -Is) queue $JOB_RUN finished"
  exit 0
fi
RUN=runs/$JOB_RUN
if [[ -f $RUN/DONE ]]; then echo "job $JOB_RUN already finished"; exit 0; fi
resume_args "$JOB_RUN"
echo "[run_job] $(date -Is) host=$(hostname) job=$JOB_RUN config=$JOB_CONFIG resume=${RESUME[*]:-fresh}"
nvidia-smi -L
# shellcheck disable=SC2086
exec scripts/launch.sh "$JOB_CONFIG" "${RESUME[@]}" run.name="$JOB_RUN" $JOB_ARGS
