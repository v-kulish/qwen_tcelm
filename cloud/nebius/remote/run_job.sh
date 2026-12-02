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
# runs/_queues/<JOB_RUN>.current (entry in progress) and runs/_queues/<JOB_RUN>.DONE (all jobs finished).
# An entry is finished when runs/<run>/DONE exists or, for an entry with train.stop_at_step=N (a P6 trunk that
# stops early and may appear again later with a larger N), runs/<run>/STOPPED_AT_<N, 6 digits>.json.
# "@cmd <name> <command...>" entries run a repo command (exports, evaluations) with bash; finished when
# runs/_queues/<JOB_RUN>.<name>.DONE exists; the command must be resumable (it is rerun after a preemption).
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
    if [[ $cfg == @cmd ]]; then
      M=$Q.$run.DONE
      [[ -f $M ]] && { echo "[run_job] queue $JOB_RUN: cmd:$run already finished"; continue; }
      echo "cmd:$run" > "$Q.current"
      echo "[run_job] $(date -Is) host=$(hostname) queue=$JOB_RUN cmd:$run: $extra"
      rc=0
      bash -c "$extra" < /dev/null || rc=$?
      if [[ $rc -eq 75 || $STOP -eq 1 ]]; then echo "[run_job] cmd:$run stopped (preemption); reruns on next boot"; exit 75; fi
      [[ $rc -eq 0 ]] || { echo "[run_job] cmd:$run failed (exit $rc)" >&2; exit "$rc"; }
      date -Is > "$M"
      continue
    fi
    MARK=runs/$run/DONE; ID=$run
    if [[ " $extra " =~ [[:space:]]train\.stop_at_step=([0-9]+) ]]; then
      MARK=runs/$run/STOPPED_AT_$(printf %06d "${BASH_REMATCH[1]}").json; ID=$run@${BASH_REMATCH[1]}
    fi
    [[ -f runs/$run/DONE || -f $MARK ]] && { echo "[run_job] queue $JOB_RUN: $ID already finished"; continue; }
    echo "$ID" > "$Q.current"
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
    [[ $rc -eq 0 && -f $MARK ]] || { echo "[run_job] $ID failed (exit $rc)" >&2; exit $(( rc == 0 ? 1 : rc )); }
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
