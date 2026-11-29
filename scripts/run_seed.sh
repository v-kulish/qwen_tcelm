#!/usr/bin/env bash
# P5/P6: one seed end to end: main run (9,537 steps), then the 2.5B and 5.0B decay branches from its
# milestone checkpoints. Re-running resumes whatever is unfinished.
#   scripts/run_seed.sh 0          (seed 0 = configs/train/baseline.yaml; 1/2 = baseline_s1/s2.yaml)
set -euo pipefail
cd "$(dirname "$0")/.."
S=${1:?seed}
CFG=configs/train/baseline.yaml; [[ $S != 0 ]] && CFG=configs/train/baseline_s$S.yaml
RUN=runs/baseline_s$S
done_(){ [[ -f $1/checkpoints/step_$(printf %06d $2)/COMPLETE ]]; }
if ! done_ $RUN 9537; then
  if [[ -d $RUN/checkpoints ]]; then scripts/launch.sh $CFG --resume auto; else scripts/launch.sh $CFG; fi
fi
for spec in "decay_2p5B 1907 2384 d2p5B" "decay_5B 3815 4769 d5B"; do
  set -- $spec
  B=runs/baseline_s${S}_$4
  done_ $B $3 && continue
  if [[ -d $B/checkpoints ]] && ls $B/checkpoints/step_* >/dev/null 2>&1; then
    scripts/launch.sh configs/train/branches/$1.yaml --resume auto run.name=baseline_s${S}_$4 train.init_seed=$S \
      run.branch_of=baseline_s$S@$2
  else
    scripts/launch.sh configs/train/branches/$1.yaml --resume $RUN/checkpoints/step_$(printf %06d $2) \
      run.name=baseline_s${S}_$4 train.init_seed=$S run.branch_of=baseline_s$S@$2
  fi
done
