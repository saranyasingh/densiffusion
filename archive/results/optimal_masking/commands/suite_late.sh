#!/bin/bash
# usage: suite_late.sh <seed> <initial sleep>: noise-fill checkpoint, groups below step 30, when a core is free.
S=/tmp/claude-0/s/252973844253/scratchpad
R=$S/runs/suite
seed=$1
count() { ps -eo comm | grep -c "^python"; }
sleep "$2"
while [ "$(count)" -ge 4 ]; do sleep 5; done
name=noise_s${seed}_late30
if [ -f $R/noise_s${seed}/csdi.pt ] && [ ! -f $R/$name/results.json ]; then
  mkdir -p $R/$name
  cp $R/noise_s${seed}/csdi.pt $R/noise_s${seed}/csdi.pt.meta.json $R/$name/
  bash $S/work/suite_run.sh $name --seed $seed --allow-stale-checkpoint --unavailable-fill noise --sampling-groups 3 --sampling-group-below 30
fi
echo SUITE_LATE_DONE $seed
