#!/bin/bash
# Paired suite-runner seeds (zero fill and noise fill), at most 4 python processes on the machine.
S=/tmp/claude-0/s/252973844253/scratchpad
count() { ps -eo comm | grep -c "^python"; }
for seed in "$@"; do
  for fill in zeros noise; do
    [ -f $S/runs/suite/${fill}_s${seed}/results.json ] && continue
    while [ "$(count)" -ge 4 ]; do sleep 10; done
    extra=""; [ $fill = noise ] && extra="--unavailable-fill noise"
    bash $S/work/suite_run.sh ${fill}_s${seed} --seed $seed $extra &
    sleep 30
  done
done
wait
echo SUITE_QUEUE_DONE
