#!/bin/bash
# Lower-priority follow-ups: start each only when fewer than 4 python processes are running.
S=/tmp/claude-0/s/252973844253/scratchpad
count() { ps -eo comm | grep -c "^python"; }
cd /home/user/densiffusion
while [ "$(count)" -ge 4 ]; do sleep 10; done
bash $S/work/run_lines1.sh $S/work/batch9.txt $S/runs/b5
while [ "$(count)" -ge 4 ]; do sleep 10; done
rm -f $S/runs/suite/noise_s1/results.json
bash $S/work/suite_run.sh noise_s1 --seed 1 --unavailable-fill noise
echo AFTER_DONE
