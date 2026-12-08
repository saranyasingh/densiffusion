#!/bin/bash
# Second worker: re-score saved lab models with the two CRPS terms, when a core is free.
S=/tmp/claude-0/s/252973844253/scratchpad
count() { ps -eo comm | grep -c "^python"; }
cd /home/user/densiffusion
sleep 100
while [ "$(count)" -ge 4 ]; do sleep 10; done
bash $S/work/run_lines1.sh $S/work/batch11.txt $S/runs/b5
echo AFTER3_DONE
