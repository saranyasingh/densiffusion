#!/bin/bash
# Third worker: grouping only at the low-noise steps (mechanism check).
S=/tmp/claude-0/s/252973844253/scratchpad
count() { ps -eo comm | grep -c "^python"; }
cd /home/user/densiffusion
sleep 200
while [ "$(count)" -ge 4 ]; do sleep 10; done
bash $S/work/run_lines1.sh $S/work/batch12.txt $S/runs/b5
echo AFTER4_DONE
