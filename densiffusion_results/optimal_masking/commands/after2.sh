#!/bin/bash
# Grouped sampling on the current (12 on / 12 off) benchmark, when a core is free.
S=/tmp/claude-0/s/252973844253/scratchpad
count() { ps -eo comm | grep -c "^python"; }
cd /home/user/densiffusion
sleep 45
while [ "$(count)" -ge 4 ]; do sleep 10; done
bash $S/work/run_lines1.sh $S/work/batch10.txt $S/runs/b5
echo AFTER2_DONE
