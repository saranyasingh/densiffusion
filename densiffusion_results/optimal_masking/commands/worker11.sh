#!/bin/bash
# usage: worker.sh <batchfile> <initial sleep seconds>: run a lab batch when a core is free.
S=/tmp/claude-0/s/252973844253/scratchpad
count() { ps -eo comm | grep -c "^python"; }
cd /home/user/densiffusion
sleep "$2"
while [ "$(count)" -ge 4 ]; do sleep 7; done
bash $S/work/run_lines1.sh "$1" $S/runs/b11
echo WORKER_DONE "$1"
