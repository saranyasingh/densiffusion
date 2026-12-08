#!/bin/bash
# usage: run_batch.sh <batchfile> <outdir> <seed> [extra args...]
S=/tmp/claude-0/s/252973844253/scratchpad
batch=$1; out=$2; seed=$3; shift 3
cd /home/user/densiffusion
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while read -r name rest; do
  [ -z "$name" ] && continue
  [ -f "$out/${name}_s${seed}.json" ] && continue
  echo "$name $rest"
done < "$batch" | xargs -P 4 -L 1 bash -c 'name=$0; shift 0; '"$S"'/venv/bin/python scripts/run_mask_design_lab.py --data '"$S"'/data/electricity.npz --seed '"$seed"' --out '"$out"'/${name}_s'"$seed"'.json "$@" '"$*"' > '"$out"'/${name}_s'"$seed"'.log 2>&1'
echo BATCH_DONE
