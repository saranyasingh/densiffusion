#!/bin/bash
# usage: run_lines.sh <batchfile> <outdir> [extra args...]   (each line: name args...)
S=/tmp/claude-0/s/252973844253/scratchpad
batch=$1; out=$2; shift 2
mkdir -p "$out"
cd /home/user/densiffusion
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while read -r name rest; do
  [ -z "$name" ] && continue
  [ -f "$out/${name}.json" ] && continue
  echo "$name $rest"
done < "$batch" | xargs -P 4 -L 1 bash -c 'name=$0; '"$S"'/venv/bin/python scripts/run_mask_design_lab.py --data '"$S"'/data/electricity.npz --out '"$out"'/${name}.json "$@" '"$*"' > '"$out"'/${name}.log 2>&1'
echo BATCH_DONE
