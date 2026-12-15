#!/bin/bash
# usage: suite_run.sh <name> [extra runner args...]   -> runs/suite/<name>/results.json
S=/tmp/claude-0/s/252973844253/scratchpad
name=$1; shift
mkdir -p $S/runs/suite
cd /home/user/densiffusion
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$S/venv/bin/python scripts/run_csdi_chronos2_bandit.py --preset electricity_mixed \
  --data $S/data8/electricity8.npz --output $S/runs/suite/$name \
  --mask-strategy even_mix --impute-only --block-length 13 --observe-length 12 \
  --window-length 73 --stride 24 --impute-stride 72 --epochs 42 --batch-size 16 \
  --validation-steps sampled --hidden-channels 32 --residual-layers 2 --attention-heads 4 \
  --diffusion-embedding-dim 64 --time-embedding-dim 64 --feedforward-dim 64 \
  --n-samples 4 --sample-batch-size 256 --seed 0 "$@" > $S/runs/suite/$name.log 2>&1
echo SUITE_DONE $name $?
