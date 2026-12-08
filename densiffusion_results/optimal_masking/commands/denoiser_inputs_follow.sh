#!/bin/bash
# How far a cell's fill follows the other missing cells, one checkpoint at a time.
S=/tmp/claude-0/s/252973844253/scratchpad
cd /home/user/densiffusion || exit 1
export PYTHONPATH=src OMP_NUM_THREADS=1
M=$S/models; O=$S/runs/pull; mkdir -p $O
P="nice -n 5 $S/venv/bin/python $S/work/arch/pull.py"
PR="--arch pristi --hidden 32 --layers 2 --heads 4 --beta-end 0.2"
SS="--arch sssd --hidden 32 --layers 2 --heads 4 --diffusion-steps 200 --beta-end 0.02 --schedule linear"
TR="--data $S/data_traffic/traffic.npz"
TA="--arch timeautodiff --hidden 64 --layers 2 --heads 4 --diffusion-steps 100 --beta-end 0.1 --schedule linear"
run() { name=$1; ckpt=$2; fill=$3; shift 3
  [ -s $O/$name.json ] && return 0
  [ -f $ckpt ] || { echo "missing $ckpt"; return 0; }
  $P $name $ckpt $fill "$@" > $O/$name.json.tmp 2> $O/$name.err && mv $O/$name.json.tmp $O/$name.json
  echo "done $name $(date -u +%H:%M:%S)"; }
run tad64_noise_s0 $M/tad64_noise_s0.pt noise --seed 0 $TA
run csdi_noise_s1 $M/even_mix_noise_s1.pt noise --seed 1
run pristi_noise_s0 $M/pristi_noise_s0.pt noise --seed 0 $PR
run sssd32x10k_noise_s0 $M/sssd32x10k_noise_s0.pt noise --seed 0 $SS
run tad64_noise_s1 $M/tad64_noise_s1.pt noise --seed 1 $TA
run csdi_noise_s3 $M/even_mix_noise_s3.pt noise --seed 3
run traffic_noise_s0 $M/traffic_noise_s0.pt noise --seed 0 $TR
run tad64_zeros_s0 $M/tad64_zeros_s0.pt zeros --seed 0 $TA
run csdi_zeros_s3 $M/even_mix_zeros_s3.pt zeros --seed 3
run traffic_zeros_s0 $M/traffic_zeros_s0.pt zeros --seed 0 $TR
run pristi_zeros_s0 $M/pristi_zeros_s0.pt zeros --seed 0 $PR
run sssd32x10k_zeros_s0 $M/sssd32x10k_zeros_s0.pt zeros --seed 0 $SS
run traffic_noise_s1 $M/traffic_noise_s1.pt noise --seed 1 $TR
run pristi_noise_s1 $M/pristi_noise_s1.pt noise --seed 1 $PR
echo PULL_DONE
