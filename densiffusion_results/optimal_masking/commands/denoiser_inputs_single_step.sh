#!/bin/bash
# Run the denoiser-input diagnostic on every checkpoint named below, one at a time.
S=/tmp/claude-0/s/252973844253/scratchpad
cd /home/user/densiffusion || exit 1
export PYTHONPATH=src OMP_NUM_THREADS=1
M=$S/models; O=$S/runs/sens3; mkdir -p $O
P="$S/venv/bin/python $S/work/arch/sensitivity.py"
PR="--arch pristi --hidden 32 --layers 2 --heads 4 --beta-end 0.2"
SS="--arch sssd --hidden 32 --layers 2 --heads 4 --diffusion-steps 200 --beta-end 0.02 --schedule linear"
TA="--arch timeautodiff --hidden 64 --layers 2 --heads 4 --diffusion-steps 100 --beta-end 0.1 --schedule linear"
run() { name=$1; ckpt=$2; fill=$3; shift 3
  [ -s $O/$name.json ] && return 0
  [ -f $ckpt ] || { echo "missing $ckpt"; return 0; }
  $P $name $ckpt $fill "$@" > $O/$name.json.tmp 2> $O/$name.err && mv $O/$name.json.tmp $O/$name.json
  echo "done $name $(date -u +%H:%M:%S)"; }
run csdi_noise_s1 $M/even_mix_noise_s1.pt noise
run tad64_noise_s0 $M/tad64_noise_s0.pt noise $TA
run pristi_noise_s0 $M/pristi_noise_s0.pt noise $PR
run sssd32x10k_noise_s0 $M/sssd32x10k_noise_s0.pt noise $SS
run tad64_zeros_s0 $M/tad64_zeros_s0.pt zeros $TA
run csdi_zeros_s3 $M/even_mix_zeros_s3.pt zeros
run csdi_zeros_s4 $M/even_mix_zeros_s4.pt zeros
run csdi_noise_s3 $M/even_mix_noise_s3.pt noise
run pristi_zeros_s0 $M/pristi_zeros_s0.pt zeros $PR
run pristi_zeros_s1 $M/pristi_zeros_s1.pt zeros $PR
run pristi_noise_s1 $M/pristi_noise_s1.pt noise $PR
run sssd32x10k_zeros_s0 $M/sssd32x10k_zeros_s0.pt zeros $SS
run tad64_zeros_s1 $M/tad64_zeros_s1.pt zeros $TA
run tad64_noise_s1 $M/tad64_noise_s1.pt noise $TA
echo SENS3_DONE
