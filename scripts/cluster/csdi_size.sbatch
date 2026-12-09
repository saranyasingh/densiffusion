#!/bin/bash
# One-shot against grouped sampling with a CSDI-size model: the procedure of
# scripts/modal_csdi_size.py on the cluster (scripts/run_csdi_size.py).
#
# Submit from the repository root. Give the data set and the model; nothing
# else changes a result:
#
#   DATASET=metr_la_block MODEL=pristi sbatch scripts/cluster/csdi_size.sbatch
#
#   DATASET  metr_la_block | pems_bay_block | aqi36_block | intel_lab_block
#            (PriSTI's block-missing mask: stretches of 1 to 4 hours per
#            sensor, plus 5% of single readings), or one of the suite's six:
#            electricity_mixed | electricity | traffic | physionet | aqi36 |
#            beijing_air
#   MODEL    csdi | pristi | sssd
#
# The job is an array of three tasks, one per seed (0, 1, 2), each on one GPU.
# Each task trains the model (64 wide, 4 layers, 8 heads, 200 epochs), samples
# one-shot and grouped (4 draws), and rebuilds
#   outputs/<DATASET>_csdi_size/summary.md            (MODEL=csdi)
#   outputs/<DATASET>_<MODEL>_csdi_size/summary.md    (pristi, sssd)
# from the seeds finished so far. A finished seed is skipped on resubmission.
#
# One-time setup on a login node (the compute nodes have no internet):
#   uv sync --extra research
#   mkdir -p logs
#   # PEMS-BAY is not downloaded for you: put pems-bay.h5 of the DCRNN release
#   # in data/pems_bay_cache/ first (see scripts/prepare_pems_bay.py).
#   for d in metr_la_block pems_bay_block aqi36_block intel_lab_block; do
#       uv run --with h5py python scripts/run_csdi_size.py --dataset $d \
#           --model csdi --prepare-only
#   done
#
# A few-minute test that the setup works (numbers mean nothing):
#   DATASET=metr_la_block MODEL=csdi sbatch --array=0 \
#       scripts/cluster/csdi_size.sbatch --smoke
#
# RUN (default "uv run --no-sync python") is how Python is started. The
# partition and account are those of this repository's other job scripts.

#SBATCH --job-name=csdi-size
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

DATASET="${DATASET:?set DATASET (see the top of this file)}"
MODEL="${MODEL:?set MODEL to csdi, pristi or sssd}"
SEED="${SLURM_ARRAY_TASK_ID:?submit with sbatch: the array index is the seed}"
RUN="${RUN:-uv run --no-sync python}"

export UV_OFFLINE=1
mkdir -p logs

# "$@": only options that change no result, such as --smoke.
$RUN scripts/run_csdi_size.py --dataset "$DATASET" --model "$MODEL" \
    --seeds "$SEED" "$@"
