#!/bin/bash
# Sample again from the trained CSDI-size models with another grouping: the
# procedure of scripts/modal_csdi_size_sample.py on the cluster
# (scripts/run_csdi_size_sample.py). No training.
#
# Submit from the repository root. Give the data set and the model; VARIANT
# defaults to spans:
#
#   DATASET=electricity MODEL=pristi sbatch scripts/cluster/csdi_size_sample.sbatch
#
#   DATASET  electricity_mixed | electricity | traffic | beijing_air | aqi36 |
#            physionet (or a block-missing data set trained on the cluster)
#   MODEL    csdi | pristi | sssd
#   VARIANT  spans (default) | steps | cells | below30 | steps_below30 | draws12
#            | third | spans_third
#
# Equal compute at equal draws: third (run grouping) and spans_third give
# grouped sampling a third of the diffusion steps and leave one-shot at all of
# them, so both make 4 draws with the same number of model calls:
#   for m in csdi pristi sssd; do
#     for d in electricity_mixed electricity traffic beijing_air aqi36 physionet; do
#       DATASET=$d MODEL=$m VARIANT=spans_third sbatch scripts/cluster/csdi_size_sample.sbatch
#     done
#   done
#
# All 12 jobs that the span grid still needs:
#   for m in pristi sssd; do
#     for d in electricity_mixed electricity traffic beijing_air aqi36 physionet; do
#       DATASET=$d MODEL=$m sbatch scripts/cluster/csdi_size_sample.sbatch
#     done
#   done
#
# The job is an array of three tasks, one per seed (0, 1, 2), each on one GPU.
# Each task loads densiffusion_results/<run folder>/seed<k>.pt (or the same
# file under outputs/), samples one-shot and grouped (4 draws), and rebuilds
#   outputs/<DATASET>_csdi_size_<VARIANT>/summary.md           (MODEL=csdi)
#   outputs/<DATASET>_<MODEL>_csdi_size_<VARIANT>/summary.md   (pristi, sssd)
# from the seeds finished so far. A finished seed is skipped on resubmission.
#
# One-time setup on a login node (the compute nodes have no internet):
#   uv sync --extra research
#   mkdir -p logs
#   # The trained models are on the branch jeffrey/grouped-suite-results:
#   git fetch origin jeffrey/grouped-suite-results
#   git restore --source=FETCH_HEAD --worktree densiffusion_results
#   # The data files, once per data set:
#   uv run python scripts/run_csdi_size.py --dataset electricity --model csdi \
#       --prepare-only
#
# A short test that the setup works (numbers mean nothing):
#   DATASET=electricity MODEL=pristi sbatch --array=0 \
#       scripts/cluster/csdi_size_sample.sbatch --smoke

#SBATCH --job-name=csdi-size-sample
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

DATASET="${DATASET:?set DATASET (see the top of this file)}"
MODEL="${MODEL:?set MODEL to csdi, pristi or sssd}"
VARIANT="${VARIANT:-spans}"
SEED="${SLURM_ARRAY_TASK_ID:?submit with sbatch: the array index is the seed}"
RUN="${RUN:-uv run --no-sync python}"

export UV_OFFLINE=1
mkdir -p logs

# "$@": only options that change no result, such as --smoke.
$RUN scripts/run_csdi_size_sample.py --dataset "$DATASET" --model "$MODEL" \
    --variant "$VARIANT" --seeds "$SEED" "$@"
