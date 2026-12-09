#!/bin/bash
# One-shot against grouped sampling: the fixed suite (docs/grouped_suite.md).
#
# Submit from the repository root. Give the data set and the model; nothing
# else changes a result:
#
#   DATASET=traffic MODEL=csdi sbatch scripts/cluster/grouped_suite.sbatch
#
#   DATASET  electricity_mixed | electricity | traffic | physionet | aqi36 |
#            beijing_air
#   MODEL    csdi | pristi | sssd
#
# The job is an array of three tasks, one per seed (0, 1, 2). Each task runs
#   scripts/run_grouped_suite.py --dataset $DATASET --model $MODEL --seeds <task>
# which is the command a laptop or Modal runs too, and then rebuilds
#   outputs/grouped_suite/<DATASET>/<MODEL>/summary.md
# from the seeds finished so far. A finished seed is skipped on resubmission.
#
# One-time setup on a login node (the compute nodes have no internet):
#   uv sync --extra research
#   mkdir -p logs
#   for d in electricity_mixed electricity traffic physionet aqi36 beijing_air; do
#       uv run python scripts/run_grouped_suite.py --dataset $d --model csdi \
#           --prepare-only
#   done
#
# The suite runs on CPU with four threads and uses no GPU. The partition and
# account below are the ones of this repository's other job scripts; to use a
# CPU partition instead, pass it on the command line, for example
#   DATASET=... MODEL=... sbatch --partition=<name> --gres=none \
#       scripts/cluster/grouped_suite.sbatch
# RUN (default "uv run --no-sync python") is how Python is started.
#
# A few-minute test that the setup works (numbers mean nothing):
#   DATASET=traffic MODEL=csdi sbatch --array=0 scripts/cluster/grouped_suite.sbatch --smoke

#SBATCH --job-name=grouped-suite
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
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

# "$@": only the suite's own options that change no result, such as --smoke.
$RUN scripts/run_grouped_suite.py --dataset "$DATASET" --model "$MODEL" \
    --seeds "$SEED" "$@"
