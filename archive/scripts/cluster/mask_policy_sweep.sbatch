#!/bin/bash
# Bernoulli mask-rate grid vs CSDI uniform on a natural-missingness dataset
# (default: Beijing air). One fixed rate per array task.
#
# One-time setup on a login node (needs internet):
#   uv sync --extra research --extra chronos
#   mkdir -p logs
#   uv run python scripts/prepare_beijing_air.py --output data/beijing_air.npz
#
# List cells (6 total):
#   uv run python scripts/run_mask_policy_sweep.py --list
#
# Submit from the repository root:
#   sbatch scripts/cluster/mask_policy_sweep.sbatch
#   PRESET=electricity DATA=data/electricity.npz sbatch scripts/cluster/mask_policy_sweep.sbatch
#
# Summarize:
#   uv run python scripts/run_mask_policy_sweep.py --summarize \
#       --output-root outputs/mask_policy_sweep

#SBATCH --job-name=mask-rate-sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

PRESET="${PRESET:-beijing_air}"
DATA="${DATA:-data/${PRESET}.npz}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/mask_policy_sweep}"
TASK_ID="${ARRAY_TASK_ID:-${SLURM_ARRAY_TASK_ID:-0}}"

export UV_OFFLINE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID:-local}"
export C_INCLUDE_PATH="/n/sw/Miniforge3-25.3.1-0.el9/include/python3.12:${C_INCLUDE_PATH:-}"
nvidia-smi || true

if [[ ! -f "$DATA" ]]; then
    echo "Missing $DATA — run scripts/prepare_${PRESET}.py (or prepare_beijing_air.py) on a login node first" >&2
    exit 1
fi

mkdir -p logs "$OUTPUT_ROOT"

uv run --frozen --extra research --extra chronos python \
    scripts/run_mask_policy_sweep.py \
    --array-task-id "$TASK_ID" \
    --preset "$PRESET" \
    --data "$DATA" \
    --output-root "$OUTPUT_ROOT" \
    --device cuda \
    --impute-only \
    --job-id "${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${TASK_ID}" \
    "$@"
