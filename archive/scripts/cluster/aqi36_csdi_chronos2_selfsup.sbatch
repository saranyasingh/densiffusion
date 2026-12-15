#!/bin/bash
# Self-supervised CSDI → Chronos-2 on AQI-36 (36 Beijing PM2.5 stations; CSDI's
# benchmark). Natural gaps + CSDI's held-out eval cells scored vs ground truth.
#
# One-time setup on a login node (needs internet):
#   uv sync --extra research --extra chronos
#   mkdir -p logs
#   uv run python scripts/prepare_aqi36.py --output data/aqi36.npz
#
# Submit from the repository root:
#   sbatch scripts/cluster/aqi36_csdi_chronos2_selfsup.sbatch
#
# Results: outputs/aqi36_selfsup_<jobid>/

#SBATCH --job-name=aqi36-selfsup
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

DATA="${DATA:-data/aqi36.npz}"
OUTPUT="${OUTPUT:-outputs/aqi36_selfsup_${SLURM_JOB_ID:-local}}"

export UV_OFFLINE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID:-local}"
export C_INCLUDE_PATH="/n/sw/Miniforge3-25.3.1-0.el9/include/python3.12:${C_INCLUDE_PATH:-}"
nvidia-smi || true

if [[ ! -f "$DATA" ]]; then
    echo "Missing $DATA — run scripts/prepare_aqi36.py on a login node first" >&2
    exit 1
fi

mkdir -p logs "$(dirname "$OUTPUT")"

# --frozen avoids multi-job .venv races if other arrays are running.
uv run --frozen --extra research --extra chronos python \
    scripts/run_csdi_chronos2_selfsup.py \
    --preset aqi36 \
    --data "$DATA" \
    --output "$OUTPUT" \
    --device cuda \
    --ssl-mask-rate 0.25 \
    "$@"
