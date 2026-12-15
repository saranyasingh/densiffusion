#!/bin/bash
# Self-supervised CSDI → Chronos-2 on Beijing multi-site PM2.5 (natural NA gaps).
#
# One-time setup on a login node (needs internet):
#   uv sync --extra research --extra chronos
#   mkdir -p logs
#   uv run python scripts/prepare_beijing_air.py --output data/beijing_air.npz
#
# Submit from the repository root:
#   sbatch scripts/cluster/beijing_air_csdi_chronos2_selfsup.sbatch
#
# Results: outputs/beijing_air_selfsup_<jobid>/

#SBATCH --job-name=beijing-selfsup
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

DATA="${DATA:-data/beijing_air.npz}"
OUTPUT="${OUTPUT:-outputs/beijing_air_selfsup_${SLURM_JOB_ID:-local}}"

export UV_OFFLINE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID:-local}"
export C_INCLUDE_PATH="/n/sw/Miniforge3-25.3.1-0.el9/include/python3.12:${C_INCLUDE_PATH:-}"
nvidia-smi || true

if [[ ! -f "$DATA" ]]; then
    echo "Missing $DATA — run scripts/prepare_beijing_air.py on a login node first" >&2
    exit 1
fi

mkdir -p logs "$(dirname "$OUTPUT")"

# --frozen avoids multi-job .venv races if other arrays are running.
uv run --frozen --extra research --extra chronos python \
    scripts/run_csdi_chronos2_selfsup.py \
    --preset beijing_air \
    --data "$DATA" \
    --output "$OUTPUT" \
    --device cuda \
    --ssl-mask-rate 0.25 \
    "$@"
