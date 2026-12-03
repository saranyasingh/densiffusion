#!/bin/bash
# Self-supervised CSDI imputation only (no forecasting), comparing how SSL
# training targets are masked. Writes imputation CRPS to results.json.
#
#   --csdi-masking    CSDI's random strategy: per-window rate ~ U(0, 1)
#   --bandit-masking  discounted GP Thompson bandit picks rate / gap length /
#                     historical probability every burst; reward = −probe_loss
#                     on a test-like probe (default burst 250 steps)
#
# Pass one flag, or both to run the two back to back in one job. Anything
# after the flags goes to scripts/run_csdi_chronos2_bandit.py.
#
# One-time setup on a login node (needs internet):
#   uv sync --extra research --extra chronos
#   mkdir -p logs
#
# Submit from the repository root:
#   sbatch scripts/cluster/csdi_impute_masking.sbatch --csdi-masking
#   sbatch scripts/cluster/csdi_impute_masking.sbatch --bandit-masking
#   PRESET=aqi36 sbatch scripts/cluster/csdi_impute_masking.sbatch --bandit-masking --epochs 300
#
# Results: outputs/<preset>_impute_<csdi|bandit>_<jobid>/results.json
#   imputation.base_*     base-missing cells vs dense truth (synthetic missingness)
#   imputation.heldout_*  dataset eval_mask cells vs ground truth (e.g. AQI-36)
#   imputation.ssl_*      held-out observed cells, re-imputed
#   each as *_all_* (whole series) and *_test_* (test split), CSDI vs linear.

#SBATCH --job-name=csdi-impute-mask
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

STRATEGIES=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --csdi-masking) STRATEGIES+=(uniform); shift ;;
        --bandit-masking) STRATEGIES+=(bandit); shift ;;
        *) break ;;
    esac
done
if [[ ${#STRATEGIES[@]} -eq 0 ]]; then
    echo "Pass --csdi-masking and/or --bandit-masking" >&2
    exit 1
fi

PRESET="${PRESET:-electricity}"
DATA="${DATA:-data/${PRESET}.npz}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
JOB="${SLURM_JOB_ID:-local}"

export UV_OFFLINE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-${JOB}"
export C_INCLUDE_PATH="/n/sw/Miniforge3-25.3.1-0.el9/include/python3.12:${C_INCLUDE_PATH:-}"
nvidia-smi || true

if [[ ! -f "$DATA" ]]; then
    echo "Missing $DATA — run the matching scripts/prepare_*.py on a login node first" >&2
    exit 1
fi

mkdir -p logs "$OUTPUT_ROOT"

for strategy in "${STRATEGIES[@]}"; do
    name=$([[ "$strategy" == uniform ]] && echo csdi || echo bandit)
    output="${OUTPUT_ROOT}/${PRESET}_impute_${name}_${JOB}"
    echo "=== ${name} masking -> ${output}"
    # --frozen avoids multi-job .venv races if other jobs are running.
    uv run --frozen --extra research --extra chronos python \
        scripts/run_csdi_chronos2_bandit.py \
        --preset "$PRESET" \
        --data "$DATA" \
        --output "$output" \
        --device cuda \
        --mask-strategy "$strategy" \
        --impute-only \
        "$@"
done
