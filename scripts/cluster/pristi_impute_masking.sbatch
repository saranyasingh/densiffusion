#!/bin/bash
# Self-supervised PriSTI imputation only (no forecasting), comparing SSL masks.
#
#   --pristi-masking  PriSTI paper hybrid (50% point / 50% block by default)
#   --bandit-masking  Thompson over PriSTI paper arms (point/block/hybrid)
#   --csdi-masking    also run CSDI-uniform with the PriSTI backbone (ablation)
#
# Extra args go to scripts/run_csdi_chronos2_bandit.py (--imputer pristi is set).
#
# Submit from the repository root:
#   PRESET=electricity_mixed DATA=data/electricity.npz sbatch \
#       scripts/cluster/pristi_impute_masking.sbatch \
#       --pristi-masking --bandit-masking
#   # AQI-style hybrid (historical on the non-point half):
#   PRESET=electricity_mixed DATA=data/electricity.npz sbatch \
#       scripts/cluster/pristi_impute_masking.sbatch \
#       --pristi-masking --bandit-masking \
#       --pristi-hybrid-historical-prob 1.0
#   # SSL-heldout bandit probe (aligned with ssl_* CRPS):
#   PRESET=electricity_mixed DATA=data/electricity.npz sbatch \
#       scripts/cluster/pristi_impute_masking.sbatch \
#       --pristi-masking --bandit-masking \
#       --bandit-probe ssl_heldout --probe-ssl-style historical
#   # Combined family∪PriSTI arms (default for --imputer pristi bandit):
#   PRESET=electricity_mixed DATA=data/electricity.npz sbatch \
#       scripts/cluster/pristi_impute_masking.sbatch \
#       --pristi-masking --bandit-masking \
#       --arm-set combined --prefer-uniform-prior --reward-mode forecast_probe
#
# Results: outputs/<preset>_pristi_impute_<pristi|bandit|csdi>_<jobid>/results.json

#SBATCH --job-name=pristi-impute-mask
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
        --pristi-masking) STRATEGIES+=(pristi_hybrid); shift ;;
        --bandit-masking) STRATEGIES+=(bandit); shift ;;
        --csdi-masking) STRATEGIES+=(uniform); shift ;;
        *) break ;;
    esac
done
if [[ ${#STRATEGIES[@]} -eq 0 ]]; then
    echo "Pass --pristi-masking, --bandit-masking, and/or --csdi-masking" >&2
    exit 1
fi

PRESET="${PRESET:-electricity_mixed}"
case "$PRESET" in
    electricity|electricity_*) DATA_DEFAULT="data/electricity.npz" ;;
    *) DATA_DEFAULT="data/${PRESET}.npz" ;;
esac
DATA="${DATA:-$DATA_DEFAULT}"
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
    case "$strategy" in
        pristi_hybrid) name=pristi ;;
        bandit) name=bandit ;;
        uniform) name=csdi ;;
        *) echo "Unknown strategy $strategy" >&2; exit 1 ;;
    esac
    output="${OUTPUT_ROOT}/${PRESET}_pristi_impute_${name}_${JOB}"
    echo "=== PriSTI backbone + ${name} masking -> ${output}"
    extra=()
    if [[ "$strategy" == "bandit" ]]; then
        # Default combined menu (family∪PriSTI); override with --arm-set in extra args.
        extra+=(--arm-set combined --prefer-uniform-prior)
    fi
    uv run --frozen --extra research --extra chronos python \
        scripts/run_csdi_chronos2_bandit.py \
        --preset "$PRESET" \
        --data "$DATA" \
        --output "$output" \
        --device cuda \
        --imputer pristi \
        --mask-strategy "$strategy" \
        --impute-only \
        "${extra[@]}" \
        "$@"
done
