#!/bin/bash
# Self-supervised CSDI imputation only (no forecasting), comparing how SSL
# training targets are masked. Writes imputation CRPS to results.json.
#
#   --csdi-masking    CSDI uniform: per-window Bernoulli rate ~ U(0, 1)
#   --even-mix-masking  non-adaptive control: same arm menu as bandit, draw
#                     one arm uniformly at random for each training window
#   --bandit-masking  discounted Thompson over mask families
#                     (Bernoulli / uniform / gap / historical / mix);
#                     default reward = −probe_loss. Use
#                     --arm-set rates for the legacy Bernoulli-rate menu.
#   --replay-masking  replay ssl_masks.history from a prior bandit results.json
#                     (pass --replay-schedule PATH in extra args)
#
# Default preset is Beijing air (natural missingness). Pass one flag, or both
# to run back to back. Extra args go to scripts/run_csdi_chronos2_bandit.py.
#
# Jobs run with --no-sync (uv must not touch the shared .venv once multiple
# jobs are running concurrently — relinking it from more than one job at once
# races over NFS and corrupts it with "Stale file handle" / "Directory not
# empty" errors). Always rerun `uv sync` below on a login node first if
# dependencies change, and avoid submitting overlapping jobs right after a
# dependency change until that sync has finished.
#
# One-time setup on a login node (needs internet):
#   uv sync --extra research --extra chronos
#   mkdir -p logs
#   uv run python scripts/prepare_beijing_air.py --output data/beijing_air.npz
#
# Submit from the repository root:
#   sbatch scripts/cluster/csdi_impute_masking.sbatch --csdi-masking
#   sbatch scripts/cluster/csdi_impute_masking.sbatch --bandit-masking
#   sbatch scripts/cluster/csdi_impute_masking.sbatch --csdi-masking --bandit-masking
#   PRESET=electricity DATA=data/electricity.npz sbatch \
#       scripts/cluster/csdi_impute_masking.sbatch --bandit-masking
#   # Artificial patterned missingness on electricity (densify GT; family bandit):
#   PRESET=electricity_mixed DATA=data/electricity.npz sbatch \
#       scripts/cluster/csdi_impute_masking.sbatch \
#       --csdi-masking --even-mix-masking --bandit-masking
#   PRESET=electricity_channel DATA=data/electricity.npz sbatch \
#       scripts/cluster/csdi_impute_masking.sbatch --bandit-masking
#   PRESET=electricity_longgap|electricity_seasonal|electricity_burst ...
#   # SSL-heldout bandit probe (aligned with ssl_* CRPS) on electricity_mixed:
#   PRESET=electricity_mixed DATA=data/electricity.npz sbatch \
#       scripts/cluster/csdi_impute_masking.sbatch --csdi-masking --bandit-masking \
#       --bandit-probe ssl_heldout --probe-ssl-style historical
#   PRESET=intel_lab sbatch scripts/cluster/csdi_impute_masking.sbatch \
#       --replay-masking \
#       --replay-schedule densiffusion_results/intel_lab_impute_bandit_65880820/results.json
#
# Results: outputs/<preset>_impute_<csdi|evenmix|bandit|replay>_<jobid>/results.json
#   imputation.base_*     base-missing cells vs dense truth (synthetic / mixed)
#   imputation.heldout_*  dataset eval_mask cells (e.g. AQI-36)
#   imputation.ssl_*      held-out observed cells, re-imputed
#   each as *_all_* / *_test_*, CSDI vs linear.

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
        --even-mix-masking) STRATEGIES+=(even_mix); shift ;;
        --bandit-masking) STRATEGIES+=(bandit); shift ;;
        --replay-masking) STRATEGIES+=(replay); shift ;;
        *) break ;;
    esac
done
if [[ ${#STRATEGIES[@]} -eq 0 ]]; then
    echo "Pass --csdi-masking, --even-mix-masking, --bandit-masking, and/or --replay-masking" >&2
    exit 1
fi

PRESET="${PRESET:-beijing_air}"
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
        uniform) name=csdi ;;
        even_mix) name=evenmix ;;
        bandit) name=bandit ;;
        replay) name=replay ;;
        *) echo "Unknown strategy $strategy" >&2; exit 1 ;;
    esac
    output="${OUTPUT_ROOT}/${PRESET}_impute_${name}_${JOB}"
    echo "=== ${name} masking -> ${output}"
    # --no-sync avoids multi-job .venv races if other jobs are running.
    uv run --no-sync python \
        scripts/run_csdi_chronos2_bandit.py \
        --preset "$PRESET" \
        --data "$DATA" \
        --output "$output" \
        --device cuda \
        --mask-strategy "$strategy" \
        --impute-only \
        "$@"
done
