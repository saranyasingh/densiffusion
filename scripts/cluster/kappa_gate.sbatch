#!/bin/bash
# Kappa-gated mask selection pilot (branch kappa-gate-mask-selection, commit
# 86015a8): per-window hardest-arm-below-threshold draw over the same 5-family
# menu as bandit/even_mix, scored by a proxy conditioning number kappa fitted
# from the sparse training data (Ye & Chen, arXiv:2510.02216). No reward, no
# probe, no Thompson updates -- a data-driven heuristic, not a learned bandit.
# Default --kappa-threshold/--kappa-kernel/--kappa-min-pairs (50.0 /
# exponential / 20) used as-is; this is the first real comparison run, not yet
# checked against bandit/even_mix for forecast quality.
#
#   sbatch --array=0-1 scripts/cluster/kappa_gate.sbatch

#SBATCH --job-name=kappa-gate
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:05:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

SEED="${SLURM_ARRAY_TASK_ID:-0}"
OUT="outputs/modal_suite/kappa_gate/kappa_gate_seed${SEED}"

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export UV_OFFLINE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID:-local}"
export C_INCLUDE_PATH="/n/sw/Miniforge3-25.3.1-0.el9/include/python3.12:${C_INCLUDE_PATH:-}"
nvidia-smi || true

GIT_COMMIT="$(git rev-parse HEAD 2>/dev/null || true)"
mkdir -p logs "$OUT"

echo "[kappa_gate_seed${SEED}] python -u scripts/run_csdi_chronos2_bandit.py --seed ${SEED} --mask-strategy kappa_gate"
PYTHONPATH="$PWD/src" DENSIFFUSION_GIT_COMMIT="$GIT_COMMIT" \
    uv run --no-sync python -u scripts/run_csdi_chronos2_bandit.py \
    --preset electricity_mixed \
    --data data/electricity.npz \
    --output "$OUT" \
    --device cuda \
    --seed "$SEED" \
    --mask-strategy kappa_gate

echo "done   kappa_gate_seed${SEED}"
