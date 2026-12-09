#!/bin/bash
# CSDI on the five data sets of the CSDI paper (solar, electricity, traffic,
# taxi, wiki; Tashiro et al. 2021, Table 6), used here as a sparse-imputation
# task. One job trains CSDI on a sparse copy of one data set, fills the copy
# with one-shot sampling and with grouped sampling from the same checkpoint,
# and scores both fills against the dense series with the paper's metrics
# (CRPS, CRPS-sum, MAE, RMSE, MSE) and with the joint checks of
# densiffusion.joint_scores. See docs/optimal_masking.md, section 2.10.
#
# The model is the runner's default, which is the size of the paper (4 layers,
# 64 channels, 8 heads, 50 diffusion steps). The dense series is read for the
# scores only.
#
# The sparse copy is the one of the write-up's experiments: a block of 13
# steps hidden in all channels after every 12 observed, plus irregular and
# channel-specific gaps. With the preset's own 12 hidden after 12 observed the
# block falls on the same hours every day and most scored cells can never be
# learned (docs/optimal_masking.md, section 1).
#
# One-time setup on a login node (needs internet):
#   uv sync --extra research
#   mkdir -p logs data
#   for d in solar electricity traffic taxi; do
#       uv run python scripts/prepare_gluonts.py --dataset $d \
#           --n-channels 64 --output data/gluonts_$d.npz
#   done
#   uv run python scripts/prepare_gluonts.py --dataset wiki --selection iqr \
#       --n-channels 64 --output data/gluonts_wiki.npz
#
# Submit from the repository root, one job per data set, fill and seed:
#   DATASET=solar sbatch scripts/cluster/csdi_paper_datasets.sbatch
#   DATASET=taxi FILL=noise SEED=1 sbatch scripts/cluster/csdi_paper_datasets.sbatch
# Extra arguments go to both runs of scripts/run_csdi_chronos2_bandit.py:
#   DATASET=wiki sbatch scripts/cluster/csdi_paper_datasets.sbatch --epochs 300
#
# Environment:
#   DATASET   solar | electricity | traffic | taxi | wiki (required)
#   FILL      zeros (default, the pipeline's) | noise (the original CSDI's)
#   SEED      default 0
#   DRAWS     draws per window, default 100 as in the paper
#   SAMPLING_GROUPS  groups of the grouped sampler, default 3
#   STRIDE    step between training windows; the default gives every data set
#             about 4,000 to 5,000 training steps at the default 200 epochs
#   DATA      default data/gluonts_<DATASET>.npz
#   OUTPUT_ROOT  default outputs
#   DEVICE    default cuda
#   RUN       how to start Python, default "uv run --no-sync python"
#
# Results: <OUTPUT_ROOT>/paper_<DATASET>_<FILL>_s<SEED>_<jobid>/
#   one_shot/results.json, grouped/results.json   the runner's own scores
#   comparison.txt, comparison.json               paper metrics, joint checks

#SBATCH --job-name=csdi-paper-sets
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

DATASET="${DATASET:?set DATASET to solar, electricity, traffic, taxi or wiki}"
case "$DATASET" in
    solar|electricity) STRIDE_DEFAULT=12 ;;
    traffic) STRIDE_DEFAULT=8 ;;
    taxi) STRIDE_DEFAULT=3 ;;
    wiki) STRIDE_DEFAULT=2 ;;
    *) echo "Unknown DATASET $DATASET" >&2; exit 1 ;;
esac
FILL="${FILL:-zeros}"
SEED="${SEED:-0}"
DRAWS="${DRAWS:-100}"
# Not GROUPS: bash keeps the user's group ids in a variable of that name.
SAMPLING_GROUPS="${SAMPLING_GROUPS:-3}"
STRIDE="${STRIDE:-$STRIDE_DEFAULT}"
DATA="${DATA:-data/gluonts_${DATASET}.npz}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
DEVICE="${DEVICE:-cuda}"
RUN="${RUN:-uv run --no-sync python}"
JOB="${SLURM_JOB_ID:-local}"

export UV_OFFLINE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-${JOB}"
export C_INCLUDE_PATH="/n/sw/Miniforge3-25.3.1-0.el9/include/python3.12:${C_INCLUDE_PATH:-}"
nvidia-smi || true

if [[ ! -f "$DATA" ]]; then
    echo "Missing $DATA — run scripts/prepare_gluonts.py on a login node first" >&2
    exit 1
fi

output="${OUTPUT_ROOT}/paper_${DATASET}_${FILL}_s${SEED}_${JOB}"
mkdir -p logs "$output/one_shot" "$output/grouped"

runner() {
    # The pipeline's sparse pattern (shared blocks and irregular gaps) with a
    # block of 13 steps, and its even-mix training masks; --impute-only stops
    # after the fill scores.
    $RUN scripts/run_csdi_chronos2_bandit.py \
        --preset electricity_mixed \
        --block-length 13 \
        --observe-length 12 \
        --data "$DATA" \
        --device "$DEVICE" \
        --mask-strategy even_mix \
        --impute-only \
        --unavailable-fill "$FILL" \
        --stride "$STRIDE" \
        --n-samples "$DRAWS" \
        --seed "$SEED" \
        "$@"
}

echo "=== train, then one-shot sampling -> ${output}/one_shot"
runner --output "$output/one_shot" "$@"

echo "=== grouped sampling from the same checkpoint -> ${output}/grouped"
cp "$output/one_shot/csdi.pt" "$output/one_shot/csdi.pt.meta.json" "$output/grouped/"
runner --output "$output/grouped" --sampling-groups "$SAMPLING_GROUPS" \
    --allow-stale-checkpoint "$@"

echo "=== paper metrics and joint checks -> ${output}/comparison.txt"
$RUN scripts/compare_samplers.py "$output/one_shot" "$output/grouped" \
    --dense --paper | tee "$output/comparison.txt"
$RUN scripts/compare_samplers.py "$output/one_shot" "$output/grouped" \
    --dense --paper --json > "$output/comparison.json"
