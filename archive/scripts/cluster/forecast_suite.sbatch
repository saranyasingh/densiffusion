#!/bin/bash
# Slurm translation of scripts/modal_forecast_suite.py (the 12-job forecast suite).
#
# Same experiment, same logic, no new behavior: this file only replaces Modal's
# plumbing with Slurm's. Everything that defines *what runs* is imported from
# scripts/forecast_suite.py (job matrix, per-arm flags, argv) rather than
# re-implemented, so it cannot drift from the Modal version.
#
#   Modal                                   ->  here
#   -----                                       ----
#   build_jobs(parse_seeds(seeds), arms)    ->  same call; array task i runs jobs[i]
#                                               (seed-major: 0,1 = seed 0; 2,3 = seed 1 ...)
#   run_job.spawn(...) per job              ->  one array task per job
#   max_containers=4                        ->  --array=0-11%4
#   cpu=4, memory=32 GiB                    ->  --cpus-per-task=4, --mem=32G
#   gpu="L4"                                ->  --gres=gpu:1 (cluster GPU; L4 not available)
#   timeout=90 min per attempt              ->  `timeout` per attempt; --time covers 2 attempts
#   retries=Retries(max_retries=1, 15 s)    ->  one retry after 15 s
#   volume /results/<run>/<run_id>          ->  $OUTPUT_ROOT/<run>/<run_id> (shared filesystem)
#   dirty working tree refused              ->  same check (ALLOW_DIRTY=1 = --allow-dirty)
#   cached-job skip / commit-mismatch error ->  same check (FORCE=1 = --force)
#   image env (PYTHONUNBUFFERED, MPLBACKEND)->  exported below
#   main()'s failures.json + analyze        ->  scripts/cluster/forecast_suite_analyze.sbatch
#
# One-time setup on a login node (needs internet; compute nodes run offline):
#   uv sync --extra research --extra chronos
#   mkdir -p logs
#   # Chronos-2 weights must be in the HF cache (Modal bakes them into the image):
#   uv run python -c "from huggingface_hub import snapshot_download as d; \
#       [d(r) for r in ('amazon/chronos-2', 'autogluon/chronos-2-small')]"
#
# Commit first: like Modal, a dirty working tree is refused (the tree is what
# runs). The cluster checkout must also stay put while the array is queued.
#
# Order of runs (mirrors the Modal docstring: smoke, 1-seed pilot, the rest):
#   QUICK=1 RUN_NAME=smoke sbatch --array=0-1 scripts/cluster/forecast_suite.sbatch
#   sbatch --array=0-1 scripts/cluster/forecast_suite.sbatch       # seed 0 pilot
#   sbatch --array=2-11%4 scripts/cluster/forecast_suite.sbatch    # seeds 1-5
#   # or everything at once (default array):
#   sbatch scripts/cluster/forecast_suite.sbatch
#
# Then aggregate failures and run the analysis once the array finishes:
#   sbatch --dependency=afterany:<ARRAY_JOBID> scripts/cluster/forecast_suite_analyze.sbatch
#
# Environment knobs (same meaning as the Modal flags):
#   RUN_NAME      --run-name        (default forecast_suite_v2)
#   SEEDS         --seeds           (default 0-5; also "0,2,4"); must match --array
#   ARMS          --arms            (default bandit_forecast,csdi_even_mix)
#   QUICK=1       --quick
#   FORCE=1       --force
#   ALLOW_DIRTY=1 --allow-dirty
#   OUTPUT_ROOT   --out-dir         (default outputs/modal_suite)
#   DENSIFFUSION_TIMEOUT_MIN        per-attempt limit (default 90; Modal: ..._MODAL_TIMEOUT_MIN)
#
# Results: $OUTPUT_ROOT/<run_name>/<arm>_seed<k>/{results.json,training.log,...}

#SBATCH --job-name=forecast-suite
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:05:00
#SBATCH --array=0-11%4
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

TASK_ID="${ARRAY_TASK_ID:-${SLURM_ARRAY_TASK_ID:-0}}"
RUN_NAME="${RUN_NAME:-forecast_suite_v2}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/modal_suite}"
SEEDS="${SEEDS:-}"
ARMS="${ARMS:-}"
QUICK="${QUICK:-0}"
FORCE="${FORCE:-0}"
ALLOW_DIRTY="${ALLOW_DIRTY:-0}"
TIMEOUT_MIN="${DENSIFFUSION_TIMEOUT_MIN:-90}"
MAX_RETRIES=1       # modal.Retries(max_retries=1, initial_delay=15.0)
RETRY_DELAY_SEC=15
export TASK_ID RUN_NAME OUTPUT_ROOT SEEDS ARMS QUICK FORCE ALLOW_DIRTY TIMEOUT_MIN

# Image env from modal_forecast_suite.py (HF_HOME is left to the cluster cache).
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export UV_OFFLINE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID:-local}"
export C_INCLUDE_PATH="/n/sw/Miniforge3-25.3.1-0.el9/include/python3.12:${C_INCLUDE_PATH:-}"
nvidia-smi || true

mkdir -p logs "$OUTPUT_ROOT"

# --- main(): _git_state(), refuse a dirty working tree unless --allow-dirty ---
GIT_COMMIT="$(git rev-parse HEAD 2>/dev/null || true)"
GIT_DIRTY=""
if [[ -n "$GIT_COMMIT" && -n "$(git status --porcelain)" ]]; then
    GIT_DIRTY=1
fi
export GIT_COMMIT GIT_DIRTY
if [[ -n "$GIT_DIRTY" && "$ALLOW_DIRTY" != "1" ]]; then
    echo "Working tree has uncommitted changes, and they are what would run." \
        "Commit them first, or pass ALLOW_DIRTY=1 (recorded in manifest.json)." >&2
    exit 1
fi

# --- main(): build_jobs(...), manifest.json, then pick this task's job; the
#     argv is Job.argv(out, device="cuda", quick=...) exactly as run_job builds it.
PLAN="$(uv run --no-sync python - <<'PY'
import json
import os
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, "scripts")
from forecast_suite import ARMS, SEEDS, build_jobs, parse_seeds

seeds = os.environ["SEEDS"] or ",".join(map(str, SEEDS))
arms = os.environ["ARMS"] or ",".join(ARMS)
jobs = build_jobs(parse_seeds(seeds), [a.strip() for a in arms.split(",") if a.strip()])
task_id = int(os.environ["TASK_ID"])
if not 0 <= task_id < len(jobs):
    sys.exit(f"array task {task_id} has no job: this suite has {len(jobs)} jobs (0-{len(jobs) - 1})")
job = jobs[task_id]

root = Path(os.environ["OUTPUT_ROOT"]) / os.environ["RUN_NAME"]
root.mkdir(parents=True, exist_ok=True)
manifest = {
    "run_name": os.environ["RUN_NAME"],
    "output_root": os.environ["OUTPUT_ROOT"],
    "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
    "max_containers": 4,
    "timeout_min": int(os.environ["TIMEOUT_MIN"]),
    "quick": os.environ["QUICK"] == "1",
    "launched_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    "git": {
        "commit": os.environ["GIT_COMMIT"] or None,
        "dirty": (bool(os.environ["GIT_DIRTY"]) if os.environ["GIT_COMMIT"] else None),
    },
    "allow_dirty": os.environ["ALLOW_DIRTY"] == "1",
    "jobs": [j.run_id for j in jobs],
}
try:  # every array task runs this; the first one writes the manifest
    with open(root / "manifest.json", "x") as handle:
        handle.write(json.dumps(manifest, indent=2))
except FileExistsError:
    pass

out = root / job.run_id
argv = job.argv(out, device="cuda", quick=os.environ["QUICK"] == "1")
print(f"RUN_ID={shlex.quote(job.run_id)}")
print(f"OUT={shlex.quote(str(out))}")
print(f"ARGV=({shlex.join(argv)})")
PY
)"
eval "$PLAN"
export RUN_ID OUT

# --- run_job(): failure bookkeeping (main() collected these into failures.json) ---
FAIL_DIR="$OUTPUT_ROOT/$RUN_NAME/failures"
record_failure() {  # $1 = "<ExceptionType>: <message>"
    mkdir -p "$FAIL_DIR"
    printf '%s\n' "$1" > "$FAIL_DIR/$RUN_ID.txt"
    echo "FAILED $RUN_ID: $(printf '%s\n' "$1" | head -n 1)" >&2
}
tail_log() {  # _tail(out / "training.log", 60)
    if [[ -f "$OUT/training.log" ]]; then
        tail -n 60 "$OUT/training.log"
    else
        echo "<no training.log>"
    fi
}

# --- run_job(): reuse a finished job only if it came from the same commit ---
if [[ -f "$OUT/results.json" && "$FORCE" != "1" ]]; then
    if ! CACHE_MSG="$(uv run --no-sync python - 2>&1 <<'PY'
import json
import os
import sys
from pathlib import Path

results = Path(os.environ["OUT"]) / "results.json"
cached = json.loads(results.read_text())
cached_commit = (cached.get("checkpoint") or {}).get("git_commit")
commit = os.environ["GIT_COMMIT"] or None
if cached_commit != commit:
    sys.exit(
        f"[{os.environ['RUN_ID']}] volume already holds results from commit "
        f"{cached_commit}, but this launch is commit {commit}. "
        "Use a new RUN_NAME, or FORCE=1 to recompute."
    )
PY
)"; then
        record_failure "RuntimeError: $CACHE_MSG"
        exit 1
    fi
    echo "[$RUN_ID] cached on volume, skipping"
    echo "done   $RUN_ID (cached)"
    rm -f "$FAIL_DIR/$RUN_ID.txt"
    exit 0
fi

# --- run_job(): run the runner (cmd = python -u RUNNER *argv, cwd = repo root) ---
mkdir -p "$OUT"
echo "[$RUN_ID] python -u scripts/run_csdi_chronos2_bandit.py ${ARGV[*]}"

OK=0
RC=0
for ((ATTEMPT = 0; ATTEMPT <= MAX_RETRIES; ATTEMPT++)); do
    if ((ATTEMPT > 0)); then
        echo "[$RUN_ID] attempt $((ATTEMPT)) failed (exit $RC); retrying in ${RETRY_DELAY_SEC}s"
        sleep "$RETRY_DELAY_SEC"
    fi
    SECONDS=0
    RC=0
    # PYTHONPATH=<repo>/src and DENSIFFUSION_GIT_COMMIT as in run_job's env=;
    # `timeout` is the per-attempt Modal timeout.
    PYTHONPATH="$PWD/src" DENSIFFUSION_GIT_COMMIT="$GIT_COMMIT" \
        timeout --kill-after=60 "$((TIMEOUT_MIN * 60))" \
        uv run --no-sync python -u scripts/run_csdi_chronos2_bandit.py "${ARGV[@]}" || RC=$?
    if [[ "$RC" -eq 0 && -f "$OUT/results.json" ]]; then
        OK=1
        break
    fi
done

if [[ "$OK" -ne 1 ]]; then
    record_failure "RuntimeError: [$RUN_ID] runner exited $RC
$(tail_log)"
    exit 1
fi

rm -f "$FAIL_DIR/$RUN_ID.txt"
echo "done   $RUN_ID ($(awk -v s="$SECONDS" 'BEGIN { printf "%.1f", s / 60 }') min)"
