#!/bin/bash
# Second half of scripts/modal_forecast_suite.py::main(): after all jobs finish,
# collect failures into failures.json, run the analysis, and exit non-zero if any
# job failed. Pairs with scripts/cluster/forecast_suite.sbatch (the 12 jobs).
#
#   JID=$(sbatch --parsable scripts/cluster/forecast_suite.sbatch)
#   sbatch --dependency=afterany:$JID scripts/cluster/forecast_suite_analyze.sbatch
#
# Same RUN_NAME / OUTPUT_ROOT as the array. Needs no GPU. No partition is set, so
# the cluster default is used; pass --partition=<cpu partition> if that is not
# what you want. It is also fine to run directly on a login node:
#   bash scripts/cluster/forecast_suite_analyze.sbatch
#
# Output: $OUTPUT_ROOT/<run_name>/analysis/ (report.md, figures, ...)

#SBATCH --job-name=forecast-suite-analyze
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=kempner_undergrads

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

export RUN_NAME="${RUN_NAME:-forecast_suite_v2}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/modal_suite}"
export ANALYZE="${ANALYZE:-1}"   # --no-analyze is ANALYZE=0
export UV_OFFLINE=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID:-local}"

mkdir -p logs

uv run --no-sync python - <<'PY'
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "scripts")

root = Path(os.environ["OUTPUT_ROOT"]) / os.environ["RUN_NAME"]
jobs = json.loads((root / "manifest.json").read_text())["jobs"]


def _analyze(root: Path) -> None:
    try:
        from analyze_forecast_suite import analyze

        analyze(root, root / "analysis")
    except Exception as exc:  # results are saved; analysis can be rerun by hand
        print(
            f"analysis skipped ({type(exc).__name__}: {exc}); rerun with\n"
            f"  uv run --extra research python scripts/analyze_forecast_suite.py {root}"
        )


# Each failed array task left "<ExceptionType>: <message>" in failures/<run_id>.txt.
failed = {
    path.stem: path.read_text().strip()
    for path in sorted((root / "failures").glob("*.txt"))
    if path.stem in jobs
}
if failed:
    (root / "failures.json").write_text(json.dumps(failed, indent=2))
    print(f"{len(failed)}/{len(jobs)} jobs failed; see {root / 'failures.json'}")
print(f"Results in {root}")
if os.environ["ANALYZE"] == "1" and len(failed) < len(jobs):
    _analyze(root)
if failed:
    raise SystemExit(1)
PY
