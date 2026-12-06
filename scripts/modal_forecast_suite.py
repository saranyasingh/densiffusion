"""Run the bandit-vs-even-mix forecast suite (12 jobs) on Modal GPUs.

Jobs (see ``forecast_suite.py``), seeds 0-5 for each of two arms on the
``electricity_mixed`` preset:

- ``bandit_forecast``: bandit with the forecast-only reward
  (``--mask-strategy bandit --reward-mode forecast_loss``)
- ``csdi_even_mix``: no bandit, even mix over the same mask-family menu
  (``--mask-strategy even_mix``)

Each job reports base CRPS and Chronos-2 forecast MAE. One GPU container is
launched per job; all 12 run in parallel and persist to a Modal Volume.

One-time setup (the local env only needs the ``modal`` client):

    uv run --with modal modal setup

Run everything, wait for it, download results, and write the analysis:

    uv run --with modal modal run scripts/modal_forecast_suite.py

Fire-and-forget (safe to close the laptop), then fetch + analyze later:

    uv run --with modal modal run --detach scripts/modal_forecast_suite.py \\
        --run-name forecast_suite_v1
    uv run --with modal modal run scripts/modal_forecast_suite.py::collect \\
        --run-name forecast_suite_v1

Cheap end-to-end smoke test (tiny model, ~minutes) before the real run:

    uv run --with modal modal run scripts/modal_forecast_suite.py \\
        --run-name smoke --seeds 0 --quick

Options: ``--seeds 0-5`` (also ``0,2,4``),
``--arms bandit_forecast,csdi_even_mix,csdi_uniform``, ``--force`` (recompute
jobs already stored on the Volume), ``--out-dir``, ``--no-analyze``,
``--allow-dirty``. GPU type: ``DENSIFFUSION_MODAL_GPU`` (default ``A100``).

The image mounts the *working tree* (``src/``, ``scripts/``,
``data/electricity.npz``), so uncommitted changes would be what runs. Launching
from a dirty tree is therefore refused unless ``--allow-dirty``; the git commit
and dirty flag are recorded in ``manifest.json`` next to the local results.
Runs are resumable: a finished job is skipped (only if it was produced by the
same commit; otherwise the launch fails and asks for a new ``--run-name`` or
``--force``), and a rerun of an interrupted job reuses its saved CSDI checkpoint
only if the runner's settings-and-code fingerprint still matches.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root/densiffusion"
RESULTS_DIR = "/results"
VOLUME_NAME = "densiffusion-forecast-suite"
GPU = os.environ.get("DENSIFFUSION_MODAL_GPU", "A100")
JOB_TIMEOUT_SEC = 6 * 3600
# Files worth downloading per run (imputed.npz / checkpoints stay on the Volume).
FETCH = ("results.json", "training.log", "bandit.png")

# ``forecast_suite`` lives next to this file locally and under REMOTE_ROOT/scripts
# inside the container.
for _path in (Path(__file__).resolve().parent, Path(REMOTE_ROOT) / "scripts"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from forecast_suite import (  # noqa: E402
    ARMS,
    DATA,
    RUNNER,
    SEEDS,
    Job,
    build_jobs,
    parse_seeds,
)

app = modal.App("densiffusion-forecast-suite")
results_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Versions mirror uv.lock (extras: research + chronos). Chronos-2 weights are
# baked into the image so 12 parallel jobs never hit the Hub.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy==2.5.3",
        "scipy==1.18.1",
        "pandas==2.3.3",
        "torch==2.14.1",
        "transformers==4.57.6",
        "accelerate==1.16.0",
        "peft==0.21.3",
        "chronos-forecasting==2.3.2",
        "matplotlib==3.11.2",
    )
    .env({"HF_HOME": "/opt/hf", "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
    .run_commands(
        'python -c "from huggingface_hub import snapshot_download as d; '
        "[d(r) for r in ('amazon/chronos-2', 'autogluon/chronos-2-small')]\""
    )
    .add_local_dir(REPO / "src", f"{REMOTE_ROOT}/src", ignore=["**/__pycache__"])
    .add_local_dir(
        REPO / "scripts", f"{REMOTE_ROOT}/scripts", ignore=["**/__pycache__"]
    )
    .add_local_file(REPO / DATA, f"{REMOTE_ROOT}/{DATA}")
)


def _tail(path: Path, lines: int = 60) -> str:
    if not path.is_file():
        return "<no training.log>"
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


@app.function(
    image=image,
    gpu=GPU,
    cpu=4,
    memory=32 * 1024,
    timeout=JOB_TIMEOUT_SEC,
    volumes={RESULTS_DIR: results_volume},
    retries=modal.Retries(max_retries=1, initial_delay=15.0),
)
def run_job(spec: dict) -> dict:
    """Train + evaluate one (arm, seed) cell and persist it to the Volume."""
    job = Job(spec["arm"], int(spec["seed"]))
    out = Path(RESULTS_DIR) / spec["run_name"] / job.run_id
    results_path = out / "results.json"

    results_volume.reload()
    if results_path.is_file() and not spec["force"]:
        cached = json.loads(results_path.read_text())
        cached_commit = (cached.get("checkpoint") or {}).get("git_commit")
        if cached_commit != spec.get("git_commit"):
            raise RuntimeError(
                f"[{job.run_id}] volume already holds results from commit "
                f"{cached_commit}, but this launch is commit {spec.get('git_commit')}. "
                "Use a new --run-name, or --force to recompute."
            )
        print(f"[{job.run_id}] cached on volume, skipping")
        return {
            "run_id": job.run_id,
            "cached": True,
            "results": json.loads(results_path.read_text()),
            "log_tail": _tail(out / "training.log"),
        }

    out.mkdir(parents=True, exist_ok=True)
    argv = job.argv(out, device="cuda", quick=bool(spec["quick"]))
    cmd = [sys.executable, "-u", f"{REMOTE_ROOT}/{RUNNER}", *argv]
    print(f"[{job.run_id}] {' '.join(cmd)}", flush=True)
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=REMOTE_ROOT,
            env={
                **os.environ,
                "PYTHONPATH": f"{REMOTE_ROOT}/src",
                # No .git inside the container; the runner records this instead.
                "DENSIFFUSION_GIT_COMMIT": str(spec.get("git_commit") or ""),
            },
        )
    finally:
        # Persist logs / checkpoints even on failure so a retry can resume.
        results_volume.commit()
    if proc.returncode != 0 or not results_path.is_file():
        raise RuntimeError(
            f"[{job.run_id}] runner exited {proc.returncode}\n"
            f"{_tail(out / 'training.log')}"
        )
    return {
        "run_id": job.run_id,
        "cached": False,
        "wall_sec": time.time() - started,
        "results": json.loads(results_path.read_text()),
        "log_tail": _tail(out / "training.log"),
    }


def _git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _save_run(root: Path, run_id: str, files: dict[str, bytes]) -> None:
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (run_dir / name).write_bytes(data)


def _analyze(root: Path) -> None:
    try:
        from analyze_forecast_suite import analyze

        analyze(root, root / "analysis")
    except Exception as exc:  # results are saved; analysis can be rerun by hand
        print(
            f"analysis skipped ({type(exc).__name__}: {exc}); rerun with\n"
            f"  uv run --extra research python scripts/analyze_forecast_suite.py {root}"
        )


@app.local_entrypoint()
def main(
    run_name: str = "forecast_suite",
    seeds: str = ",".join(map(str, SEEDS)),
    arms: str = ",".join(ARMS),
    quick: bool = False,
    force: bool = False,
    out_dir: str = "outputs/modal_suite",
    analyze: bool = True,
    allow_dirty: bool = False,
):
    """Launch every (arm, seed) job in parallel, download results, analyze."""
    git_state = _git_state()
    # The working tree is what runs, so uncommitted edits would make the results
    # unreproducible from the recorded commit.
    if git_state["dirty"] and not allow_dirty:
        raise SystemExit(
            "Working tree has uncommitted changes, and they are what would run. "
            "Commit them first, or pass --allow-dirty (recorded in manifest.json)."
        )
    jobs = build_jobs(
        parse_seeds(seeds), [a.strip() for a in arms.split(",") if a.strip()]
    )
    root = REPO / out_dir / run_name
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_name": run_name,
        "volume": VOLUME_NAME,
        "gpu": GPU,
        "quick": quick,
        "launched_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state,
        "allow_dirty": allow_dirty,
        "jobs": [job.run_id for job in jobs],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Launching {len(jobs)} jobs on {GPU} -> volume {VOLUME_NAME}:/{run_name}")

    calls = {
        job.run_id: run_job.spawn(
            {
                "arm": job.arm,
                "seed": job.seed,
                "run_name": run_name,
                "quick": quick,
                "force": force,
                "git_commit": git_state["commit"],
            }
        )
        for job in jobs
    }

    failed: dict[str, str] = {}
    for run_id, call in calls.items():
        try:
            out = call.get()
        except Exception as exc:  # keep collecting the other jobs
            failed[run_id] = f"{type(exc).__name__}: {exc}"
            print(f"FAILED {run_id}: {failed[run_id].splitlines()[0]}")
            continue
        _save_run(
            root,
            run_id,
            {
                "results.json": json.dumps(out["results"], indent=2).encode(),
                "training.log": out["log_tail"].encode(),
            },
        )
        tag = "cached" if out["cached"] else f"{out['wall_sec'] / 60:.1f} min"
        print(f"done   {run_id} ({tag})")

    if failed:
        (root / "failures.json").write_text(json.dumps(failed, indent=2))
        print(f"{len(failed)}/{len(jobs)} jobs failed; see {root / 'failures.json'}")
    print(f"Results in {root}")
    print("(training.log here is only the tail; run ::collect for full logs and plots)")
    if analyze and len(failed) < len(jobs):
        _analyze(root)
    if failed:
        raise SystemExit(1)


@app.local_entrypoint()
def collect(
    run_name: str = "forecast_suite",
    out_dir: str = "outputs/modal_suite",
    analyze: bool = True,
):
    """Download finished runs (results, full logs, bandit plots) from the Volume."""
    root = REPO / out_dir / run_name
    vol = modal.Volume.from_name(VOLUME_NAME)
    entries = vol.listdir(f"/{run_name}")
    run_ids = sorted(Path(e.path).name for e in entries if "_seed" in Path(e.path).name)
    if not run_ids:
        raise SystemExit(f"nothing under {VOLUME_NAME}:/{run_name} (yet?)")
    got = 0
    for run_id in run_ids:
        present = {Path(e.path).name for e in vol.listdir(f"/{run_name}/{run_id}")}
        if "results.json" not in present:
            print(f"pending {run_id} (no results.json yet)")
            continue
        files = {
            name: b"".join(vol.read_file(f"/{run_name}/{run_id}/{name}"))
            for name in FETCH
            if name in present
        }
        _save_run(root, run_id, files)
        got += 1
        print(f"fetched {run_id}")
    print(f"{got}/{len(run_ids)} runs in {root}")
    if analyze and got:
        _analyze(root)
