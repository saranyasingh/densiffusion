"""Run the fixed grouped-sampling suite on Modal (docs/grouped_suite.md).

Give the data set and the model; nothing else changes a result:

    uv run --with modal modal run --env Densiffusion \\
        scripts/modal_grouped_suite.py --dataset traffic --model csdi

Three containers, one per seed (0, 1, 2), each run

    python scripts/run_grouped_suite.py --dataset D --model M --seeds S

which is the command a laptop or the Slurm script runs. The suite is CPU
only: four cores per container, as everywhere else, and no GPU. The data file
is prepared once on the Volume ``densiffusion-grouped-suite``; results are
written there and copied to ``outputs/grouped_suite/<dataset>/<model>/``.

Other options change no result: ``--seeds 0`` (a subset of 0,1,2),
``--smoke`` (a few minutes, numbers mean nothing, written under ``smoke/``),
``--allow-dirty`` (the working tree is what runs, so launching with
uncommitted changes is refused without it). A finished seed is skipped.

Course rules: the Function sets ``max_containers`` and a timeout, and uses no
GPU. One-time setup: ``uv run --with modal modal setup``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root/densiffusion"
VOLUME_DIR = "/suite"
VOLUME_NAME = "densiffusion-grouped-suite"
JOB_TIMEOUT_SEC = int(os.environ.get("DENSIFFUSION_MODAL_TIMEOUT_MIN", "720")) * 60
MAX_CONTAINERS = 9
# Per seed: the scores, the log, the settings stamp. Models and draws stay on
# the Volume (modal volume get densiffusion-grouped-suite ...).
FETCH = ("seed{seed}.json", "seed{seed}.log", "seed{seed}.run.json")

app = modal.App("densiffusion-grouped-suite")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Versions mirror uv.lock (extra: research), as in modal_forecast_suite.py.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.5.3", "scipy==1.18.1", "torch==2.14.1")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO / "src", f"{REMOTE_ROOT}/src", ignore=["**/__pycache__"])
    .add_local_dir(
        REPO / "scripts", f"{REMOTE_ROOT}/scripts", ignore=["**/__pycache__"]
    )
)


def _suite(*arguments: str, commit: str) -> None:
    command = [
        sys.executable,
        "-u",
        f"{REMOTE_ROOT}/scripts/run_grouped_suite.py",
        *arguments,
        "--data-dir",
        f"{VOLUME_DIR}/data",
        "--output",
        f"{VOLUME_DIR}/outputs",
    ]
    print(" ".join(command), flush=True)
    subprocess.run(
        command,
        check=True,
        cwd=REMOTE_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": f"{REMOTE_ROOT}/src",
            # No .git inside the container; the suite records this instead.
            "DENSIFFUSION_GIT_COMMIT": commit,
        },
    )


@app.function(
    image=image, cpu=2, timeout=1800, max_containers=1, volumes={VOLUME_DIR: volume}
)
def prepare(dataset: str, commit: str) -> None:
    """Write the data file to the Volume, once."""
    volume.reload()
    _suite("--dataset", dataset, "--model", "csdi", "--prepare-only", commit=commit)
    volume.commit()


@app.function(
    image=image,
    cpu=4,
    memory=32 * 1024,
    timeout=JOB_TIMEOUT_SEC,
    max_containers=MAX_CONTAINERS,
    volumes={VOLUME_DIR: volume},
)
def run_seed(dataset: str, model: str, seed: int, smoke: bool, commit: str) -> dict:
    """Train and score one seed; return its small files."""
    volume.reload()
    arguments = ["--dataset", dataset, "--model", model, "--seeds", str(seed)]
    try:
        _suite(*arguments, *(["--smoke"] if smoke else []), commit=commit)
    finally:
        volume.commit()
    out = Path(VOLUME_DIR) / "outputs" / ("smoke" if smoke else "") / dataset / model
    files = {}
    for pattern in FETCH:
        path = out / pattern.format(seed=seed)
        if path.is_file():
            files[path.name] = path.read_bytes()
    return files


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
        return {"commit": "unknown", "dirty": None}


@app.local_entrypoint()
def main(
    dataset: str,
    model: str,
    seeds: str = "0,1,2",
    smoke: bool = False,
    allow_dirty: bool = False,
    out_dir: str = "outputs/grouped_suite",
):
    """Run the seeds in parallel, copy the results here, write the summary."""
    git_state = _git_state()
    if git_state["dirty"] and not allow_dirty:
        raise SystemExit(
            "Working tree has uncommitted changes, and they are what would run. "
            "Commit them first, or pass --allow-dirty."
        )
    commit = git_state["commit"] + ("-dirty" if git_state["dirty"] else "")
    chosen = [int(seed) for seed in seeds.split(",")]
    prepare.remote(dataset, commit)
    calls = {
        seed: run_seed.spawn(dataset, model, seed, smoke, commit) for seed in chosen
    }
    root = REPO / out_dir / ("smoke" if smoke else "") / dataset / model
    root.mkdir(parents=True, exist_ok=True)
    failed = {}
    for seed, call in calls.items():
        try:
            files = call.get()
        except Exception as exc:  # keep collecting the other seeds
            failed[seed] = f"{type(exc).__name__}: {exc}"
            print(f"FAILED seed {seed}: {failed[seed].splitlines()[0]}")
            continue
        for name, data in files.items():
            (root / name).write_bytes(data)
        print(f"done   seed {seed}")
    if failed:
        (root / "failures.json").write_text(json.dumps(failed, indent=2))
    # The same summary code as everywhere else, on the files copied here.
    command = [
        sys.executable,
        str(REPO / "scripts" / "run_grouped_suite.py"),
        "--dataset",
        dataset,
        "--model",
        model,
        "--summary-only",
        "--output",
        str(REPO / out_dir),
    ]
    subprocess.run(command + (["--smoke"] if smoke else []), check=False)
