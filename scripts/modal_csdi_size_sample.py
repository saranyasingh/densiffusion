"""Sample again from the checkpoints of a CSDI-size run, with another sampler setting.

scripts/modal_csdi_size.py trains one model per seed and leaves its checkpoint
on the Volume. This script loads those checkpoints (no training) and runs the
same comparison of one-shot against grouped sampling with one setting of the
sampler changed:

    uv run --with modal modal run --env Densiffusion \\
        scripts/modal_csdi_size_sample.py --dataset traffic --variant below30

Variants:

- ``below30``: grouped sampling groups only at the diffusion steps below 30
  (``--group-below 30``), the variant of archive/docs/optimal_masking.md section 2.3
  for noise-fill models. For CSDI and PriSTI, which have 50 diffusion steps.
- ``steps``: the groups are whole time steps (``--group-mode steps``), the
  grouping for values missing at scattered single cells.
- ``steps_below30``: both.
- ``spans``: every stretch of time steps in which some channel is hidden is
  one unit (``--group-mode spans``), so cells hidden at one time step are
  never in different groups.
- ``cells``: every cell gets a group at random (``--group-mode cells``).
- ``draws12``: 12 draws for every sampler instead of 4. One-shot sampling with
  12 draws costs what grouped sampling with 4 draws and 3 groups costs, so
  its one-shot score against the grouped score of the original run is the
  comparison at equal cost.

``--model``, ``--steps`` and ``--fill`` choose the run whose checkpoints are
used, as in scripts/modal_csdi_size.py. Results go to
``outputs/<run folder>_<variant>/`` with the suite's tables. One-shot sampling
of every variant but ``draws12`` uses the noise of the original run, so its
scores repeat that run's.

One GPU container per seed, as in scripts/modal_csdi_size.py (L4,
``max_containers`` and a timeout; course rules as there).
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
GPU = os.environ.get("DENSIFFUSION_MODAL_GPU", "L4")
JOB_TIMEOUT_SEC = int(os.environ.get("DENSIFFUSION_MODAL_TIMEOUT_MIN", "600")) * 60
SEEDS = (0, 1, 2)

# What each variant changes in the lab arguments of the run.
VARIANTS = {
    "below30": {"--group-below": "30"},
    "steps": {"--group-mode": "steps"},
    "steps_below30": {"--group-mode": "steps", "--group-below": "30"},
    "spans": {"--group-mode": "spans"},
    "cells": {"--group-mode": "cells"},
    "draws12": {"--n-samples": "12"},
}
SMOKE = ("--eval-max-windows", "4")

app = modal.App("densiffusion-csdi-size-sample")
volume = modal.Volume.from_name(VOLUME_NAME)

# Versions mirror uv.lock (extra: research), as in modal_grouped_suite.py.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.5.3", "scipy==1.18.1", "torch==2.14.1")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO / "src", f"{REMOTE_ROOT}/src", ignore=["**/__pycache__"])
    .add_local_dir(
        REPO / "scripts", f"{REMOTE_ROOT}/scripts", ignore=["**/__pycache__"]
    )
)


def with_variant(arguments: list, variant: str) -> list:
    """The run's lab arguments with the variant's values put in."""
    out = list(arguments)
    for flag, value in VARIANTS[variant].items():
        if flag in out:
            out[out.index(flag) + 1] = value
        else:
            out += [flag, value]
    return out


@app.function(
    image=image,
    gpu=GPU,
    cpu=4,
    memory=32 * 1024,
    timeout=JOB_TIMEOUT_SEC,
    max_containers=3,
    volumes={VOLUME_DIR: volume},
)
def sample_seed(job: dict, seed: int) -> dict:
    """Load one seed's checkpoint, sample and score; return the small file."""
    volume.reload()
    data = Path(VOLUME_DIR) / "data" / job["file"]
    model = Path(VOLUME_DIR) / "outputs" / job["source"] / f"seed{seed}.pt"
    for needed in (data, model):
        if not needed.exists():
            raise FileNotFoundError(f"{needed} is not on the Volume")
    out = Path(VOLUME_DIR) / "outputs" / job["name"]
    out.mkdir(parents=True, exist_ok=True)
    result = out / f"seed{seed}.json"
    if not result.exists():
        command = [
            sys.executable,
            "-u",
            f"{REMOTE_ROOT}/scripts/run_imputation.py",
            "--data",
            str(data),
            *job["arguments"],
            "--seed",
            str(seed),
            "--load-model",
            str(model),
            "--out",
            str(result),
        ]
        print(" ".join(command), flush=True)
        try:
            subprocess.run(
                command,
                check=True,
                cwd=REMOTE_ROOT,
                env={
                    **os.environ,
                    "PYTHONPATH": f"{REMOTE_ROOT}/src",
                    "DENSIFFUSION_GIT_COMMIT": job["commit"],
                },
            )
        finally:
            volume.commit()
    return {result.name: result.read_bytes()}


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
    variant: str,
    model: str = "csdi",
    steps: int = 0,
    fill: str = "noise",
    seeds: str = "0,1,2",
    smoke: bool = False,
    allow_dirty: bool = False,
    out_dir: str = "outputs",
):
    """Sample every seed in parallel, copy the results here, write the summary."""
    sys.path.insert(0, str(REPO / "scripts"))
    import modal_csdi_size as size
    import run_grouped_suite as suite

    if variant not in VARIANTS:
        raise SystemExit(f"--variant takes one of {', '.join(VARIANTS)}")
    if model not in size.MODELS:
        raise SystemExit(f"--model takes one of {', '.join(size.MODELS)}")
    if dataset not in (*size.STEPS, "aqi36"):
        raise SystemExit(f"--dataset takes one of {', '.join(size.STEPS)}, aqi36")
    if "below30" in variant and model == "sssd":
        raise SystemExit("below30 is for the 50 diffusion steps of CSDI and PriSTI")
    git_state = _git_state()
    if git_state["dirty"] and not allow_dirty:
        raise SystemExit(
            "Working tree has uncommitted changes, and they are what would run. "
            "Commit them first, or pass --allow-dirty."
        )
    commit = git_state["commit"] + ("-dirty" if git_state["dirty"] else "")
    chosen = [int(seed) for seed in seeds.split(",")]
    if not set(chosen) <= set(SEEDS):
        raise SystemExit(f"--seeds takes a subset of {SEEDS}")
    spec = suite.DATASETS[dataset]
    source = size._name(dataset, False, 4, model, steps, fill)
    trained = size.job_arguments(dataset, model, 4, False, suite, steps, fill)
    arguments = with_variant(trained, variant) + list(SMOKE if smoke else ())
    job = {
        "name": f"{source}_{variant}" + ("_smoke" if smoke else ""),
        "source": source,
        "file": spec["file"],
        "arguments": arguments,
        "commit": commit,
    }
    calls = {seed: sample_seed.spawn(job, seed) for seed in chosen}
    root = REPO / out_dir / job["name"]
    root.mkdir(parents=True, exist_ok=True)
    for seed, call in calls.items():
        try:
            files = call.get()
        except Exception as exc:  # keep collecting the other seeds
            print(f"FAILED seed {seed}: {type(exc).__name__}: {exc}")
            continue
        for name, data in files.items():
            (root / name).write_bytes(data)
        print(f"done   seed {seed}")
    (root / "run.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "model": model,
                "checkpoints": source,
                "variant": variant,
                "changed": VARIANTS[variant],
                "commit": commit,
                "gpu": GPU,
                "smoke": smoke,
                "arguments": arguments,
            },
            indent=1,
        )
    )
    changed = ", ".join(f"{flag} {value}" for flag, value in VARIANTS[variant].items())
    suite.summarise_folder(
        root,
        title=f"{dataset}, {size.LABEL[model]}CSDI-size model, {variant}"
        + (" (SMOKE TEST, not a result)" if smoke else ""),
        what=f"{spec['what']}; the checkpoints of `{source}`, sampled with {changed}",
        scored=spec["scored"],
    )
