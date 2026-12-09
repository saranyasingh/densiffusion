"""AQI-36 with a CSDI-size model on a Modal GPU: one-shot against grouped sampling.

The suite's small model (docs/grouped_suite.md) is weak on AQI-36. This is the
same test with the model and training of the CSDI paper (its appendix E.2):
64 wide, 4 layers, 8 heads, 50 diffusion steps, batch 16, 200 epochs, which
is about 70,000 training steps here. Everything else is the suite's `aqi36`: CSDI's
test cells and test months, even mix over five arms, noise fill, 3 groups,
mask seed 0, and the same three samplers and tables.

    uv run --with modal modal run --env Densiffusion \\
        scripts/modal_aqi36_csdi_size.py

One GPU container per seed (0, 1, 2). Results go to the Volume
``densiffusion-grouped-suite`` and are copied to
``outputs/aqi36_csdi_size/``; ``summary.md`` there has the suite's tables.

Options: ``--seeds 0`` (a subset of 0,1,2); ``--draws 100`` (default 4, as in
the suite; CSDI uses 100); ``--smoke`` (200 training steps, 4 windows, a few
minutes, numbers mean nothing); ``--allow-dirty``.

This is not a suite result: it has its own settings and its own output
folder, and the suite's numbers for ``aqi36`` stay as they are.

Course rules: the Function sets ``max_containers`` and a timeout; the GPU is
an L4 (``DENSIFFUSION_MODAL_GPU`` to change it; anything bigger needs a line
on Ed first).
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
NAME = "aqi36_csdi_size"
SEEDS = (0, 1, 2)

# The suite's aqi36 test, with the size and training length of the paper.
# 200 epochs of the 5,656 training windows at batch 16 are 70,700 steps.
ARGUMENTS = (
    "--n-channels 36 --file-test-cells --train-on-recorded "
    "--test-months 3,6,9,12 --window 36 --period 36 --stride 1 --eval-stride 36 "
    "--arch csdi --diffusion-steps 50 --beta-start 0.0001 --beta-end 0.5 "
    "--schedule quadratic --hidden 64 --layers 4 --heads 8 "
    "--policy even_mix --menu family --fill noise --batch-size 16 --lr 0.001 "
    "--groups 3 --group-mode runs --joint --no-proxy --mask-seed 0 --threads 4 "
    "--device cuda"
).split()
STEPS = 70000
SMOKE = ("--steps", "200", "--eval-max-windows", "4")

app = modal.App("densiffusion-aqi36-csdi-size")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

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


def _python(*arguments: str, commit: str) -> None:
    command = [sys.executable, "-u", *arguments]
    print(" ".join(command), flush=True)
    subprocess.run(
        command,
        check=True,
        cwd=REMOTE_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": f"{REMOTE_ROOT}/src",
            "DENSIFFUSION_GIT_COMMIT": commit,
        },
    )


def _folder(smoke: bool, draws: int) -> Path:
    name = f"{NAME}_smoke" if smoke else NAME
    return Path(VOLUME_DIR) / "outputs" / (name if draws == 4 else f"{name}_d{draws}")


@app.function(
    image=image,
    gpu=GPU,
    cpu=4,
    memory=32 * 1024,
    timeout=JOB_TIMEOUT_SEC,
    max_containers=3,
    volumes={VOLUME_DIR: volume},
)
def run_seed(seed: int, draws: int, smoke: bool, commit: str) -> dict:
    """Train and score one seed on the GPU; return its small files."""
    volume.reload()
    data = Path(VOLUME_DIR) / "data" / "aqi36.npz"
    if not data.exists():
        data.parent.mkdir(parents=True, exist_ok=True)
        _python(
            f"{REMOTE_ROOT}/scripts/prepare_aqi36.py",
            "--output",
            str(data),
            "--cache",
            str(data.parent / "raw" / "STMVL-Release.zip"),
            commit=commit,
        )
    out = _folder(smoke, draws)
    out.mkdir(parents=True, exist_ok=True)
    result = out / f"seed{seed}.json"
    if not result.exists():
        steps = SMOKE if smoke else ("--steps", str(STEPS))
        try:
            _python(
                f"{REMOTE_ROOT}/scripts/run_mask_design_lab.py",
                "--data",
                str(data),
                *ARGUMENTS,
                *steps,
                "--n-samples",
                str(draws),
                "--seed",
                str(seed),
                "--save-model",
                str(out / f"seed{seed}.pt"),
                "--save-draws",
                str(out / f"seed{seed}_draws.npz"),
                "--out",
                str(result),
                commit=commit,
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
    seeds: str = "0,1,2",
    draws: int = 4,
    smoke: bool = False,
    allow_dirty: bool = False,
    out_dir: str = "outputs",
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
    if not set(chosen) <= set(SEEDS):
        raise SystemExit(f"--seeds takes a subset of {SEEDS}")
    if GPU.upper() != "L4":
        print(f"NOTE: GPU is {GPU}, not L4. Course rule: one line on Ed first.")
    calls = {seed: run_seed.spawn(seed, draws, smoke, commit) for seed in chosen}
    root = REPO / out_dir / _folder(smoke, draws).name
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
                "commit": commit,
                "gpu": GPU,
                "draws": draws,
                "smoke": smoke,
                "steps": SMOKE[1] if smoke else STEPS,
                "arguments": list(ARGUMENTS),
            },
            indent=1,
        )
    )
    # The suite's own summary tables, on the files copied here.
    sys.path.insert(0, str(REPO / "scripts"))
    import run_grouped_suite as suite

    suite.summarise_folder(
        root,
        title=f"aqi36, CSDI-size model{' (SMOKE TEST, not a result)' if smoke else ''}",
        what="AQI-36 with CSDI's test cells and months; 64 wide, 4 layers, "
        f"8 heads; {SMOKE[1] if smoke else f'{STEPS:,}'} training steps",
        scored="test",
    )
