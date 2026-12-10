"""A suite data set with a CSDI-size model on a Modal GPU: one-shot against grouped.

scripts/modal_aqi36_csdi_size.py runs AQI-36 with the model and training of the
CSDI paper (its appendix E.2). This is the same run for the other five data
sets of the suite, so that all six have a result with that model:

    uv run --with modal modal run --env Densiffusion \\
        scripts/modal_csdi_size.py --dataset traffic

``--model pristi`` or ``--model sssd`` runs the same comparison with that model
(default ``csdi``). The noise schedule is the suite's for the model
(``run_grouped_suite.MODELS``); size, training rule and everything else are
the same as for CSDI. For SSSD the steps are never below the suite's 10,000.
PriSTI and SSSD also take ``--dataset aqi36`` (70,000 steps); for CSDI that
data set keeps its own script. Results of these two models go to
``outputs/<dataset>_<model>_csdi_size/``.

The model and training are those of the AQI-36 run: 64 wide, 4 layers, 8
heads, 50 diffusion steps, batch 16, and 200 epochs of the data set's training
windows (``STEPS`` below, rounded down to a thousand as 70,000 is for AQI-36).
Everything else is the suite's setup for that data set
(``run_grouped_suite.DATASETS``): its data, mask, windows and split, even mix
over five arms, noise fill, 3 groups, mask seed 0, and the same three samplers
and tables.

One GPU container per seed (0, 1, 2). Results go to the Volume
``densiffusion-grouped-suite`` and are copied to
``outputs/<dataset>_csdi_size/``; ``summary.md`` there has the suite's tables.

Options: ``--seeds 0`` (a subset of 0,1,2); ``--draws 100`` (default 4, as in
the suite; CSDI uses 100); ``--smoke`` (200 training steps, 4 windows, a few
minutes, numbers mean nothing); ``--allow-dirty``; ``--out-dir``.

``--steps 2000`` trains for that many steps instead of 200 epochs and writes
to a folder ending in ``_s2000``: the CSDI-size model at the suite's training
length, to separate the size of the model from the length of its training.
With ``--steps``, ``aqi36`` is a data set for CSDI here too.

``--fill zeros`` trains and samples with a zero at the cells that have no
value, instead of noise, and writes to a folder ending in ``_zeros``. With
it, ``aqi36`` is a data set for CSDI here too (70,000 steps).

The data sets with the block-missing mask (``metr_la_block``,
``pems_bay_block``, ``intel_lab_block``, ``aqi36_block``; see
``run_grouped_suite.DATASETS``) take the arguments of scripts/run_csdi_size.py
word for word, with the lab counting the 200 epochs (``--epochs 200``).
Their data file has to be on the Volume under ``data/`` first.

These are not suite results: they have their own settings and their own
output folders, and the suite's numbers stay as they are.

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
SEEDS = (0, 1, 2)

# Size and training of scripts/modal_aqi36_csdi_size.py, word for word. The
# model's own arguments (--arch and its noise schedule) come before these,
# from run_grouped_suite.MODELS.
MODELS = ("csdi", "pristi", "sssd")
LABEL = {"csdi": "", "pristi": "PriSTI, ", "sssd": "SSSD, "}  # in the title
SIZE = (
    "--hidden 64 --layers 4 --heads 8 "
    "--policy even_mix --menu family --fill noise --batch-size 16 --lr 0.001 "
    "--groups 3 --group-mode runs --joint --no-proxy --mask-seed 0 --threads 4 "
    "--device cuda"
).split()

# 200 epochs at batch 16, rounded down to a thousand. Training windows, as
# the lab builds them from the suite's arguments: electricity_mixed 765,
# electricity 4,128, traffic 2,846, physionet 2,798, beijing_air 1,020
# (and aqi36 5,656, which gives the 70,000 of its own script).
STEPS = {
    "electricity_mixed": 9000,
    "electricity": 51000,
    "traffic": 35000,
    "physionet": 34000,
    "beijing_air": 12000,
}
AQI36_STEPS = 70000  # as in scripts/modal_aqi36_csdi_size.py
EPOCHS = 200  # for a data set without a number above: the lab counts the steps
SMOKE = ("--steps", "200", "--eval-max-windows", "4")

app = modal.App("densiffusion-csdi-size")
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


def _name(
    dataset: str,
    smoke: bool,
    draws: int,
    model: str = "csdi",
    steps: int = 0,
    fill: str = "noise",
) -> str:
    middle = "" if model == "csdi" else f"_{model}"
    name = f"{dataset}{middle}_csdi_size" + (f"_s{steps}" if steps else "")
    name += "" if fill == "noise" else f"_{fill}"
    name += "_smoke" if smoke else ""
    return name if draws == 4 else f"{name}_d{draws}"


def training_steps(dataset: str, model: str, suite, given: int = 0) -> int:
    """200 epochs at batch 16, and never fewer steps than the suite's.

    ``given`` (``--steps``) replaces both.
    """
    if given:
        return given
    if dataset != "aqi36" and dataset not in STEPS:
        return 0  # counted by the lab from --epochs
    steps = AQI36_STEPS if dataset == "aqi36" else STEPS[dataset]
    own = suite.MODELS[model]
    return max(steps, int(own[own.index("--steps") + 1]))


def job_arguments(
    dataset: str,
    model: str,
    draws: int,
    smoke: bool,
    suite,
    given: int = 0,
    fill: str = "noise",
) -> list:
    """The lab arguments of one job: data set, model, size, steps, draws."""
    own = list(suite.MODELS[model])
    at = own.index("--steps")
    least = own[at + 1]  # the suite's training length for this model
    del own[at : at + 2]  # and it is replaced below
    trained = training_steps(dataset, model, suite, given)
    if smoke:
        steps = SMOKE
    elif trained:
        steps = ("--steps", str(trained))
    else:  # as scripts/run_csdi_size.py does
        steps = ("--epochs", str(EPOCHS), "--min-steps", least)
    spec = suite.DATASETS[dataset]
    size = list(SIZE)
    size[size.index("--fill") + 1] = fill
    return [*spec["lab"].split(), *own, *size, *steps, "--n-samples", str(draws)]


@app.function(
    image=image,
    gpu=GPU,
    cpu=4,
    memory=32 * 1024,
    timeout=JOB_TIMEOUT_SEC,
    max_containers=3,
    volumes={VOLUME_DIR: volume},
)
def run_seed(job: dict, seed: int) -> dict:
    """Train and score one seed on the GPU; return its small files."""
    volume.reload()
    data = Path(VOLUME_DIR) / "data" / job["file"]
    if not data.exists():
        data.parent.mkdir(parents=True, exist_ok=True)
        script, *extra = job["prepare"]
        _python(
            f"{REMOTE_ROOT}/scripts/{script}",
            *extra,
            "--output",
            str(data),
            commit=job["commit"],
        )
        volume.commit()
    out = Path(VOLUME_DIR) / "outputs" / job["name"]
    out.mkdir(parents=True, exist_ok=True)
    result = out / f"seed{seed}.json"
    weights = out / f"seed{seed}.pt"
    if not result.exists():
        # A seed whose model is already trained (the container was stopped
        # while sampling) is sampled from that model and not trained again.
        trained = weights.exists()
        try:
            _python(
                f"{REMOTE_ROOT}/scripts/run_mask_design_lab.py",
                "--data",
                str(data),
                *job["arguments"],
                "--seed",
                str(seed),
                "--load-model" if trained else "--save-model",
                str(weights),
                "--save-draws",
                str(out / f"seed{seed}_draws.npz"),
                "--out",
                str(result),
                commit=job["commit"],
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
    model: str = "csdi",
    seeds: str = "0,1,2",
    draws: int = 4,
    steps: int = 0,
    fill: str = "noise",
    smoke: bool = False,
    allow_dirty: bool = False,
    out_dir: str = "outputs",
):
    """Run the seeds in parallel, copy the results here, write the summary."""
    sys.path.insert(0, str(REPO / "scripts"))
    import run_grouped_suite as suite

    if fill not in ("noise", "zeros"):
        raise SystemExit("--fill takes noise or zeros")
    if model not in MODELS:
        raise SystemExit(f"--model takes one of {', '.join(MODELS)}")
    if dataset == "aqi36" and model == "csdi" and not steps and fill == "noise":
        raise SystemExit("aqi36 has its own script: scripts/modal_aqi36_csdi_size.py")
    blocks = [name for name in suite.DATASETS if name.endswith("_block")]
    if dataset not in (*STEPS, "aqi36", *blocks):
        raise SystemExit(
            f"--dataset takes one of {', '.join((*STEPS, 'aqi36', *blocks))}"
        )
    if dataset in blocks and (steps or fill != "noise" or draws != 4):
        raise SystemExit("the block-missing data sets take no --steps, --fill, --draws")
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
    spec = suite.DATASETS[dataset]
    arguments = job_arguments(dataset, model, draws, smoke, suite, steps, fill)
    trained = training_steps(dataset, model, suite, steps)
    job = {
        "name": _name(dataset, smoke, draws, model, steps, fill),
        "file": spec["file"],
        "prepare": spec["prepare"],
        "arguments": arguments,
        "commit": commit,
    }
    calls = {seed: run_seed.spawn(job, seed) for seed in chosen}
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
    shown = SMOKE[1] if smoke else f"{trained:,}" if trained else f"{EPOCHS} epochs of"
    (root / "run.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "model": model,
                "commit": commit,
                "gpu": GPU,
                "draws": draws,
                "smoke": smoke,
                "steps": SMOKE[1] if smoke else trained or f"{EPOCHS} epochs",
                "arguments": arguments,
            },
            indent=1,
        )
    )
    # The suite's own summary tables, on the files copied here.
    suite.summarise_folder(
        root,
        title=f"{dataset}, {LABEL[model]}CSDI-size model"
        + (" (SMOKE TEST, not a result)" if smoke else ""),
        what=f"{spec['what']}; 64 wide, 4 layers, 8 heads; {shown} training steps",
        scored=spec["scored"],
    )
