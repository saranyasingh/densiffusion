"""One-shot against grouped sampling on the forecast metric, from one checkpoint.

For every seed one GPU container trains the imputer once with the forecast
pipeline (``scripts/run_csdi_chronos2_bandit.py``, even mix, the
``electricity_mixed`` preset with the 13-hour block of
docs/optimal_masking.md section 1.3), fills the series by sampling all missing
cells at once and scores the Chronos-2 forecast. It then copies the checkpoint
to a second folder and runs the same command with ``--sampling-groups 3``,
which loads the checkpoint instead of training. The two results differ in the
sampler only.

    uv run --with modal modal run --env Densiffusion \\
        scripts/modal_forecast_samplers.py --model pristi --seeds 0,1,2,3

Options: ``--model`` (``pristi`` or ``csdi``), ``--fill`` (``zeros`` or
``noise``, the runner's ``--unavailable-fill``), ``--seeds``, ``--quick`` (the
runner's smoke settings), ``--run-name`` (folder on the Volume; default
``samplers_<model>_<fill>_l4``), ``--out-dir``, ``--allow-dirty``.

Results stay on the Volume ``densiffusion-forecast-suite`` under
``<run name>/<one_shot|grouped3>_seed<k>/`` and ``results.json`` of each is
copied to ``<out dir>/<run name>/`` with a ``summary.md``. A finished job is
not run again, so the same command collects a detached run.

Course rules as in scripts/modal_forecast_suite.py: L4, ``max_containers``
and a timeout on the Function.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root/densiffusion"
RESULTS_DIR = "/results"
DATA_DIR = "/suite"
RESULTS_VOLUME = "densiffusion-forecast-suite"
DATA_VOLUME = "densiffusion-grouped-suite"
DATA = f"{DATA_DIR}/data/electricity.npz"
RUNNER = "scripts/run_csdi_chronos2_bandit.py"
GPU = os.environ.get("DENSIFFUSION_MODAL_GPU", "L4")
JOB_TIMEOUT_SEC = int(os.environ.get("DENSIFFUSION_MODAL_TIMEOUT_MIN", "240")) * 60
MODELS = ("pristi", "csdi")
ARMS = (("one_shot", "1"), ("grouped3", "3"))
# The settings of the runs these are compared with (see the summary).
COMMON = (
    "--preset electricity_mixed --mask-strategy even_mix --block-length 13 "
    "--observe-length 12 --sample-batch-size 64 --device cuda"
).split()

app = modal.App("densiffusion-forecast-samplers")
results_volume = modal.Volume.from_name(RESULTS_VOLUME)
data_volume = modal.Volume.from_name(DATA_VOLUME)

# The image of scripts/modal_forecast_suite.py, without the data file.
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
        "scikit-learn==1.9.1",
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
)


@app.function(
    image=image,
    gpu=GPU,
    cpu=4,
    memory=32 * 1024,
    timeout=JOB_TIMEOUT_SEC,
    max_containers=4,
    volumes={RESULTS_DIR: results_volume, DATA_DIR: data_volume},
    retries=modal.Retries(max_retries=1, initial_delay=15.0),
)
def run_seed(spec: dict) -> dict:
    """Train once, score one-shot, then score grouped from the same checkpoint."""
    results_volume.reload()
    seed = int(spec["seed"])
    weights = "pristi.pt" if spec["model"] == "pristi" else "csdi.pt"
    root = Path(RESULTS_DIR) / spec["run_name"]
    folders = {arm: root / f"{arm}_seed{seed}" for arm, _ in ARMS}
    out = {}
    for arm, groups in ARMS:
        folder = folders[arm]
        result = folder / "results.json"
        if not result.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            if arm != "one_shot":
                for name in (weights, f"{weights}.meta.json"):
                    shutil.copy2(folders["one_shot"] / name, folder / name)
            command = [
                sys.executable,
                "-u",
                f"{REMOTE_ROOT}/{RUNNER}",
                "--data",
                DATA,
                "--output",
                str(folder),
                "--seed",
                str(seed),
                *spec["arguments"],
                "--sampling-groups",
                groups,
            ]
            print(f"[{arm} seed {seed}] {' '.join(command)}", flush=True)
            try:
                subprocess.run(
                    command,
                    check=True,
                    cwd=REMOTE_ROOT,
                    env={
                        **os.environ,
                        "PYTHONPATH": f"{REMOTE_ROOT}/src",
                        "DENSIFFUSION_GIT_COMMIT": spec["commit"],
                    },
                )
            finally:
                results_volume.commit()
        payload = json.loads(result.read_text())
        if arm != "one_shot" and not payload["checkpoint"]["reused"]:
            raise RuntimeError(f"{folder} trained a model of its own")
        out[f"{arm}_seed{seed}"] = result.read_bytes()
    return out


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


METRICS = (
    ("Fill CRPS, test weeks", ("imputation", "base_test_csdi_crps")),
    ("Fill CRPS, all weeks", ("imputation", "base_all_csdi_crps")),
    ("Forecast MAE", ("forecast", "zeroshot_csdi", "mae")),
    ("Forecast MASE", ("forecast", "zeroshot_csdi", "mase")),
    ("Forecast WQL", ("forecast", "zeroshot_csdi", "wql")),
)


def _value(results: dict, path: tuple) -> float:
    for key in path:
        results = results[key]
    return float(results)


def summarise(root: Path, title: str) -> str:
    """Table of the paired change, grouped against one-shot, for every seed."""
    seeds = sorted(
        int(path.name.rsplit("seed", 1)[1])
        for path in root.glob("one_shot_seed*")
        if (root / path.name.replace("one_shot", "grouped3") / "results.json").exists()
    )
    pairs = {
        seed: tuple(
            json.loads((root / f"{arm}_seed{seed}" / "results.json").read_text())
            for arm, _ in ARMS
        )
        for seed in seeds
    }
    lines = [
        f"# {title}",
        "",
        "Grouped sampling (3 groups) against one-shot sampling of the same "
        "checkpoint. Change in percent; negative means grouped is better.",
        "",
        "| Metric | " + " | ".join(f"Seed {s}" for s in seeds) + " | Mean |",
        "| --- |" + " ---: |" * (len(seeds) + 1),
    ]
    for label, path in METRICS:
        changes = [
            100 * (_value(pairs[s][1], path) / _value(pairs[s][0], path) - 1)
            for s in seeds
        ]
        mean = sum(changes) / len(changes) if changes else float("nan")
        lines.append(
            f"| {label} | "
            + " | ".join(f"{c:+.1f}%" for c in changes)
            + f" | {mean:+.1f}% |"
        )
    lines += [
        "",
        "| Seed | Forecast MAE, one-shot | Forecast MAE, grouped | Dense series "
        "| Sparse series | Linear fill |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for seed in seeds:
        one, grouped = (pair["forecast"] for pair in pairs[seed])
        lines.append(
            f"| {seed} | {one['zeroshot_csdi']['mae']:.0f} "
            f"| {grouped['zeroshot_csdi']['mae']:.0f} "
            f"| {one['dense_oracle']['mae']:.0f} "
            f"| {one['zeroshot_sparse']['mae']:.0f} "
            f"| {one['zeroshot_linear']['mae']:.0f} |"
        )
    return "\n".join(lines) + "\n"


@app.local_entrypoint()
def main(
    model: str = "pristi",
    fill: str = "zeros",
    seeds: str = "0,1,2,3",
    quick: bool = False,
    run_name: str = "",
    allow_dirty: bool = False,
    out_dir: str = "outputs",
):
    """Run every seed in parallel, copy the results here, write the summary."""
    if model not in MODELS:
        raise SystemExit(f"--model takes one of {', '.join(MODELS)}")
    if fill not in ("zeros", "noise"):
        raise SystemExit("--fill takes zeros or noise")
    git_state = _git_state()
    if git_state["dirty"] and not allow_dirty:
        raise SystemExit(
            "Working tree has uncommitted changes, and they are what would run. "
            "Commit them first, or pass --allow-dirty."
        )
    commit = git_state["commit"] + ("-dirty" if git_state["dirty"] else "")
    chosen = [int(seed) for seed in seeds.split(",")]
    name = run_name or f"samplers_{model}_{fill}_l4" + ("_quick" if quick else "")
    arguments = [*COMMON, "--imputer", model, "--unavailable-fill", fill]
    if quick:
        arguments.append("--quick")
    calls = {
        seed: run_seed.spawn(
            {
                "seed": seed,
                "model": model,
                "run_name": name,
                "arguments": arguments,
                "commit": commit,
            }
        )
        for seed in chosen
    }
    root = REPO / out_dir / name
    for seed, call in calls.items():
        try:
            files = call.get()
        except Exception as exc:  # keep collecting the other seeds
            print(f"FAILED seed {seed}: {type(exc).__name__}: {exc}")
            continue
        for folder, data in files.items():
            (root / folder).mkdir(parents=True, exist_ok=True)
            (root / folder / "results.json").write_bytes(data)
        print(f"done   seed {seed}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "run.json").write_text(
        json.dumps(
            {
                "model": model,
                "fill": fill,
                "commit": commit,
                "gpu": GPU,
                "quick": quick,
                "volume": f"{RESULTS_VOLUME}:/{name}",
                "arguments": arguments,
            },
            indent=1,
        )
    )
    title = f"Forecast with {model}, {fill} fill: grouped against one-shot sampling"
    summary = summarise(root, title + (" (SMOKE TEST, not a result)" if quick else ""))
    (root / "summary.md").write_text(summary)
    print(summary)
