"""Run population-based training (PBT) of the SSL mask mix on Modal GPUs.

One job per seed on the ``electricity_mixed`` preset, same runner, data, image
and evaluation as the forecast suite (``modal_forecast_suite.py``), with
``--mask-strategy pbt``: ``--population`` CSDI models train in lockstep in one
container, each with its own mix over the mask-family menu; every
``--interval`` steps the worst copy a top member's weights and mix, then
perturb the mix (see ``densiffusion.pbt_masking``). Each job reports base CRPS
and Chronos-2 forecast MAE like the suite, plus the winning lineage's mix
schedule (``results.json`` -> ``ssl_masks.pbt.schedule``, plotted in
``pbt.png``).

A PBT job costs about ``population`` x one suite job of training, so the
per-job limit is 180 min (``DENSIFFUSION_MODAL_TIMEOUT_MIN``) and at most
``MAX_CONTAINERS`` (2) run at a time. Course rules as in the suite: every
Function sets ``max_containers`` and a timeout; L4 is the default GPU
(``DENSIFFUSION_MODAL_GPU``).

Commit first (a dirty tree is refused), then smoke test, then a 1-seed pilot
to time and price one job, then the remaining seeds:

    uv run --with modal modal run --env Densiffusion \\
        scripts/modal_pbt.py::main --run-name pbt_smoke --seeds 0 --quick
    uv run --with modal modal run --detach --env Densiffusion \\
        scripts/modal_pbt.py::main --seeds 0
    uv run --with modal modal run --detach --env Densiffusion \\
        scripts/modal_pbt.py::main --seeds 1-5
    uv run --with modal modal run --env Densiffusion \\
        scripts/modal_pbt.py::collect

Compare against the suite's ``csdi_even_mix`` / ``bandit_forecast`` runs of the
same seeds (same data, mask and split per seed). Options: ``--seeds 0-5``,
``--population 6``, ``--interval 400``, ``--fitness ssl_impute_loss``,
``--impute-only`` (skip the Chronos-2 forecast backtest), ``--force``,
``--run-name`` (default ``pbt_v1``), ``--allow-dirty``. Results persist to the
suite's Modal Volume under ``/<run-name>/csdi_pbt_seed<k>``.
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
GPU = os.environ.get("DENSIFFUSION_MODAL_GPU", "L4")
JOB_TIMEOUT_SEC = int(os.environ.get("DENSIFFUSION_MODAL_TIMEOUT_MIN", "180")) * 60
MAX_CONTAINERS = 2
RUN_NAME = "pbt_v1"
ARM = "csdi_pbt"
PRESET = "electricity_mixed"
DATA = "data/electricity.npz"
RUNNER = "scripts/run_csdi_chronos2_bandit.py"
FETCH = ("results.json", "training.log", "pbt.png")

app = modal.App("densiffusion-pbt")
results_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Same image as modal_forecast_suite.py (versions mirror uv.lock).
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


def run_id(seed: int) -> str:
    return f"{ARM}_seed{int(seed)}"


def job_argv(spec: dict, output: str | Path, *, device: str = "cuda") -> list[str]:
    """CLI args for ``scripts/run_csdi_chronos2_bandit.py``."""
    argv = [
        "--preset",
        PRESET,
        "--data",
        DATA,
        "--output",
        str(output),
        "--device",
        device,
        "--seed",
        str(int(spec["seed"])),
        "--mask-strategy",
        "pbt",
        "--pbt-population",
        str(int(spec["population"])),
        "--pbt-interval",
        str(int(spec["interval"])),
        "--pbt-fitness",
        str(spec["fitness"]),
    ]
    if spec.get("impute_only"):
        argv.append("--impute-only")
    if spec.get("quick"):
        argv.append("--quick")
    return argv


def parse_seeds(text: str) -> list[int]:
    """``"0,1,4"`` or ``"0-5"`` (inclusive) or a mix."""
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"need distinct seeds, got {text!r}")
    return seeds


def _tail(path: Path, lines: int = 80) -> str:
    if not path.is_file():
        return "<no training.log>"
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


@app.function(
    image=image,
    gpu=GPU,
    cpu=4,
    memory=32 * 1024,
    timeout=JOB_TIMEOUT_SEC,
    max_containers=MAX_CONTAINERS,
    volumes={RESULTS_DIR: results_volume},
    retries=modal.Retries(max_retries=1, initial_delay=15.0),
)
def run_job(spec: dict) -> dict:
    """Train a PBT population for one seed, evaluate the best member, persist."""
    name = run_id(spec["seed"])
    out = Path(RESULTS_DIR) / spec["run_name"] / name
    results_path = out / "results.json"

    results_volume.reload()
    if results_path.is_file() and not spec["force"]:
        cached = json.loads(results_path.read_text())
        cached_commit = (cached.get("checkpoint") or {}).get("git_commit")
        if cached_commit != spec.get("git_commit"):
            raise RuntimeError(
                f"[{name}] volume already holds results from commit "
                f"{cached_commit}, but this launch is commit {spec.get('git_commit')}. "
                "Use a new --run-name, or --force to recompute."
            )
        print(f"[{name}] cached on volume, skipping")
        return {
            "run_id": name,
            "cached": True,
            "results": cached,
            "log_tail": _tail(out / "training.log"),
        }

    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", f"{REMOTE_ROOT}/{RUNNER}", *job_argv(spec, out)]
    print(f"[{name}] {' '.join(cmd)}", flush=True)
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=REMOTE_ROOT,
            env={
                **os.environ,
                "PYTHONPATH": f"{REMOTE_ROOT}/src",
                "DENSIFFUSION_GIT_COMMIT": str(spec.get("git_commit") or ""),
            },
        )
    finally:
        # Persist logs / checkpoints even on failure so a retry can resume.
        results_volume.commit()
    if proc.returncode != 0 or not results_path.is_file():
        raise RuntimeError(
            f"[{name}] runner exited {proc.returncode}\n{_tail(out / 'training.log')}"
        )
    return {
        "run_id": name,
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


def _save_run(root: Path, name: str, files: dict[str, bytes]) -> None:
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in files.items():
        (run_dir / filename).write_bytes(data)


def summarize(results: dict) -> str:
    """One-screen summary: headline metrics and the winning mix schedule."""
    lines = []
    imputation = results.get("imputation", {})
    forecast = results.get("forecast", {}).get("zeroshot_csdi", {})
    for label, value in (
        ("base CRPS (all)", imputation.get("base_all_csdi_crps")),
        ("base CRPS (test)", imputation.get("base_test_csdi_crps")),
        ("forecast MAE", forecast.get("mae")),
        ("forecast MASE", forecast.get("mase")),
    ):
        if value is not None:
            lines.append(f"  {label}: {float(value):.4f}")
    pbt = results.get("ssl_masks", {}).get("pbt")
    if pbt:
        names = [arm["family"] for arm in pbt["arms"]]
        lines.append(
            f"  best member m{pbt['best_member']} "
            f"(fitness {pbt['best_fitness']:.4f}); schedule:"
        )
        for seg in pbt["schedule"]:
            pairs = sorted(
                zip(names, seg["weights"], strict=True), key=lambda pair: -pair[1]
            )
            mix = ", ".join(f"{n} {w:.0%}" for n, w in pairs)
            lines.append(f"    steps {seg['start']}-{seg['end']}: {mix}")
    return "\n".join(lines)


@app.local_entrypoint()
def main(
    run_name: str = RUN_NAME,
    seeds: str = "0",
    population: int = 6,
    interval: int = 400,
    fitness: str = "ssl_impute_loss",
    impute_only: bool = False,
    quick: bool = False,
    force: bool = False,
    out_dir: str = "outputs/modal_pbt",
    allow_dirty: bool = False,
):
    """Launch one PBT job per seed, wait, and download results."""
    git_state = _git_state()
    if git_state["dirty"] and not allow_dirty:
        raise SystemExit(
            "Working tree has uncommitted changes, and they are what would run. "
            "Commit them first, or pass --allow-dirty (recorded in manifest.json)."
        )
    seed_list = parse_seeds(seeds)
    root = REPO / out_dir / run_name
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_name": run_name,
        "volume": VOLUME_NAME,
        "gpu": GPU,
        "max_containers": MAX_CONTAINERS,
        "timeout_min": JOB_TIMEOUT_SEC / 60,
        "population": population,
        "interval": interval,
        "fitness": fitness,
        "impute_only": impute_only,
        "quick": quick,
        "launched_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state,
        "allow_dirty": allow_dirty,
        "jobs": [run_id(s) for s in seed_list],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if GPU.upper() != "L4":
        print(
            f"NOTE: GPU is {GPU}, not L4. Course rule: post one line on Ed before "
            "the team's first run on anything bigger than an L4."
        )
    print(
        f"Launching {len(seed_list)} PBT job(s) (population {population}) on {GPU} "
        f"(at most {MAX_CONTAINERS} at a time, {JOB_TIMEOUT_SEC // 60} min each) "
        f"-> volume {VOLUME_NAME}:/{run_name}"
    )
    calls = {
        run_id(seed): run_job.spawn(
            {
                "seed": seed,
                "run_name": run_name,
                "population": population,
                "interval": interval,
                "fitness": fitness,
                "impute_only": impute_only,
                "quick": quick,
                "force": force,
                "git_commit": git_state["commit"],
            }
        )
        for seed in seed_list
    }
    failed: dict[str, str] = {}
    for name, call in calls.items():
        try:
            out = call.get()
        except Exception as exc:  # keep collecting the other jobs
            failed[name] = f"{type(exc).__name__}: {exc}"
            print(f"FAILED {name}: {failed[name].splitlines()[0]}")
            continue
        _save_run(
            root,
            name,
            {
                "results.json": json.dumps(out["results"], indent=2).encode(),
                "training.log": out["log_tail"].encode(),
            },
        )
        tag = "cached" if out["cached"] else f"{out['wall_sec'] / 60:.1f} min"
        print(f"done   {name} ({tag})\n{summarize(out['results'])}")
    if failed:
        (root / "failures.json").write_text(json.dumps(failed, indent=2))
        print(f"{len(failed)}/{len(calls)} jobs failed; see {root / 'failures.json'}")
    print(f"Results in {root}")
    print("(training.log here is only the tail; run ::collect for full logs and plots)")
    if failed:
        raise SystemExit(1)


@app.local_entrypoint()
def collect(run_name: str = RUN_NAME, out_dir: str = "outputs/modal_pbt"):
    """Download finished runs (results, full logs, pbt plots) from the Volume."""
    root = REPO / out_dir / run_name
    vol = modal.Volume.from_name(VOLUME_NAME)
    entries = vol.listdir(f"/{run_name}")
    names = sorted(Path(e.path).name for e in entries if "_seed" in Path(e.path).name)
    if not names:
        raise SystemExit(f"nothing under {VOLUME_NAME}:/{run_name} (yet?)")
    got = 0
    for name in names:
        present = {Path(e.path).name for e in vol.listdir(f"/{run_name}/{name}")}
        if "results.json" not in present:
            print(f"pending {name} (no results.json yet)")
            continue
        files = {
            filename: b"".join(vol.read_file(f"/{run_name}/{name}/{filename}"))
            for filename in FETCH
            if filename in present
        }
        _save_run(root, name, files)
        got += 1
        print(f"fetched {name}\n{summarize(json.loads(files['results.json']))}")
    print(f"{got}/{len(names)} runs in {root}")
