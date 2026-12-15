"""Sample again from the checkpoints of a CSDI-size run, on this machine.

The procedure of ``scripts/modal_csdi_size_sample.py``, without Modal, for a
Slurm job or a workstation: load the trained model of every seed (no
training) and repeat the comparison of one-shot against grouped sampling with
one setting of the sampler changed. Give the data set, the model and the
variant; nothing else changes a result:

    uv run python scripts/run_csdi_size_sample.py --dataset traffic \\
        --model pristi --variant spans

``--variant`` (the Modal script's, word for word):

- ``spans``: every stretch of time steps in which some channel is hidden is
  one unit (``--group-mode spans``).
- ``steps``: the groups are whole time steps (``--group-mode steps``).
- ``cells``: every cell gets a group at random (``--group-mode cells``).
- ``below30``: groups only at the diffusion steps below 30; CSDI and PriSTI.
- ``steps_below30``: both of the two above.
- ``draws12``: 12 draws for every sampler instead of 4.
- ``third``: grouped sampling with a third of the diffusion steps (17 of 50;
  67 of 200 for SSSD), one-shot with all of them: 3 passes of grouped sampling
  then cost the model calls of one pass of one-shot, at the same 4 draws.
- ``spans_third``: the same with the span grouping.

The checkpoints are ``seed<k>.pt`` in ``<checkpoints>/<run folder>/``, where
the run folder is ``<dataset>_csdi_size`` for CSDI and
``<dataset>_<model>_csdi_size`` for the others. ``--checkpoints`` defaults to
``results/fully_trained`` (the trained models kept in the repository) and falls
back to ``--out-dir`` (the runs of ``scripts/run_csdi_size.py``). The lab
arguments are those recorded in the run folder's ``run.json``, with the
variant's values put in; without that file they are rebuilt from
``scripts/run_csdi_size.py``.

Results go to ``<out-dir>/<run folder>_<variant>/`` with the suite's tables.
One-shot sampling of every variant but ``draws12`` uses the noise of the
original run, so its scores repeat that run's. A finished seed is skipped.

Options that change no result: ``--seeds 0`` (a subset of 0,1,2);
``--device`` (default ``cuda``); ``--data-dir``; ``--out-dir``;
``--checkpoints``. ``--smoke`` is a short test whose numbers mean nothing
(4 windows; folder ``..._smoke``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_csdi_size as size  # noqa: E402
import run_grouped_suite as suite  # noqa: E402

THIRD = object()  # stands for a third of the run's diffusion steps

# What each variant changes in the lab arguments of the run: the VARIANTS of
# scripts/modal_csdi_size_sample.py, and the two equal-compute ones.
VARIANTS = {
    "below30": {"--group-below": "30"},
    "steps": {"--group-mode": "steps"},
    "steps_below30": {"--group-mode": "steps", "--group-below": "30"},
    "spans": {"--group-mode": "spans"},
    "cells": {"--group-mode": "cells"},
    "draws12": {"--n-samples": "12"},
    # Equal compute at equal draws: grouped sampling takes a third of the
    # diffusion steps (17 of 50, 67 of 200), so its 3 passes cost what one-shot's
    # single pass at all the steps costs. One-shot is unchanged.
    "third": {"--grouped-sample-steps": THIRD},
    "spans_third": {"--group-mode": "spans", "--grouped-sample-steps": THIRD},
}
SMOKE = ("--eval-max-windows", "4")


def third_of_steps(arguments: list) -> str:
    """A third of the run's diffusion steps, rounded up."""
    steps = int(arguments[arguments.index("--diffusion-steps") + 1])
    return str(-(-steps // 3))


def variant_flags(arguments: list, variant: str) -> dict:
    """The flags the variant sets, with a third of the steps worked out."""
    return {
        flag: third_of_steps(arguments) if value is THIRD else value
        for flag, value in VARIANTS[variant].items()
    }


def with_variant(arguments: list, variant: str) -> list:
    """The run's lab arguments with the variant's values put in."""
    out = list(arguments)
    for flag, value in variant_flags(arguments, variant).items():
        if flag in out:
            out[out.index(flag) + 1] = value
        else:
            out += [flag, value]
    return out


def trained_arguments(source: Path, dataset: str, model: str, device: str) -> list:
    """The lab arguments the checkpoints were trained with, on this device."""
    record = source / "run.json"
    arguments = []
    if record.exists():
        arguments = list(json.loads(record.read_text())["arguments"])
    # A record that keeps the steps or the draws elsewhere (the AQI-36 script's)
    # is rebuilt, like a missing one.
    if not {"--steps", "--n-samples", "--device"} <= set(arguments):
        arguments = size.job_arguments(dataset, model, device)
    arguments[arguments.index("--device") + 1] = device
    return arguments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True, choices=sorted(suite.DATASETS))
    parser.add_argument("--model", required=True, choices=size.MODELS)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--data-dir", type=Path, default=REPO / "data")
    parser.add_argument("--out-dir", type=Path, default=REPO / "outputs")
    parser.add_argument(
        "--checkpoints", type=Path, default=REPO / "results" / "fully_trained"
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    if not set(seeds) <= set(suite.SEEDS):
        raise SystemExit(f"--seeds takes a subset of {suite.SEEDS}")
    if "below30" in args.variant and args.model == "sssd":
        raise SystemExit("below30 is for the 50 diffusion steps of CSDI and PriSTI")
    name = size.folder(args.dataset, args.model)
    source = next(
        (
            root / name
            for root in (args.checkpoints, args.out_dir)
            if all((root / name / f"seed{seed}.pt").exists() for seed in seeds)
        ),
        None,
    )
    if source is None:
        raise SystemExit(
            f"No seed<k>.pt for seeds {args.seeds} in {args.checkpoints / name} "
            f"or {args.out_dir / name}"
        )
    data = suite.prepare(args.dataset, args.data_dir)
    spec = suite.DATASETS[args.dataset]
    arguments = with_variant(
        trained_arguments(source, args.dataset, args.model, args.device),
        args.variant,
    ) + list(SMOKE if args.smoke else ())
    out = args.out_dir / (f"{name}_{args.variant}" + ("_smoke" if args.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "model": args.model,
                "checkpoints": str(source),
                "variant": args.variant,
                "changed": variant_flags(arguments, args.variant),
                "commit": suite.git_commit(),
                "smoke": args.smoke,
                "arguments": arguments,
            },
            indent=1,
        )
    )
    for seed in seeds:
        result = out / f"seed{seed}.json"
        if result.exists():
            print(f"seed {seed}: already done", flush=True)
            continue
        command = [
            sys.executable,
            "-u",
            str(suite.LAB),
            "--data",
            str(data),
            *arguments,
            "--seed",
            str(seed),
            "--load-model",
            str(source / f"seed{seed}.pt"),
            "--out",
            str(result),
        ]
        print(" ".join(command), flush=True)
        with (out / f"seed{seed}.log").open("w") as log:
            process = subprocess.Popen(
                command,
                cwd=REPO,
                env=suite.environment(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if process.wait() != 0:
                raise SystemExit(f"seed {seed} failed: see {out / f'seed{seed}.log'}")
    changed = ", ".join(
        f"{flag} {value}"
        for flag, value in variant_flags(arguments, args.variant).items()
    )
    suite.summarise_folder(
        out,
        title=f"{args.dataset}, {size.LABEL[args.model]}CSDI-size model, {args.variant}"
        + (" (SMOKE TEST, not a result)" if args.smoke else ""),
        what=f"{spec['what']}; the checkpoints of `{name}`, sampled with {changed}",
        scored=spec["scored"],
    )


if __name__ == "__main__":
    main()
