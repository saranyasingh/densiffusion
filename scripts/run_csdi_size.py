"""One-shot against grouped sampling with a CSDI-size model, on this machine.

The procedure of ``scripts/modal_csdi_size.py``, without Modal, for a Slurm
job or a workstation: the model and training of the CSDI paper (64 wide, 4
layers, 8 heads, batch 16, 200 epochs of the data set's training windows),
even mix over five arms, noise fill, 3 groups, 4 draws, seeds 0, 1 and 2, and
the suite's tables. Give the data set and the model; nothing else changes a
result:

    uv run python scripts/run_csdi_size.py --dataset metr_la_block --model pristi

``--dataset``: the six data sets of the suite, and the four with the
block-missing mask of PriSTI (``metr_la_block``, ``pems_bay_block``,
``aqi36_block``, ``intel_lab_block``; see ``run_grouped_suite.DATASETS``).
``--model``: ``csdi``, ``pristi`` or ``sssd``, each with the suite's noise
schedule for it; SSSD never trains for fewer than the suite's 10,000 steps.

For the six suite data sets the arguments are those of the Modal script, word
for word (tests/test_csdi_size.py checks it). The four block-missing data sets
take their 200 epochs from the lab (``--epochs 200``), by the same rule.

Results go to ``outputs/<dataset>_csdi_size/`` for CSDI and
``outputs/<dataset>_<model>_csdi_size/`` for the others: ``seed<k>.json``,
``seed<k>.pt`` (the trained model), ``run.json`` and ``summary.md``. A
finished seed is skipped.

Options that change no result: ``--seeds 0`` (a subset of 0,1,2);
``--device`` (default ``cuda``; ``cpu`` works but is slow at this size);
``--data-dir``; ``--out-dir``; ``--prepare-only``. ``--smoke`` is a few-minute
test whose numbers mean nothing (200 steps, 4 windows; folder ``..._smoke``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_grouped_suite as suite  # noqa: E402

MODELS = ("csdi", "pristi", "sssd")
LABEL = {"csdi": "", "pristi": "PriSTI, ", "sssd": "SSSD, "}
DRAWS = 4
EPOCHS = 200
# Size and training of scripts/modal_csdi_size.py, word for word (its SIZE,
# without the device).
SIZE = (
    "--hidden 64 --layers 4 --heads 8 "
    "--policy even_mix --menu family --fill noise --batch-size 16 --lr 0.001 "
    "--groups 3 --group-mode runs --joint --no-proxy --mask-seed 0 --threads 4"
).split()
# 200 epochs at batch 16, rounded down to a thousand: the numbers of the Modal
# scripts. A data set not listed here gets the same rule from the lab.
STEPS = {
    "electricity_mixed": 9000,
    "electricity": 51000,
    "traffic": 35000,
    "physionet": 34000,
    "beijing_air": 12000,
    "aqi36": 70000,
}
SMOKE = ("--steps", "200", "--eval-max-windows", "4")


def folder(dataset: str, model: str, smoke: bool = False) -> str:
    middle = "" if model == "csdi" else f"_{model}"
    return f"{dataset}{middle}_csdi_size" + ("_smoke" if smoke else "")


def job_arguments(dataset: str, model: str, device: str, smoke: bool = False) -> list:
    """The lab arguments of one job: data set, model, size, steps, draws."""
    own = list(suite.MODELS[model])
    at = own.index("--steps")
    least = int(own[at + 1])  # the suite's training length for this model
    del own[at : at + 2]
    if smoke:
        steps = SMOKE
    elif dataset in STEPS:
        steps = ("--steps", str(max(STEPS[dataset], least)))
    else:
        steps = ("--epochs", str(EPOCHS), "--min-steps", str(least))
    return [
        *suite.DATASETS[dataset]["lab"].split(),
        *own,
        *SIZE,
        "--device",
        device,
        *steps,
        "--n-samples",
        str(DRAWS),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True, choices=sorted(suite.DATASETS))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--data-dir", type=Path, default=REPO / "data")
    parser.add_argument("--out-dir", type=Path, default=REPO / "outputs")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    if not set(seeds) <= set(suite.SEEDS):
        raise SystemExit(f"--seeds takes a subset of {suite.SEEDS}")
    data = suite.prepare(args.dataset, args.data_dir)
    if args.prepare_only:
        return
    spec = suite.DATASETS[args.dataset]
    arguments = job_arguments(args.dataset, args.model, args.device, args.smoke)
    out = args.out_dir / folder(args.dataset, args.model, args.smoke)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "model": args.model,
                "commit": suite.git_commit(),
                "draws": DRAWS,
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
            # A seed whose model is already trained (the job was stopped while
            # sampling) is sampled from that model and not trained again.
            "--load-model" if (out / f"seed{seed}.pt").exists() else "--save-model",
            str(out / f"seed{seed}.pt"),
            "--out",
            str(result),
        ]
        print(" ".join(command), flush=True)
        # The lab's progress lines go to the seed's log and to this output
        # (on the cluster: the job's file in logs/).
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
    suite.summarise_folder(
        out,
        title=f"{args.dataset}, {LABEL[args.model]}CSDI-size model"
        + (" (SMOKE TEST, not a result)" if args.smoke else ""),
        what=f"{spec['what']}; 64 wide, 4 layers, 8 heads; "
        + ("200 steps" if args.smoke else f"{EPOCHS} epochs"),
        scored=spec["scored"],
    )


if __name__ == "__main__":
    main()
