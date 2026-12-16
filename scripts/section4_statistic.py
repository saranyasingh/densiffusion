"""Section 4 statistic, E[rho * m_B * (1/2 - F_A(Y_A))], for the trained models.

Re-samples the one-shot draws behind the paper's main table (same models, seeds
and random numbers; 4 draws), then averages rho_AB * m_B * (1/2 - F_A(Y_A)) over
pairs of cells in different span groups: A a scored cell, B any missing cell.
rho, m_B and F_A are estimated from the one-shot draws. Trains nothing.

Run from the repository root:
  PYTHONPATH=src python scripts/section4_statistic.py --device cuda
  PYTHONPATH=src python scripts/section4_statistic.py --device cpu \\
      --datasets electricity_mixed --models csdi
A finished run is skipped, so it can be stopped and started again.
PhysioNet is left out: span grouping leaves it no pairs in different groups.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

DATA = {
    "electricity_mixed": "electricity.npz",
    "electricity": "gluonts_electricity.npz",
    "traffic": "gluonts_traffic.npz",
    "beijing_air": None,
    "aqi36": None,
}

# Options that older result files do not record, at the runner's defaults.
DEFAULTS = {
    "grouped_sample_steps": None,
    "sample_steps": None,
    "sample_seed": None,
    "group_below": None,
    "block_missing": False,
    "fault_rate": 0.0015,
    "point_rate": 0.05,
    "fault_min": 12,
    "fault_max": 48,
    "missing_rate": None,
    "file_test_cells": False,
    "train_on_recorded": False,
    "test_months": None,
    "score_normalised": False,
    "whole_series": False,
}


def unit(v):
    """Each column centred and scaled to length one (zero if it is constant)."""
    return np.divide(
        v - v.mean(0),
        np.sqrt(((v - v.mean(0)) ** 2).sum(0)),
        out=np.zeros_like(v),
        where=v.std(0) > 0,
    )


def statistic(one, truth, cells, hidden, labels):
    """Per window: the sum over cross-group pairs, and the number of pairs."""
    rows = []
    for w in range(len(one)):
        b, a = hidden[w], cells[w]
        if not a.any():
            continue
        x, y = one[w][:, b], one[w][:, a]
        rho = unit(y).T @ unit(x)
        cross = labels[w][a][:, None] != labels[w][b][None, :]
        half_minus_f = 0.5 - (y < truth[w][a]).mean(0)
        rows.append(
            ((rho * cross * x.mean(0)[None] * half_minus_f[:, None]).sum(), cross.sum())
        )
    return np.array(rows, dtype=float)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--datasets", default=",".join(DATA))
    p.add_argument("--models", default="csdi,pristi,sssd")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("outputs/section4"))
    o = p.parse_args()
    root = Path.cwd()
    sys.path[:0] = [str(root / "src"), str(root / "scripts")]
    import run_grouped_suite as suite
    import run_imputation as lab_module

    from divide_and_impute.grouped_sampling import group_labels
    from divide_and_impute.training import TrainingConfig

    o.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(o.threads)
    trained = root / "results" / "fully_trained"
    for model_name in o.models.split(","):
        for dataset in o.datasets.split(","):
            name = (
                dataset
                + ("" if model_name == "csdi" else f"_{model_name}")
                + "_csdi_size"
            )
            for seed in o.seeds.split(","):
                target = o.out / f"{dataset}_{model_name}_{seed}.json"
                if target.exists():
                    continue
                stored = json.loads(
                    (trained / f"{name}_spans" / f"seed{seed}.json").read_text()
                )
                known = DATA[dataset]
                data = (
                    o.data_dir / known
                    if known and (o.data_dir / known).exists()
                    else suite.prepare(dataset, o.data_dir)
                )
                args = SimpleNamespace(**{**DEFAULTS, **stored["args"]})
                args.data, args.device, args.threads = str(data), o.device, o.threads
                began = time.time()
                lab = lab_module.Lab(args)
                config = TrainingConfig(
                    diffusion_steps=args.diffusion_steps,
                    beta_start=args.beta_start,
                    beta_end=args.beta_end,
                    schedule=args.schedule,
                    batch_size=256,
                )
                model = lab_module.build_model(args).to(o.device)
                model.load_state_dict(
                    torch.load(
                        trained / name / f"seed{seed}.pt",
                        map_location=o.device,
                        weights_only=True,
                    )
                )
                # Some runs score every window of the series, not a test split.
                split = "all" if args.whole_series else "test"
                available, truth = lab.avail[split], lab.z[split]
                draws, _ = lab_module.sample_missing(
                    model, config, available, truth, args, 1
                )
                cells = lab.cells(split, len(available))
                # The groups that grouped sampling drew in the paper's run.
                labels = group_labels(
                    ~available,
                    args.groups,
                    np.random.default_rng(args.seed + 99),
                    mode="spans",
                )
                rows = statistic(draws, truth, cells, ~available, labels)
                total = rows.sum(0)
                value = total[0] / total[1]
                error = (
                    np.sqrt(((rows[:, 0] - value * rows[:, 1]) ** 2).sum()) / total[1]
                )
                score = float(
                    np.sum(lab_module.window_crps(draws, truth, cells)) / cells.sum()
                )
                target.write_text(
                    json.dumps(
                        {
                            "dataset": dataset,
                            "model": model_name,
                            "seed": int(seed),
                            "statistic": value,
                            "standard_error": error,
                            "windows": len(rows),
                            "pairs": int(total[1]),
                            "crps": score,
                            "crps_stored": stored[split]["crps"],
                            "energy_form_change": stored[f"{split}_change"]["change"],
                        },
                        indent=1,
                    )
                )
                print(
                    f"{dataset} {model_name} seed {seed}: "
                    f"{1e3 * value:+.2f} +- {1e3 * error:.2f} (x1e-3); "
                    f"CRPS {score:.5f}, stored {stored[split]['crps']:.5f}; "
                    f"{time.time() - began:.0f} s",
                    flush=True,
                )
    print("\ndata set, model, statistic x1e-3 (mean of seeds), each seed")
    for model_name in o.models.split(","):
        for dataset in o.datasets.split(","):
            runs = [
                json.loads(f.read_text())
                for f in sorted(o.out.glob(f"{dataset}_{model_name}_[0-9].json"))
            ]
            if runs:
                v = [1e3 * r["statistic"] for r in runs]
                print(
                    dataset, model_name, f"{np.mean(v):+.2f}", [round(x, 2) for x in v]
                )


if __name__ == "__main__":
    main()
