"""Deterministic Bernoulli-rate grid vs CSDI uniform; score imputation CRPS.

Trains one CSDI per cell with a fixed Bernoulli hide rate (plus a uniform
baseline that draws per-window rate ~ U(0, 1)). Default preset is Beijing air
(natural missingness).

Grid (6 cells):

    0  uniform baseline (CSDI random)
    1  rate=0.10
    2  rate=0.25
    3  rate=0.50
    4  rate=0.75
    5  rate=0.90

List / run / summarize:

    uv run python scripts/run_mask_policy_sweep.py --list

    uv run --extra research --extra chronos python \\
        scripts/run_mask_policy_sweep.py --index 3 \\
        --preset beijing_air --data data/beijing_air.npz \\
        --output-root outputs/mask_policy_sweep --device cuda

    PRESET=beijing_air sbatch scripts/cluster/mask_policy_sweep.sbatch

    uv run python scripts/run_mask_policy_sweep.py --summarize \\
        --output-root outputs/mask_policy_sweep
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Cell:
    index: int
    label: str
    flags: tuple[str, ...]

    @property
    def dirname(self) -> str:
        return f"mask_{self.index:02d}_{self.label}"


def cells() -> list[Cell]:
    out = [Cell(0, "uniform", ("--mask-strategy", "uniform"))]
    for i, rate in enumerate((0.10, 0.25, 0.50, 0.75, 0.90), start=1):
        out.append(
            Cell(
                i,
                f"rate{rate:g}",
                ("--mask-strategy", "fixed", "--fixed-rate", str(rate)),
            )
        )
    return out


def run_cell(cell: Cell, args) -> Path:
    output = Path(args.output_root) / cell.dirname
    if args.job_id:
        output = Path(f"{output}_{args.job_id}")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_csdi_chronos2_bandit.py"),
        "--preset",
        args.preset,
        "--data",
        str(args.data),
        "--output",
        str(output),
        "--device",
        args.device,
        *cell.flags,
    ]
    if args.impute_only:
        cmd.append("--impute-only")
    if args.extra:
        cmd.extend(args.extra)
    print(" ".join(cmd), flush=True)
    if not args.dry_run:
        subprocess.run(cmd, check=True)
    return output


def summarize(root: Path) -> None:
    rows = []
    for path in sorted(root.glob("**/results.json")):
        data = json.loads(path.read_text())
        imp = data.get("imputation") or {}
        ssl = data.get("ssl_masks") or {}
        theta = ssl.get("fixed_theta") or ssl.get("best_theta") or {}
        metric_keys = [
            k
            for k in (
                "base_test_csdi_crps",
                "heldout_test_csdi_crps",
                "ssl_test_csdi_crps",
                "base_all_csdi_crps",
                "heldout_all_csdi_crps",
                "ssl_all_csdi_crps",
            )
            if k in imp
        ]
        primary = metric_keys[0] if metric_keys else None
        rows.append(
            {
                "path": str(path.parent.name),
                "strategy": ssl.get("strategy", data.get("mask_strategy")),
                "rate": theta.get("rate"),
                "primary": primary,
                "primary_val": None if primary is None else imp[primary],
                "ssl_test": imp.get("ssl_test_csdi_crps"),
                "base_test": imp.get("base_test_csdi_crps"),
                "heldout_test": imp.get("heldout_test_csdi_crps"),
                "linear_test": imp.get("base_test_linear_crps")
                or imp.get("heldout_test_linear_crps")
                or imp.get("ssl_test_linear_crps"),
            }
        )
    if not rows:
        print(f"No results.json under {root}")
        return
    header = (
        f"{'dir':42s} {'strat':7s} {'rate':>5s} {'ssl_test':>10s} "
        f"{'base_test':>10s} {'heldout':>10s}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        rate = "" if row["rate"] is None else f"{row['rate']:.2f}"

        def fmt(v):
            return f"{v:10.4f}" if v is not None else f"{'':>10s}"

        print(
            f"{row['path'][:42]:42s} {str(row['strategy'])[:7]:7s} "
            f"{rate:>5s} {fmt(row['ssl_test'])} {fmt(row['base_test'])} "
            f"{fmt(row['heldout_test'])}"
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="Print cells and exit")
    parser.add_argument("--index", type=int, default=None, help="0-based cell index")
    parser.add_argument(
        "--array-task-id",
        type=int,
        default=None,
        help="Alias for --index (Slurm arrays)",
    )
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--preset", default="beijing_air")
    parser.add_argument("--data", type=Path, default=Path("data/beijing_air.npz"))
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/mask_policy_sweep")
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--job-id", default="")
    parser.add_argument("--impute-only", action="store_true", default=True)
    parser.add_argument("--no-impute-only", action="store_false", dest="impute_only")
    parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args(argv)
    args.extra = extra
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    grid = cells()
    if args.list:
        for cell in grid:
            print(f"{cell.index:2d}  {cell.label:16s}  {' '.join(cell.flags)}")
        return
    if args.summarize:
        summarize(args.output_root)
        return
    index = args.array_task_id if args.array_task_id is not None else args.index
    if index is None:
        raise SystemExit("Pass --list, --summarize, or --index / --array-task-id")
    if not 0 <= index < len(grid):
        raise SystemExit(f"--index must be in [0, {len(grid) - 1}]")
    run_cell(grid[index], args)


if __name__ == "__main__":
    main()
