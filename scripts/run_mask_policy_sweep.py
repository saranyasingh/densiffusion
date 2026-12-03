"""Deterministic grid over fixed SSL mask policies; score imputation CRPS.

Trains one CSDI per cell with a constant ``(rate, gap_multiplier,
historical_prob)`` (plus a uniform baseline) and writes imputation metrics.
Use this to check whether arms in the bandit box actually move densify CRPS.

Grid (8 cells; ranges match ``MaskPolicySpace`` defaults):

    0  uniform baseline (CSDI random)
    1  rate=0.10  gap_x=1.0  hist=0.0   # easy
    2  rate=0.50  gap_x=1.0  hist=0.0
    3  rate=0.90  gap_x=1.0  hist=0.0   # hard
    4  rate=0.50  gap_x=0.5  hist=0.0   # short gaps
    5  rate=0.50  gap_x=2.0  hist=0.0   # long gaps
    6  rate=0.50  gap_x=1.0  hist=1.0   # historical overlays
    7  rate=0.90  gap_x=2.0  hist=1.0   # hard corner

List / run / summarize:

    uv run python scripts/run_mask_policy_sweep.py --list

    uv run --extra research --extra chronos python \\
        scripts/run_mask_policy_sweep.py --index 3 \\
        --data data/electricity.npz --output-root outputs/mask_policy_sweep \\
        --device cuda --impute-only

    sbatch scripts/cluster/mask_policy_sweep.sbatch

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
    fixed = [
        (0.10, 1.0, 0.0, "rate0.1_gap1_hist0"),
        (0.50, 1.0, 0.0, "rate0.5_gap1_hist0"),
        (0.90, 1.0, 0.0, "rate0.9_gap1_hist0"),
        (0.50, 0.5, 0.0, "rate0.5_gap0.5_hist0"),
        (0.50, 2.0, 0.0, "rate0.5_gap2_hist0"),
        (0.50, 1.0, 1.0, "rate0.5_gap1_hist1"),
        (0.90, 2.0, 1.0, "rate0.9_gap2_hist1"),
    ]
    out = [
        Cell(
            0,
            "uniform",
            ("--mask-strategy", "uniform"),
        )
    ]
    for i, (rate, gap, hist, label) in enumerate(fixed, start=1):
        out.append(
            Cell(
                i,
                label,
                (
                    "--mask-strategy",
                    "fixed",
                    "--fixed-rate",
                    str(rate),
                    "--fixed-gap-multiplier",
                    str(gap),
                    "--fixed-historical-prob",
                    str(hist),
                ),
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
        rows.append(
            {
                "path": str(path.parent.name),
                "strategy": ssl.get("strategy", data.get("mask_strategy")),
                "rate": theta.get("rate"),
                "gap_x": theta.get("gap_multiplier"),
                "hist": theta.get("historical_prob"),
                "base_test": imp.get("base_test_csdi_crps"),
                "base_all": imp.get("base_all_csdi_crps"),
                "ssl_test": imp.get("ssl_test_csdi_crps"),
                "linear_test": imp.get("base_test_linear_crps"),
            }
        )
    if not rows:
        print(f"No results.json under {root}")
        return
    header = (
        f"{'dir':40s} {'strat':7s} {'rate':>5s} {'gapx':>5s} {'hist':>5s} "
        f"{'base_test':>10s} {'base_all':>10s} {'ssl_test':>10s} {'vs_lin':>7s}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        rate = "" if row["rate"] is None else f"{row['rate']:.2f}"
        gap = "" if row["gap_x"] is None else f"{row['gap_x']:.2f}"
        hist = "" if row["hist"] is None else f"{row['hist']:.2f}"
        bt = row["base_test"]
        lin = row["linear_test"]
        vs = "" if bt is None or lin is None else f"{bt / lin:.3f}"
        print(
            f"{row['path'][:40]:40s} {str(row['strategy'])[:7]:7s} "
            f"{rate:>5s} {gap:>5s} {hist:>5s} "
            f"{bt if bt is not None else float('nan'):10.4f} "
            f"{row['base_all'] if row['base_all'] is not None else float('nan'):10.4f} "
            f"{row['ssl_test'] if row['ssl_test'] is not None else float('nan'):10.4f} "
            f"{vs:>7s}"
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
    parser.add_argument("--preset", default="electricity")
    parser.add_argument("--data", type=Path, default=Path("data/electricity.npz"))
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
            print(f"{cell.index:2d}  {cell.label:24s}  {' '.join(cell.flags)}")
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
