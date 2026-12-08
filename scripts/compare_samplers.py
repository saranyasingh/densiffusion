"""Compare two samplers on one checkpoint without the dense series.

``run_csdi_chronos2_bandit.py --impute-only`` hides some observed cells, fills
them and saves the draws in ``imputed.npz``. Run it twice from one checkpoint,
for instance with ``--sampling-groups 1`` and with ``--sampling-groups 3``, and
pass the two output directories here:

    uv run python scripts/compare_samplers.py outputs/one_shot outputs/grouped

The script scores both runs on the hidden observed cells and prints the
relative change of the CRPS from the first run to the second, with a paired
standard error over consecutive blocks of the series. It reads no value
outside the observed cells. ``--dense`` adds the same comparison on the
missing cells against the dense series, for benchmarks that have one. See
docs/optimal_masking.md, section 2.8.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from densiffusion.grouped_sampling import paired_score_change, window_score_totals


def load(path: Path) -> dict[str, np.ndarray]:
    """Arrays of an ``imputed.npz``, given the file or the run directory."""
    path = Path(path)
    path = path / "imputed.npz" if path.is_dir() else path
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def block_totals(
    draws: np.ndarray, target: np.ndarray, cells: np.ndarray, block: int
) -> np.ndarray:
    """CRPS totals over ``cells`` in consecutive blocks of ``block`` steps.

    ``draws`` is ``(draws, time, channels)`` for one series, ``target`` and
    ``cells`` are ``(time, channels)``. ``target`` is read at ``cells`` only.
    """
    if block < 1:
        raise ValueError("block must be positive")
    pad = -cells.shape[0] % block

    def blocks(array: np.ndarray) -> np.ndarray:
        shape = (*array.shape[:-2], pad, array.shape[-1])
        array = np.concatenate((array, np.zeros(shape, dtype=array.dtype)), axis=-2)
        array = array.reshape(*array.shape[:-2], -1, block, array.shape[-1])
        return np.moveaxis(array, -3, 0)

    return window_score_totals(blocks(draws), blocks(target), blocks(cells))


def compare(first: dict, second: dict, *, block: int = 72, dense: bool = False) -> dict:
    """Paired change of the CRPS from ``first`` to ``second`` on the same cells.

    Without ``dense`` the cells are the hidden observed ones (``ssl_targets``)
    and the draws are ``ssl_draws_norm``. With it they are the missing cells
    and ``draws_norm``, scored against the dense series.
    """
    for key in ("observed", "ssl_targets"):
        if not np.array_equal(first[key], second[key]):
            raise ValueError(
                f"the two runs differ in {key}: run both from one checkpoint, "
                "with the same data and seed"
            )
    if first["observed"].shape[0] != 1:
        raise ValueError("expected one series per file")
    cells = ~first["observed"][0] if dense else first["ssl_targets"][0]
    cells = np.asarray(cells, dtype=bool)
    if not cells.any():
        raise ValueError("no cells to score")
    key = "draws_norm" if dense else "ssl_draws_norm"
    target = np.where(cells, first["target_norm"][0], 0.0)
    totals = [block_totals(run[key], target, cells, block) for run in (first, second)]
    out = paired_score_change(*totals)
    out.update(
        n_cells=int(cells.sum()),
        block=block,
        first=float(totals[0].sum() / cells.sum()),
        second=float(totals[1].sum() / cells.sum()),
    )
    return out


def describe(name: str, result: dict) -> str:
    change, error = 100 * result["change"], 100 * result["standard_error"]
    if result["z"] < -2:
        verdict = "the second run is better by more than two standard errors"
    elif result["z"] > 2:
        verdict = "the second run is worse by more than two standard errors"
    else:
        verdict = "no difference beyond two standard errors"
    return (
        f"{name}: {result['n_cells']:,} cells in {result['n_windows']} blocks of "
        f"{result['block']} steps\n"
        f"  CRPS {result['first']:.4f} -> {result['second']:.4f}, "
        f"change {change:+.1f}% ± {error:.1f} (z = {result['z']:+.1f})\n"
        f"  {verdict}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first", type=Path, help="run directory or imputed.npz")
    parser.add_argument("second", type=Path, help="run directory or imputed.npz")
    parser.add_argument(
        "--block",
        type=int,
        default=72,
        help="steps per block; the blocks are the sampling units of the error",
    )
    parser.add_argument(
        "--dense",
        action="store_true",
        help="also compare on the missing cells against the dense series",
    )
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args()
    first, second = load(args.first), load(args.second)
    results = {"held_out": compare(first, second, block=args.block)}
    if args.dense:
        results["dense"] = compare(first, second, block=args.block, dense=True)
    if args.json:
        print(json.dumps(results, indent=1))
        return
    print(describe("held-out observed cells", results["held_out"]))
    if args.dense:
        print(describe("missing cells against the dense series", results["dense"]))


if __name__ == "__main__":
    main()
