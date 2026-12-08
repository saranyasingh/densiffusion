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

``--paper`` scores the missing cells of both runs against the dense series
with the metrics of the CSDI paper (CRPS, CRPS-sum, MAE, RMSE, MSE, in the
units of the data) and with scores that see whether the filled cells move
together as the real ones do. See section 2.10 there.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from densiffusion.grouped_sampling import paired_score_change, window_score_totals
from densiffusion.joint_scores import compare_scores, score_draws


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
    return window_score_totals(
        to_blocks(draws, block), to_blocks(target, block), to_blocks(cells, block)
    )


def to_blocks(array: np.ndarray, block: int) -> np.ndarray:
    """Cut ``(..., time, channels)`` into ``(blocks, ..., block, channels)``.

    The last block is padded with zeros (``False`` for a mask).
    """
    if block < 1:
        raise ValueError("block must be positive")
    pad = -array.shape[-2] % block
    shape = (*array.shape[:-2], pad, array.shape[-1])
    array = np.concatenate((array, np.zeros(shape, dtype=array.dtype)), axis=-2)
    array = array.reshape(*array.shape[:-2], -1, block, array.shape[-1])
    return np.moveaxis(array, -3, 0)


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


PAPER_ROWS = (
    # name in the table, key of the score, key of its paired change
    ("CRPS (Eq. 18)", "crps", "crps"),
    ("CRPS-sum (Eq. 19)", "crps_sum", "crps_sum"),
    ("MAE", "mae", "abs_error"),
    ("RMSE", "rmse", "rmse"),
    ("MSE", "mse", "squared_error"),
    ("CRPS of sums over time", "crps_time_sum", "crps_time_sum"),
    ("CRPS of block sums", "crps_window_sum", "crps_window_sum"),
    ("energy score", "energy", "energy"),
    ("variogram score", "variogram_all", "variogram_all"),
)


def compare_paper(first: dict, second: dict, *, block: int = 72) -> dict:
    """The CSDI paper's metrics and joint checks for two runs, on the missing cells.

    Reads the dense series. The series is cut into blocks of ``block`` steps;
    a block plays the part of a window in :mod:`densiffusion.joint_scores`.
    The paper's metrics are in the units of the data when the file holds the
    ``mean`` and ``std`` of the channels, the joint scores in normalised
    values. The runs do not record which cells were drawn together, so the
    pairs are not split by group: ``all`` pairs are every two missing cells of
    a block, ``same_time`` pairs two channels at one step.
    """
    if not np.array_equal(first["observed"], second["observed"]):
        raise ValueError("the two runs differ in observed: use one data set and seed")
    if first["observed"].shape[0] != 1:
        raise ValueError("expected one series per file")
    cells = to_blocks(~np.asarray(first["observed"][0], dtype=bool), block)
    target = to_blocks(np.asarray(first["target_norm"][0], dtype=np.float64), block)
    labels = np.zeros(cells.shape, dtype=np.int64)
    scored = []
    for run in (first, second):
        draws = to_blocks(np.asarray(run["draws_norm"], dtype=np.float64), block)
        scored.append(
            score_draws(
                draws,
                target,
                cells,
                labels,
                scale=first.get("std"),
                shift=first.get("mean"),
            )
        )
    changes = compare_scores(*scored)
    changes["variogram_all"] = changes.pop("variogram_within")
    out = {"block": block, "changes": changes}
    for name, scores in zip(("first", "second"), scored, strict=True):
        del scores["totals"]
        # One label for every cell: no pair is across groups, all are "within".
        out[name] = {
            key.removesuffix("_within")
            + ("_all" if key.endswith("_within") else ""): value
            for key, value in scores.items()
            if not key.endswith("_cross")
        }
    return out


def describe_paper(result: dict) -> str:
    first, second, changes = result["first"], result["second"], result["changes"]
    lines = [
        f"missing cells against the dense series: {first['n_cells']:,} cells, "
        f"{first['n_draws']} draws, blocks of {result['block']} steps",
        f"  {'score':26s} {'first':>12s} {'second':>12s}   change",
    ]
    for name, key, change_key in PAPER_ROWS:
        change = changes.get(change_key)
        tail = (
            ""
            if change is None
            else f"   {100 * change['change']:+.1f}% ± "
            f"{100 * change['standard_error']:.1f}"
        )
        lines.append(f"  {name:26s} {first[key]:12.4g} {second[key]:12.4g}{tail}")
    lines.append("  two channels at one time step, on one side of their median draws:")
    for name, scores in (("first", first), ("second", second)):
        predicted = 100 * scores["same_side_predicted_same_time"]
        realised = 100 * scores["same_side_realised_same_time"]
        lines.append(
            f"    {name}: the draws say {predicted:.1f}%, the truth is {realised:.1f}% "
            f"(correlation of the draws {scores['correlation_same_time']:+.2f})"
        )
    return "\n".join(lines)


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
    parser.add_argument(
        "--paper",
        action="store_true",
        help="also score the missing cells against the dense series with the "
        "metrics of the CSDI paper and with joint scores",
    )
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args()
    first, second = load(args.first), load(args.second)
    results = {"held_out": compare(first, second, block=args.block)}
    if args.dense:
        results["dense"] = compare(first, second, block=args.block, dense=True)
    if args.paper:
        results["paper"] = compare_paper(first, second, block=args.block)
    if args.json:
        print(json.dumps(results, indent=1))
        return
    print(describe("held-out observed cells", results["held_out"]))
    if args.dense:
        print(describe("missing cells against the dense series", results["dense"]))
    if args.paper:
        print(describe_paper(results["paper"]))


if __name__ == "__main__":
    main()
