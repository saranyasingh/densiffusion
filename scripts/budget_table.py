"""Equal-compute CRPS change at growing budgets, per data set, as a LaTeX table.

    PYTHONPATH=src python scripts/budget_table.py

Reads the 4-draw span-grouping runs in ``results/fully_trained`` and writes
``results/tables/budget_by_dataset.tex``. Samples nothing.

Each run stores, for one-shot and for grouped sampling, the mean absolute
error of a draw (A) and the mean distance between two draws (S). The expected
CRPS of n draws is A - (n - 1) / (2 n) * S, so the score at any number of
draws follows from the stored 4-draw run. One grouped draw costs three
one-shot draws, so equal compute compares n grouped draws with 3 n one-shot
draws.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASETS = {
    "electricity_mixed": "Electricity (mixed)",
    "electricity": "Electricity",
    "traffic": "Traffic",
    "beijing_air": "Beijing Air",
    "aqi36": "AQI-36",
    "physionet": "PhysioNet",
}
MODELS = {
    "CSDI": "_csdi_size",
    "PriSTI": "_pristi_csdi_size",
    "SSSD": "_sssd_csdi_size",
}
# (column heading, grouped draws, one-shot draws); None is the limit of many draws.
BUDGETS = [
    ("4 v.\\ 4", 4, 4),
    ("4 v.\\ 12", 4, 12),
    ("16 v.\\ 48", 16, 48),
    ("33 v.\\ 100", 33, 100),
    ("100 v.\\ 300", 100, 300),
    ("$n \\to \\infty$", None, None),
]


def samplers(run: dict) -> tuple[dict, dict]:
    """One-shot and grouped scores; whole-series data sets use other keys."""
    if "test" in run:
        return run["test"], run["test_grouped"]
    return run["all"], run["all_grouped"]


def expected_crps(scores: dict, draws: int | None) -> float:
    share = 1.0 if draws is None else (draws - 1) / draws
    return scores["abs_error"] - share * scores["pair_distance"] / 2


def changes(results: Path) -> dict[tuple[str, str], list[float]]:
    """Percent change of grouped against one-shot per budget, mean of the seeds."""
    table = {}
    for model, suffix in MODELS.items():
        for dataset in DATASETS:
            paths = sorted(
                (results / f"{dataset}{suffix}_spans").glob("seed[0-9].json")
            )
            if len(paths) != 3:
                raise SystemExit(
                    f"expected 3 seeds for {dataset} {model}, found {len(paths)}"
                )
            runs = [samplers(json.loads(path.read_text())) for path in paths]
            table[model, dataset] = [
                float(
                    np.mean(
                        [
                            100 * (expected_crps(g, n) / expected_crps(o, m) - 1)
                            for o, g in runs
                        ]
                    )
                )
                for _, n, m in BUDGETS
            ]
    return table


def cell(value: float) -> str:
    shown = round(value, 1) + 0.0  # no "-0.0"
    text = "0.0" if shown == 0 else f"{shown:+.1f}".replace("-", "-")
    if shown <= -10:
        return f"\\cellcolor{{better!42}}$\\mathbf{{{text}}}$"
    if shown <= -2:
        return f"\\cellcolor{{better!18}}$\\mathbf{{{text}}}$"
    return f"${text}$"


def latex(table: dict[tuple[str, str], list[float]]) -> str:
    lines = [
        "\\begin{table*}[!ht]",
        "  \\caption{Equal compute at growing budgets, by data set: change in CRPS in",
        "    percent of $n$ grouped draws against $3n$ one-shot draws (negative:",
        "    grouped is better), mean of three seeds, span grouping, all diffusion",
        "    steps. Column headings give grouped v.\\ one-shot draws; the first and",
        "    last columns are equal-draw comparisons. No column was sampled at its",
        "    budget: all are computed from the stored 4-draw runs with the",
        "    expected-score formula of \\cref{sec:equal-compute}. This table uses",
        "    the energy form of the CRPS on standardised values, so its first",
        "    column differs from \\cref{tab:main}. Bold: grouped sampling is at",
        "    least 2\\% better. Shading",
        "    gives the size of that gain: \\colorbox{better!18}{2--10\\%},",
        "    \\colorbox{better!42}{10\\% or more}. Cells where one-shot sampling is",
        "    better are not marked.}",
        "  \\label{tab:budget-datasets}",
        "  \\begin{center}",
        "    \\begin{small}",
        "      \\begin{tabular}{ll rrrrrr}",
        "        \\toprule",
        "        Model & Data set & "
        + " & ".join(name for name, _, _ in BUDGETS)
        + " \\\\",
    ]
    for model in MODELS:
        lines.append("        \\midrule")
        rows = [table[model, dataset] for dataset in DATASETS]
        for index, (dataset, label) in enumerate(DATASETS.items()):
            first = model if index == 0 else ""
            cells = " & ".join(cell(v) for v in table[model, dataset])
            lines.append(f"        {first} & {label} & {cells} \\\\")
        means = " & ".join(cell(v) for v in np.mean(rows, axis=0))
        lines.append("        \\cmidrule(l){2-8}")
        lines.append(f"         & Mean & {means} \\\\")
    lines += [
        "        \\bottomrule",
        "      \\end{tabular}",
        "    \\end{small}",
        "  \\end{center}",
        "  \\vskip -0.1in",
        "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results", type=Path, default=REPO / "results" / "fully_trained"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "results" / "tables" / "budget_by_dataset.tex",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(latex(changes(args.results)))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
