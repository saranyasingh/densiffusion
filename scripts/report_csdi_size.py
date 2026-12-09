"""Figures for the runs at the CSDI paper's model size and training length.

    uv run --with matplotlib python scripts/report_csdi_size.py \
        --results densiffusion_results

Reads ``<results>/<dataset>_csdi_size/``, ``<dataset>_csdi_size_s2000/``,
``<dataset>_pristi_csdi_size/`` and ``<dataset>_sssd_csdi_size/`` (the folders
written by ``scripts/modal_csdi_size.py``; they are on the branch
``jeffrey/grouped-suite-results``) and the suite's own CSDI results in
``outputs/grouped_suite/``. Writes ``outputs/csdi_size/figures/*.png``.
Nothing is recomputed from draws.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_grouped_suite as rep  # noqa: E402

DATASETS = rep.DATASETS
MODELS = rep.MODELS
NAME = rep.MODEL_NAME
FOLDER = {
    "csdi": "_csdi_size",
    "pristi": "_pristi_csdi_size",
    "sssd": "_sssd_csdi_size",
}
GAP_SETS = ("electricity_mixed", "electricity", "traffic", "beijing_air")


def seeds(folder: Path) -> list[dict]:
    """The joint scores of every finished seed in a results folder."""
    out = []
    for seed in (0, 1, 2):
        path = folder / f"seed{seed}.json"
        if not path.exists():
            continue
        run = json.loads(path.read_text())
        out.append(run[next(key for key in run if key.endswith("_joint"))])
    return out


def change(joint: list[dict], metric: str) -> tuple[float, float, list[float]]:
    """Mean percentage change, its standard error, and the change of each seed."""
    rows = [j["changes"]["grouped_vs_one_shot"][metric] for j in joint]
    each = [100 * row["change"] for row in rows]
    error = [100 * row["standard_error"] for row in rows]
    return (
        float(np.mean(each)),
        float(np.sqrt(np.sum(np.square(error))) / len(error)),
        each,
    )


def score(joint: list[dict], sampler: str, metric: str = "crps") -> float:
    return float(np.mean([j[sampler][metric] for j in joint]))


def save(figure, path: Path, plt, top: float = 0.93) -> None:
    figure.tight_layout(rect=(0, 0, 1, top))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)
    print(path.relative_to(REPO) if path.is_relative_to(REPO) else path)


def figure_grid(large: dict, path: Path, plt) -> None:
    """Mean CRPS change of every fully trained job, as a coloured grid."""
    figure, axis = plt.subplots(figsize=(8.4, 4.6))
    passed = 0
    for row, dataset in enumerate(DATASETS):
        for column, model in enumerate(MODELS):
            mean, error, each = change(large[dataset, model], "crps")
            strength = min(abs(mean) / 12, 1)
            base = rep.BLUE if mean < 0 else rep.RED
            rule = all(value <= -rep.BAR for value in each)
            passed += rule
            axis.add_patch(
                plt.Rectangle(
                    (column, -row), 0.94, 0.9, color=base, alpha=0.12 + 0.78 * strength
                )
            )
            if rule:
                axis.add_patch(
                    plt.Rectangle(
                        (column, -row),
                        0.94,
                        0.9,
                        fill=False,
                        edgecolor=rep.INK,
                        linewidth=2,
                    )
                )
            axis.text(
                column + 0.47,
                -row + 0.45,
                f"{rep.signed(mean)} ± {error:.1f}",
                ha="center",
                va="center",
                fontsize=10.5,
                color="#ffffff" if strength > 0.6 else rep.INK,
                fontweight="bold" if rule else "normal",
            )
        axis.text(
            -0.08,
            -row + 0.45,
            dataset,
            ha="right",
            va="center",
            fontsize=10,
            color=rep.INK,
        )
    for column, model in enumerate(MODELS):
        axis.text(
            column + 0.47, 1.08, NAME[model], ha="center", fontsize=11, color=rep.INK
        )
    axis.text(
        0,
        -len(DATASETS) + 0.62,
        "CRPS change, one-shot to grouped (mean of 3 seeds ± standard error). "
        "Blue is better.\n"
        f"Outlined: at least {rep.BAR:.0f}% better in every seed.",
        fontsize=9,
        color=rep.INK_2,
        va="top",
    )
    axis.set_xlim(-1.35, 3.05)
    axis.set_ylim(-len(DATASETS) + 0.1, 1.45)
    axis.axis("off")
    rep.headline(
        figure,
        f"Fully trained: {passed} of {len(DATASETS) * len(MODELS)} jobs pass the rule, "
        "all on long shared gaps",
        size=13,
    )
    save(figure, path, plt)


def figure_tally(large: dict, path: Path, plt) -> None:
    """One square per fully trained model: is grouped better?"""
    figure, axis = plt.subplots(figsize=(8.2, 4.3))
    total = wins = 0
    for row, dataset in enumerate(DATASETS):
        column = 0
        for model in MODELS:
            for value in change(large[dataset, model], "crps")[2]:
                total += 1
                wins += value < 0
                axis.add_patch(
                    plt.Rectangle(
                        (column, -row),
                        0.86,
                        0.86,
                        color=rep.BLUE if value < 0 else rep.RED,
                    )
                )
                column += 1
            column += 1
        axis.text(
            -0.4,
            -row + 0.43,
            dataset,
            ha="right",
            va="center",
            fontsize=10,
            color=rep.INK,
        )
    for k, model in enumerate(MODELS):
        axis.text(
            4 * k + 1.43, 1.25, NAME[model], ha="center", fontsize=10.5, color=rep.INK
        )
    axis.text(0, -len(DATASETS) + 0.55, "■ grouped better", color=rep.BLUE, fontsize=10)
    axis.text(4.6, -len(DATASETS) + 0.55, "■ grouped worse", color=rep.RED, fontsize=10)
    axis.text(
        9.2,
        -len(DATASETS) + 0.55,
        "one square = one seed",
        color=rep.INK_2,
        fontsize=9.5,
    )
    axis.set_xlim(-4.6, 11.4)
    axis.set_ylim(-len(DATASETS) + 0.3, 1.9)
    axis.set_aspect("equal")
    axis.axis("off")
    rep.headline(
        figure, f"Fully trained: grouped has the lower CRPS in {wins} of {total} models"
    )
    save(figure, path, plt)


def figure_training(stages: dict, path: Path, plt) -> None:
    """CSDI: the gain at three stages of size and training."""
    labels = (
        "Small model\n2,000 steps",
        "Large model\n2,000 steps",
        "Large model\nfully trained",
    )
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    rep.style(axis)
    means = np.array(
        [[change(stages[k][d], "crps")[0] for k in range(3)] for d in DATASETS]
    )
    order = np.argsort(means[:, 2])
    spots = means[order, 2].copy()
    for k in range(1, len(spots)):
        spots[k] = max(spots[k], spots[k - 1] + 1.0)
    for row in means:
        axis.plot(
            range(3),
            row,
            color=rep.INK_2,
            alpha=0.35,
            linewidth=1.2,
            marker="o",
            markersize=4,
        )
    for k, spot in zip(order, spots, strict=True):
        axis.text(2.06, spot, DATASETS[k], fontsize=8.5, color=rep.INK_2, va="center")
    overall = means.mean(0)
    axis.plot(range(3), overall, color=rep.BLUE, linewidth=3, marker="o", markersize=9)
    for k, value in enumerate(overall):
        axis.text(
            k,
            value - 1.6,
            rep.signed(value),
            ha="center",
            va="top",
            fontsize=12,
            color=rep.BLUE,
            fontweight="bold",
        )
    axis.axhline(0, color=rep.INK_2, linewidth=1)
    axis.set_xticks(range(3), labels, fontsize=10, color=rep.INK)
    axis.set_xlim(-0.3, 2.75)
    axis.set_ylabel("CRPS change, one-shot to grouped (%)", color=rep.INK_2, fontsize=9)
    axis.set_xlabel(
        "Thick line: mean of six data sets. Thin lines: each data set "
        "(mean of 3 seeds). Below zero is better.",
        color=rep.INK_2,
        fontsize=8.5,
    )
    rep.headline(figure, "CSDI: the gain goes away with training, not with model size")
    save(figure, path, plt)


def figure_pristi(large: dict, path: Path, plt) -> None:
    """PriSTI on the gap-mask sets: one-shot and grouped CRPS, with CSDI for scale."""
    sets = ("electricity", "electricity_mixed", "traffic")
    figure, axes = plt.subplots(1, 3, figsize=(9.6, 4.2))
    for axis, dataset in zip(axes, sets, strict=True):
        rep.style(axis)
        one = score(large[dataset, "pristi"], "one_shot")
        grouped = score(large[dataset, "pristi"], "grouped")
        csdi = score(large[dataset, "csdi"], "one_shot")
        axis.bar(
            [0, 1],
            [one, grouped],
            width=0.62,
            color=[rep.SAMPLER_COLOR["one_shot"], rep.SAMPLER_COLOR["grouped"]],
        )
        for x, value in ((0, one), (1, grouped)):
            axis.text(
                x,
                value,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
                color=rep.INK,
            )
        axis.hlines(csdi, -0.55, 1.5, color=rep.INK, linewidth=1.2, linestyle="--")
        axis.text(
            1.5,
            csdi,
            f" CSDI\n one-shot\n {csdi:.3f}",
            ha="left",
            va="center",
            fontsize=8.5,
            color=rep.INK,
        )
        mean, error, _ = change(large[dataset, "pristi"], "crps")
        axis.set_title(
            f"{dataset}\n{rep.signed(mean)} ± {error:.1f}", fontsize=10.5, color=rep.INK
        )
        axis.set_xticks([0, 1], ["One-shot", "Grouped"], fontsize=9.5, color=rep.INK)
        axis.set_ylim(0, 1.22 * max(one, csdi))
        axis.set_xlim(-0.55, 2.35)
    axes[0].set_ylabel("CRPS (lower is better)", color=rep.INK_2, fontsize=9)
    rep.headline(
        figure,
        "Fully trained PriSTI: grouped is better in every seed on these three sets",
    )
    save(figure, path, plt, top=0.92)


def figure_totals(large: dict, path: Path, plt) -> None:
    """CSDI on the gap-mask sets: per-sensor score against the total over sensors."""
    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    rep.style(axis)
    rows = np.arange(len(GAP_SETS))[::-1]
    for offset, metric, color, label in (
        (0.17, "crps", rep.INK_2, "Each sensor (CRPS)"),
        (-0.17, "crps_sum", rep.BLUE, "Total over sensors (CRPS-sum)"),
    ):
        values = [change(large[d, "csdi"], metric) for d in GAP_SETS]
        axis.barh(
            rows + offset,
            [v[0] for v in values],
            height=0.32,
            color=color,
            xerr=[v[1] for v in values],
            error_kw={"ecolor": rep.INK, "linewidth": 1},
            label=label,
        )
        for row, (mean, error, _) in zip(rows, values, strict=True):
            axis.text(
                min(mean - error, 0) - 0.3,
                row + offset,
                rep.signed(mean),
                ha="right",
                va="center",
                fontsize=9.5,
                color=rep.INK,
            )
    axis.axvline(0, color=rep.INK_2, linewidth=1)
    axis.set_yticks(rows, GAP_SETS)
    axis.tick_params(axis="y", labelsize=10, labelcolor=rep.INK)
    axis.set_xlim(-12.5, 4)
    axis.set_xlabel(
        "Change, one-shot to grouped (%, mean of 3 seeds, bar = standard error). "
        "Left of zero is better.",
        color=rep.INK_2,
        fontsize=9,
    )
    axis.legend(
        frameon=False, fontsize=9.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2
    )
    rep.headline(
        figure,
        "Fully trained CSDI: totals over sensors improve where single sensors do not",
    )
    save(figure, path, plt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=REPO / "densiffusion_results")
    parser.add_argument(
        "--suite", type=Path, default=REPO / "outputs" / "grouped_suite"
    )
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "csdi_size")
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    large = {
        (d, m): seeds(args.results / f"{d}{FOLDER[m]}")
        for d in DATASETS
        for m in MODELS
    }
    missing = [key for key, value in large.items() if len(value) != 3]
    if missing:
        raise SystemExit(f"not three seeds in: {missing}")
    stages = (
        {d: seeds(args.suite / d / "csdi") for d in DATASETS},
        {d: seeds(args.results / f"{d}_csdi_size_s2000") for d in DATASETS},
        {d: large[d, "csdi"] for d in DATASETS},
    )
    figures = args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure_grid(large, figures / "full_training_grid.png", plt)
    figure_tally(large, figures / "full_training_tally.png", plt)
    figure_training(stages, figures / "csdi_training_length.png", plt)
    figure_pristi(large, figures / "pristi_full_training.png", plt)
    figure_totals(large, figures / "csdi_totals.png", plt)


if __name__ == "__main__":
    main()
