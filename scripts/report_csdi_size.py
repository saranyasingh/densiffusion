"""Figures for the runs at the CSDI paper's model size and training length.

    uv run --with matplotlib python scripts/report_csdi_size.py \
        --results results/fully_trained

Reads ``<results>/<dataset>_csdi_size/``, ``<dataset>_csdi_size_s2000/``,
``<dataset>_pristi_csdi_size/`` and ``<dataset>_sssd_csdi_size/`` (the folders
written by ``scripts/modal_csdi_size.py``; they are on the branch
``jeffrey/grouped-suite-results``) and the suite's own CSDI results in
``results/suite_2000_steps/``. Writes ``results/figures/*.png``.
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


BLOCK_SETS = ("metr_la_block", "pems_bay_block", "intel_lab_block", "aqi36_block")


def figure_grid(
    large: dict,
    path: Path,
    plt,
    title: str | None = None,
    extra: tuple = (),
    values: dict | None = None,
    note: str | None = None,
) -> None:
    """Mean CRPS change of every fully trained job, as a coloured grid.

    ``extra``: data sets with the block-missing mask, drawn as rows after the
    suite's six.
    """
    rows = (*DATASETS, *extra)
    figure, axis = plt.subplots(figsize=(8.4, 4.6 + 0.62 * len(extra)))
    passed = 0
    for row, dataset in enumerate(rows):
        for column, model in enumerate(MODELS):
            known = (
                (dataset, model) in values
                if values is not None
                else len(large.get((dataset, model), ())) == 3
            )
            if not known:
                axis.add_patch(
                    plt.Rectangle((column, -row), 0.94, 0.9, color=rep.AXIS, alpha=0.35)
                )
                axis.text(
                    column + 0.47,
                    -row + 0.45,
                    "not run",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    color=rep.INK_2,
                )
                continue
            if values is not None:
                mean, error = values[dataset, model]
            else:
                mean, error, _ = change(large[dataset, model], "crps")
            strength = min(abs(mean) / 12, 1)
            base = rep.BLUE if mean < 0 else rep.RED
            rule = mean <= -rep.BAR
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
        -len(rows) + 0.62,
        (
            note
            or "CRPS change, one-shot to grouped (mean of 3 seeds ± standard error). "
            "Blue is better.\n"
        )
        + f"Outlined: at least {rep.BAR:.0f}% better on average."
        + (
            "\n_block: PriSTI's block-missing mask (1 to 4 hours per sensor)."
            if extra
            else ""
        ),
        fontsize=9,
        color=rep.INK_2,
        va="top",
    )
    axis.set_xlim(-1.35, 3.05)
    axis.set_ylim(-len(rows) + (-0.15 if extra else 0.1), 1.45)
    axis.axis("off")
    rep.headline(
        figure,
        title
        or f"Fully trained: {passed} of {len(rows) * len(MODELS)} jobs improve "
        "by 2% or more"
        + ("" if extra else ", all on long shared gaps"),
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


SPLIT = "same_side_predicted_same_time_cross"
SPLIT_TRUTH = "same_side_realised_same_time_cross"


def agreement(joint: list[dict], sampler: str) -> float:
    """Share of split pairs on the same side of their medians, in percent."""
    if sampler == "truth":
        return 100 * score(joint, "one_shot", SPLIT_TRUTH)
    return 100 * score(joint, sampler, SPLIT)


def figure_coherence_jobs(large: dict, path: Path, plt) -> None:
    """Split-pair agreement of the three samplers in every fully trained job."""
    figure, axes = plt.subplots(1, 3, figsize=(10.4, 4.3), sharey=True)
    rows = np.arange(len(DATASETS))[::-1]
    for axis, model in zip(axes, MODELS, strict=True):
        rep.style(axis)
        for row, dataset in zip(rows, DATASETS, strict=True):
            joint = large[dataset, model]
            one, grouped = agreement(joint, "one_shot"), agreement(joint, "grouped")
            axis.plot([grouped, one], [row, row], color=rep.AXIS, linewidth=5, zorder=1)
            axis.scatter(
                grouped, row, s=95, color=rep.SAMPLER_COLOR["grouped"], zorder=3
            )
            axis.scatter(one, row, s=150, color=rep.SAMPLER_COLOR["one_shot"], zorder=3)
            axis.scatter(
                agreement(joint, "repaired"),
                row,
                s=38,
                color=rep.SAMPLER_COLOR["repaired"],
                zorder=4,
            )
            axis.plot(
                [agreement(joint, "truth")] * 2,
                [row - 0.3, row + 0.3],
                color=rep.INK,
                linewidth=2,
                zorder=2,
            )
        axis.axvline(50, color=rep.INK_2, linewidth=1, linestyle="--")
        axis.set_title(NAME[model], fontsize=11, color=rep.INK)
        axis.set_xlim(44, 80)
        axis.set_ylim(-0.6, len(DATASETS) - 0.4)
    axes[0].set_yticks(rows, DATASETS)
    axes[0].tick_params(axis="y", labelsize=10, labelcolor=rep.INK)
    axes[1].set_xlabel(
        "Split pairs moving the same way (%, mean of 3 seeds). Pink: grouped. "
        "Purple with green centre: one-shot and re-paired. Black tick: truth.",
        color=rep.INK_2,
        fontsize=9,
    )
    rep.headline(
        figure,
        "Fully trained: grouping still cuts split pairs to 50%, "
        "re-pairing still restores them",
        size=13,
    )
    save(figure, path, plt, top=0.92)


def figure_coherence_models(large: dict, path: Path, plt) -> None:
    """Mean split-pair agreement per model and sampler."""
    figure, axis = plt.subplots(figsize=(8.4, 4.4))
    rep.style(axis)
    axis.grid(False)
    order = ("one_shot", "grouped", "repaired")
    for k, model in enumerate(MODELS):
        values = [
            float(np.mean([agreement(large[d, model], s) for d in DATASETS]))
            for s in order
        ]
        truth = float(np.mean([agreement(large[d, model], "truth") for d in DATASETS]))
        for j, (sampler, value) in enumerate(zip(order, values, strict=True)):
            x = k + 0.25 * (j - 1)
            axis.bar(x, value, width=0.22, color=rep.SAMPLER_COLOR[sampler])
            axis.text(
                x,
                41,
                f"{value:.0f}%",
                ha="center",
                fontsize=10,
                color="#ffffff",
                fontweight="bold",
            )
        axis.plot([k - 0.4, k + 0.4], [truth, truth], color=rep.INK, linewidth=2)
        axis.text(
            k,
            truth + 0.4,
            f"truth {truth:.0f}%",
            ha="center",
            fontsize=9,
            color=rep.INK,
        )
    axis.axhline(50, color=rep.INK_2, linewidth=1, linestyle="--")
    axis.set_xticks(
        range(len(MODELS)), [NAME[m] for m in MODELS], fontsize=11, color=rep.INK
    )
    axis.set_ylim(40, 66)
    axis.set_xlim(-0.55, 2.95)
    axis.set_ylabel("Split pairs moving the same way (%)", color=rep.INK_2, fontsize=9)
    for j, sampler in enumerate(order):
        axis.text(
            -0.5 + 0.75 * j,
            64.6,
            "■ " + rep.SAMPLER_NAME[sampler],
            color=rep.SAMPLER_COLOR[sampler],
            fontsize=10,
        )
    axis.set_xlabel(
        "Mean of six data sets, 3 seeds each. "
        "Dashed line: 50%, no link between sensors.",
        color=rep.INK_2,
        fontsize=9,
    )
    rep.headline(
        figure,
        "Fully trained PriSTI has no link between sensors to lose; CSDI and SSSD do",
    )
    save(figure, path, plt)


def figure_repair_totals(large: dict, path: Path, plt) -> None:
    """CRPS-sum of grouped and re-paired against one-shot, every job."""
    jobs = [(d, m) for m in MODELS for d in DATASETS]
    figure, axis = plt.subplots(figsize=(8.6, 0.33 * len(jobs) + 1.7))
    rep.style(axis)
    rows = np.arange(len(jobs))[::-1]
    widest = 0.0
    for row, key in zip(rows, jobs, strict=True):
        one = score(large[key], "one_shot", "crps_sum")
        grouped = 100 * (score(large[key], "grouped", "crps_sum") / one - 1)
        repaired = 100 * (score(large[key], "repaired", "crps_sum") / one - 1)
        widest = max(widest, abs(repaired - grouped))
        axis.plot(
            [grouped, repaired], [row, row], color=rep.AXIS, linewidth=3, zorder=1
        )
        axis.scatter(grouped, row, s=80, color=rep.SAMPLER_COLOR["grouped"], zorder=3)
        axis.scatter(repaired, row, s=30, color=rep.SAMPLER_COLOR["repaired"], zorder=4)
    axis.axvline(0, color=rep.INK_2, linewidth=1)
    axis.set_yticks(rows, [f"{d}  ·  {NAME[m]}" for d, m in jobs])
    axis.tick_params(axis="y", labelsize=9.5, labelcolor=rep.INK)
    axis.set_xlabel(
        "CRPS-sum against one-shot (%, mean of 3 seeds). Pink: grouped. "
        "Green: re-paired. "
        "Left of zero is better.",
        color=rep.INK_2,
        fontsize=9,
    )
    rep.headline(
        figure,
        "Fully trained: re-pairing moves CRPS-sum by at most "
        f"{widest:.1f} points in any job",
    )
    save(figure, path, plt, top=0.95)


KINDS = (
    ("Long shared gaps", GAP_SETS),
    ("Scattered gaps", ("aqi36", "physionet")),
)


def figure_gap_kind(large: dict, path: Path, plt) -> None:
    """One dot per fully trained job, by the kind of gap in its data set."""
    figure, axis = plt.subplots(figsize=(8.8, 4.0))
    rep.style(axis)
    for row, (_, sets) in zip((1, 0), KINDS, strict=True):
        values = []
        for k, model in enumerate(MODELS):
            each = [change(large[d, model], "crps")[0] for d in sets]
            values += each
            axis.scatter(
                each,
                [row + 0.16 * (1 - k)] * len(each),
                s=95,
                color=rep.MODEL_COLOR[model],
                alpha=0.9,
                zorder=3,
            )
        mean = float(np.mean(values))
        better = sum(value < 0 for value in values)
        axis.plot(
            [mean, mean],
            [row - 0.36, row + 0.36],
            color=rep.INK,
            linewidth=2.5,
            zorder=2,
        )
        axis.text(
            mean,
            row + 0.4,
            f"mean {rep.signed(mean)}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            color=rep.INK,
            fontweight="bold",
        )
        axis.text(
            11.6,
            row,
            f"better in\n{better} of {len(values)} jobs",
            ha="left",
            va="center",
            fontsize=10,
            color=rep.BLUE if better > len(values) / 2 else rep.RED,
        )
    axis.axvline(0, color=rep.INK_2, linewidth=1)
    axis.set_yticks(
        (1, 0),
        [
            "Long shared gaps\n(electricity_mixed, electricity,\ntraffic, beijing_air)",
            "Scattered gaps\n(aqi36, physionet)",
        ],
    )
    axis.tick_params(axis="y", labelsize=9.5, labelcolor=rep.INK)
    axis.set_ylim(-0.6, 1.75)
    axis.set_xlim(-18.5, 15.5)
    for k, model in enumerate(MODELS):
        axis.text(
            -18 + 3.4 * k,
            -0.52,
            "● " + NAME[model],
            color=rep.MODEL_COLOR[model],
            fontsize=10,
        )
    axis.set_xlabel(
        "CRPS change, one-shot to grouped (%, mean of 3 seeds, one dot per job). "
        "Left of zero is better.",
        color=rep.INK_2,
        fontsize=9,
    )
    rep.headline(
        figure, "Fully trained: grouping wins on long shared gaps, not scattered ones"
    )
    save(figure, path, plt)


def two_settings(rows, first, second, names, title, note, path, plt) -> None:
    """One row per data set, one dot per setting: the mean CRPS change."""
    figure, axis = plt.subplots(figsize=(8.6, 0.55 * len(rows) + 1.9))
    rep.style(axis)
    spots = np.arange(len(rows))[::-1]
    colors = (rep.INK_2, rep.BLUE)
    for spot, a, b in zip(spots, first, second, strict=True):
        axis.plot([a, b], [spot, spot], color=rep.AXIS, linewidth=3, zorder=1)
        axis.scatter(a, spot, s=70, color=colors[0], zorder=3)
        axis.scatter(b, spot, s=110, color=colors[1], zorder=4)
        axis.text(
            b + (-0.5 if b <= a else 0.5),
            spot + 0.26,
            rep.signed(b),
            ha="right" if b <= a else "left",
            va="center",
            fontsize=9.5,
            color=rep.BLUE,
            fontweight="bold",
        )
        axis.text(
            a + (0.5 if b <= a else -0.5),
            spot - 0.28,
            rep.signed(a),
            ha="left" if b <= a else "right",
            va="center",
            fontsize=8.5,
            color=rep.INK_2,
        )
    axis.axvline(0, color=rep.INK_2, linewidth=1)
    axis.set_yticks(spots, rows)
    axis.tick_params(axis="y", labelsize=10, labelcolor=rep.INK)
    axis.set_ylim(-0.7, len(rows) - 0.3)
    low, high = min(*first, *second), max(*first, *second)
    axis.set_xlim(low - 0.22 * (high - low) - 1, high + 0.22 * (high - low) + 1)
    axis.legend(
        handles=[
            plt.Line2D([], [], marker="o", linestyle="", color=color, label=name)
            for color, name in zip(colors, names, strict=True)
        ],
        frameon=False,
        fontsize=9.5,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=2,
    )
    axis.set_xlabel(note, color=rep.INK_2, fontsize=9)
    rep.headline(figure, title, size=13)
    save(figure, path, plt, top=0.94)


NOTE = "CRPS change against one-shot (%, mean of 3 seeds). Left of zero is better."


def mean_change(joint: list[dict]) -> float:
    return change(joint, "crps")[0]


def figure_equal_cost(large: dict, results: Path, path: Path, plt) -> None:
    """PriSTI: grouped with 4 draws against one-shot with 4 and with 12 draws."""
    rows, same, equal = [], [], []
    for dataset in DATASETS:
        more = seeds(results / f"{dataset}_pristi_csdi_size_draws12")
        if len(more) != 3:
            continue
        base = large[dataset, "pristi"]
        rows.append(dataset)
        same.append(mean_change(base))
        equal.append(
            float(
                np.mean(
                    [
                        100 * (a["grouped"]["crps"] / b["one_shot"]["crps"] - 1)
                        for a, b in zip(base, more, strict=True)
                    ]
                )
            )
        )
    if not rows:
        return
    held = sum(value < 0 for value in equal)
    two_settings(
        rows,
        same,
        equal,
        ("Against one-shot, 4 draws", "Against one-shot, 12 draws (equal cost)"),
        "PriSTI at equal compute: grouped stays ahead on "
        f"{held} of {len(rows)} data sets",
        "CRPS change of grouped sampling with 4 draws (%, mean of 3 seeds). "
        "Left of zero is better.",
        path,
        plt,
    )


def figure_variant(large, results, suffix, names, title, path, plt) -> None:
    """CSDI: the suite's setting against one changed setting, per data set."""
    rows, first, second = [], [], []
    for dataset in DATASETS:
        other = seeds(results / f"{dataset}_csdi_size{suffix}")
        if len(other) != 3:
            continue
        rows.append(dataset)
        first.append(mean_change(large[dataset, "csdi"]))
        second.append(mean_change(other))
    if rows:
        two_settings(rows, first, second, names, title, NOTE, path, plt)


def figure_time_steps(large: dict, results: Path, path: Path, plt) -> None:
    """Scattered gaps: grouping by run against grouping by whole time step."""
    rows, first, second = [], [], []
    for dataset in DATASETS:
        other = seeds(results / f"{dataset}_csdi_size_steps")
        if len(other) != 3:
            continue
        rows.append(dataset)
        first.append(mean_change(large[dataset, "csdi"]))
        second.append(mean_change(other))
    if rows:
        two_settings(
            rows,
            first,
            second,
            ("Groups of runs (the suite's)", "Groups of whole time steps"),
            "CSDI, whole time steps: better on physionet, worse on aqi36 and traffic",
            NOTE,
            path,
            plt,
        )


GROUPINGS = (
    ("", "Runs\n(the suite's)"),
    ("_steps", "Whole\ntime steps"),
    ("_spans", "Spans"),
)


def grouping_table(large: dict, results: Path) -> dict:
    """CSDI's CRPS change for every grouping with three finished seeds."""
    table = {}
    for dataset in DATASETS:
        for suffix, _ in GROUPINGS:
            joint = (
                large[dataset, "csdi"]
                if not suffix
                else seeds(results / f"{dataset}_csdi_size{suffix}")
            )
            if len(joint) == 3:
                table[dataset, suffix] = change(joint, "crps")
    return table


def figure_grouping_grid(large: dict, results: Path, path: Path, plt) -> None:
    """Six data sets by four groupings: the mean CRPS change of fully trained CSDI."""
    table = grouping_table(large, results)
    if not any(suffix for _, suffix in table):
        return
    figure, axis = plt.subplots(figsize=(8.0, 4.9))
    limit = 12.0
    for row, dataset in enumerate(DATASETS):
        for column, (suffix, _) in enumerate(GROUPINGS):
            if (dataset, suffix) not in table:
                continue
            mean, _, each = table[dataset, suffix]
            shade = min(abs(mean), limit) / limit
            color = (
                plt.cm.Blues(0.15 + 0.6 * shade)
                if mean < 0
                else plt.cm.Reds(0.15 + 0.6 * shade)
            )
            axis.add_patch(
                plt.Rectangle((column, row), 1, 1, color=color, ec="white", lw=2)
            )
            ink = "white" if shade > 0.7 else rep.INK
            axis.text(
                column + 0.5,
                row + 0.42,
                rep.signed(mean),
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color=ink,
            )
            better = sum(value < 0 for value in each)
            axis.text(
                column + 0.5,
                row + 0.74,
                f"{better} of 3 seeds better",
                ha="center",
                va="center",
                fontsize=7.5,
                color=ink,
            )
    axis.set_xlim(0, len(GROUPINGS))
    axis.set_ylim(len(DATASETS), 0)
    axis.set_xticks(np.arange(len(GROUPINGS)) + 0.5, [name for _, name in GROUPINGS])
    axis.set_yticks(np.arange(len(DATASETS)) + 0.5, DATASETS)
    axis.xaxis.tick_top()
    axis.tick_params(length=0, labelsize=10, labelcolor=rep.INK)
    for side in axis.spines.values():
        side.set_visible(False)
    figure.suptitle(
        "Fully trained CSDI: no grouping wins everywhere; "
        "spans never loses by more than 0.4%",
        fontsize=12.5,
        fontweight="bold",
        color=rep.INK,
        x=0.02,
        ha="left",
    )
    figure.text(
        0.02,
        0.02,
        "CRPS change against one-shot (%, mean of 3 seeds). "
        "Blue is better, red is worse.",
        fontsize=9,
        color=rep.INK_2,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def figure_scattered_grouping(large: dict, results: Path, path: Path, plt) -> None:
    """The two scattered-gap sets: CRPS change under three groupings."""
    table = grouping_table(large, results)
    sets = KINDS[1][1]
    kinds = GROUPINGS
    if any((dataset, suffix) not in table for dataset in sets for suffix, _ in kinds):
        return
    figure, axes = plt.subplots(1, len(sets), figsize=(9.2, 4.0), sharey=True)
    for axis, dataset in zip(axes, sets, strict=True):
        rep.style(axis)
        axis.grid(False)
        best = min(table[dataset, suffix][0] for suffix, _ in kinds)
        for spot, (suffix, _) in enumerate(kinds):
            mean, error, each = table[dataset, suffix]
            color = rep.BLUE if mean < 0 else rep.RED
            axis.bar(
                spot, mean, width=0.62, color=color, alpha=1.0 if mean == best else 0.55
            )
            axis.errorbar(
                spot, mean, yerr=error, color=rep.INK, linewidth=1.2, capsize=3
            )
            axis.scatter([spot] * 3, each, s=14, color=rep.INK, zorder=4)
            top = (
                max(mean + error, max(each))
                if mean > 0
                else min(mean - error, min(each))
            )
            axis.text(
                spot,
                top + (0.5 if mean > 0 else -0.5),
                rep.signed(mean),
                ha="center",
                va="bottom" if mean > 0 else "top",
                fontsize=12,
                fontweight="bold",
                color=color,
            )
        axis.axhline(0, color=rep.INK, linewidth=1.2)
        axis.set_xticks(
            range(len(kinds)), [name.replace("\n", " ") for _, name in kinds]
        )
        axis.tick_params(axis="x", labelsize=9.5, labelcolor=rep.INK)
        axis.set_title(dataset, fontsize=12, color=rep.INK, loc="left")
    axes[0].set_ylabel(
        "CRPS change against one-shot (%)", fontsize=9.5, color=rep.INK_2
    )
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(low - 3.0, high + 1.5)
    figure.suptitle(
        "Scattered gaps: the right grouping removes the loss, "
        "but it is a different one on each data set",
        fontsize=12,
        fontweight="bold",
        color=rep.INK,
        x=0.02,
        ha="left",
    )
    figure.text(
        0.02,
        0.02,
        "Fully trained CSDI, 3 seeds (dots), mean ± standard error. "
        "Below zero is better than one-shot.",
        fontsize=9,
        color=rep.INK_2,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def figure_gap_kind_simple(large: dict, path: Path, plt, blocks: tuple = ()) -> None:
    """One bar per kind of gap: the mean CRPS change over its jobs.

    ``blocks``: data sets with the block-missing mask (finished jobs only),
    drawn as a third bar.
    """
    labels = [
        "Long shared gaps\nelectricity_mixed, electricity,\ntraffic, beijing_air",
        "Scattered gaps\naqi36, physionet",
    ]
    kinds = [sets for _, sets in KINDS]
    if blocks:
        labels.append("Blocks per sensor\n" + ", ".join(blocks))
        kinds.append(blocks)
    spots = tuple(range(len(kinds) - 1, -1, -1))
    figure, axis = plt.subplots(figsize=(8.4, 1.5 * len(kinds) + 0.6))
    rep.style(axis)
    axis.grid(False)
    for row, sets in zip(spots, kinds, strict=True):
        values = [
            change(large[d, m], "crps")[0]
            for d in sets
            for m in MODELS
            if len(large[d, m]) == 3
        ]
        mean = float(np.mean(values))
        better = sum(value < 0 for value in values)
        color = rep.BLUE if mean < 0 else rep.RED
        axis.barh(row, mean, height=0.56, color=color)
        axis.text(
            mean + (-0.25 if mean < 0 else 0.25),
            row,
            rep.signed(mean),
            ha="right" if mean < 0 else "left",
            va="center",
            fontsize=22,
            color=color,
            fontweight="bold",
        )
        axis.text(
            0.3 if mean < 0 else -0.3,
            row,
            f"grouped better in\n{better} of {len(values)} jobs"
            + (
                "\n("
                + ", ".join(
                    f"{NAME[m]} {rep.signed(change(large[d, m], 'crps')[0])}"
                    for d in sets
                    for m in MODELS
                    if len(large[d, m]) == 3
                )
                + ")"
                if sets is blocks and len(sets) == 1
                else ""
            ),
            ha="left" if mean < 0 else "right",
            va="center",
            fontsize=11,
            color=rep.INK,
        )
    axis.axvline(0, color=rep.INK, linewidth=1.2)
    axis.set_yticks(spots, labels)
    axis.tick_params(axis="y", labelsize=10.5, labelcolor=rep.INK)
    axis.set_ylim(-0.55, len(kinds) - 0.45)
    axis.set_xlim(-9.5, 9.5)
    axis.set_xlabel(
        "Mean CRPS change, one-shot to grouped. Left of zero is better.\n"
        "Fully trained CSDI, PriSTI and SSSD, 3 seeds each.",
        color=rep.INK_2,
        fontsize=9,
    )
    rep.headline(
        figure, "Grouped sampling helps on long shared gaps, not on scattered ones"
    )
    save(figure, path, plt, top=0.9)


def figure_one_job(
    joint: list[dict], name: str, path: Path, plt, zoom: bool = False
) -> None:
    """Two bars for one job: the CRPS of one-shot and of grouped sampling.

    ``zoom``: the axis starts just below the lower bar, and says so.
    """
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    rep.style(axis)
    axis.grid(False)
    mean, _, each = change(joint, "crps")
    values = (score(joint, "one_shot"), score(joint, "grouped"))
    colors = (rep.INK_2, rep.BLUE if mean < 0 else rep.RED)
    gap = abs(values[0] - values[1])
    floor = np.floor((min(values) - 0.7 * gap) * 200) / 200 if zoom else 0.0
    span = max(values) - floor
    for spot, (value, color, sampler) in enumerate(
        zip(values, colors, ("one_shot", "grouped"), strict=True)
    ):
        axis.bar(spot, value - floor, width=0.58, color=color, bottom=floor)
        axis.scatter(
            [spot] * 3,
            [j[sampler]["crps"] for j in joint],
            s=16,
            color=rep.INK,
            zorder=4,
        )
        axis.text(
            spot,
            floor + (value - floor) / 2,
            f"{value:.4f}",
            ha="center",
            va="center",
            fontsize=15,
            color="#ffffff",
            fontweight="bold",
        )
    axis.annotate(
        "",
        xy=(1, values[1] + 0.04 * span),
        xytext=(0, values[0] + 0.04 * span),
        arrowprops={
            "arrowstyle": "->",
            "color": colors[1],
            "linewidth": 1.6,
            "connectionstyle": "arc3,rad=-0.25",
        },
    )
    axis.text(
        0.5,
        max(values) + 0.2 * span,
        rep.signed(mean),
        ha="center",
        fontsize=20,
        fontweight="bold",
        color=colors[1],
    )
    axis.set_xticks((0, 1), ("One-shot", "Grouped"))
    axis.tick_params(axis="x", labelsize=11.5, labelcolor=rep.INK)
    axis.set_ylim(floor, max(values) + 0.42 * span)
    axis.set_ylabel(
        "CRPS (lower is better)" + (f"; axis starts at {floor:.3f}" if zoom else ""),
        fontsize=9.5,
        color=rep.INK_2,
    )
    seeds_text = ", ".join(rep.signed(value) for value in each)
    axis.set_xlabel(
        f"Fully trained, mean of 3 seeds (dots). Change per seed: {seeds_text}.",
        color=rep.INK_2,
        fontsize=9,
    )
    rep.headline(figure, f"{name}: grouping lowers CRPS by {abs(mean):.1f}%")
    save(figure, path, plt, top=0.9)


def figure_block(blocks: dict, dataset: str, path: Path, plt) -> None:
    """One block-missing data set: the CRPS change of each model, with its seeds."""
    figure, axis = plt.subplots(figsize=(8.2, 4.2))
    rep.style(axis)
    axis.grid(False)
    models = [m for m in MODELS if len(blocks[dataset, m]) == 3]
    for spot, model in enumerate(models):
        joint = blocks[dataset, model]
        mean, error, each = change(joint, "crps")
        color = rep.BLUE if mean < 0 else rep.RED
        axis.bar(spot, mean, width=0.6, color=color)
        axis.errorbar(spot, mean, yerr=error, color=rep.INK, linewidth=1.2, capsize=3)
        axis.scatter([spot] * 3, each, s=16, color=rep.INK, zorder=4)
        edge = min(mean - error, *each) if mean < 0 else max(mean + error, *each)
        axis.text(
            spot,
            edge + (-0.4 if mean < 0 else 0.4),
            rep.signed(mean),
            ha="center",
            va="top" if mean < 0 else "bottom",
            fontsize=15,
            fontweight="bold",
            color=color,
        )
        axis.text(
            spot,
            5.4,
            f"CRPS {score(joint, 'one_shot'):.3f} → {score(joint, 'grouped'):.3f}",
            ha="center",
            fontsize=9,
            color=rep.INK_2,
        )
    axis.axhline(0, color=rep.INK, linewidth=1.2)
    axis.set_xticks(range(len(models)), [NAME[m] for m in models])
    axis.tick_params(axis="x", labelsize=11, labelcolor=rep.INK)
    axis.set_ylim(-11.5, 6.3)
    axis.set_ylabel(
        "CRPS change, one-shot to grouped (%)", fontsize=9.5, color=rep.INK_2
    )
    axis.set_xlabel(
        "Fully trained, 3 seeds (dots), mean ± standard error. Below zero is better.\n"
        "Each sensor loses stretches of 1 to 4 hours, plus 5% of single readings.",
        color=rep.INK_2,
        fontsize=9,
    )
    best = min(models, key=lambda m: change(blocks[dataset, m], "crps")[0])
    rep.headline(
        figure,
        f"{dataset} (PriSTI's own mask): grouping helps {NAME[best]} only",
    )
    save(figure, path, plt, top=0.9)


def figure_totals_clear(large: dict, path: Path, plt) -> None:
    """CSDI on the long-gap sets: per-sensor change and change of the total."""
    figure, axis = plt.subplots(figsize=(8.8, 4.3))
    rep.style(axis)
    rows = np.arange(len(GAP_SETS))[::-1]
    series = (
        ("crps", rep.INK_2, "Each sensor (CRPS)", 0.17, 60),
        ("crps_sum", rep.BLUE, "Total over sensors (CRPS-sum)", -0.17, 130),
    )
    wins = 0
    for row, dataset in zip(rows, GAP_SETS, strict=True):
        joint = large[dataset, "csdi"]
        for metric, color, _, offset, size in series:
            mean, error, each = change(joint, metric)
            axis.plot(
                [mean - error, mean + error],
                [row + offset] * 2,
                color=color,
                linewidth=2,
                alpha=0.45,
                zorder=2,
            )
            axis.scatter(mean, row + offset, s=size, color=color, zorder=3)
            axis.text(
                mean - error - 0.3,
                row + offset,
                rep.signed(mean),
                ha="right",
                va="center",
                fontsize=11 if metric == "crps_sum" else 9.5,
                color=color,
                fontweight="bold" if metric == "crps_sum" else "normal",
            )
        better = sum(value < 0 for value in change(joint, "crps_sum")[2])
        wins += better == len(joint)
        axis.text(
            4.6,
            row - 0.17,
            f"total better in\n{better} of {len(joint)} seeds",
            ha="left",
            va="center",
            fontsize=9.5,
            color=rep.BLUE if better == len(joint) else rep.INK_2,
        )
    axis.axvline(0, color=rep.INK, linewidth=1.2)
    axis.set_yticks(rows, GAP_SETS)
    axis.tick_params(axis="y", labelsize=10.5, labelcolor=rep.INK)
    axis.set_ylim(-0.6, len(GAP_SETS) - 0.4)
    axis.set_xlim(-12.5, 8.5)
    axis.legend(
        handles=[
            plt.Line2D([], [], marker="o", linestyle="", color=color, label=label)
            for _, color, label, _, _ in series
        ],
        frameon=False,
        fontsize=9.5,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=2,
    )
    axis.set_xlabel(
        "Change, one-shot to grouped (%, mean of 3 seeds; line = standard error). "
        "Left of zero is better.",
        color=rep.INK_2,
        fontsize=9,
    )
    rep.headline(
        figure,
        "Fully trained CSDI: totals over sensors improve on "
        f"{wins} of {len(GAP_SETS)} long-gap data sets",
        size=13,
    )
    save(figure, path, plt, top=0.93)


def figure_totals_bars(large: dict, path: Path, plt) -> None:
    """CSDI on the long-gap sets: two plain bars per data set."""
    figure, axis = plt.subplots(figsize=(8.4, 4.4))
    rep.style(axis)
    axis.grid(False)
    series = (
        ("crps", rep.AXIS, "Each sensor (CRPS)", -0.2),
        ("crps_sum", rep.BLUE, "Total over sensors (CRPS-sum)", 0.2),
    )
    for k, dataset in enumerate(GAP_SETS):
        for metric, color, _, offset in series:
            mean = change(large[dataset, "csdi"], metric)[0]
            axis.bar(k + offset, mean, width=0.38, color=color)
            axis.text(
                k + offset,
                mean + (-0.25 if mean < 0 else 0.25),
                rep.signed(mean),
                ha="center",
                va="top" if mean < 0 else "bottom",
                fontsize=11,
                color=rep.INK,
                fontweight="bold" if metric == "crps_sum" else "normal",
            )
    axis.axhline(0, color=rep.INK, linewidth=1.2)
    axis.spines["bottom"].set_visible(False)
    axis.set_xticks(range(len(GAP_SETS)), GAP_SETS, fontsize=10.5, color=rep.INK)
    axis.xaxis.tick_top()
    axis.tick_params(axis="x", length=0, pad=6)
    axis.set_ylim(-8.6, 2.2)
    axis.set_ylabel("Change, one-shot to grouped (%)", color=rep.INK_2, fontsize=9)
    axis.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=color, label=label)
            for _, color, label, _ in series
        ],
        frameon=False,
        fontsize=10,
        loc="lower center",
        ncol=2,
    )
    axis.set_xlabel(
        "Mean of 3 seeds. Below zero is better.", color=rep.INK_2, fontsize=9
    )
    wins = sum(change(large[d, "csdi"], "crps_sum")[0] < 0 for d in GAP_SETS)
    rep.headline(
        figure,
        "Fully trained CSDI: totals over sensors improve on "
        f"{wins} of {len(GAP_SETS)} long-gap data sets",
        size=13,
    )
    save(figure, path, plt, top=0.93)


def figure_sorted(
    jobs: dict,
    title: str,
    path: Path,
    plt,
    values: dict | None = None,
    note: str | None = None,
) -> None:
    """Every job as one bar, sorted from the largest gain to the largest loss."""
    if values is not None:
        rows = sorted((values[key][0], key) for key in values)
    else:
        rows = sorted(
            (
                (change(joint, "crps")[0], key)
                for key, joint in jobs.items()
                if len(joint) == 3
            )
        )
    figure, axis = plt.subplots(figsize=(8.6, 0.32 * len(rows) + 1.7))
    rep.style(axis)
    axis.grid(False)
    for spot, (mean, _) in enumerate(rows):
        color = (
            rep.BLUE if mean <= -rep.BAR else rep.RED if mean >= rep.BAR else "#b9b9b9"
        )
        axis.barh(spot, mean, height=0.72, color=color)
        axis.text(
            mean - 0.25 if mean < 0 else mean + 0.25,
            spot,
            f"{mean:+.1f}%",
            ha="right" if mean < 0 else "left",
            va="center",
            fontsize=9,
            color=rep.INK,
        )
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([f"{NAME[m]}  {d}" for _, (d, m) in rows], fontsize=9)
    axis.invert_yaxis()
    axis.axvline(0, color=rep.INK, linewidth=0.9)
    low = min(r[0] for r in rows)
    axis.set_xlim(min(low * 1.18, low - 3.5), max(4.0, max(r[0] for r in rows) * 1.2))
    axis.set_xlabel("CRPS change against one-shot (%, mean of 3 seeds)")
    figure.suptitle(title, fontsize=13, fontweight="bold", x=0.02, ha="left")
    figure.text(
        0.02,
        0.012,
        note
        or "Blue: 2% or more better. Grey: within 2%. Red: 2% or more worse. "
        "Span grouping (block data sets: run grouping).",
        fontsize=8.5,
        color=rep.INK_2,
    )
    figure.tight_layout(rect=(0, 0.03, 1, 0.94))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)
    print(path.relative_to(REPO) if path.is_relative_to(REPO) else path)


def figure_wins(jobs: dict, path: Path, plt) -> None:
    """One-shot against grouped CRPS for the jobs that improve by 2% or more."""
    wins = sorted(
        (change(joint, "crps")[0], key, joint)
        for key, joint in jobs.items()
        if len(joint) == 3 and change(joint, "crps")[0] <= -rep.BAR
    )
    figure, axes = plt.subplots(1, len(wins), figsize=(2.05 * len(wins), 4.3))
    for axis, (mean, (dataset, model), joint) in zip(axes, wins, strict=True):
        rep.style(axis)
        axis.grid(False)
        values = (score(joint, "one_shot"), score(joint, "grouped"))
        axis.bar((0, 1), values, width=0.7, color=(rep.INK_2, rep.BLUE))
        for spot, sampler in enumerate(("one_shot", "grouped")):
            axis.scatter(
                [spot] * 3,
                [j[sampler]["crps"] for j in joint],
                s=10,
                color=rep.INK,
                zorder=4,
            )
        axis.set_xticks((0, 1))
        axis.set_xticklabels(("One-shot", "Grouped"), fontsize=8.5)
        axis.set_yticks([])
        for side in ("left", "top", "right"):
            axis.spines[side].set_visible(False)
        axis.set_ylim(0, max(values) * 1.32)
        axis.text(
            0.5,
            max(values) * 1.16,
            f"{mean:+.1f}%",
            ha="center",
            fontsize=17,
            fontweight="bold",
            color=rep.BLUE,
        )
        axis.set_title(f"{NAME[model]}\n{dataset}", fontsize=9.5, color=rep.INK)
    seeds_better = sum(x < 0 for _, _, joint in wins for x in change(joint, "crps")[2])
    figure.suptitle(
        f"Fully trained models: the {len(wins)} jobs where grouped sampling "
        "lowers CRPS by 2% or more",
        fontsize=13,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    figure.text(
        0.02,
        0.012,
        "Bars: mean CRPS of 3 seeds (lower is better), each panel on its own "
        "scale. Dots: seeds. Span grouping (block data sets: run grouping). "
        f"Grouped is better in {seeds_better} of {3 * len(wins)} seeds.",
        fontsize=8.5,
        color=rep.INK_2,
    )
    figure.tight_layout(rect=(0, 0.03, 1, 0.92))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)
    print(path.relative_to(REPO) if path.is_relative_to(REPO) else path)


def equal_compute(grouped: list[dict], more: list[dict]) -> tuple[float, list[float]]:
    """Grouped with 4 draws against one-shot with 12: CRPS change (%), by seed."""
    each = [
        100 * (a["grouped"]["crps"] / b["one_shot"]["crps"] - 1)
        for a, b in zip(grouped, more, strict=True)
    ]
    return float(np.mean(each)), each


def figure_equal_compute_all(spans: dict, results: Path, path: Path, plt) -> None:
    """Every job twice: grouped (spans, 4 draws) against one-shot with 4 and 12."""
    rows = []
    for (dataset, model), joint in spans.items():
        more = seeds(results / f"{dataset}{FOLDER[model]}_draws12")
        if len(joint) != 3 or len(more) != 3:
            continue
        rows.append(
            (equal_compute(joint, more)[0], change(joint, "crps")[0], dataset, model)
        )
    if not rows:
        return
    rows.sort()
    figure, axis = plt.subplots(figsize=(8.8, 0.34 * len(rows) + 2.0))
    rep.style(axis)
    axis.grid(False)
    for spot, (equal, same, _, _) in enumerate(rows):
        color = (
            rep.BLUE
            if equal <= -rep.BAR
            else rep.RED
            if equal >= rep.BAR
            else "#9a9a9a"
        )
        axis.plot([same, equal], [spot, spot], color="#cfcfcf", linewidth=2, zorder=1)
        axis.scatter(
            same,
            spot,
            s=46,
            facecolor="#ffffff",
            edgecolor=rep.INK_2,
            linewidth=1.3,
            zorder=3,
        )
        axis.scatter(equal, spot, s=58, color=color, zorder=4)
        axis.text(
            equal + (0.6 if equal >= same else -0.6),
            spot,
            f"{equal:+.1f}%",
            ha="left" if equal >= same else "right",
            va="center",
            fontsize=9,
            color=rep.INK,
        )
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([f"{NAME[m]}  {d}" for _, _, d, m in rows], fontsize=9)
    axis.invert_yaxis()
    axis.axvline(0, color=rep.INK, linewidth=0.9)
    axis.set_xlim(min(r[1] for r in rows) - 2.5, max(r[0] for r in rows) + 4)
    axis.set_xlabel("CRPS change of grouped sampling, 4 draws (%, mean of 3 seeds)")
    held = sum(r[0] <= -rep.BAR for r in rows)
    figure.suptitle(
        f"Equal compute: {held} of {len(rows)} jobs still improve by 2% or more",
        fontsize=13,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    figure.text(
        0.02,
        0.012,
        "Hollow: against one-shot with 4 draws (grouped uses 3 times the model runs). "
        "Filled: against one-shot with 12 draws\n(equal model runs). Fully trained "
        "models, span grouping. Left of zero is better.",
        fontsize=8.5,
        color=rep.INK_2,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.94))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)
    print(path.relative_to(REPO) if path.is_relative_to(REPO) else path)


def figure_three_ways(spans: dict, third: dict, equal: dict, path: Path, plt) -> None:
    """Every job under the three comparisons: equal draws, and equal compute twice."""
    rows = sorted(
        (change(third[key], "crps")[0], key)
        for key in third
        if len(third[key]) == 3 and len(spans.get(key, ())) == 3
    )
    if not rows:
        return
    figure, axis = plt.subplots(figsize=(9.2, 0.36 * len(rows) + 2.3))
    rep.style(axis)
    axis.grid(False)
    marks = (
        ("Equal draws (grouped: 3 times the model calls)", "o", "#ffffff", rep.INK_2),
        ("Equal compute: grouped takes a third of the steps", "o", rep.BLUE, rep.BLUE),
        ("Equal compute: one-shot takes 3 times the draws", "D", rep.RED, rep.RED),
    )
    for spot, (by_steps, key) in enumerate(rows):
        values = [change(spans[key], "crps")[0], by_steps]
        if key in equal:
            values.append(equal[key][0])
        axis.plot(
            [min(values), max(values)],
            [spot, spot],
            color="#d6d6d6",
            linewidth=1.6,
            zorder=1,
        )
        for value, (_, shape, face, edge) in zip(values, marks, strict=False):
            axis.scatter(
                value,
                spot,
                s=44,
                marker=shape,
                facecolor=face,
                edgecolor=edge,
                linewidth=1.3,
                zorder=3,
            )
    for label, shape, face, edge in marks:
        axis.scatter(
            [],
            [],
            s=44,
            marker=shape,
            facecolor=face,
            edgecolor=edge,
            linewidth=1.3,
            label=label,
        )
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([f"{NAME[m]}  {d}" for _, (d, m) in rows], fontsize=9)
    axis.invert_yaxis()
    axis.axvline(0, color=rep.INK, linewidth=0.9)
    axis.set_xlabel(
        "CRPS change of grouped sampling against one-shot (%, mean of 3 seeds)"
    )
    axis.legend(
        loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=1, frameon=False, fontsize=9
    )
    figure.suptitle(
        "Whether grouped sampling wins at equal compute depends on how the compute "
        "is equalised",
        fontsize=12.5,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    figure.text(
        0.02,
        0.012,
        "Fully trained models, span grouping, 4 grouped draws. Left of zero is better.",
        fontsize=8.5,
        color=rep.INK_2,
    )
    figure.tight_layout(rect=(0, 0.03, 1, 0.95))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)
    print(path.relative_to(REPO) if path.is_relative_to(REPO) else path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--results", type=Path, default=REPO / "results" / "fully_trained"
    )
    parser.add_argument(
        "--suite", type=Path, default=REPO / "results" / "suite_2000_steps"
    )
    parser.add_argument("--out", type=Path, default=REPO / "results")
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
    blocks = {
        (d, m): seeds(args.results / f"{d}{FOLDER[m]}")
        for d in BLOCK_SETS
        for m in MODELS
    }
    extra = tuple(d for d in BLOCK_SETS if any(len(blocks[d, m]) == 3 for m in MODELS))
    figure_grid(large, figures / "full_training_grid.png", plt)
    for dataset in extra:
        figure_block(blocks, dataset, figures / f"{dataset}.png", plt)
        if len(blocks[dataset, "sssd"]) == 3:
            figure_one_job(
                blocks[dataset, "sssd"],
                f"SSSD on {dataset}",
                figures / f"{dataset}_sssd.png",
                plt,
            )
            figure_one_job(
                blocks[dataset, "sssd"],
                f"SSSD on {dataset}",
                figures / f"{dataset}_sssd_zoom.png",
                plt,
                zoom=True,
            )
    figure_tally(large, figures / "full_training_tally.png", plt)
    figure_training(stages, figures / "csdi_training_length.png", plt)
    figure_pristi(large, figures / "pristi_full_training.png", plt)
    figure_totals(large, figures / "csdi_totals.png", plt)
    figure_totals_clear(large, figures / "csdi_totals_clear.png", plt)
    figure_totals_bars(large, figures / "csdi_totals_bars.png", plt)
    figure_coherence_jobs(large, figures / "coherence_three_samplers.png", plt)
    figure_coherence_models(large, figures / "coherence_by_model.png", plt)
    figure_repair_totals(large, figures / "repair_crps_sum.png", plt)
    figure_gap_kind(large, figures / "wins_by_gap_kind.png", plt)
    figure_gap_kind_simple(
        {**large, **blocks}, figures / "wins_by_gap_kind_simple.png", plt, blocks=extra
    )
    figure_equal_cost(large, args.results, figures / "pristi_equal_cost.png", plt)
    figure_variant(
        large,
        args.results,
        "_below30",
        ("Groups at every step", "Groups only below step 30"),
        "CSDI: grouping only at the late steps helps on the electricity sets",
        figures / "csdi_late_grouping.png",
        plt,
    )
    figure_variant(
        large,
        args.results,
        "_zeros",
        ("Noise fill", "Zero fill"),
        "CSDI with zero fill: a clear gain on traffic, losses on two other sets",
        figures / "csdi_zero_fill.png",
        plt,
    )
    figure_time_steps(large, args.results, figures / "time_step_grouping.png", plt)
    figure_grouping_grid(large, args.results, figures / "csdi_grouping_grid.png", plt)
    spans = {
        (dataset, model): seeds(args.results / f"{dataset}{FOLDER[model]}_spans")
        for dataset in DATASETS
        for model in MODELS
    }
    done = [key for key, joint in spans.items() if len(joint) == 3]
    passed = sum(change(spans[key], "crps")[0] <= -rep.BAR for key in done)
    worst = max(change(spans[key], "crps")[0] for key in done)
    figure_grid(
        spans,
        figures / "full_training_grid_spans.png",
        plt,
        f"Fully trained, span grouping: {passed} of {len(done)} jobs improve by "
        f"2% or more, none worse than {worst:+.1f}%",
    )
    figure_scattered_grouping(
        large, args.results, figures / "scattered_gaps_grouping.png", plt
    )
    everything = dict(spans)
    everything.update({key: blocks[key] for key in blocks if len(blocks[key]) == 3})
    rows = [change(j, "crps")[0] for j in everything.values() if len(j) == 3]
    figure_sorted(
        everything,
        f"Equal draws: {sum(r <= -rep.BAR for r in rows)} of {len(rows)} jobs "
        f"improve by 2% or more, {sum(r >= rep.BAR for r in rows)} get worse by "
        "2% or more",
        figures / "sorted_all_jobs.png",
        plt,
    )
    figure_wins(everything, figures / "wins_before_after.png", plt)
    figure_equal_compute_all(
        spans, args.results, figures / "equal_compute_all.png", plt
    )
    equal = {}
    for (dataset, model), joint in spans.items():
        more = seeds(args.results / f"{dataset}{FOLDER[model]}_draws12")
        if len(joint) == 3 and len(more) == 3:
            mean, each = equal_compute(joint, more)
            equal[dataset, model] = (mean, float(np.std(each, ddof=1) / np.sqrt(3)))
    if equal:
        better = sum(v[0] <= -rep.BAR for v in equal.values())
        worse = sum(v[0] >= rep.BAR for v in equal.values())
        figure_sorted(
            {},
            f"Equal compute by more one-shot draws: {better} of {len(equal)} jobs "
            f"improve by 2% or more, {worse} get worse",
            figures / "sorted_equal_compute.png",
            plt,
            values=equal,
            note="Grouped with 4 draws against one-shot with 12 draws (equal model "
            "runs). Fully trained, span grouping.\nBlue: 2% or more better. Grey: "
            "within 2%. Red: 2% or more worse.",
        )
        figure_grid(
            {},
            figures / "equal_compute_grid.png",
            plt,
            f"Equal compute by more one-shot draws: {better} of {len(equal)} jobs "
            "improve by 2% or more",
            values=equal,
            note="CRPS change, grouped with 4 draws against one-shot with 12 draws "
            "(mean of 3 seeds ± standard error\nover seeds). Fully trained, span "
            "grouping. Blue is better. ",
        )
    third = {
        (dataset, model): seeds(args.results / f"{dataset}{FOLDER[model]}_spans_third")
        for dataset in DATASETS
        for model in MODELS
    }
    done = [key for key, joint in third.items() if len(joint) == 3]
    if done:
        means = [change(third[key], "crps")[0] for key in done]
        better = sum(v <= -rep.BAR for v in means)
        worse = sum(v >= rep.BAR for v in means)
        how = (
            "Grouped with a third of the diffusion steps against one-shot with all "
            "of them, 4 draws each (equal model calls)."
        )
        figure_grid(
            third,
            figures / "equal_steps_grid.png",
            plt,
            f"Equal compute by fewer grouped steps: {better} of {len(done)} jobs "
            "improve by 2% or more",
            note="CRPS change (mean of 3 seeds ± standard error). Grouped with a "
            "third of the diffusion steps\nagainst one-shot with all of them, 4 draws "
            "each (equal model calls). Fully trained,\nspan grouping. Blue is better. ",
        )
        figure_sorted(
            {key: third[key] for key in done},
            f"Equal compute by fewer grouped steps: {better} of {len(done)} jobs "
            f"improve by 2% or more, {worse} get worse",
            figures / "sorted_equal_steps.png",
            plt,
            note=f"{how} Fully trained, span grouping.\nBlue: 2% or more better. "
            "Grey: within 2%. Red: 2% or more worse.",
        )
        figure_three_ways(
            spans, third, equal, figures / "equal_compute_three_ways.png", plt
        )


if __name__ == "__main__":
    main()
