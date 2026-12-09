"""One report for every finished job of the grouped-sampling suite.

    uv run --with matplotlib python scripts/report_grouped_suite.py

Reads ``outputs/grouped_suite/<dataset>/<model>/summary.json`` (and the
``seed<k>.json`` next to it) and writes, in ``outputs/grouped_suite/``:

- ``SUMMARY.md``: all tables in one file, with the figures linked;
- ``all_results.csv``: one row per data set, model, seed and sampler;
- ``figures/*.png``: the figures.

Nothing is recomputed from draws: every number comes from the suite's own
output. ``--no-figures`` skips the figures (then matplotlib is not needed).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_grouped_suite as suite  # noqa: E402

DATASETS = (
    "electricity_mixed",
    "electricity",
    "traffic",
    "beijing_air",
    "aqi36",
    "physionet",
)
MASK = {
    "electricity_mixed": "gap mask",
    "electricity": "gap mask",
    "traffic": "gap mask",
    "beijing_air": "gap mask on real gaps",
    "aqi36": "CSDI's test cells",
    "physionet": "CSDI's 50% random",
}
MODELS = ("csdi", "pristi", "sssd")
MODEL_NAME = {"csdi": "CSDI", "pristi": "PriSTI", "sssd": "SSSD"}
METRICS = ("crps", "mae", "mse", "rmse", "crps_sum")
METRIC_NAME = {
    "crps": "CRPS",
    "mae": "MAE",
    "mse": "MSE",
    "rmse": "RMSE",
    "crps_sum": "CRPS-sum",
}
SAMPLERS = ("one_shot", "grouped", "repaired")
SAMPLER_NAME = {"one_shot": "One-shot", "grouped": "Grouped", "repaired": "Re-paired"}
BAR = 2.0  # the team rule: at least this many percent better in every seed

# Colours: the reference palette of the charts guideline (validated there).
MODEL_COLOR = {"csdi": "#257de0", "pristi": "#f47230", "sssd": "#00b894"}
SAMPLER_COLOR = {"one_shot": "#6a4ce2", "grouped": "#ee7fac", "repaired": "#008a17"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, RED, MID = "#1b64be", "#dc3c3d", "#efefef"


def load(root: Path) -> dict:
    runs = {}
    for dataset in DATASETS:
        for model in MODELS:
            folder = root / dataset / model
            path = folder / "summary.json"
            if not path.exists():
                continue
            summary = json.loads(path.read_text())
            expected = suite.settings_id(dataset, model)
            seeds = {int(k): v for k, v in summary["seeds"].items()}
            for seed, value in seeds.items():
                raw = json.loads((folder / f"seed{seed}.json").read_text())
                scored = raw[suite.DATASETS[dataset]["scored"]]
                # Normalised MAE of the model's median and of a straight line
                # between the readings on both sides of a gap.
                value["model_mae"] = scored["mae"]
                value["linear_mae"] = scored["linear_mae"]
            runs[dataset, model] = {
                "seeds": seeds,
                "settings": summary["settings"],
                "settings_ok": summary["settings"] == expected,
                "smoke": bool(summary.get("smoke")),
            }
    return runs


def change(run: dict, metric: str, name: str = "grouped_vs_one_shot") -> list:
    """Per-seed (percent, standard error) of a metric's change against one-shot."""
    out = []
    for seed in sorted(run["seeds"]):
        entry = run["seeds"][seed]["changes"][name].get(metric)
        out.append((entry["percent"], entry["se"]) if entry else (np.nan, np.nan))
    return out


def mean_change(run: dict, metric: str, name: str = "grouped_vs_one_shot") -> float:
    return float(np.mean([value for value, _ in change(run, metric, name)]))


def score(run: dict, sampler: str, metric: str) -> float:
    return float(np.mean([s["scores"][sampler][metric] for s in run["seeds"].values()]))


def coherence(run: dict, key: str) -> dict:
    """Seed means of the coherence numbers of one kind of pair."""
    blocks = [s["coherence"][key] for s in run["seeds"].values()]
    out = {"pairs": blocks[0]["pairs"]}
    for sampler in SAMPLERS:
        for name in ("draws", "truth", "gap"):
            out[sampler, name] = float(np.mean([b[sampler][name] for b in blocks]))
    for sampler in ("grouped", "repaired"):
        entries = [b[f"{sampler}_minus_one_shot"] for b in blocks]
        out[sampler, "minus"] = float(np.mean([e["gap"] for e in entries]))
        out[sampler, "worse"] = sum(e["gap"] > 2 * e["gap_se"] for e in entries)
        out[sampler, "better"] = sum(e["gap"] < -2 * e["gap_se"] for e in entries)
    return out


def verdict(run: dict) -> str:
    values = [value for value, _ in change(run, "crps")]
    if all(value <= -BAR for value in values):
        return "Passes"
    if all(value < 0 for value in values):
        return "Better in every seed, under 2% in some"
    if np.mean(values) < 0:
        return "Better on average, not in every seed"
    return "Worse on average"


def signed(value: float, digits: int = 1) -> str:
    if np.isnan(value):
        return "n/a"
    text = f"{value:+.{digits}f}%"
    return text[1:] if float(text[:-1]) == 0 else text  # no sign on a zero


def number(value: float) -> str:
    return f"{value:.4g}"


def write_csv(runs: dict, path: Path) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        head = ["dataset", "model", "seed", "sampler", *METRICS]
        head += [f"{m}_change_percent" for m in METRICS]
        head += [f"{m}_change_se" for m in METRICS]
        for key in ("same_time", "same_time_two_groups"):
            head += [f"{key}_{n}" for n in ("pairs", "draws", "truth", "gap", "gap_se")]
        writer.writerow(head)
        for (dataset, model), run in runs.items():
            for seed, value in sorted(run["seeds"].items()):
                for sampler in SAMPLERS:
                    row = [dataset, model, seed, sampler]
                    row += [value["scores"][sampler][m] for m in METRICS]
                    changes = value["changes"].get(f"{sampler}_vs_one_shot", {})
                    row += [changes.get(m, {}).get("percent", "") for m in METRICS]
                    row += [changes.get(m, {}).get("se", "") for m in METRICS]
                    for key in ("same_time", "same_time_two_groups"):
                        block = value["coherence"][key]
                        row += [block["pairs"]]
                        row += [
                            block[sampler][n]
                            for n in ("draws", "truth", "gap", "gap_se")
                        ]
                    writer.writerow(row)


def tables(runs: dict, figures: bool) -> str:
    done = len(runs)
    seeds = sum(len(run["seeds"]) for run in runs.values())
    passes = [key for key, run in runs.items() if verdict(run) == "Passes"]
    better = [key for key, run in runs.items() if mean_change(run, "crps") < 0]
    every = [
        key
        for key, run in runs.items()
        if all(value < 0 for value, _ in change(run, "crps"))
    ]
    seed_better = sum(
        value < 0 for run in runs.values() for value, _ in change(run, "crps")
    )
    means = [mean_change(run, "crps") for run in runs.values()]
    bad_ids = [key for key, run in runs.items() if not run["settings_ok"]]
    lines = [
        "# Grouped sampling against one-shot: all results of the suite",
        "",
        "Written by `scripts/report_grouped_suite.py` from the suite's own output "
        "files. Setup and definitions: `docs/grouped_suite.md`.",
        "",
        "## 1. Summary",
        "",
        f"- **Coverage:** {done} of {len(DATASETS) * len(MODELS)} jobs "
        f"(data set × model), {seeds} trained models. "
        + (
            "Every settings id matches `docs/grouped_suite.md`."
            if not bad_ids
            else f"Settings ids that do not match: {bad_ids}."
        ),
        "- **What is compared:** one model per seed, trained with even mix over 5 "
        "arms. One-shot sampling is the baseline. Grouped sampling draws the "
        "hidden cells in 3 groups from that same model. 4 draws per window.",
        f"- **CRPS, mean over seeds:** grouped is better in {len(better)} of "
        f"{done} jobs. The mean change ranges from {signed(min(means))} to "
        f"{signed(max(means))}.",
        f"- **Per seed:** grouped is better in {seed_better} of {seeds} trained "
        f"models, and in every seed of {len(every)} of {done} jobs.",
        f"- **Team rule (at least {BAR:.0f}% better in every seed):** "
        f"{len(passes)} of {done} jobs pass.",
        "",
    ]
    if figures:
        lines += [
            "![Mean change of each metric](figures/change_heatmaps.png)",
            "",
        ]
    lines += [
        "## 2. CRPS change, every seed",
        "",
        "Grouped against one-shot. Negative is better. ± is the standard error "
        "over windows within a seed.",
        "",
        "| Data set | Test mask | Model | Seed 0 | Seed 1 | Seed 2 | Mean | Verdict |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for (dataset, model), run in runs.items():
        cells = [f"{signed(v)} ± {e:.1f}" for v, e in change(run, "crps")]
        cells += ["n/a"] * (3 - len(cells))
        lines.append(
            f"| `{dataset}` | {MASK[dataset]} | {MODEL_NAME[model]} | "
            + " | ".join(cells)
            + f" | **{signed(mean_change(run, 'crps'))}** | {verdict(run)} |"
        )
    if figures:
        lines += ["", "![CRPS change by seed](figures/crps_change_by_seed.png)"]
    lines += [
        "",
        "## 3. Mean change of every metric",
        "",
        "Grouped against one-shot, mean over the seeds. Negative is better.",
        "",
        "| Data set | Model | " + " | ".join(METRIC_NAME[m] for m in METRICS) + " |",
        "| --- | --- | " + " | ".join("---:" for _ in METRICS) + " |",
    ]
    for (dataset, model), run in runs.items():
        cells = [signed(mean_change(run, metric)) for metric in METRICS]
        lines.append(
            f"| `{dataset}` | {MODEL_NAME[model]} | " + " | ".join(cells) + " |"
        )
    lines += [
        "",
        "## 4. Scores",
        "",
        "Mean over the seeds. In the units of the data, except `physionet` "
        "(normalised values). Re-paired has the CRPS, MAE and MSE of grouped by "
        "construction, so only its CRPS-sum is listed.",
        "",
        "| Data set | Model | CRPS one-shot | CRPS grouped | MAE one-shot | "
        "MAE grouped | MSE one-shot | MSE grouped | CRPS-sum one-shot | "
        "CRPS-sum grouped | CRPS-sum re-paired |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (dataset, model), run in runs.items():
        cells = []
        for metric in ("crps", "mae", "mse", "crps_sum"):
            cells += [number(score(run, s, metric)) for s in ("one_shot", "grouped")]
        cells.append(number(score(run, "repaired", "crps_sum")))
        lines.append(
            f"| `{dataset}` | {MODEL_NAME[model]} | " + " | ".join(cells) + " |"
        )
    lines += [
        "",
        "## 5. Coherence",
        "",
        "For two hidden cells at one time step: the share of draws in which "
        "both are on the same side of their median (Draws), and the same share "
        "for the true values (Truth). Gap = Truth minus Draws. The last columns "
        "give the sampler's gap minus one-shot's gap in points (positive means "
        "less coherent than one-shot), and in how many seeds it is above zero by "
        "more than two standard errors.",
        "",
    ]
    for key, title in (
        ("same_time_two_groups", "Pairs that grouped sampling draws in two groups"),
        ("same_time", "Every pair of hidden cells at one time step"),
    ):
        lines += [
            f"### {title}",
            "",
            "| Data set | Model | Pairs | Truth | Draws, one-shot | Draws, grouped "
            "| Draws, re-paired | Grouped: gap minus one-shot's | Seeds worse "
            "| Re-paired: gap minus one-shot's | Seeds worse |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
            "| ---: |",
        ]
        for (dataset, model), run in runs.items():
            c = coherence(run, key)
            n = len(run["seeds"])
            lines.append(
                f"| `{dataset}` | {MODEL_NAME[model]} | {c['pairs']:,} | "
                f"{c['one_shot', 'truth']:.1f}% | {c['one_shot', 'draws']:.1f}% | "
                f"{c['grouped', 'draws']:.1f}% | {c['repaired', 'draws']:.1f}% | "
                f"{c['grouped', 'minus']:+.1f} | {c['grouped', 'worse']} of {n} | "
                f"{c['repaired', 'minus']:+.1f} | {c['repaired', 'worse']} of {n} |"
            )
        lines.append("")
        if figures and key == "same_time_two_groups":
            lines += ["![Coherence of split pairs](figures/coherence_split_pairs.png)"]
            lines.append("")
    lines += [
        "Re-paired draws have the ranks of the one-shot draws at every cell, "
        "so their Draws share is one-shot's by construction. "
        "Truth is read against the one-shot medians in these tables. With 4 "
        "draws the median is coarse, so the Truth share differs slightly "
        "between samplers; the per-seed values are in each job's `summary.md`.",
        "",
        "## 6. Which sampler to report, and what re-pairing costs",
        "",
        "The rule of `docs/grouped_suite.md`: report re-paired where grouped's "
        "gap is above one-shot's by more than two standard errors. Re-pairing "
        "keeps CRPS, MAE and MSE and changes CRPS-sum.",
        "",
        "| Data set | Model | Seeds where grouped is less coherent | Report | "
        "CRPS-sum change, grouped | CRPS-sum change, re-paired |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    for (dataset, model), run in runs.items():
        tripped = 0
        for value in run["seeds"].values():
            hit = False
            for key in ("same_time", "same_time_two_groups"):
                entry = value["coherence"][key]["grouped_minus_one_shot"]
                hit = hit or entry["gap"] > 2 * entry["gap_se"]
            tripped += hit
        n = len(run["seeds"])
        report = "Grouped" if tripped == 0 else "Re-paired"
        if 0 < tripped < n:
            report = "Re-paired (rule met in some seeds only)"
        lines.append(
            f"| `{dataset}` | {MODEL_NAME[model]} | {tripped} of {n} | {report} | "
            f"{signed(mean_change(run, 'crps_sum'))} | "
            f"{signed(mean_change(run, 'crps_sum', 'repaired_vs_one_shot'))} |"
        )
    lines += [
        "",
        "## 7. How good the baseline model is",
        "",
        "Normalised MAE of the one-shot model's median, next to a straight line "
        "drawn between the readings on both sides of each gap. Mean over the "
        "seeds. Where the model is no better than the line, the comparison is "
        "between two samplers of a weak model.",
        "",
        "| Data set | Model | Model MAE | Straight-line MAE | Model against line |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for (dataset, model), run in runs.items():
        ours = float(np.mean([s["model_mae"] for s in run["seeds"].values()]))
        line = float(np.mean([s["linear_mae"] for s in run["seeds"].values()]))
        lines.append(
            f"| `{dataset}` | {MODEL_NAME[model]} | {ours:.3f} | {line:.3f} | "
            f"{signed(100 * (ours / line - 1))} |"
        )
    if figures:
        lines += ["", "![Baseline strength and gain](figures/gain_vs_baseline.png)"]
    lines += [
        "",
        "## 8. What was scored",
        "",
        "| Data set | Windows | Scored cells | Channels | Settings ids "
        "(CSDI, PriSTI, SSSD) |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for dataset in DATASETS:
        present = [runs[dataset, m] for m in MODELS if (dataset, m) in runs]
        if not present:
            continue
        first = next(iter(present[0]["seeds"].values()))
        channels = suite.DATASETS[dataset]["lab"].split()[1]
        ids = ", ".join(f"`{run['settings']}`" for run in present)
        lines.append(
            f"| `{dataset}` | {first['windows']} | {first['cells']:,} | "
            f"{channels} | {ids} |"
        )
    lines += [
        "",
        "## 9. Limits",
        "",
        "- **4 draws per window.** One seed's change has a standard error of 1 "
        "to 5 points on most data sets, so read the three seeds together.",
        "- **± is within a seed.** It is the spread over windows and says "
        "nothing about the spread between seeds, which section 2 shows directly.",
        "- **Small models, short training.** 32 wide, 2 layers; 2,000 steps "
        "(SSSD 10,000). Section 7 shows where that leaves the model weak.",
        "- **Not comparable with the CSDI paper's tables.** The model, the "
        "training masks and, for electricity and traffic, the test are different.",
        "",
    ]
    return "\n".join(lines)


def style(axis) -> None:
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(AXIS)
    axis.tick_params(colors=INK_2, length=0, labelsize=9)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def figure_heatmaps(runs: dict, path: Path, plt) -> None:
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    metrics = ("crps", "mae", "mse", "crps_sum")
    cmap = LinearSegmentedColormap.from_list("change", [BLUE, MID, RED])
    grids = {
        metric: np.array(
            [
                [
                    mean_change(runs[d, m], metric) if (d, m) in runs else np.nan
                    for m in MODELS
                ]
                for d in DATASETS
            ]
        )
        for metric in metrics
    }
    limit = max(np.nanmax(np.abs(grid)) for grid in grids.values())
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    figure, axes = plt.subplots(1, 4, figsize=(13, 4.4), sharey=True)
    for axis, metric in zip(axes, metrics, strict=True):
        grid = grids[metric]
        axis.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isnan(grid[i, j]):
                    continue
                dark = abs(grid[i, j]) > 0.55 * limit
                axis.text(
                    j,
                    i,
                    signed(grid[i, j])[:-1],
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="#ffffff" if dark else INK,
                )
        axis.set_xticks(range(len(MODELS)), [MODEL_NAME[m] for m in MODELS])
        axis.set_yticks(range(len(DATASETS)), DATASETS)
        axis.set_title(METRIC_NAME[metric], fontsize=11, color=INK, loc="left")
        axis.tick_params(colors=INK_2, length=0, labelsize=9)
        for spine in axis.spines.values():
            spine.set_visible(False)
        # A surface gap between the cells.
        axis.set_xticks(np.arange(-0.5, len(MODELS)), minor=True)
        axis.set_yticks(np.arange(-0.5, len(DATASETS)), minor=True)
        axis.grid(which="minor", color="#ffffff", linewidth=2)
        axis.tick_params(which="minor", length=0)
    figure.suptitle(
        "Change from one-shot to grouped sampling, mean over 3 seeds (%). "
        "Blue: grouped is better. Red: worse.",
        fontsize=12,
        color=INK,
        x=0.01,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_seeds(runs: dict, path: Path, plt) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), sharex=True)
    for axis, dataset in zip(axes.ravel(), DATASETS, strict=True):
        style(axis)
        axis.axvline(0, color=AXIS, linewidth=1)
        axis.axvline(-BAR, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
        for row, model in enumerate(MODELS):
            if (dataset, model) not in runs:
                continue
            run = runs[dataset, model]
            y = len(MODELS) - 1 - row
            for k, (value, error) in enumerate(change(run, "crps")):
                offset = y + 0.2 * (1 - k)
                axis.plot(
                    [value - error, value + error],
                    [offset, offset],
                    color=MODEL_COLOR[model],
                    linewidth=1.5,
                    alpha=0.55,
                    solid_capstyle="round",
                )
                axis.plot(
                    value,
                    offset,
                    "o",
                    color=MODEL_COLOR[model],
                    markersize=6,
                    markeredgecolor="#ffffff",
                    markeredgewidth=1,
                )
            mean = mean_change(run, "crps")
            axis.plot([mean, mean], [y - 0.36, y + 0.36], color=INK, linewidth=2)
            axis.text(
                1.02,
                y,
                f"mean\n{signed(mean)}",
                transform=axis.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=9,
                color=INK,
            )
        names = [MODEL_NAME[m] for m in reversed(MODELS)]
        axis.set_yticks(range(len(MODELS)), names)
        axis.set_ylim(-0.6, len(MODELS) - 0.4)
        axis.set_title(
            f"{dataset}  ({MASK[dataset]})", fontsize=10.5, color=INK, loc="left"
        )
    for axis in axes[1]:
        axis.set_xlabel("CRPS change against one-shot (%)", color=INK_2, fontsize=9)
    figure.suptitle(
        "CRPS change by seed. Dots: seeds 0, 1, 2 with ± one standard error. "
        "Black bar: mean. Left of zero: grouped is better. Dashed: the 2% bar.",
        fontsize=12,
        color=INK,
        x=0.01,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94), w_pad=4.5)
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_coherence(runs: dict, path: Path, plt) -> None:
    """Draws against truth on the pairs grouped sampling splits.

    Re-paired draws have the ranks of the one-shot draws at every cell, so
    their share is exactly one-shot's: one marker stands for both.
    """
    keys = [(d, m) for d in DATASETS for m in MODELS if (d, m) in runs]
    figure, axis = plt.subplots(figsize=(10.5, 0.36 * len(keys) + 2.2))
    style(axis)
    shown = (("one_shot", "o", 7.5), ("grouped", "s", 6.5))
    rows = []
    y = 0.0
    previous = None
    for dataset, model in keys:
        if previous is not None and dataset != previous:
            y -= 0.6
        previous = dataset
        rows.append(y)
        c = coherence(runs[dataset, model], "same_time_two_groups")
        truth = c["one_shot", "truth"]
        values = [c[s, "draws"] for s, _, _ in shown] + [truth]
        axis.plot([min(values), max(values)], [y, y], color=AXIS, linewidth=1)
        axis.plot([truth, truth], [y - 0.3, y + 0.3], color=INK, linewidth=2)
        for sampler, marker, size in shown:
            axis.plot(
                c[sampler, "draws"],
                y,
                marker,
                color=SAMPLER_COLOR[sampler],
                markersize=size,
                markeredgecolor="#ffffff",
                markeredgewidth=1,
            )
        y -= 1.0
    axis.axvline(50, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
    note = "independent draws: 50%"
    axis.text(50.3, 0.8, note, fontsize=8.5, color=INK_2, ha="left")
    axis.set_yticks(rows, [f"{d}  ·  {MODEL_NAME[m]}" for d, m in keys])
    axis.set_ylim(min(rows) - 0.7, 1.3)
    axis.set_xlabel(
        "Share of pairs on the same side of their medians (%)", color=INK_2, fontsize=9
    )
    labels = {
        "one_shot": "One-shot draws (re-paired draws are identical)",
        "grouped": "Grouped draws",
    }
    handles = [
        plt.Line2D(
            [],
            [],
            marker=marker,
            linestyle="",
            color=SAMPLER_COLOR[sampler],
            markeredgecolor="#ffffff",
            markersize=size,
            label=labels[sampler],
        )
        for sampler, marker, size in shown
    ]
    handles.append(plt.Line2D([], [], color=INK, linewidth=2, label="Truth"))
    figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.955),
        ncol=3,
        frameon=False,
        fontsize=9,
        labelcolor=INK_2,
    )
    figure.suptitle(
        "Coherence of the same-time pairs that grouped sampling draws in two "
        "groups (mean over 3 seeds)",
        fontsize=12,
        color=INK,
        x=0.01,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_baseline(runs: dict, path: Path, plt) -> None:
    """One row per job: how the model compares with a straight line, and the gain."""
    keys = [(d, m) for d in DATASETS for m in MODELS if (d, m) in runs]
    ratio = {
        key: float(
            np.mean([s["model_mae"] for s in runs[key]["seeds"].values()])
            / np.mean([s["linear_mae"] for s in runs[key]["seeds"].values()])
        )
        for key in keys
    }
    order = sorted(keys, key=lambda key: ratio[key])
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, 0.33 * len(order) + 1.9), sharey=True
    )
    rows = np.arange(len(order))[::-1]
    for axis in (left, right):
        style(axis)
    left.set_xscale("log")
    left.axvline(1.0, color=AXIS, linewidth=1)
    right.axvline(0.0, color=AXIS, linewidth=1)
    for y, key in zip(rows, order, strict=True):
        color = MODEL_COLOR[key[1]]
        gain = mean_change(runs[key], "crps")
        left.plot([1.0, ratio[key]], [y, y], color=color, linewidth=2, alpha=0.5)
        left.plot(
            ratio[key], y, "o", color=color, markersize=7, markeredgecolor="#ffffff"
        )
        right.barh(y, gain, height=0.55, color=color)
        right.text(
            gain + (0.3 if gain >= 0 else -0.3),
            y,
            signed(gain),
            ha="left" if gain >= 0 else "right",
            va="center",
            fontsize=8.5,
            color=INK,
        )
    left.set_yticks(rows, [f"{d}  ·  {MODEL_NAME[m]}" for d, m in order])
    ticks = [0.5, 1, 2, 4]
    left.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    left.minorticks_off()
    left.set_xlabel(
        "One-shot model's MAE ÷ straight-line MAE (log scale)\n"
        "right of 1×: the model is worse than the line",
        color=INK_2,
        fontsize=9,
    )
    right.set_xlabel(
        "CRPS change, grouped against one-shot (%)\nleft of zero: grouped is better",
        color=INK_2,
        fontsize=9,
    )
    low, high = right.get_xlim()
    right.set_xlim(low - 2.5, high + 2.5)
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=MODEL_COLOR[m],
            markeredgecolor="#ffffff",
            markersize=8,
            label=MODEL_NAME[m],
        )
        for m in MODELS
    ]
    figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.95),
        ncol=3,
        frameon=False,
        fontsize=9,
        labelcolor=INK_2,
    )
    figure.suptitle(
        "Strength of the baseline model and the gain from grouping, jobs sorted "
        "from strongest to weakest model (mean over 3 seeds)",
        fontsize=12,
        color=INK,
        x=0.01,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO / "outputs/grouped_suite")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    runs = load(args.root)
    if not runs:
        raise SystemExit(f"no summary.json under {args.root}")
    write_csv(runs, args.root / "all_results.csv")
    if not args.no_figures:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.family"] = "DejaVu Sans"
        out = args.root / "figures"
        out.mkdir(exist_ok=True)
        figure_heatmaps(runs, out / "change_heatmaps.png", plt)
        figure_seeds(runs, out / "crps_change_by_seed.png", plt)
        figure_coherence(runs, out / "coherence_split_pairs.png", plt)
        figure_baseline(runs, out / "gain_vs_baseline.png", plt)
    (args.root / "SUMMARY.md").write_text(tables(runs, not args.no_figures))
    print(f"wrote {args.root / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
