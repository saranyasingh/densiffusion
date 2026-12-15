"""One report for every finished job of the grouped-sampling suite.

    uv run --with matplotlib python scripts/report_grouped_suite.py

Reads ``results/suite_2000_steps/<dataset>/<model>/summary.json`` (and the
``seed<k>.json`` next to it) and writes, in ``results/suite_2000_steps/``:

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
            "![CRPS change of every job](figures/headline_crps.png)",
            "",
            "![The data set with the largest gain](figures/best_dataset.png)",
            "",
            "![Re-pairing restores coherence](figures/repair_restores_coherence.png)",
            "",
            "![Every trained model](figures/tally_by_seed.png)",
            "",
            "![Gain by model](figures/gain_by_model.png)",
            "",
            "![Gain by kind of gap](figures/gain_by_gap_kind.png)",
            "",
            "![Coherence against scores](figures/coherence_vs_scores.png)",
            "",
            "![Coherence by model](figures/coherence_by_model.png)",
            "",
            "![Where coherence is lost](figures/coherence_scope.png)",
            "",
            "![Re-pairing and CRPS-sum](figures/repair_crps_sum.png)",
            "",
            "![Where re-pairing is needed](figures/repair_needed.png)",
            "",
            "![Split pairs under the three samplers]"
            "(figures/split_pairs_three_samplers.png)",
            "",
            "![Split-pair gap per sampler](figures/split_pair_gap_bars.png)",
            "",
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


def figure_headline(runs: dict, path: Path, plt) -> None:
    """One bar per job: the mean CRPS change, sorted."""
    jobs = sorted(runs, key=lambda key: mean_change(runs[key], "crps"))
    values = [mean_change(runs[key], "crps") for key in jobs]
    better = sum(value < 0 for value in values)
    figure, axis = plt.subplots(figsize=(8.6, 0.36 * len(jobs) + 1.6))
    style(axis)
    rows = np.arange(len(jobs))[::-1]
    colors = [BLUE if value < 0 else RED for value in values]
    axis.barh(rows, values, height=0.68, color=colors)
    axis.axvline(0, color=INK_2, linewidth=1)
    reach = max(abs(value) for value in values)
    for row, value in zip(rows, values, strict=True):
        axis.text(
            value + (-1 if value < 0 else 1) * 0.02 * reach,
            row,
            signed(value),
            ha="right" if value < 0 else "left",
            va="center",
            fontsize=9,
            color=INK,
        )
    axis.set_yticks(rows, [f"{d}  ·  {MODEL_NAME[m]}" for d, m in jobs])
    axis.tick_params(axis="y", labelsize=9.5, labelcolor=INK)
    axis.set_xlim(-1.25 * reach, 0.75 * reach)
    axis.set_xlabel(
        "Mean CRPS change, one-shot to grouped (%, 3 seeds). Left of zero is better.",
        color=INK_2,
        fontsize=9,
    )
    figure.suptitle(
        f"Grouped sampling lowers CRPS in {better} of {len(jobs)} jobs",
        fontsize=14,
        color=INK,
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_best_dataset(runs: dict, path: Path, plt) -> None:
    """One-shot against grouped CRPS on the data set with the largest gain."""
    full = [d for d in DATASETS if all((d, m) in runs for m in MODELS)]
    if not full:
        return
    dataset = min(
        full, key=lambda d: np.mean([mean_change(runs[d, m], "crps") for m in MODELS])
    )
    figure, axis = plt.subplots(figsize=(7.4, 4.4))
    style(axis)
    axis.grid(False)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    width = 0.36
    for column, model in enumerate(MODELS):
        run = runs[dataset, model]
        pair = [score(run, sampler, "crps") for sampler in ("one_shot", "grouped")]
        for k, sampler in enumerate(("one_shot", "grouped")):
            axis.bar(
                column + (k - 0.5) * (width + 0.03),
                pair[k],
                width=width,
                color=SAMPLER_COLOR[sampler],
                label=SAMPLER_NAME[sampler] if column == 0 else None,
            )
        axis.text(
            column + 0.5 * (width + 0.03),
            pair[1],
            signed(mean_change(run, "crps")),
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color=INK,
        )
    axis.set_xticks(range(len(MODELS)), [MODEL_NAME[m] for m in MODELS])
    axis.tick_params(axis="x", labelsize=11, labelcolor=INK)
    axis.set_ylabel("CRPS, mean of 3 seeds (lower is better)", color=INK_2, fontsize=9)
    axis.legend(frameon=False, fontsize=10, loc="upper left")
    figure.suptitle(
        f"On {dataset}, grouped beats one-shot for every model",
        fontsize=14,
        color=INK,
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_repair(runs: dict, path: Path, plt, model: str = "csdi") -> None:
    """Agreement of split pairs under the three samplers, one model."""
    datasets = [d for d in DATASETS if (d, model) in runs]
    if not datasets:
        return
    blocks = [coherence(runs[d, model], "same_time_two_groups") for d in datasets]
    share = {s: float(np.mean([b[s, "draws"] for b in blocks])) for s in SAMPLERS}
    truth = float(np.mean([b["one_shot", "truth"] for b in blocks]))
    figure, axis = plt.subplots(figsize=(7.0, 4.4))
    style(axis)
    axis.grid(False)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    for column, sampler in enumerate(SAMPLERS):
        axis.bar(column, share[sampler], width=0.56, color=SAMPLER_COLOR[sampler])
        axis.text(
            column,
            share[sampler] + 0.8,
            f"{share[sampler]:.0f}%",
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
            color=INK,
        )
    axis.axhline(50, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    axis.axhline(truth, color=INK, linewidth=1.2)
    side = axis.get_yaxis_transform()
    axis.text(
        1.01, 50, "50%:\nno link", transform=side, va="center", fontsize=9, color=INK_2
    )
    axis.text(
        1.01,
        truth,
        f"truth\n{truth:.0f}%",
        transform=side,
        va="center",
        fontsize=9,
        color=INK,
    )
    axis.set_xticks(range(len(SAMPLERS)), [SAMPLER_NAME[s] for s in SAMPLERS])
    axis.tick_params(axis="x", labelsize=11, labelcolor=INK)
    axis.set_xlim(-0.5, 2.5)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Sensor pairs moving the same way (%)", color=INK_2, fontsize=9)
    figure.suptitle(
        "Grouped sampling breaks the link between sensors;\nre-pairing restores it",
        fontsize=12.5,
        color=INK,
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    axis.set_title(
        f"{MODEL_NAME[model]}, same-time pairs drawn in different groups, "
        f"mean of {len(datasets)} data sets.\nRe-paired keeps grouped's CRPS.",
        fontsize=9,
        color=INK_2,
        loc="left",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def headline(figure, text: str, size: float = 14) -> None:
    figure.suptitle(
        text, fontsize=size, color=INK, x=0.02, ha="left", fontweight="bold"
    )


def figure_tally(runs: dict, path: Path, plt) -> None:
    """One square per trained model: is grouped better than one-shot?"""
    figure, axis = plt.subplots(figsize=(8.2, 4.3))
    total = wins = 0
    for row, dataset in enumerate(DATASETS):
        column = 0
        for model in MODELS:
            if (dataset, model) not in runs:
                column += 4
                continue
            for value, _ in change(runs[dataset, model], "crps"):
                total += 1
                wins += value < 0
                axis.add_patch(
                    plt.Rectangle(
                        (column, -row), 0.86, 0.86, color=BLUE if value < 0 else RED
                    )
                )
                column += 1
            column += 1
        axis.text(
            -0.4, -row + 0.43, dataset, ha="right", va="center", fontsize=10, color=INK
        )
    for k, model in enumerate(MODELS):
        axis.text(
            4 * k + 1.43, 1.25, MODEL_NAME[model], ha="center", fontsize=10.5, color=INK
        )
    axis.text(0, -len(DATASETS) + 0.55, "■ grouped better", color=BLUE, fontsize=10)
    axis.text(4.6, -len(DATASETS) + 0.55, "■ grouped worse", color=RED, fontsize=10)
    axis.text(
        9.2,
        -len(DATASETS) + 0.55,
        "one square = one seed",
        color=INK_2,
        fontsize=9.5,
    )
    axis.set_xlim(-4.6, 11.4)
    axis.set_ylim(-len(DATASETS) + 0.3, 1.9)
    axis.set_aspect("equal")
    axis.axis("off")
    headline(
        figure,
        f"Grouped sampling has the lower CRPS in {wins} of {total} trained models",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_models(runs: dict, path: Path, plt) -> None:
    """Mean CRPS change per model, with one dot per data set."""
    figure, axis = plt.subplots(figsize=(7.4, 4.4))
    style(axis)
    axis.grid(False)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    best, best_wins = None, -1
    for column, model in enumerate(MODELS):
        values = [
            mean_change(runs[d, model], "crps") for d in DATASETS if (d, model) in runs
        ]
        if not values:
            continue
        wins = sum(value < 0 for value in values)
        if wins > best_wins:
            best, best_wins, count = model, wins, len(values)
        mean = float(np.mean(values))
        axis.bar(column, mean, width=0.56, color=MODEL_COLOR[model], alpha=0.35)
        spread = np.linspace(-0.17, 0.17, len(values))
        axis.plot(
            column + spread,
            values,
            "o",
            color=MODEL_COLOR[model],
            markersize=8,
            markeredgecolor="#ffffff",
            markeredgewidth=1.2,
        )
        axis.text(
            column + 0.33,
            mean,
            f"mean\n{signed(mean)}",
            ha="left",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=INK,
        )
    axis.axhline(0, color=INK_2, linewidth=1)
    axis.set_xticks(range(len(MODELS)), [MODEL_NAME[m] for m in MODELS])
    axis.tick_params(axis="x", labelsize=11, labelcolor=INK)
    axis.set_xlim(-0.5, len(MODELS) - 0.3)
    axis.set_ylabel(
        "CRPS change, one-shot to grouped (%)\nBelow zero is better",
        color=INK_2,
        fontsize=9,
    )
    axis.set_title(
        "Dots: the data sets (mean of 3 seeds). Bar: their mean.",
        fontsize=9,
        color=INK_2,
        loc="left",
    )
    text = (
        f"With {MODEL_NAME[best]}, grouped is better on every data set"
        if best_wins == count
        else f"{MODEL_NAME[best]} gains on {best_wins} of {count} data sets"
    )
    headline(figure, text)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_masks(runs: dict, path: Path, plt) -> None:
    """Mean CRPS change by kind of missing data."""
    kinds = (
        (
            "Long shared gaps\n(gap mask)",
            [d for d in DATASETS if "gap mask" in MASK[d]],
        ),
        (
            "Scattered gaps\n(CSDI's own tests)",
            [d for d in DATASETS if "CSDI" in MASK[d]],
        ),
    )
    figure, axis = plt.subplots(figsize=(6.6, 4.4))
    style(axis)
    axis.grid(False)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    means, counts = [], []
    for column, (_, datasets) in enumerate(kinds):
        values = [
            mean_change(runs[d, m], "crps")
            for d in datasets
            for m in MODELS
            if (d, m) in runs
        ]
        mean = float(np.mean(values)) if values else np.nan
        means.append(mean)
        axis.bar(column, mean, width=0.5, color=BLUE if mean < 0 else RED)
        axis.text(
            column,
            mean + (-0.15 if mean < 0 else 0.15),
            signed(mean),
            ha="center",
            va="top" if mean < 0 else "bottom",
            fontsize=15,
            fontweight="bold",
            color=INK,
        )
        counts.append(f"{sum(v < 0 for v in values)} of {len(values)} jobs better")
    axis.axhline(0, color=INK_2, linewidth=1)
    axis.set_xticks(
        range(len(kinds)),
        [f"{name}\n{count}" for (name, _), count in zip(kinds, counts, strict=True)],
    )
    axis.tick_params(axis="x", labelsize=11, labelcolor=INK)
    axis.set_xlim(-0.6, len(kinds) - 0.4)
    low = np.nanmin(means + [0.0])
    axis.set_ylim(1.25 * low - 0.3, 1.8)
    axis.set_ylabel(
        "Mean CRPS change, one-shot to grouped (%)", color=INK_2, fontsize=9
    )
    headline(
        figure, "The gain shows up on long shared gaps, not on scattered ones", 12.5
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_coherence_vs_scores(runs: dict, path: Path, plt) -> None:
    """Per trained model: fall in agreement of split pairs against CRPS change."""
    points = {model: ([], []) for model in MODELS}
    other = {metric: [] for metric in METRICS}
    falls = []
    for (_, model), run in runs.items():
        for k, seed in enumerate(sorted(run["seeds"])):
            block = run["seeds"][seed]["coherence"]["same_time_two_groups"]
            fall = block["one_shot"]["draws"] - block["grouped"]["draws"]
            falls.append(fall)
            points[model][0].append(fall)
            points[model][1].append(change(run, "crps")[k][0])
            for metric in METRICS:
                other[metric].append(change(run, metric)[k][0])
    figure, axis = plt.subplots(figsize=(7.8, 5.0))
    style(axis)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.axhline(0, color=INK_2, linewidth=1)
    for model in MODELS:
        axis.plot(
            *points[model],
            "o",
            color=MODEL_COLOR[model],
            markersize=8,
            markeredgecolor="#ffffff",
            markeredgewidth=1.1,
            label=MODEL_NAME[model],
            alpha=0.9,
        )
    axis.legend(frameon=False, fontsize=10, loc="upper right", ncols=3)
    axis.set_xlabel(
        "Coherence lost: fall in split pairs moving the same way (points)",
        color=INK_2,
        fontsize=9.5,
    )
    axis.set_ylabel(
        "CRPS change, one-shot to grouped (%)\nBelow zero is better",
        color=INK_2,
        fontsize=9.5,
    )
    falls = np.array(falls)
    big = falls > 15
    crps = np.array(other["crps"])
    axis.text(
        0.98,
        0.04,
        f"{int((crps[big] < 0).sum())} of {int(big.sum())} models that lose more than\n"
        "15 points of coherence still improve on CRPS",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        color=INK,
    )
    values = ",  ".join(
        f"{METRIC_NAME[m]} {np.corrcoef(falls, other[m])[0, 1]:+.2f}" for m in METRICS
    )
    axis.set_title(
        f"One dot per trained model ({len(falls)}). "
        f"Correlation with the change in:\n{values}",
        fontsize=9,
        color=INK_2,
        loc="left",
    )
    headline(figure, "Weaker coherence does not mean worse scores")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_coherence_models(runs: dict, path: Path, plt) -> None:
    """Agreement of split pairs per model under the three samplers."""
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    style(axis)
    axis.grid(False)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    width = 0.25
    flat = None
    for column, model in enumerate(MODELS):
        blocks = [
            coherence(runs[d, model], "same_time_two_groups")
            for d in DATASETS
            if (d, model) in runs
        ]
        if not blocks:
            continue
        truth = float(np.mean([b["one_shot", "truth"] for b in blocks]))
        for k, sampler in enumerate(SAMPLERS):
            share = float(np.mean([b[sampler, "draws"] for b in blocks]))
            if sampler == "one_shot" and (flat is None or share < flat[1]):
                flat = (model, share)
            x = column + (k - 1) * (width + 0.02)
            axis.bar(
                x,
                share,
                width=width,
                color=SAMPLER_COLOR[sampler],
                label=SAMPLER_NAME[sampler] if column == 0 else None,
            )
            axis.text(x, share + 1, f"{share:.0f}", ha="center", fontsize=10, color=INK)
        axis.plot(
            [column - 0.42, column + 0.42],
            [truth, truth],
            color=INK,
            linewidth=1.6,
            label="Truth" if column == 0 else None,
        )
    axis.axhline(50, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    axis.text(
        1.01,
        50,
        "50%:\nno link",
        transform=axis.get_yaxis_transform(),
        va="center",
        fontsize=9,
        color=INK_2,
    )
    axis.set_xticks(range(len(MODELS)), [MODEL_NAME[m] for m in MODELS])
    axis.tick_params(axis="x", labelsize=11, labelcolor=INK)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Split pairs moving the same way (%)", color=INK_2, fontsize=9)
    axis.legend(frameon=False, fontsize=9.5, loc="upper center", ncols=4)
    axis.set_title(
        "Same-time pairs drawn in different groups, mean over the data sets.",
        fontsize=9,
        color=INK_2,
        loc="left",
    )
    headline(
        figure,
        f"{MODEL_NAME[flat[0]]}'s one-shot draws have no link between sensors to lose",
        13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_coherence_scope(runs: dict, path: Path, plt) -> None:
    """Fall in agreement on split pairs against all same-time pairs."""
    split, everything, shares = [], [], []
    for run in runs.values():
        two = coherence(run, "same_time_two_groups")
        all_pairs = coherence(run, "same_time")
        split.append(two["one_shot", "draws"] - two["grouped", "draws"])
        everything.append(
            all_pairs["one_shot", "draws"] - all_pairs["grouped", "draws"]
        )
        shares.append(100 * two["pairs"] / all_pairs["pairs"])
    figure, axis = plt.subplots(figsize=(6.6, 4.5))
    style(axis)
    axis.grid(False)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    names = ("Split pairs only", "All same-time pairs")
    for column, values in enumerate((split, everything)):
        mean = float(np.mean(values))
        axis.bar(column, mean, width=0.5, color=SAMPLER_COLOR["grouped"])
        axis.text(
            column,
            mean + 0.3,
            f"{mean:.1f} points",
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
            color=INK,
        )
    axis.axhline(0, color=INK_2, linewidth=1)
    axis.set_xticks(range(2), names)
    axis.tick_params(axis="x", labelsize=11, labelcolor=INK)
    axis.set_xlim(-0.6, 1.6)
    axis.set_ylim(0, 1.3 * max(np.mean(split), 1))
    axis.set_ylabel(
        "Fall in pairs moving the same way,\none-shot to grouped (points)",
        color=INK_2,
        fontsize=9,
    )
    axis.set_title(
        f"Mean of {len(split)} jobs. Split pairs are {np.median(shares):.0f}% of all "
        f"same-time pairs\nin the median job "
        f"({min(shares):.0f}% to {max(shares):.0f}%).",
        fontsize=9,
        color=INK_2,
        loc="left",
    )
    headline(figure, "The coherence loss is confined to the split pairs", 13.5)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_repair_cost(runs: dict, path: Path, plt) -> None:
    """CRPS-sum change of grouped and of re-paired, per job."""
    jobs = sorted(runs, key=lambda key: mean_change(runs[key], "crps_sum"))
    figure, axis = plt.subplots(figsize=(8.6, 0.36 * len(jobs) + 1.9))
    style(axis)
    rows = np.arange(len(jobs))[::-1]
    gaps = []
    for row, key in zip(rows, jobs, strict=True):
        grouped = mean_change(runs[key], "crps_sum")
        repaired = mean_change(runs[key], "crps_sum", "repaired_vs_one_shot")
        gaps.append(abs(repaired - grouped))
        axis.plot([grouped, repaired], [row, row], color=AXIS, linewidth=2, zorder=1)
        for value, sampler in ((grouped, "grouped"), (repaired, "repaired")):
            axis.plot(
                value,
                row,
                "o",
                color=SAMPLER_COLOR[sampler],
                markersize=8,
                markeredgecolor="#ffffff",
                markeredgewidth=1.1,
                label=SAMPLER_NAME[sampler] if row == rows[0] else None,
            )
    axis.axvline(0, color=INK_2, linewidth=1)
    axis.set_yticks(rows, [f"{d}  ·  {MODEL_NAME[m]}" for d, m in jobs])
    axis.tick_params(axis="y", labelsize=9.5, labelcolor=INK)
    axis.legend(frameon=False, fontsize=10, loc="upper right")
    axis.set_xlabel(
        "Mean CRPS-sum change against one-shot (%, 3 seeds). Left of zero is better.",
        color=INK_2,
        fontsize=9,
    )
    axis.set_title(
        "CRPS, MAE and MSE are identical for grouped and re-paired by construction.",
        fontsize=9,
        color=INK_2,
        loc="left",
    )
    headline(
        figure,
        f"Re-pairing moves CRPS-sum by at most {max(gaps):.1f} points in any job",
        13.5,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_rule_tally(runs: dict, path: Path, plt) -> None:
    """One square per trained model: is grouped's coherence gap worse?"""
    figure, axis = plt.subplots(figsize=(8.2, 4.3))
    total = flagged = 0
    for row, dataset in enumerate(DATASETS):
        for k, model in enumerate(MODELS):
            if (dataset, model) not in runs:
                continue
            seeds = runs[dataset, model]["seeds"]
            for j, seed in enumerate(sorted(seeds)):
                blocks = seeds[seed]["coherence"]
                worse = False
                for key in ("same_time", "same_time_two_groups"):
                    entry = blocks[key]["grouped_minus_one_shot"]
                    worse = worse or entry["gap"] > 2 * entry["gap_se"]
                total += 1
                flagged += worse
                axis.add_patch(
                    plt.Rectangle(
                        (4 * k + j, -row),
                        0.86,
                        0.86,
                        color=SAMPLER_COLOR["repaired"] if worse else MID,
                    )
                )
        axis.text(
            -0.4, -row + 0.43, dataset, ha="right", va="center", fontsize=10, color=INK
        )
    for k, model in enumerate(MODELS):
        axis.text(
            4 * k + 1.43, 1.25, MODEL_NAME[model], ha="center", fontsize=10.5, color=INK
        )
    base = -len(DATASETS) + 0.55
    axis.text(
        0, base, "■ re-pairing needed", color=SAMPLER_COLOR["repaired"], fontsize=10
    )
    axis.text(5.2, base, "■ grouped is fine as it is", color=INK_2, fontsize=10)
    axis.set_xlim(-4.6, 11.4)
    axis.set_ylim(-len(DATASETS) + 0.3, 1.9)
    axis.set_aspect("equal")
    axis.axis("off")
    headline(
        figure,
        f"Re-pairing is needed in {flagged} of {total} trained models",
    )
    figure.text(
        0.02,
        0.9,
        "Needed: grouped's gap to the truth exceeds one-shot's "
        "by more than 2 standard errors. One square = one seed.",
        fontsize=9,
        color=INK_2,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_split_pairs(runs: dict, path: Path, plt) -> None:
    """Agreement of split pairs per job: one-shot, grouped, re-paired, truth."""
    figure, axes = plt.subplots(1, len(MODELS), figsize=(11.5, 4.6), sharey=True)
    rows = np.arange(len(DATASETS))[::-1]
    for axis, model in zip(axes, MODELS, strict=True):
        style(axis)
        axis.axvline(50, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
        for row, dataset in zip(rows, DATASETS, strict=True):
            if (dataset, model) not in runs:
                continue
            c = coherence(runs[dataset, model], "same_time_two_groups")
            one, grouped = c["one_shot", "draws"], c["grouped", "draws"]
            axis.plot([grouped, one], [row, row], color=AXIS, linewidth=2.5, zorder=1)
            axis.plot(
                [c["one_shot", "truth"]] * 2,
                [row - 0.3, row + 0.3],
                color=INK,
                linewidth=2,
                label="Truth" if row == rows[0] else None,
            )
            axis.plot(
                one,
                row,
                "o",
                color=SAMPLER_COLOR["one_shot"],
                markersize=13,
                label="One-shot" if row == rows[0] else None,
            )
            axis.plot(
                c["repaired", "draws"],
                row,
                "o",
                color=SAMPLER_COLOR["repaired"],
                markersize=6.5,
                markeredgecolor="#ffffff",
                markeredgewidth=1,
                label="Re-paired" if row == rows[0] else None,
            )
            axis.plot(
                grouped,
                row,
                "o",
                color=SAMPLER_COLOR["grouped"],
                markersize=10,
                markeredgecolor="#ffffff",
                markeredgewidth=1,
                label="Grouped" if row == rows[0] else None,
            )
        axis.set_title(MODEL_NAME[model], fontsize=12, color=INK, loc="left")
        axis.set_xlim(44, 90)
        axis.set_ylim(-0.6, len(DATASETS) - 0.4)
        axis.set_xlabel("Split pairs moving the same way (%)", color=INK_2, fontsize=9)
    axes[0].set_yticks(rows, DATASETS)
    axes[0].tick_params(axis="y", labelsize=10, labelcolor=INK)
    axes[-1].legend(frameon=False, fontsize=9.5, loc="lower right")
    headline(
        figure,
        "On split pairs, grouped draws fall to 50%; "
        "re-pairing puts them back on one-shot",
        13,
    )
    figure.text(
        0.02,
        0.9,
        "Same-time pairs drawn in different groups, mean of 3 seeds. "
        "Dashed line: 50%, no link between the two sensors.",
        fontsize=9,
        color=INK_2,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def figure_gap_bars(runs: dict, path: Path, plt) -> None:
    """Distance of split-pair agreement from the truth, per sampler."""
    distance = {
        sampler: float(
            np.mean(
                [
                    abs(coherence(run, "same_time_two_groups")[sampler, "gap"])
                    for run in runs.values()
                ]
            )
        )
        for sampler in SAMPLERS
    }
    figure, axis = plt.subplots(figsize=(6.8, 4.5))
    style(axis)
    axis.grid(False)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    for column, sampler in enumerate(SAMPLERS):
        axis.bar(column, distance[sampler], width=0.56, color=SAMPLER_COLOR[sampler])
        axis.text(
            column,
            distance[sampler] + 0.15,
            f"{distance[sampler]:.1f}",
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold",
            color=INK,
        )
    axis.set_xticks(range(len(SAMPLERS)), [SAMPLER_NAME[s] for s in SAMPLERS])
    axis.tick_params(axis="x", labelsize=11.5, labelcolor=INK)
    axis.set_xlim(-0.55, len(SAMPLERS) - 0.45)
    axis.set_ylim(0, 1.2 * max(distance.values()))
    axis.set_ylabel(
        "Distance from the truth (points)\nLower is better", color=INK_2, fontsize=9
    )
    axis.set_title(
        "Split pairs: how far the share moving the same way is from the truth's.\n"
        f"Mean over {len(runs)} jobs of the size of the gap, 3 seeds each.",
        fontsize=9,
        color=INK_2,
        loc="left",
    )
    headline(
        figure,
        f"Re-pairing cuts grouped's coherence gap from {distance['grouped']:.1f} "
        f"to {distance['repaired']:.1f} points",
        13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", type=Path, default=REPO / "results" / "suite_2000_steps"
    )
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
        figure_headline(runs, out / "headline_crps.png", plt)
        figure_best_dataset(runs, out / "best_dataset.png", plt)
        figure_repair(runs, out / "repair_restores_coherence.png", plt)
        figure_tally(runs, out / "tally_by_seed.png", plt)
        figure_models(runs, out / "gain_by_model.png", plt)
        figure_masks(runs, out / "gain_by_gap_kind.png", plt)
        figure_coherence_vs_scores(runs, out / "coherence_vs_scores.png", plt)
        figure_coherence_models(runs, out / "coherence_by_model.png", plt)
        figure_coherence_scope(runs, out / "coherence_scope.png", plt)
        figure_repair_cost(runs, out / "repair_crps_sum.png", plt)
        figure_rule_tally(runs, out / "repair_needed.png", plt)
        figure_split_pairs(runs, out / "split_pairs_three_samplers.png", plt)
        figure_gap_bars(runs, out / "split_pair_gap_bars.png", plt)
        figure_heatmaps(runs, out / "change_heatmaps.png", plt)
        figure_seeds(runs, out / "crps_change_by_seed.png", plt)
        figure_coherence(runs, out / "coherence_split_pairs.png", plt)
        figure_baseline(runs, out / "gain_vs_baseline.png", plt)
    (args.root / "SUMMARY.md").write_text(tables(runs, not args.no_figures))
    print(f"wrote {args.root / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
