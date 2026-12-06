# ruff: noqa: E501  (report table strings)
"""Statistics and figures for the bandit-vs-even-mix forecast suite.

Reads ``<root>/<arm>_seed<k>/results.json`` (written by
``modal_forecast_suite.py``) and writes to ``<root>/analysis`` (or ``--out``):

- ``report.md``       tables + plain-language readout of the paired comparison
- ``per_run.csv``     one row per run, every extracted metric
- ``paired_stats.json``  the numbers behind the report
- ``fig_paired.png``  per-seed paired lines for both metrics
- ``fig_delta.png``   per-seed % change of bandit vs even-mix, with CI
- ``fig_context.png`` CSDI arms against reference forecasters / linear fill
- ``fig_tradeoff.png``  base CRPS vs forecast MAE, pairs joined by seed
- ``fig_bandit.png``  what the bandit did: arm usage and its probe reward signal

Comparison: for every seed with both arms, ``diff = bandit - even_mix`` (negative
is better for both metrics). With only a handful of seeds, treat the p-value as a
coarse guide: the exact sign-flip test cannot go below ``2 / 2**n`` (0.031 at
n=6), and the t-interval assumes roughly normal seed-to-seed differences.

    uv run --extra research python scripts/analyze_forecast_suite.py \\
        outputs/modal_suite/forecast_suite
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "mpl")
)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_suite import (  # noqa: E402
    ARMS,
    CONTROL,
    HEADLINE,
    REFERENCE,
    TREATMENT,
    Run,
    load_runs,
)

COLORS = {TREATMENT: "#d95f02", CONTROL: "#1b9e77", REFERENCE: "#7570b3"}
SHORT = {
    TREATMENT: "Bandit\n(forecast-only)",
    CONTROL: "Even-mix\n(no bandit)",
    REFERENCE: "CSDI uniform\n(standard)",
}
FAMILIES = ("bernoulli", "uniform", "gap", "historical", "mix")
FAMILY_COLORS = {
    "bernoulli": "#8da0cb",
    "uniform": "#66c2a5",
    "gap": "#fc8d62",
    "historical": "#e78ac3",
    "mix": "#a6d854",
}
ALPHA = 0.05

# Two-sided 95% Student-t critical values by degrees of freedom.
_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042,
}  # fmt: skip


def t_crit(df: int) -> float:
    if df < 1:
        return float("nan")
    below = [k for k in _T975 if k <= df]
    return _T975[max(below)] if df <= 30 else 1.96


# --------------------------------------------------------------------- stats
def paired_stats(
    treatment, control, *, n_boot: int = 20000, seed: int = 0
) -> dict[str, float]:
    """Paired comparison with ``diff = treatment - control`` (negative = better)."""
    treatment = np.asarray(treatment, dtype=float)
    control = np.asarray(control, dtype=float)
    if treatment.shape != control.shape or treatment.ndim != 1 or not treatment.size:
        raise ValueError("need equal-length, non-empty 1-D arrays")
    diff = treatment - control
    n = int(diff.size)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    half = t_crit(n - 1) * se if n > 1 else float("nan")

    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)

    # Exact sign-flip permutation test on the mean difference.
    if n <= 16:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
    else:
        signs = rng.choice((-1.0, 1.0), size=(1 << 16, n))
    flipped = np.abs((signs * diff).mean(axis=1))
    p_value = float(np.mean(flipped >= abs(mean) * (1 - 1e-9) - 1e-15))

    return {
        "n": n,
        "mean_diff": mean,
        "sd_diff": sd,
        "t_ci_low": mean - half,
        "t_ci_high": mean + half,
        "boot_ci_low": float(np.percentile(boots, 2.5)),
        "boot_ci_high": float(np.percentile(boots, 97.5)),
        "p_signflip": p_value,
        "effect_size_dz": mean / sd if n > 1 and sd > 0 else float("nan"),
        "wins": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
        "mean_treatment": float(treatment.mean()),
        "mean_control": float(control.mean()),
        "mean_rel_change_pct": float(np.mean(diff / control) * 100.0),
        "rel_change_of_means_pct": float(mean / control.mean() * 100.0),
    }


def paired_arrays(
    runs: list[Run], key: str, treatment: str = TREATMENT, control: str = CONTROL
):
    """(seeds, treatment values, control values) over seeds with both arms."""
    by_seed: dict[int, dict[str, float]] = {}
    for run in runs:
        if key in run.metrics:
            by_seed.setdefault(run.seed, {})[run.arm] = run.metrics[key]
    seeds = sorted(
        s for s, arms in by_seed.items() if treatment in arms and control in arms
    )
    return (
        seeds,
        np.array([by_seed[s][treatment] for s in seeds]),
        np.array([by_seed[s][control] for s in seeds]),
    )


def _comparison(runs: list[Run], treatment: str, control: str) -> dict:
    out: dict = {}
    for metric in HEADLINE:
        seeds, treat, ctrl = paired_arrays(runs, metric.key, treatment, control)
        if not seeds:
            continue
        out[metric.key] = {
            "seeds": seeds,
            "treatment": treat.tolist(),
            "control": ctrl.tolist(),
            **paired_stats(treat, ctrl),
        }
    return out


def compute_stats(runs: list[Run]) -> dict:
    # Primary: bandit vs even-mix. Secondary: each arm vs standard CSDI.
    out: dict = {"metrics": _comparison(runs, TREATMENT, CONTROL)}
    out["vs_reference"] = {
        arm: _comparison(runs, arm, REFERENCE) for arm in (TREATMENT, CONTROL)
    }
    out["arms"] = {
        arm: {
            "seeds": sorted(r.seed for r in runs if r.arm == arm),
            **{
                m.key: _describe(
                    [
                        r.metrics[m.key]
                        for r in runs
                        if r.arm == arm and m.key in r.metrics
                    ]
                )
                for m in HEADLINE
            },
        }
        for arm in ARMS
    }
    # Sparse-context Chronos MAE does not depend on the imputer, so for a given
    # seed both arms must agree. A gap means the arms did not see the same data.
    gaps = []
    for other in (CONTROL, REFERENCE):
        seeds, sparse_t, sparse_o = paired_arrays(runs, "sparse_mae", TREATMENT, other)
        if seeds:
            gaps.append(float(np.abs(sparse_t - sparse_o).max()))
    out["data_check"] = {"sparse_mae_max_abs_gap": max(gaps) if gaps else None}
    return out


def _describe(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else float("nan"),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


# -------------------------------------------------------------------- report
def _fmt(x: float, spec: str = ".4g") -> str:
    return (
        "n/a"
        if x is None or (isinstance(x, float) and math.isnan(x))
        else format(x, spec)
    )


def verdict(stats: dict) -> str:
    better = stats["mean_diff"] < 0
    word = "lower" if better else "higher"
    sig = (
        "significant at 0.05"
        if stats["p_signflip"] < ALPHA
        else "not significant at 0.05"
    )
    return (
        f"bandit is {word} on average ({stats['mean_rel_change_pct']:+.1f}%, "
        f"better in {stats['wins']}/{stats['n']} seeds; {sig}, "
        f"sign-flip p={stats['p_signflip']:.3f})"
    )


def bandit_arm_shares(runs: list[Run]) -> dict[int, dict[str, float]]:
    shares: dict[int, dict[str, float]] = {}
    for run in runs:
        if run.arm != TREATMENT or not run.history:
            continue
        counts: dict[str, int] = {}
        for row in run.history:
            counts[row["family"]] = counts.get(row["family"], 0) + 1
        total = sum(counts.values())
        shares[run.seed] = {k: v / total for k, v in counts.items()}
    return shares


def build_report(runs: list[Run], stats: dict) -> str:
    lines = ["# Bandit (forecast-only) vs CSDI even-mix", ""]
    seeds_by_arm = {a: sorted(r.seed for r in runs if r.arm == a) for a in ARMS}
    lines += [
        f"Runs: {len(runs)} "
        + ", ".join(f"{ARMS[a].label}: seeds {seeds_by_arm[a]}" for a in ARMS),
        "",
        "Both metrics are lower-is-better. Differences are `bandit - even-mix` "
        "within a seed (same data, mask and split), so negative favors the bandit.",
        "",
        "## Paired comparison",
        "",
        "| Metric | Even-mix mean | Bandit mean | Mean diff | % change | 95% t-CI | "
        "Bandit wins | Sign-flip p | d_z |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for metric in HEADLINE:
        s = stats["metrics"].get(metric.key)
        if s is None:
            continue
        lines.append(
            f"| {metric.label} | {_fmt(s['mean_control'])} | {_fmt(s['mean_treatment'])} "
            f"| {_fmt(s['mean_diff'], '+.4g')} | {_fmt(s['mean_rel_change_pct'], '+.1f')}% "
            f"| [{_fmt(s['t_ci_low'], '+.3g')}, {_fmt(s['t_ci_high'], '+.3g')}] "
            f"| {s['wins']}/{s['n']} | {_fmt(s['p_signflip'], '.3f')} "
            f"| {_fmt(s['effect_size_dz'], '+.2f')} |"
        )
    lines += ["", "## Readout", ""]
    for metric in HEADLINE:
        s = stats["metrics"].get(metric.key)
        if s is not None:
            lines.append(f"- **{metric.label}**: {verdict(s)}.")
    n_pairs = max((s["n"] for s in stats["metrics"].values()), default=0)
    if n_pairs and n_pairs < 6:
        lines.append(f"- Only {n_pairs} paired seeds so far; expect wide intervals.")
    if n_pairs:
        lines.append(
            f"- With n={n_pairs} the smallest attainable two-sided sign-flip p is "
            f"{2 / 2**n_pairs:.3f}."
        )
    gap = stats["data_check"]["sparse_mae_max_abs_gap"]
    if gap is not None:
        status = (
            "OK"
            if gap < 1e-6 * max(1.0, abs(runs[0].metrics["sparse_mae"]))
            else "MISMATCH"
        )
        lines.append(
            f"- Data check ({status}): max per-seed gap in sparse-context Chronos "
            f"MAE between arms = {gap:.3g} (should be ~0)."
        )

    secondary = stats.get("vs_reference", {})
    if any(secondary.get(arm) for arm in (TREATMENT, CONTROL)):
        lines += [
            "",
            f"## Against standard CSDI ({ARMS[REFERENCE].label})",
            "",
            "Differences are `arm - CSDI uniform` within a seed; negative means the "
            "arm beats ordinary CSDI masking.",
            "",
            "| Arm | Metric | Mean diff | % change | 95% t-CI | Wins | Sign-flip p |",
            "|---|---|---|---|---|---|---|",
        ]
        for arm in (TREATMENT, CONTROL):
            for metric in HEADLINE:
                c = secondary.get(arm, {}).get(metric.key)
                if c is None:
                    continue
                lines.append(
                    f"| {ARMS[arm].label} | {metric.label} | {_fmt(c['mean_diff'], '+.4g')} "
                    f"| {_fmt(c['mean_rel_change_pct'], '+.1f')}% "
                    f"| [{_fmt(c['t_ci_low'], '+.3g')}, {_fmt(c['t_ci_high'], '+.3g')}] "
                    f"| {c['wins']}/{c['n']} | {_fmt(c['p_signflip'], '.3f')} |"
                )

    lines += [
        "",
        "## Per-arm summary",
        "",
        "| Arm | Metric | n | mean | sd | median | min | max |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        for metric in HEADLINE:
            d = stats["arms"][arm][metric.key]
            if d is None:
                continue
            lines.append(
                f"| {ARMS[arm].label} | {metric.label} | {d['n']} | {_fmt(d['mean'])} | "
                f"{_fmt(d['sd'])} | {_fmt(d['median'])} | {_fmt(d['min'])} | {_fmt(d['max'])} |"
            )

    lines += [
        "",
        "## Per-seed values",
        "",
        "| Seed | Base CRPS uniform | Base CRPS even-mix | Base CRPS bandit "
        "| MASE uniform | MASE even-mix | MASE bandit "
        "| MAE uniform | MAE even-mix | MAE bandit |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    table = {(r.seed, r.arm): r.metrics for r in runs}
    for seed in sorted({r.seed for r in runs}):
        cells = [
            _fmt(table[(seed, arm)][key])
            if (seed, arm) in table and key in table[(seed, arm)]
            else "-"
            for key in ("base_crps", "forecast_mase", "forecast_mae")
            for arm in (REFERENCE, CONTROL, TREATMENT)
        ]
        lines.append(f"| {seed} | " + " | ".join(cells) + " |")

    shares = bandit_arm_shares(runs)
    if shares:
        fams = _families(runs)
        lines += [
            "",
            "## What the bandit chose (fraction of bursts per mask family)",
            "",
            "| Seed | " + " | ".join(fams) + " |",
            "|---|" + "---|" * len(fams),
        ]
        for seed in sorted(shares):
            lines.append(
                f"| {seed} | "
                + " | ".join(f"{shares[seed].get(f, 0.0):.2f}" for f in fams)
                + " |"
            )
        mean_share = {f: np.mean([shares[s].get(f, 0.0) for s in shares]) for f in fams}
        lines.append(
            "| **mean** | " + " | ".join(f"{mean_share[f]:.2f}" for f in fams) + " |"
        )
        lines.append(
            f"\nEven-mix uses each of its {len(fams)} families 1/{len(fams)} = "
            f"{1 / len(fams):.2f} of the time by construction."
        )
    lines += [
        "",
        "Figures: `fig_paired.png`, `fig_delta.png`, `fig_context.png`, `fig_tradeoff.png`, `fig_bandit.png`.",
        "",
    ]
    return "\n".join(lines)


def write_csv(runs: list[Run], path: Path) -> None:
    keys = sorted(
        {k for r in runs for k in r.metrics},
        key=lambda k: (k not in {m.key for m in HEADLINE}, k),
    )
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run_id", "arm", "seed", *keys])
        for run in runs:
            writer.writerow(
                [run.run_id, run.arm, run.seed, *[run.metrics.get(k, "") for k in keys]]
            )


# ------------------------------------------------------------------- figures
def _style() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 110,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_paired(stats: dict, path: Path) -> Path | None:
    metrics = [m for m in HEADLINE if m.key in stats["metrics"]]
    if not metrics:
        return None
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(5.2 * len(metrics), 4.8), squeeze=False
    )
    for ax, metric in zip(axes[0], metrics, strict=False):
        s = stats["metrics"][metric.key]
        control, treat = np.array(s["control"]), np.array(s["treatment"])
        for seed, c, t in zip(s["seeds"], control, treat, strict=False):
            better = t < c
            ax.plot(
                [0, 1],
                [c, t],
                color="#2a9d3f" if better else "#c0392b",
                alpha=0.55,
                lw=1.4,
                zorder=1,
            )
            ax.annotate(
                f"s{seed}",
                (1, t),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color="0.3",
            )
        for x, arm, vals in ((0, CONTROL, control), (1, TREATMENT, treat)):
            ax.scatter(
                np.full_like(vals, x),
                vals,
                color=COLORS[arm],
                s=42,
                zorder=3,
                edgecolor="white",
            )
            ax.hlines(
                vals.mean(), x - 0.2, x + 0.2, color=COLORS[arm], lw=3.5, zorder=4
            )
        ax.set_xlim(-0.4, 1.45)
        ax.set_xticks([0, 1], [SHORT[CONTROL], SHORT[TREATMENT]])
        ax.set_ylabel(f"{metric.label} ({metric.unit})")
        ax.set_title(
            f"{metric.label}\n{s['mean_rel_change_pct']:+.1f}%, wins {s['wins']}/{s['n']}, p={s['p_signflip']:.3f}",
            fontsize=10,
        )
    fig.suptitle(
        "Paired by seed (green = bandit better; bars = mean)", y=1.02, fontsize=12
    )
    return _save(fig, path)


def fig_delta(stats: dict, path: Path) -> Path | None:
    metrics = [m for m in HEADLINE if m.key in stats["metrics"]]
    if not metrics:
        return None
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(5.2 * len(metrics), 4.2), squeeze=False
    )
    for ax, metric in zip(axes[0], metrics, strict=False):
        s = stats["metrics"][metric.key]
        control, treat = np.array(s["control"]), np.array(s["treatment"])
        rel = (treat - control) / control * 100.0
        x = np.arange(len(rel))
        ax.bar(
            x, rel, color=["#2a9d3f" if r < 0 else "#c0392b" for r in rel], alpha=0.85
        )
        ax.axhline(0, color="0.2", lw=1)
        mean_rel = s["mean_rel_change_pct"]
        ax.axhline(
            mean_rel, color="#264653", lw=2, ls="--", label=f"mean {mean_rel:+.1f}%"
        )
        if s["n"] > 1:
            # t-interval on the per-seed relative changes (same units as the bars).
            half = t_crit(s["n"] - 1) * rel.std(ddof=1) / math.sqrt(s["n"])
            ax.axhspan(
                mean_rel - half,
                mean_rel + half,
                color="#264653",
                alpha=0.12,
                label="95% t-CI",
            )
        ax.set_xticks(x, [f"s{seed}" for seed in s["seeds"]])
        ax.set_ylabel("% change, bandit vs even-mix")
        ax.set_title(f"{metric.label}  (below 0 = bandit better)")
        ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def _per_seed(runs: list[Run], arm: str, key: str) -> dict[int, float]:
    return {r.seed: r.metrics[key] for r in runs if r.arm == arm and key in r.metrics}


def fig_context(runs: list[Run], path: Path) -> Path | None:
    forecast_rows = [
        ("Dense oracle", "oracle_mae", None),
        ("Seasonal naive", "seasonal_naive_mae", None),
        ("Chronos, sparse context", "sparse_mae", None),
        ("Chronos, linear fill", "linear_mae", None),
        (ARMS[REFERENCE].label, "forecast_mae", REFERENCE),
        (ARMS[CONTROL].label, "forecast_mae", CONTROL),
        (ARMS[TREATMENT].label, "forecast_mae", TREATMENT),
    ]
    crps_rows = [
        ("Linear fill", "linear_crps", None),
        (ARMS[REFERENCE].label, "base_crps", REFERENCE),
        (ARMS[CONTROL].label, "base_crps", CONTROL),
        (ARMS[TREATMENT].label, "base_crps", TREATMENT),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, rows, title, xlabel in (
        (
            axes[0],
            forecast_rows,
            "Forecast MAE by context source",
            "MAE (original units)",
        ),
        (axes[1], crps_rows, "Base CRPS by imputer", "CRPS (normalized units)"),
    ):
        drawn = 0
        for i, (_label, key, arm) in enumerate(rows):
            if arm is not None:
                values = _per_seed(runs, arm, key)
            else:  # reference value is arm-independent; dedupe per seed
                values = {}
                for a in (REFERENCE, CONTROL, TREATMENT):
                    values.update(
                        {
                            s: v
                            for s, v in _per_seed(runs, a, key).items()
                            if s not in values
                        }
                    )
            if not values:
                continue
            vals = np.array(list(values.values()))
            color = COLORS.get(arm, "0.6")
            y = len(rows) - 1 - i
            ax.barh(y, vals.mean(), color=color, alpha=0.8, height=0.62)
            jitter = np.linspace(-0.16, 0.16, len(vals)) if len(vals) > 1 else [0.0]
            ax.scatter(vals, y + np.array(jitter), color="k", s=14, zorder=3, alpha=0.7)
            ax.annotate(
                f"  {vals.mean():.4g}",
                (max(vals.max(), vals.mean()), y),
                va="center",
                fontsize=8,
            )
            drawn += 1
        ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0)
        if not drawn:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center")
    fig.suptitle(
        "Does imputation help? bars = mean over seeds, dots = seeds",
        y=1.02,
        fontsize=12,
    )
    return _save(fig, path)


def fig_tradeoff(stats: dict, path: Path) -> Path | None:
    if not all(k in stats["metrics"] for k in ("base_crps", "forecast_mae")):
        return None
    crps, mae = stats["metrics"]["base_crps"], stats["metrics"]["forecast_mae"]
    if crps["seeds"] != mae["seeds"]:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for seed, cx, cy, tx, ty in zip(
        crps["seeds"],
        crps["control"],
        mae["control"],
        crps["treatment"],
        mae["treatment"],
        strict=False,
    ):
        ax.annotate(
            "",
            (tx, ty),
            (cx, cy),
            arrowprops={"arrowstyle": "->", "color": "0.55", "lw": 1.1},
        )
        ax.annotate(
            f"s{seed}",
            (tx, ty),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
            color="0.3",
        )
    for arm, xs, ys in (
        (CONTROL, crps["control"], mae["control"]),
        (TREATMENT, crps["treatment"], mae["treatment"]),
    ):
        ax.scatter(
            xs,
            ys,
            color=COLORS[arm],
            s=48,
            edgecolor="white",
            zorder=3,
            label=ARMS[arm].label,
        )
        ax.scatter(
            [np.mean(xs)],
            [np.mean(ys)],
            color=COLORS[arm],
            s=240,
            marker="*",
            edgecolor="k",
            zorder=4,
        )
    ax.set_xlabel("Base CRPS (lower is better)")
    ax.set_ylabel("Forecast MAE (lower is better)")
    ax.set_title(
        "Imputation vs forecasting quality (arrow: even-mix to bandit; star = mean)",
        fontsize=10,
    )
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def _families(runs: list[Run]) -> list[str]:
    seen = {row["family"] for r in runs if r.arm == TREATMENT for row in r.history}
    return [f for f in FAMILIES if f in seen] + sorted(seen - set(FAMILIES))


def fig_bandit(runs: list[Run], path: Path, n_bins: int = 10) -> Path | None:
    bandit = [r for r in runs if r.arm == TREATMENT and r.history]
    if not bandit:
        return None
    fams = _families(runs)
    seeds = [r.seed for r in bandit]
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1, 1.3, 1.3]}
    )

    shares = bandit_arm_shares(runs)
    grid = np.array([[shares[s].get(f, 0.0) for f in fams] for s in seeds])
    ax = axes[0]
    im = ax.imshow(
        grid, aspect="auto", cmap="viridis", vmin=0, vmax=max(0.5, grid.max())
    )
    ax.set_xticks(range(len(fams)), fams, rotation=30, ha="right")
    ax.set_yticks(range(len(seeds)), [f"seed {s}" for s in seeds])
    for i in range(len(seeds)):
        for j in range(len(fams)):
            ax.text(
                j,
                i,
                f"{grid[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if grid[i, j] < 0.5 * grid.max() else "black",
            )
    ax.set_title("Arm usage per seed")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1]
    for run in bandit:
        steps = [
            row["step"] for row in run.history if row.get("forecast_loss") is not None
        ]
        loss = [
            row["forecast_loss"]
            for row in run.history
            if row.get("forecast_loss") is not None
        ]
        if steps:
            ax.plot(steps, loss, lw=1.2, alpha=0.8, label=f"seed {run.seed}")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("Chronos probe MAE, current imputations (normalized)")
    ax.set_title("Bandit's forecast signal over training")
    ax.legend(frameon=False, fontsize=7, ncol=2)

    ax = axes[2]
    stack = np.zeros((len(fams), n_bins))
    for run in bandit:
        rows = run.history
        edges = np.linspace(0, len(rows), n_bins + 1).round().astype(int)
        for b in range(n_bins):
            chunk = rows[edges[b] : edges[b + 1]]
            for row in chunk:
                stack[fams.index(row["family"]), b] += 1.0 / max(len(chunk), 1)
    stack /= len(bandit)
    x = (np.arange(n_bins) + 0.5) / n_bins * 100
    ax.stackplot(
        x,
        stack,
        labels=fams,
        colors=[FAMILY_COLORS.get(f, "0.6") for f in fams],
        alpha=0.9,
    )
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel("training progress (%)")
    ax.set_ylabel("share of bursts (mean over seeds)")
    ax.set_title("Arm choice over training")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _save(fig, path)


# ---------------------------------------------------------------------- main
def analyze(
    root: str | Path, out: str | Path | None = None, *, validate: bool = True
) -> dict:
    root = Path(root)
    out = Path(out) if out is not None else root / "analysis"
    runs = load_runs(root, validate=validate)
    if not runs:
        raise SystemExit(f"no <arm>_seed<k>/results.json under {root}")
    out.mkdir(parents=True, exist_ok=True)
    _style()

    stats = compute_stats(runs)
    (out / "paired_stats.json").write_text(json.dumps(stats, indent=2))
    write_csv(runs, out / "per_run.csv")
    report = build_report(runs, stats)
    (out / "report.md").write_text(report)

    figures = [
        fig_paired(stats, out / "fig_paired.png"),
        fig_delta(stats, out / "fig_delta.png"),
        fig_context(runs, out / "fig_context.png"),
        fig_tradeoff(stats, out / "fig_tradeoff.png"),
        fig_bandit(runs, out / "fig_bandit.png"),
    ]
    print(report)
    print(
        f"\nWrote {out}/ (report.md, per_run.csv, paired_stats.json, "
        f"{sum(f is not None for f in figures)} figures)"
    )
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="directory holding <arm>_seed<k>/")
    parser.add_argument("--out", type=Path, default=None, help="default: ROOT/analysis")
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="skip checking each run's args against its arm's expected config",
    )
    args = parser.parse_args(argv)
    analyze(args.root, args.out, validate=not args.no_validate)


if __name__ == "__main__":
    main()
