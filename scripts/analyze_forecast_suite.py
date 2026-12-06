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
is better for both metrics). The headline verdict is the team's rule: a win needs
at least 2% better in every paired seed, a loss at least 2% worse in every seed,
and anything else is a tie. The p-values are a coarse extra guide: the exact
sign-flip test cannot go below ``2 / 2**n`` (0.031 at n=6), and the t-interval
assumes roughly normal seed-to-seed differences.

The report also checks the predictions in ``docs/forecast_suite_predictions.md``:
whether week-only fills beat the gappy context, how much the old whole-series
fill (``*_peek``) flattered the forecasts, how the error depends on how much of
the last day before each start point was recorded, and whether the bandit's
reward can tell the mask families apart at all.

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
    TREATMENT,
    WIN_MARGIN,
    Run,
    load_runs,
)

COLORS = {TREATMENT: "#d95f02", CONTROL: "#1b9e77"}
SHORT = {TREATMENT: "Bandit\n(forecast delta)", CONTROL: "Even-mix\n(no bandit)"}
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


def team_rule(treatment, control, *, margin: float = WIN_MARGIN) -> str:
    """The team's verdict: ``win`` only if at least ``margin`` better in every seed.

    ``loss`` if at least ``margin`` worse in every seed, otherwise ``tie``.
    Lower is better, so "better" means ``treatment < control``.
    """
    treatment = np.asarray(treatment, dtype=float)
    control = np.asarray(control, dtype=float)
    if treatment.shape != control.shape or treatment.ndim != 1 or not treatment.size:
        raise ValueError("need equal-length, non-empty 1-D arrays")
    rel = (treatment - control) / control
    tol = 1e-9
    if np.all(rel <= -margin + tol):
        return "win"
    if np.all(rel >= margin - tol):
        return "loss"
    return "tie"


def _seed_values(runs: list[Run], arm: str | None, key: str) -> dict[int, float]:
    """Per-seed value of ``key`` for ``arm`` (``None``: first arm that has it)."""
    arms = [arm] if arm is not None else [CONTROL, TREATMENT]
    values: dict[int, float] = {}
    for a in arms:
        for run in runs:
            if run.arm == a and key in run.metrics and run.seed not in values:
                values[run.seed] = run.metrics[key]
    return values


def compare_within_arm(
    runs: list[Run], arm: str | None, new_key: str, base_key: str
) -> dict | None:
    """Team rule for ``new_key`` vs ``base_key`` on the same runs, paired by seed."""
    new = _seed_values(runs, arm, new_key)
    base = _seed_values(runs, arm, base_key)
    seeds = sorted(set(new) & set(base))
    if not seeds:
        return None
    t = np.array([new[s] for s in seeds])
    c = np.array([base[s] for s in seeds])
    return {
        "seeds": seeds,
        "rel_change_pct": ((t - c) / c * 100.0).tolist(),
        "mean_new": float(t.mean()),
        "mean_base": float(c.mean()),
        "rule": team_rule(t, c),
    }


COVERAGE_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0)


def error_by_recent_coverage(
    runs: list[Run], arm: str, edges: tuple[float, ...] = COVERAGE_EDGES
) -> list[dict]:
    """Mean per-origin MAE grouped by how much of the last day was recorded.

    Pools every start point of every seed of ``arm``. Bins are ``[lo, hi)``
    except the last, which includes 1.0. Empty bins are left out.
    """
    rows = [row for run in runs if run.arm == arm for row in run.per_origin]
    table = []
    for i, (lo, hi) in enumerate(itertools.pairwise(edges)):
        last = i == len(edges) - 2
        chosen = [
            row
            for row in rows
            if lo <= row["last_season_observed_share"]
            and (row["last_season_observed_share"] < hi or last)
        ]
        if not chosen:
            continue
        names = sorted({name for row in chosen for name in row["mae"]})
        table.append(
            {
                "label": f"{lo:.0%}-{hi:.0%}",
                "n_origins": len(chosen),
                "mae": {
                    name: float(
                        np.mean([r["mae"][name] for r in chosen if name in r["mae"]])
                    )
                    for name in names
                },
            }
        )
    return table


def _detrend(scores: np.ndarray, steps: np.ndarray, degree: int = 3) -> np.ndarray:
    """Scores minus a smooth trend over training (a cubic in the step)."""
    if scores.size <= degree + 1:
        return scores - scores.mean()
    x = (steps - steps.min()) / max(float(np.ptp(steps)), 1.0)
    return scores - np.polyval(np.polyfit(x, scores, degree), x)


def _burst_reward(row: dict) -> float | None:
    """The reward a burst earned, whether or not it was credited to an arm."""
    reward = row.get("reward")
    return reward if reward is not None else row.get("warmup_reward")


def reward_separability(runs: list[Run]) -> dict | None:
    """Do mask families earn different rewards once the training trend is removed?

    Uses each burst's reward (``history[*]["reward"]``, or ``warmup_reward``
    during warm-up): with ``--reward-transform delta`` that is how much the
    forecast error dropped over the burst. Rewards shrink as training goes on,
    and the bandit picks families at different times, so raw means mix the
    family effect with *when* a family was tried. Each run's rewards are
    detrended with a cubic in the step, then a Kruskal-Wallis test asks whether
    the families differ more than noise would explain. A large p-value means
    the reward cannot tell the families apart.
    """
    from scipy.stats import kruskal

    by_family: dict[str, list[float]] = {}
    for run in runs:
        if run.arm != TREATMENT:
            continue
        rows = [r for r in run.history if _burst_reward(r) is not None]
        if not rows:
            continue
        rows.sort(key=lambda r: r["step"])
        resid = _detrend(
            np.array([_burst_reward(r) for r in rows], dtype=float),
            np.array([r["step"] for r in rows], dtype=float),
        )
        for row, value in zip(rows, resid, strict=True):
            by_family.setdefault(str(row["family"]), []).append(float(value))
    groups = {f: v for f, v in by_family.items() if len(v) >= 2}
    if len(groups) < 2:
        return None
    p_value = float(kruskal(*groups.values()).pvalue)
    return {
        "n_rounds": sum(len(v) for v in by_family.values()),
        "p_value": p_value,
        "families": {
            f: {
                "n": len(v),
                "mean": float(np.mean(v)),
                "se": float(np.std(v, ddof=1) / math.sqrt(len(v))),
            }
            for f, v in sorted(groups.items())
        },
    }


def paired_arrays(runs: list[Run], key: str):
    """(seeds, treatment values, control values) over seeds with both arms."""
    by_seed: dict[int, dict[str, float]] = {}
    for run in runs:
        if key in run.metrics:
            by_seed.setdefault(run.seed, {})[run.arm] = run.metrics[key]
    seeds = sorted(
        s for s, arms in by_seed.items() if TREATMENT in arms and CONTROL in arms
    )
    return (
        seeds,
        np.array([by_seed[s][TREATMENT] for s in seeds]),
        np.array([by_seed[s][CONTROL] for s in seeds]),
    )


def compute_stats(runs: list[Run]) -> dict:
    out: dict = {"metrics": {}}
    for metric in HEADLINE:
        seeds, treat, control = paired_arrays(runs, metric.key)
        if not seeds:
            continue
        out["metrics"][metric.key] = {
            "seeds": seeds,
            "treatment": treat.tolist(),
            "control": control.tolist(),
            "team_rule": team_rule(treat, control),
            **paired_stats(treat, control),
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
    seeds, sparse_t, sparse_c = paired_arrays(runs, "sparse_mae")
    out["data_check"] = {
        "sparse_mae_max_abs_gap": float(np.abs(sparse_t - sparse_c).max())
        if seeds
        else None,
    }
    # Prediction checks (docs/forecast_suite_predictions.md).
    out["fills_help"] = {
        **{
            f"csdi_{arm}": compare_within_arm(runs, arm, "forecast_mae", "sparse_mae")
            for arm in ARMS
        },
        "linear": compare_within_arm(runs, None, "linear_mae", "sparse_mae"),
    }
    out["peek"] = {
        **{
            f"csdi_{arm}": compare_within_arm(runs, arm, "peek_mae", "forecast_mae")
            for arm in ARMS
        },
        "linear": compare_within_arm(runs, None, "linear_peek_mae", "linear_mae"),
    }
    out["coverage"] = {arm: error_by_recent_coverage(runs, arm) for arm in ARMS}
    out["reward_separability"] = reward_separability(runs)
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
    lines = ["# Bandit (forecast delta reward) vs CSDI even-mix", ""]
    seeds_by_arm = {a: sorted(r.seed for r in runs if r.arm == a) for a in ARMS}
    lines += [
        f"Runs: {len(runs)} "
        + ", ".join(f"{ARMS[a].label}: seeds {seeds_by_arm[a]}" for a in ARMS),
        "",
        "Both metrics are lower-is-better. Differences are `bandit - even-mix` "
        "within a seed (same data, mask and split), so negative favors the bandit.",
        "",
        "## Team rule",
        "",
        f"A win needs at least {WIN_MARGIN:.0%} better in every paired seed; at "
        f"least {WIN_MARGIN:.0%} worse in every seed is a loss; anything else is a tie.",
        "",
        "| Metric | Per-seed % change (bandit vs even-mix) | Verdict for the bandit |",
        "|---|---|---|",
    ]
    for metric in HEADLINE:
        s = stats["metrics"].get(metric.key)
        if s is None:
            continue
        rel = (
            (np.array(s["treatment"]) - np.array(s["control"]))
            / np.array(s["control"])
            * 100
        )
        lines.append(
            f"| {metric.label} | {', '.join(f'{r:+.1f}' for r in rel)} | "
            f"**{s['team_rule']}** |"
        )
    lines += [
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
            lines.append(
                f"- **{metric.label}**: team rule says **{s['team_rule']}**; "
                f"{verdict(s)}."
            )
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

    lines += _prediction_sections(stats)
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
        "| Seed | Base CRPS even-mix | Base CRPS bandit | MASE even-mix | MASE bandit "
        "| MAE even-mix | MAE bandit |",
        "|---|---|---|---|---|---|---|",
    ]
    table = {(r.seed, r.arm): r.metrics for r in runs}
    for seed in sorted({r.seed for r in runs}):
        cells = [
            _fmt(table[(seed, arm)][key])
            if (seed, arm) in table and key in table[(seed, arm)]
            else "-"
            for key in ("base_crps", "forecast_mase", "forecast_mae")
            for arm in (CONTROL, TREATMENT)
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


def _within_rows(
    entries: list[tuple[str, dict | None]], verdict_word: dict
) -> list[str]:
    lines = []
    for label, entry in entries:
        if entry is None:
            continue
        lines.append(
            f"| {label} | {_fmt(entry['mean_base'], '.5g')} | "
            f"{_fmt(entry['mean_new'], '.5g')} | "
            f"{', '.join(f'{r:+.1f}' for r in entry['rel_change_pct'])} | "
            f"{verdict_word[entry['rule']]} |"
        )
    return lines


def _prediction_sections(stats: dict) -> list[str]:
    lines: list[str] = []
    help_word = {"win": "fill helps", "loss": "fill hurts", "tie": "tie"}
    fills = stats.get("fills_help", {})
    rows = _within_rows(
        [(f"CSDI fill, {ARMS[a].label}", fills.get(f"csdi_{a}")) for a in ARMS]
        + [("Straight-line fill", fills.get("linear"))],
        help_word,
    )
    if rows:
        lines += [
            "",
            "## Do fills help without the peek?",
            "",
            "Chronos-2 forecasting from a context filled from its own week only, "
            "against forecasting from the gappy context (MAE, original units). "
            "Same team rule, per seed.",
            "",
            "| Fill | Gappy context | Filled context | Per-seed % change | Verdict |",
            "|---|---|---|---|---|",
            *rows,
        ]
    peek_word = {"win": "peek flatters", "loss": "peek hurts", "tie": "tie"}
    peek = stats.get("peek", {})
    rows = _within_rows(
        [(f"CSDI fill, {ARMS[a].label}", peek.get(f"csdi_{a}")) for a in ARMS]
        + [("Straight-line fill", peek.get("linear"))],
        peek_word,
    )
    if rows:
        lines += [
            "",
            "## How big was the peek?",
            "",
            "The old evaluation filled each context from the whole series, so it "
            "could use values from after the start point. Here the same model's "
            "forecasts with that fill (`*_peek`) against the week-only fill. "
            "Negative % means the peeking fill looked better.",
            "",
            "| Fill | Week-only | Whole-series (peek) | Per-seed % change | Verdict |",
            "|---|---|---|---|---|",
            *rows,
        ]
    coverage = stats.get("coverage", {})
    for arm in ARMS:
        table = coverage.get(arm) or []
        if not table:
            continue
        lines += [
            "",
            f"## Error by how recorded the last day was: {ARMS[arm].label}",
            "",
            "Start points grouped by the share of the last day before them that "
            "was recorded, pooled over seeds. Forecast MAE, original units.",
            "",
            "| Last day recorded | Start points | Gappy context | CSDI fill | "
            "Complete history | CSDI / complete |",
            "|---|---|---|---|---|---|",
        ]
        for row in table:
            mae = row["mae"]
            csdi, oracle = mae.get("zeroshot_csdi"), mae.get("dense_oracle")
            ratio = csdi / oracle if csdi is not None and oracle else None
            lines.append(
                f"| {row['label']} | {row['n_origins']} | "
                f"{_fmt(mae.get('zeroshot_sparse'), '.5g')} | {_fmt(csdi, '.5g')} | "
                f"{_fmt(oracle, '.5g')} | {_fmt(ratio, '.2f')} |"
            )
    sep = stats.get("reward_separability")
    if sep is not None:
        lines += [
            "",
            "## Can the reward tell mask families apart?",
            "",
            "Each bandit round's reward (the drop in forecast error over that "
            "burst), minus a smooth trend over training "
            "(rewards shrink as the model improves, and families are tried at "
            "different times). If the families' means differ by less than noise, "
            "the bandit is mostly chasing noise.",
            "",
            "| Family | Rounds | Mean reward vs trend | Standard error |",
            "|---|---|---|---|",
        ]
        for family, d in sep["families"].items():
            lines.append(
                f"| {family} | {d['n']} | {_fmt(d['mean'], '+.3g')} | "
                f"{_fmt(d['se'], '.3g')} |"
            )
        tells = "can" if sep["p_value"] < ALPHA else "cannot"
        lines.append(
            f"\nKruskal-Wallis p = {sep['p_value']:.3g} over {sep['n_rounds']} "
            f"rounds: the reward {tells} tell the families apart at 0.05."
        )
    return lines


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
        ("Chronos, complete history", "oracle_mae", None),
        ("Seasonal naive (gappy past)", "seasonal_naive_mae", None),
        ("Last value (gappy past)", "last_value_mae", None),
        ("Chronos, sparse context", "sparse_mae", None),
        ("Chronos, linear fill", "linear_mae", None),
        ("Chronos, linear fill (peek)", "linear_peek_mae", None),
        ("Even-mix CSDI fill (peek)", "peek_mae", CONTROL),
        (ARMS[CONTROL].label, "forecast_mae", CONTROL),
        (ARMS[TREATMENT].label, "forecast_mae", TREATMENT),
    ]
    crps_rows = [
        ("Linear fill", "linear_crps", None),
        (ARMS[CONTROL].label, "base_crps", CONTROL),
        (ARMS[TREATMENT].label, "base_crps", TREATMENT),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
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
        for i, (label, key, arm) in enumerate(rows):
            if arm is not None:
                values = _per_seed(runs, arm, key)
            else:  # reference value is arm-independent; dedupe per seed
                values = {}
                for a in (CONTROL, TREATMENT):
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
            # Peek rows are references (the old, future-using fill), not arms.
            peek = "(peek)" in label
            y = len(rows) - 1 - i
            ax.barh(
                y,
                vals.mean(),
                color="0.88" if peek else COLORS.get(arm, "0.6"),
                alpha=0.8,
                height=0.62,
                hatch="//" if peek else None,
                edgecolor="0.6" if peek else None,
            )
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
