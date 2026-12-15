"""Recompute the numbers of docs/optimal_masking.md from the saved run outputs.

    python densiffusion_results/optimal_masking/check_numbers.py

Each line shows a number recomputed from the JSON files of this folder next to
the number the write-up quotes, and ``MISMATCH`` when the two differ by more
than the rounding of the quoted number. The quoted numbers are typed in below
by section, so a reviewer can compare them with the write-up by eye. Standard
library only; nothing is trained or sampled.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INF = math.inf
failures: list[str] = []
checked = 0


def lab(name: str) -> dict:
    """The output of one lab run, whichever batch folder holds it."""
    found = sorted(HERE.glob(f"lab/*/{name}.json"))
    if len(found) != 1:
        raise FileNotFoundError(f"{name}: {len(found)} files")
    return json.loads(found[0].read_text())


def suite(name: str) -> dict:
    """The imputation scores of one run of the suite runner."""
    return json.loads((HERE / "suite" / name / "results.json").read_text())[
        "imputation"
    ]


def other(path: str) -> dict:
    """One JSON file of the ``other`` folder."""
    return json.loads((HERE / "other" / path).read_text())


def paired_change(first: list[float], second: list[float]) -> dict[str, float]:
    """Change of the summed window scores and its error, as the library computes them.

    The same formula as ``densiffusion.grouped_sampling.paired_score_change``,
    repeated here so that this file needs nothing but the standard library.
    """
    pairs = [(a, b) for a, b in zip(first, second, strict=True) if a != 0 or b != 0]
    total = sum(a for a, _ in pairs)
    change = sum(b - a for a, b in pairs) / total
    count = len(pairs)
    squares = sum(((b - a) - change * a) ** 2 for a, b in pairs)
    return {
        "change": change,
        "standard_error": (count / (count - 1) * squares) ** 0.5 / total,
    }


def stretch(run: dict, first: str, second: str) -> list[dict[str, float]]:
    """The change inside the first 70% of the windows (training stretch) and outside."""
    a, b = run[first]["window_crps"], run[second]["window_crps"]
    cut = int(0.7 * len(a))
    return [paired_change(a[:cut], b[:cut]), paired_change(a[cut:], b[cut:])]


def check(label: str, value: float, quoted: float, digits: int) -> None:
    """Print ``value`` next to ``quoted`` and record a mismatch."""
    global checked
    checked += 1
    good = abs(value - quoted) <= 0.5 * 10**-digits + 1e-9
    flag = "ok" if good else "MISMATCH"
    print(f"  {flag:8s} {label}: {value:.{digits}f} (quoted {quoted:.{digits}f})")
    if not good:
        failures.append(label)


def crps_at(score: dict, draws: float) -> float:
    """Expected ensemble CRPS with ``draws`` draws (section 2.5 of the write-up)."""
    share = 0.5 if draws == INF else (draws - 1) / (2 * draws)
    return score["abs_error"] - share * score["pair_distance"]


def cost_change(one: dict, grouped: dict, draws: float, passes: float) -> float:
    """Change in percent when one-shot sampling gets ``passes`` times the draws."""
    more = INF if draws == INF else passes * draws
    return 100 * (crps_at(grouped, draws) / crps_at(one, more) - 1)


def percent(new: float, old: float) -> float:
    return 100 * (new / old - 1)


def paired_t(first: list[float], second: list[float]) -> float:
    differences = [a - b for a, b in zip(first, second, strict=True)]
    error = statistics.stdev(differences) / math.sqrt(len(differences))
    return statistics.mean(differences) / error


def section(title: str) -> None:
    print(f"\n{title}")


# --------------------------------------------------------------------------
section("Section 2.4: even mix, five lab seeds (test split, 8 draws)")
current = [lab(f"even_mix_zeros_s{s}")["test"]["crps"] for s in range(5)]
noise = [lab(f"ab_noise_s{s}")["test"]["crps"] for s in range(5)]
grouped = [lab(f"ab_noise_s{s}")["test_grouped"]["crps"] for s in range(5)]
quoted_current = [0.4261, 0.3529, 0.2452, 0.4178, 0.4629]
quoted_noise = [0.2215, 0.2876, 0.2236, 0.2346, 0.2581]
quoted_grouped = [0.2115, 0.2404, 0.2128, 0.2202, 0.2295]
quoted_change = [-4.5, -16.4, -4.8, -6.2, -11.1]
quoted_both = [-50.4, -31.9, -13.2, -47.3, -50.4]
for s in range(5):
    check(f"current inputs, seed {s}", current[s], quoted_current[s], 4)
    check(f"noise fill, seed {s}", noise[s], quoted_noise[s], 4)
    check(f"noise fill + grouped, seed {s}", grouped[s], quoted_grouped[s], 4)
    check(
        f"grouped against noise fill, seed {s} (%)",
        percent(grouped[s], noise[s]),
        quoted_change[s],
        1,
    )
    check(
        f"both against current, seed {s} (%)",
        percent(grouped[s], current[s]),
        quoted_both[s],
        1,
    )
    again = lab(f"even_mix_noise_s{s}")["test"]["crps"]
    check(f"noise fill, seed {s}, training run", again, quoted_noise[s], 4)
for s, value in ((1, 0.2499), (2, 0.2291), (3, 0.2802), (4, 0.3200)):
    run = lab(f"even_mix_zeros_s{s}")["test_grouped"]["crps"]
    check(f"current inputs + grouped, seed {s}", run, value, 4)
check("mean, current inputs", statistics.mean(current), 0.3810, 4)
check("mean, noise fill", statistics.mean(noise), 0.2451, 4)
check("mean, noise fill + grouped", statistics.mean(grouped), 0.2229, 4)
check("standard deviation, current inputs", statistics.stdev(current), 0.086, 3)
check("standard deviation, noise fill", statistics.stdev(noise), 0.028, 3)
check("standard deviation, grouped", statistics.stdev(grouped), 0.012, 3)
check(
    "mean change, grouped against noise fill (%)",
    percent(statistics.mean(grouped), statistics.mean(noise)),
    -9.1,
    1,
)
check(
    "mean change, both against current (%)",
    percent(statistics.mean(grouped), statistics.mean(current)),
    -41.5,
    1,
)
check("paired t, grouped against one-shot", paired_t(noise, grouped), 3.1, 1)
check("paired t, noise fill against current", paired_t(current, noise), 3.5, 1)
for name, value in (
    ("resample_noise_s3_a", 0.2382),
    ("resample_noise_s3_b", 0.2325),
    ("resample_zeros_s3_a", 0.4263),
    ("even_mix_linear_s0", 0.2237),
):
    check(name, lab(name)["test"]["crps"], value, 4)
for name, value in (
    ("groups2_noise_s3", 0.2224),
    ("groups5_noise_s3", 0.2200),
    ("groups2_zeros_s3", 0.3037),
    ("groups5_zeros_s3", 0.2681),
    ("lg20_zeros_s3", 0.3461),
):
    check(name, lab(name)["test_grouped"]["crps"], value, 4)

# --------------------------------------------------------------------------
section("Section 2.5: same draws and same cost (percent change in CRPS)")
terms = json.loads((HERE / "suite" / "sampler_comparisons.json").read_text())
draw_terms = terms["draw_terms"]
cost_rows = {
    "lab noise s0": (-4.5, 2.0, -4.4, -1.0, -4.2),
    "lab noise s1": (-16.4, -12.0, -16.8, -14.5, -17.2),
    "lab noise s2": (-4.8, 1.0, -4.9, -1.9, -5.0),
    "lab noise s3": (-6.2, -0.9, -6.1, -3.4, -6.0),
    "lab noise s4": (-11.1, -6.3, -11.3, -8.9, -11.5),
    "lab zeros s3": (-32.9, -30.3, -33.4, -32.1, -34.0),
    "runner zeros s0": (-14.0, -3.3, -14.2, -11.4, -14.3),
    "runner zeros s1": (-30.6, -22.6, -31.7, -29.6, -32.1),
    "runner zeros s2": (-9.6, 2.0, -9.9, -6.9, -10.0),
    "runner noise s0": (-7.9, 3.6, -8.1, -5.1, -8.1),
    "runner noise s1": (-9.0, 3.4, -8.9, -5.7, -8.9),
    "runner noise s2": (-10.7, 1.2, -10.9, -7.8, -11.0),
}
columns = ("same draws", "same cost", "same draws, 16", "same cost, 16", "unlimited")
for label, quoted in cost_rows.items():
    where, fill, seed = label.split()
    if where == "lab":
        run = lab(f"ab_{fill}_{seed}")
        one, grp, ran = run["test"], run["test_grouped"], 8
    else:
        one = draw_terms[f"{fill}_{seed}"]
        grp, ran = draw_terms[f"{fill}_{seed}_grouped"], 4
    values = (
        cost_change(one, grp, ran, 1),
        cost_change(one, grp, ran, 3),
        cost_change(one, grp, 16, 1),
        cost_change(one, grp, 16, 3),
        cost_change(one, grp, INF, 1),
    )
    for column, value, number in zip(columns, values, quoted, strict=True):
        check(f"{label}, {column}", value, number, 1)
draws24 = lab("draws24_noise_s3")["test"]
check("one-shot with 24 draws, seed 3", draws24["crps"], 0.2221, 4)
check(
    "formula applied to the 8-draw run",
    crps_at(lab("ab_noise_s3")["test"], 24),
    0.2223,
    4,
)
check("median error, one-shot, 8 draws", lab("ab_noise_s3")["test"]["mae"], 0.3064, 4)
check("median error, one-shot, 24 draws", draws24["mae"], 0.2977, 4)
check(
    "median error, grouped, 8 draws",
    lab("ab_noise_s3")["test_grouped"]["mae"],
    0.2844,
    4,
)

section("Section 2.5: grouping only at the low-noise steps (lab, noise fill)")
late = {
    30: ([0.2108, 0.2407, 0.2115, 0.2191, 0.2287], [-2.1, -14.8, -3.0, -4.4, -9.7]),
    20: ([0.2122, 0.2497, 0.2129, 0.2199, 0.2362], [-2.0, -11.9, -2.8, -4.5, -7.1]),
}
for below, (scores, equal_cost) in late.items():
    passes = ((50 - below) + 3 * below) / 50
    for s in range(5):
        name = "lg20b_noise_s1" if (below, s) == (20, 1) else f"lg{below}_noise_s{s}"
        run = lab(name)
        check(
            f"below step {below}, seed {s}", run["test_grouped"]["crps"], scores[s], 4
        )
        check(
            f"below step {below}, seed {s}, same cost at 16 draws (%)",
            cost_change(run["test"], run["test_grouped"], 16, passes),
            equal_cost[s],
            1,
        )
run = lab("lg10_noise_s1")
check("below step 10, seed 1", run["test_grouped"]["crps"], 0.2717, 4)
check(
    "below step 10, seed 1, same cost at 16 draws (%)",
    cost_change(run["test"], run["test_grouped"], 16, 1.4),
    -4.6,
    1,
)
for seed, same, cost in ((0, -7.9, -5.6), (1, -8.6, -5.7), (2, -8.9, -6.5)):
    one = draw_terms[f"noise_s{seed}"]
    grp = draw_terms[f"noise_s{seed}_late30"]
    check(
        f"runner, below step 30, seed {seed}, same 4 draws (%)",
        cost_change(one, grp, 4, 1),
        same,
        1,
    )
    check(
        f"runner, below step 30, seed {seed}, same cost at 16 draws (%)",
        cost_change(one, grp, 16, 2.2),
        cost,
        1,
    )

# --------------------------------------------------------------------------
section("Section 2.6: larger model and longer training")
larger = {
    "long_noise_s1": (0.2277, 0.2151, -5.5, -4.4, -3.8, 2.2),
    "big_noise_s0": (0.2025, 0.1865, -7.9, -7.1, -6.2, 2.2),
    "big_noise_s1": (0.1916, 0.1838, -4.0, -3.9, -1.8, 2.2),
    "big_noise_s2": (0.1820, 0.1756, -3.5, -3.6, -1.2, 2.2),
    "big_noise_s3": (0.2000, 0.1866, -6.7, -5.8, -5.1, 2.2),
    "big_zeros_s0": (0.2042, 0.1938, -5.1, -5.0, -2.9, 3.0),
    "big_zeros_s1": (0.2493, 0.2163, -13.3, -13.2, -11.4, 3.0),
}
for name, (first, second, change, median, cost, passes) in larger.items():
    run = lab(name)
    one, grp = run["test"], run["test_grouped"]
    check(f"{name}, one-shot", one["crps"], first, 4)
    check(f"{name}, grouped", grp["crps"], second, 4)
    check(f"{name}, change (%)", percent(grp["crps"], one["crps"]), change, 1)
    check(f"{name}, median fill (%)", percent(grp["mae"], one["mae"]), median, 1)
    check(
        f"{name}, equal cost at 16 draws (%)",
        cost_change(one, grp, 16, passes),
        cost,
        1,
    )
for seed, quoted in ((0, 0.1907), (1, 0.2328)):
    value = crps_at(lab(f"big_zeros_s{seed}")["test"], 8)
    check(f"full size, current inputs, seed {seed}, at 8 draws", value, quoted, 4)

# --------------------------------------------------------------------------
section("Section 2.7: traffic, test split (8 draws)")
traffic = {
    "traffic_noise_s0": (0.3215, 0.3346, 4.1, 3.3, 7.2, 2.2),
    "traffic_noise_s1": (0.3417, 0.3415, -0.1, 0.8, 2.6, 2.2),
    "traffic_zeros_s0": (0.3203, 0.3420, 6.8, 5.6, 11.1, 3.0),
    "traffic_zeros_s1": (0.3487, 0.3449, -1.1, -1.4, 2.1, 3.0),
}
for name, (first, second, change, median, cost, passes) in traffic.items():
    run = lab(name)
    one, grp = run["test"], run["test_grouped"]
    check(f"{name}, one-shot", one["crps"], first, 4)
    check(f"{name}, grouped", grp["crps"], second, 4)
    check(f"{name}, change (%)", percent(grp["crps"], one["crps"]), change, 1)
    check(f"{name}, median fill (%)", percent(grp["mae"], one["mae"]), median, 1)
    check(
        f"{name}, equal cost at 16 draws (%)",
        cost_change(one, grp, 16, passes),
        cost,
        1,
    )

section("Sections 2.7 and 2.8: whole series (4 draws)")
whole = {
    "ws_traffic_noise_s0": (0.3113, 0.3093, -0.6, 1.2, 3.4, 2.2, -0.4, 1.3),
    "ws_traffic_noise_s1": (0.3208, 0.3191, -0.5, 1.3, 3.0, 2.2, 1.1, 1.2),
    "ws_traffic_zeros_s0": (0.3108, 0.3117, 0.3, 1.3, 5.7, 3.0, -0.4, 1.2),
    "ws_traffic_zeros_s1": (0.3264, 0.3157, -3.3, 1.3, 0.6, 3.0, -2.5, 1.3),
}
for name, numbers in whole.items():
    first, second, change, error, cost, passes, held, held_error = numbers
    run = lab(name)
    one, grp = run["all"], run["all_grouped"]
    check(f"{name}, one-shot", one["crps"], first, 4)
    check(f"{name}, grouped", grp["crps"], second, 4)
    check(f"{name}, true change (%)", 100 * run["all_change"]["change"], change, 1)
    check(
        f"{name}, its standard error",
        100 * run["all_change"]["standard_error"],
        error,
        1,
    )
    check(
        f"{name}, equal cost at 16 draws (%)",
        cost_change(one, grp, 16, passes),
        cost,
        1,
    )
    dense_free = run["ssl_sampled_all_change"]
    check(f"{name}, held-out change (%)", 100 * dense_free["change"], held, 1)
    check(
        f"{name}, its standard error", 100 * dense_free["standard_error"], held_error, 1
    )
for name, held, held_error in (
    ("wsp_noise_s0", -5.1, 1.8),
    ("wsp_noise_s2", -5.7, 2.1),
):
    dense_free = lab(name)["ssl_sampled_all_change"]
    check(f"{name}, held-out change (%)", 100 * dense_free["change"], held, 1)
    check(
        f"{name}, its standard error", 100 * dense_free["standard_error"], held_error, 1
    )

# --------------------------------------------------------------------------
section("Section 2.8: inside and outside the training stretch (percent, points)")
stretch_table = {
    "wsp_noise_s0": ((-7.0, 2.4), (-1.1, 2.4), None, None),
    "wsp_noise_s2": ((-6.2, 2.9), (-4.7, 2.8), None, None),
    "ws_traffic_noise_s0": ((-0.7, 1.5), (0.4, 2.3), (-1.8, 1.5), (2.0, 1.9)),
    "ws_traffic_noise_s1": ((2.4, 1.5), (-1.9, 1.8), (-1.8, 1.6), (2.5, 2.0)),
    "ws_traffic_zeros_s0": ((-0.1, 1.4), (-1.0, 2.7), (0.3, 1.7), (0.2, 2.2)),
    "ws_traffic_zeros_s1": ((-1.9, 1.7), (-3.9, 2.1), (-4.3, 1.6), (-0.9, 2.3)),
}
stretch_labels = (
    "held-out, training stretch",
    "held-out, rest",
    "true, training stretch",
    "true, rest",
)
for name, quoted in stretch_table.items():
    run = lab(name)
    parts = stretch(run, "ssl_sampled_all", "ssl_sampled_all_grouped")
    if quoted[2] is not None:
        parts += stretch(run, "all", "all_grouped")
    for label, part, numbers in zip(stretch_labels, parts, quoted, strict=False):
        check(f"{name}, {label} (%)", 100 * part["change"], numbers[0], 1)
        check(
            f"{name}, {label}, its error", 100 * part["standard_error"], numbers[1], 1
        )

# --------------------------------------------------------------------------
section("Section 2.8: the suite's held-out score against the dense series")
pairs = {
    "zeros_s0 -> zeros_s0_grouped": (0.2777, 0.2312, -16.7, 1.3, -14.0, 1.1),
    "zeros_s1 -> zeros_s1_grouped": (0.3649, 0.2444, -33.0, 1.7, -30.6, 1.7),
    "zeros_s2 -> zeros_s2_grouped": (0.2281, 0.2092, -8.3, 1.4, -9.6, 1.1),
    "noise_s0 -> noise_s0_grouped": (0.2295, 0.2172, -5.4, 1.0, -7.9, 0.9),
    "noise_s1 -> noise_s1_grouped": (0.2364, 0.2222, -6.0, 1.1, -9.0, 0.9),
    "noise_s2 -> noise_s2_grouped": (0.2282, 0.2141, -6.2, 1.3, -10.7, 1.3),
    "noise_s0 -> noise_s0_late30": (0.2295, 0.2164, -5.7, 1.0, -7.9, 0.8),
    "noise_s1 -> noise_s1_late30": (0.2364, 0.2218, -6.2, 1.0, -8.6, 0.8),
    "noise_s2 -> noise_s2_late30": (0.2282, 0.2145, -6.0, 1.3, -8.9, 1.0),
}
for name, numbers in pairs.items():
    first, second, held, held_error, true, true_error = numbers
    pair = terms["compare_samplers"][name]
    check(f"{name}, held-out, one-shot", pair["held_out"]["first"], first, 4)
    check(f"{name}, held-out, grouped", pair["held_out"]["second"], second, 4)
    check(f"{name}, held-out change (%)", 100 * pair["held_out"]["change"], held, 1)
    check(
        f"{name}, its standard error",
        100 * pair["held_out"]["standard_error"],
        held_error,
        1,
    )
    check(f"{name}, true change (%)", 100 * pair["dense"]["change"], true, 1)
    check(
        f"{name}, its standard error",
        100 * pair["dense"]["standard_error"],
        true_error,
        1,
    )
    one_name, other_name = name.split(" -> ")
    check(
        f"{name}, held-out score as the runner wrote it",
        suite(other_name)["ssl_all_csdi_crps"],
        second,
        4,
    )
    check(
        f"{one_name}, held-out score as the runner wrote it",
        suite(one_name)["ssl_all_csdi_crps"],
        first,
        4,
    )

# --------------------------------------------------------------------------
section("Sections 5.2 to 5.4: mask policies (seed 0 unless stated)")
for name, value in (
    ("even_mix_noise_s0", 0.2215),
    ("bernoulli_noise_s0", 0.2216),
    ("historical_noise_s0", 0.2235),
    ("uniform_noise_s0", 0.2237),
    ("chain_noise_s0", 0.2270),
    ("design_noise_s0", 0.2290),
    ("even_mix_iw_zeros_s0", 0.4125),
    ("design_iw_zeros_s0", 0.5333),
    ("design_iw_noise_s0", 0.2732),
    ("chain_noise_s1", 0.2680),
    ("chain_noise_s2", 0.2239),
):
    check(name, lab(name)["test"]["crps"], value, 4)
for name, value in (("historical_zeros_s0", 0.267), ("uniform_zeros_s0", 0.279)):
    check(name, lab(name)["test"]["crps"], value, 3)
for seed, value in ((0, 0.2210), (1, 0.2443), (2, 0.2256)):
    run = lab(f"chaing_noise_s{seed}")["test_grouped"]["crps"]
    check(f"chain + grouped, seed {seed}", run, value, 4)

# --------------------------------------------------------------------------
section("Section 5.6: the suite runner (8 channels, 4 draws)")
runner = {
    0: {
        "base_test": (0.7516, 0.2896, 0.2616, 0.2691, 0.2537),
        "base_all": (0.7435, 0.2726, 0.2345, 0.2456, 0.2261),
        "ssl_test": (0.5105, 0.3221, 0.2790, 0.2563, 0.2529),
        "ssl_all": (0.5142, 0.2777, 0.2312, 0.2295, 0.2172),
    },
    1: {
        "base_test": (0.7718, 0.4232, 0.2885, 0.2758, 0.2516),
        "base_all": (0.7504, 0.3890, 0.2701, 0.2508, 0.2281),
        "ssl_test": (0.4974, 0.3762, 0.2801, 0.2569, 0.2595),
        "ssl_all": (0.5046, 0.3649, 0.2444, 0.2364, 0.2222),
    },
    2: {
        "base_test": (0.7600, 0.2655, 0.2431, 0.2760, 0.2468),
        "base_all": (0.7649, 0.2378, 0.2150, 0.2503, 0.2235),
        "ssl_test": (0.4813, 0.2482, 0.2315, 0.2376, 0.2276),
        "ssl_all": (0.5122, 0.2281, 0.2092, 0.2282, 0.2141),
    },
}
runs = ("zeros_s{}", "zeros_s{}_grouped", "noise_s{}", "noise_s{}_grouped")
for seed, scores in runner.items():
    for key, quoted in scores.items():
        line = suite(f"zeros_s{seed}")[f"{key}_linear_crps"]
        check(f"seed {seed}, {key}, straight line", line, quoted[0], 4)
        for run_name, number in zip(runs, quoted[1:], strict=True):
            name = run_name.format(seed)
            check(
                f"seed {seed}, {key}, {name}",
                suite(name)[f"{key}_csdi_crps"],
                number,
                4,
            )
for seed, value in ((0, 0.2522), (1, 0.2530), (2, 0.2479)):
    run = suite(f"noise_s{seed}_late30")["base_test_csdi_crps"]
    check(f"seed {seed}, base_test, groups below step 30", run, value, 4)
# quoted in the handoff (its section 5.2), not in the write-up
for seed, value in ((0, 0.2263), (1, 0.2292), (2, 0.2279)):
    run = suite(f"noise_s{seed}_late30")["base_all_csdi_crps"]
    check(f"seed {seed}, base_all, groups below step 30", run, value, 4)

# --------------------------------------------------------------------------
section("Section 1: the 12-on / 12-off benchmark with the small model (CRPS)")
for name, key, value in (
    ("orig_even_mix_zeros_s0", "test", 1.70),
    ("orig_grouped_zeros_s0", "test_grouped", 1.07),
):
    check(f"{name}, all scored cells", lab(name)[key]["crps"], value, 2)


# ---- section 2.9, typed from the write-up's tables ----------------------
# --------------------------------------------------------------------------
section("Section 2.9: other architectures (test split, 8 draws)")
ARCHITECTURES = [
    ("pristi_zeros_s0", 0.453, 0.3424, 0.2617, -23.6, 3.1, -21.8),
    ("pristi_zeros_s1", 0.426, 0.3222, 0.2727, -15.4, 2.7, -13.1),
    ("pristi_zeros_s2", 0.414, 0.3119, 0.2506, -19.7, 3.6, -17.5),
    ("pristi_noise_s0", 0.346, 0.2621, 0.2337, -10.8, 2.6, -8.1),
    ("pristi_noise_s1", 0.362, 0.2725, 0.2414, -11.4, 2.6, -9.0),
    ("pristi_noise_s2", 0.336, 0.2532, 0.2317, -8.5, 2.9, -5.4),
    ("sssd32x10k_zeros_s0", 0.507, 0.3821, 0.3361, -12.1, 1.9, -9.4),
    ("sssd32x10k_zeros_s1", 0.517, 0.3890, 0.3386, -13.0, 2.0, -10.5),
    ("sssd32x10k_noise_s0", 0.414, 0.3156, 0.2818, -10.7, 1.5, -8.0),
    ("sssd32x10k_noise_s1", 0.476, 0.3605, 0.2978, -17.4, 2.1, -15.2),
    ("sssd64_zeros_s0", 0.441, 0.3337, 0.3097, -7.2, 2.3, -4.1),
    ("tad64_zeros_s0", 0.518, 0.3949, 0.4032, 2.1, 1.9, 5.5),
    ("tad64_zeros_s1", 0.454, 0.3418, 0.3293, -3.6, 2.0, -0.5),
    ("tad64_zeros_s2", 0.445, 0.3330, 0.3214, -3.5, 3.2, -0.3),
    ("tad64_noise_s0", 0.543, 0.4207, 0.4260, 1.3, 1.7, 4.1),
    ("tad64_noise_s1", 0.429, 0.3267, 0.3181, -2.6, 1.9, 0.3),
    ("tad64_noise_s2", 0.477, 0.3630, 0.3525, -2.9, 2.5, -0.2),
]
for run, mae, one, grouped, change, error, cost in ARCHITECTURES:
    result = lab(run)
    check(f"{run}, median error", result["test"]["mae"], mae, 3)
    check(f"{run}, one-shot", result["test"]["crps"], one, 4)
    check(f"{run}, grouped", result["test_grouped"]["crps"], grouped, 4)
    check(f"{run}, change (%)", 100 * result["test_change"]["change"], change, 1)
    check(
        f"{run}, standard error (points)",
        100 * result["test_change"]["standard_error"],
        error,
        1,
    )
    check(
        f"{run}, equal cost at 16 draws (%)",
        cost_change(result["test"], result["test_grouped"], 16, 3),
        cost,
        1,
    )

section("Section 2.9: what the other missing cells hold (two draws)")
FOLLOW = [
    ("csdi_zeros_s3", 0.585, 0.414, 0.443, 0.459, 9.1),
    ("pristi_zeros_s0", 0.523, 0.420, 0.459, 0.469, 6.3),
    ("sssd32x10k_zeros_s0", 0.608, 0.543, 0.565, 0.572, 5.8),
    ("tad64_zeros_s0", 0.630, 0.637, 0.637, 0.637, 1.1),
    ("csdi_noise_s1", 0.440, 0.382, 0.396, 0.406, 5.7),
    ("csdi_noise_s3", 0.364, 0.337, 0.326, 0.341, 7.5),
    ("pristi_noise_s0", 0.416, 0.378, 0.384, 0.395, 6.1),
    ("pristi_noise_s1", 0.428, 0.387, 0.397, 0.408, 6.0),
    ("sssd32x10k_noise_s0", 0.497, 0.445, 0.462, 0.469, 6.6),
    ("tad64_noise_s0", 0.639, 0.642, 0.639, 0.640, 0.8),
    ("tad64_noise_s1", 0.521, 0.520, 0.518, 0.520, 0.7),
]
LAB_NAME = {
    "csdi_noise_s1": "ab_noise_s1",
    "csdi_noise_s3": "ab_noise_s3",
    "csdi_zeros_s3": "ab_zeros_s3",
}
for run, one, shown_fill, shown_true, shown_day, share in FOLLOW:
    result = other(f"denoiser_inputs/follow/{run}.json")
    one_shot = lab(LAB_NAME.get(run, run))["test"]["abs_error"]
    check(f"{run}, one-shot", one_shot, one, 3)
    check(f"{run}, fill shown", result["fill"]["abs_error"], shown_fill, 3)
    check(f"{run}, true values shown", result["true"]["abs_error"], shown_true, 3)
    check(f"{run}, another day shown", result["wrong"]["abs_error"], shown_day, 3)
    check(f"{run}, share followed (%)", 100 * result["followed"], share, 1)

section("Section 2.9: single denoising steps")
SINGLE_STEP = [
    ("csdi_zeros_s3", [-2, -8, -10, -26, -43], 21.1),
    ("csdi_zeros_s4", [-1, -5, -6, -21, -39], 15.8),
    ("pristi_zeros_s0", [-1, -10, -12, -8, -5], 14.7),
    ("pristi_zeros_s1", [-1, -8, -11, -2, 0], 18.6),
    ("sssd32x10k_zeros_s0", [-1, -1, -8, -15, -17], 9.9),
    ("tad64_zeros_s0", [0, 0, 0, 0, -2], 2.3),
    ("tad64_zeros_s1", [0, 0, 0, 0, -1], 2.4),
    ("csdi_noise_s1", [-1, -2, -4, -3, -2], 7.7),
    ("csdi_noise_s3", [-1, 1, 7, 6, -1], 7.6),
    ("pristi_noise_s0", [-1, -5, -2, 4, 4], 13.7),
    ("pristi_noise_s1", [-1, -5, -5, 9, 8], 14.8),
    ("sssd32x10k_noise_s0", [-2, -6, -12, -12, -11], 13.6),
    ("tad64_noise_s0", [0, 0, 1, 1, 0], 3.2),
    ("tad64_noise_s1", [0, 0, 1, 1, 0], 4.3),
]
for run, changes, moves in SINGLE_STEP:
    result = other(f"denoiser_inputs/single_step/{run}.json")
    pairs = list(zip(result["grouped"], result["one_shot"], strict=True))
    for level, (grouped, one_shot) in zip(result["levels"], pairs, strict=True):
        quoted = changes[result["levels"].index(level)]
        check(f"{run}, step {level}, change (%)", percent(grouped, one_shot), quoted, 0)
    moved = max(
        100 * a / b for a, b in zip(result["switched"], result["one_shot"], strict=True)
    )
    check(f"{run}, prediction moves by (%)", moved, moves, 1)

section("Section 2.9: CSDI at eight draws, other content at the other cells")
OTHER_CONTENT = [
    ("csdi_noise_s1", 0.2876, 0.2404, 0.2500, 0.2801),
    ("csdi_noise_s3", 0.2346, 0.2202, 0.2105, 0.2352),
    ("csdi_zeros_s3", 0.4178, 0.2802, 0.3082, None),
]
for run, one, grouped, shown_true, shown_draft in OTHER_CONTENT:
    known = lab(LAB_NAME[run])
    check(f"{run}, one-shot", known["test"]["crps"], one, 4)
    check(f"{run}, grouped", known["test_grouped"]["crps"], grouped, 4)
    result = other(f"denoiser_inputs/true_others/{run}.json")
    check(f"{run}, true values shown", result["oracle_others"]["crps"], shown_true, 4)
    if shown_draft is not None:
        result = other(f"denoiser_inputs/draft_others/{run}.json")
        check(
            f"{run}, grouped draw shown", result["draft_others"]["crps"], shown_draft, 4
        )
        check(f"{run}, grouped, second run", result["grouped"]["crps"], grouped, 4)

section("Section 2.9: the noise fill against the zero fill, one-shot CRPS")
FILL_EFFECT = [
    ("pristi", 0, -23.5),
    ("pristi", 1, -15.4),
    ("pristi", 2, -18.8),
    ("sssd32x10k", 0, -17.4),
    ("sssd32x10k", 1, -7.3),
    ("tad64", 0, 6.5),
    ("tad64", 1, -4.4),
    ("tad64", 2, 9.0),
]
for stem, seed, quoted in FILL_EFFECT:
    noise = lab(f"{stem}_noise_s{seed}")["test"]["crps"]
    zeros = lab(f"{stem}_zeros_s{seed}")["test"]["crps"]
    check(
        f"{stem}, seed {seed}, noise fill against zero fill (%)",
        percent(noise, zeros),
        quoted,
        1,
    )

section("Section 2.9: the traffic models under the same test (two draws)")
TRAFFIC_FOLLOW = [
    ("traffic_noise_s0", [0.541, 0.551], 0.558, 0.544, 0.561, 4.3),
    ("traffic_noise_s1", [0.560, 0.551], 0.540, 0.524, 0.542, 5.3),
    ("traffic_zeros_s0", [0.545], 0.563, 0.549, 0.569, 5.1),
]
for run, ones, shown_fill, shown_true, shown_day, share in TRAFFIC_FOLLOW:
    result = other(f"denoiser_inputs/follow/{run}.json")
    for name, one in zip((run, run + "_all"), ones, strict=False):
        check(f"{name}, one-shot", lab(name)["test"]["abs_error"], one, 3)
    check(f"{run}, fill shown", result["fill"]["abs_error"], shown_fill, 3)
    check(f"{run}, true values shown", result["true"]["abs_error"], shown_true, 3)
    check(f"{run}, another day shown", result["wrong"]["abs_error"], shown_day, 3)
    check(f"{run}, share followed (%)", 100 * result["followed"], share, 1)

section("Section 2.9: the check of section 2.8 on these models")
WHOLE_SERIES = [
    ("ws_pristi_zeros_s0", 183, 26459, -29.2, 2.3, -31.7, 1.8, "grouped", True),
    ("ws_pristi_noise_s0", 183, 26459, -10.1, 2.3, -16.0, 1.7, "grouped", True),
    ("ws_sssd32x10k_zeros_s0", 183, 26459, -12.1, 1.8, -12.0, 1.7, "grouped", True),
    ("ws_sssd32x10k_noise_s0", 183, 26459, -3.1, 2.3, -12.3, 1.6, "one-shot", False),
    ("ws_tad64_zeros_s0", 183, 26459, 0.6, 1.3, 0.5, 1.6, "one-shot", True),
    ("ws_tad64_noise_s0", 183, 26459, 0.8, 1.1, -1.2, 1.3, "one-shot", True),
]
for (
    run,
    windows,
    cells,
    held,
    held_error,
    true,
    true_error,
    takes,
    right,
) in WHOLE_SERIES:
    result = lab(run)
    check(f"{run}, windows", result["windows"]["all"], windows, 0)
    check(f"{run}, held-out cells", result["ssl_sampled_all"]["n_cells"], cells, 0)
    change = result["ssl_sampled_all_change"]
    check(f"{run}, held-out change (%)", 100 * change["change"], held, 1)
    check(f"{run}, its error (points)", 100 * change["standard_error"], held_error, 1)
    decided = "grouped" if change["z"] < -2 else "one-shot"
    check(f"{run}, the rule takes {takes}", float(decided == takes), 1.0, 0)
    change = result["all_change"]
    check(f"{run}, true change (%)", 100 * change["change"], true, 1)
    check(f"{run}, its error (points)", 100 * change["standard_error"], true_error, 1)
    gains = change["z"] < -2 and change["change"] < -0.02
    agrees = gains if decided == "grouped" else abs(change["z"]) < 2
    check(f"{run}, the rule is right: {right}", float(agrees == right), 1.0, 0)

STRETCH = [
    ("ws_sssd32x10k_noise_s0", (-4.5, 2.9), (-0.4, 3.6), (-14.5, 2.1), (-8.1, 2.1)),
]
for run, held_in, held_rest, true_in, true_rest in STRETCH:
    result = lab(run)
    parts = stretch(result, "ssl_sampled_all", "ssl_sampled_all_grouped")
    parts += stretch(result, "all", "all_grouped")
    labels = (
        "held-out, training stretch",
        "held-out, rest",
        "true, training stretch",
        "true, rest",
    )
    quoted = (held_in, held_rest, true_in, true_rest)
    for label, part, (value, error) in zip(labels, parts, quoted, strict=True):
        check(f"{run}, {label} (%)", 100 * part["change"], value, 1)
        check(
            f"{run}, {label}, its error (points)",
            100 * part["standard_error"],
            error,
            1,
        )

# ---- end of section 2.9 -------------------------------------------------

print(f"\n{checked} numbers checked, {len(failures)} mismatches")
for label in failures:
    print(f"  MISMATCH {label}")
sys.exit(1 if failures else 0)
