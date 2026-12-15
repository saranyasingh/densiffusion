# Bandit (forecast delta reward) vs CSDI even-mix

Runs: 12 Bandit (forecast-only reward): seeds [0, 1, 2, 3, 4, 5], CSDI even-mix (no bandit): seeds [0, 1, 2, 3, 4, 5]

Both metrics are lower-is-better. Differences are `bandit - even-mix` within a seed (same data, mask and split), so negative favors the bandit.

## Team rule

A win needs at least 2% better in every paired seed; at least 2% worse in every seed is a loss; anything else is a tie.

| Metric | Per-seed % change (bandit vs even-mix) | Verdict for the bandit |
|---|---|---|
| Base CRPS | +4.5, -14.6, -14.5, +1.3, +4.3, -16.8 | **tie** |
| Forecast MASE | +7.6, -13.7, -9.1, -2.9, +5.5, -21.2 | **tie** |
| Forecast MAE | +7.6, -13.7, -9.1, -2.9, +5.5, -21.2 | **tie** |

## Paired comparison

| Metric | Even-mix mean | Bandit mean | Mean diff | % change | 95% t-CI | Bandit wins | Sign-flip p | d_z |
|---|---|---|---|---|---|---|---|---|
| Base CRPS | 1.142 | 1.067 | -0.07531 | -6.0% | [-0.203, +0.0526] | 3/6 | 0.250 | -0.62 |
| Forecast MASE | 2.291 | 2.159 | -0.1321 | -5.6% | [-0.41, +0.146] | 4/6 | 0.281 | -0.50 |
| Forecast MAE | 7741 | 7268 | -473.2 | -5.6% | [-1.39e+03, +441] | 4/6 | 0.250 | -0.54 |

## Readout

- **Base CRPS**: team rule says **tie**; bandit is lower on average (-6.0%, better in 3/6 seeds; not significant at 0.05, sign-flip p=0.250).
- **Forecast MASE**: team rule says **tie**; bandit is lower on average (-5.6%, better in 4/6 seeds; not significant at 0.05, sign-flip p=0.281).
- **Forecast MAE**: team rule says **tie**; bandit is lower on average (-5.6%, better in 4/6 seeds; not significant at 0.05, sign-flip p=0.250).
- With n=6 the smallest attainable two-sided sign-flip p is 0.031.
- Data check (OK): max per-seed gap in sparse-context Chronos MAE between arms = 0 (should be ~0).

## Do fills help without the peek?

Chronos-2 forecasting from a context filled from its own week only, against forecasting from the gappy context (MAE, original units). Same team rule, per seed.

| Fill | Gappy context | Filled context | Per-seed % change | Verdict |
|---|---|---|---|---|
| CSDI fill, Bandit (forecast-only reward) | 7069.6 | 7268 | +3.8, +1.2, +7.9, +4.1, +11.5, -11.8 | tie |
| CSDI fill, CSDI even-mix (no bandit) | 7069.6 | 7741.2 | -3.5, +17.3, +18.7, +7.2, +5.6, +11.9 | tie |
| Straight-line fill | 7069.6 | 6449.5 | -14.1, -4.3, -9.5, -8.6, -7.2, -8.8 | fill helps |

## How big was the peek?

The old evaluation filled each context from the whole series, so it could use values from after the start point. Here the same model's forecasts with that fill (`*_peek`) against the week-only fill. Negative % means the peeking fill looked better.

| Fill | Week-only | Whole-series (peek) | Per-seed % change | Verdict |
|---|---|---|---|---|
| CSDI fill, Bandit (forecast-only reward) | 7268 | 7296.6 | +0.1, +0.8, +0.2, +1.1, -0.0, +0.2 | tie |
| CSDI fill, CSDI even-mix (no bandit) | 7741.2 | 7771.8 | +0.7, +0.3, +0.3, +0.5, +0.3, +0.3 | tie |
| Straight-line fill | 6449.5 | 6642.3 | +3.7, +3.1, +3.9, +2.2, +1.0, +4.0 | tie |

## Error by how recorded the last day was: Bandit (forecast-only reward)

Start points grouped by the share of the last day before them that was recorded, pooled over seeds. Forecast MAE, original units.

| Last day recorded | Start points | Gappy context | CSDI fill | Complete history | CSDI / complete |
|---|---|---|---|---|---|
| 0%-25% | 102 | 7044.9 | 7126.2 | 1566.4 | 4.55 |
| 25%-50% | 667 | 7097.2 | 7282.1 | 1537.2 | 4.74 |
| 50%-75% | 179 | 6980.8 | 7296.2 | 1555.1 | 4.69 |

## Error by how recorded the last day was: CSDI even-mix (no bandit)

Start points grouped by the share of the last day before them that was recorded, pooled over seeds. Forecast MAE, original units.

| Last day recorded | Start points | Gappy context | CSDI fill | Complete history | CSDI / complete |
|---|---|---|---|---|---|
| 0%-25% | 102 | 7044.9 | 7597.4 | 1566.4 | 4.85 |
| 25%-50% | 667 | 7097.2 | 7765.8 | 1537.2 | 5.05 |
| 50%-75% | 179 | 6980.8 | 7731.8 | 1555.1 | 4.97 |

## Can the reward tell mask families apart?

Each bandit round's reward (the drop in forecast error over that burst), minus a smooth trend over training (rewards shrink as the model improves, and families are tried at different times). If the families' means differ by less than noise, the bandit is mostly chasing noise.

| Family | Rounds | Mean reward vs trend | Standard error |
|---|---|---|---|
| bernoulli | 63 | -0.0132 | 0.0161 |
| gap | 64 | +0.0448 | 0.0564 |
| historical | 45 | -0.0568 | 0.0414 |
| mix | 56 | -0.00968 | 0.0561 |
| uniform | 60 | +0.0177 | 0.0584 |

Kruskal-Wallis p = 0.768 over 288 rounds: the reward cannot tell the families apart at 0.05.

## Per-arm summary

| Arm | Metric | n | mean | sd | median | min | max |
|---|---|---|---|---|---|---|---|
| Bandit (forecast-only reward) | Base CRPS | 6 | 1.067 | 0.06504 | 1.08 | 0.9452 | 1.127 |
| Bandit (forecast-only reward) | Forecast MASE | 6 | 2.159 | 0.2625 | 2.078 | 1.925 | 2.582 |
| Bandit (forecast-only reward) | Forecast MAE | 6 | 7268 | 579.1 | 7379 | 6232 | 7946 |
| CSDI even-mix (no bandit) | Base CRPS | 6 | 1.142 | 0.1025 | 1.115 | 1.014 | 1.283 |
| CSDI even-mix (no bandit) | Forecast MASE | 6 | 2.291 | 0.1371 | 2.277 | 2.107 | 2.447 |
| CSDI even-mix (no bandit) | Forecast MAE | 6 | 7741 | 538.3 | 7750 | 6861 | 8327 |

## Per-seed values

| Seed | Base CRPS even-mix | Base CRPS bandit | MASE even-mix | MASE bandit | MAE even-mix | MAE bandit |
|---|---|---|---|---|---|---|
| 0 | 1.014 | 1.06 | 2.197 | 2.364 | 6861 | 7383 |
| 1 | 1.243 | 1.062 | 2.234 | 1.927 | 8229 | 7100 |
| 2 | 1.283 | 1.097 | 2.321 | 2.11 | 8327 | 7570 |
| 3 | 1.095 | 1.109 | 2.107 | 2.046 | 7593 | 7375 |
| 4 | 1.08 | 1.127 | 2.447 | 2.582 | 7531 | 7946 |
| 5 | 1.136 | 0.9452 | 2.442 | 1.925 | 7906 | 6232 |

## What the bandit chose (fraction of bursts per mask family)

| Seed | bernoulli | uniform | gap | historical | mix |
|---|---|---|---|---|---|
| 0 | 0.27 | 0.23 | 0.19 | 0.15 | 0.17 |
| 1 | 0.19 | 0.23 | 0.27 | 0.17 | 0.15 |
| 2 | 0.21 | 0.19 | 0.25 | 0.08 | 0.27 |
| 3 | 0.21 | 0.17 | 0.25 | 0.17 | 0.21 |
| 4 | 0.19 | 0.23 | 0.15 | 0.25 | 0.19 |
| 5 | 0.25 | 0.21 | 0.23 | 0.12 | 0.19 |
| **mean** | 0.22 | 0.21 | 0.22 | 0.16 | 0.19 |

Even-mix uses each of its 5 families 1/5 = 0.20 of the time by construction.

Figures: `fig_paired.png`, `fig_delta.png`, `fig_context.png`, `fig_tradeoff.png`, `fig_bandit.png`.
