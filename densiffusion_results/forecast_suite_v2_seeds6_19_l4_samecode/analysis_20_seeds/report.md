# Bandit (forecast delta reward) vs CSDI even-mix

Runs: 40 Bandit (forecast-only reward): seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], CSDI even-mix (no bandit): seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]

Both metrics are lower-is-better. Differences are `bandit - even-mix` within a seed (same data, mask and split), so negative favors the bandit.

## Team rule

A win needs at least 2% better in every paired seed; at least 2% worse in every seed is a loss; anything else is a tie.

| Metric | Per-seed % change (bandit vs even-mix) | Verdict for the bandit |
|---|---|---|
| Base CRPS | +4.5, -14.6, -14.5, +1.3, +4.3, -16.8, +7.4, -2.3, +8.5, -2.1, -12.6, -12.6, -3.0, +15.0, -22.9, -13.0, +6.9, -7.0, +11.2, -0.8 | **tie** |
| Forecast MASE | +7.6, -13.7, -9.1, -2.9, +5.5, -21.2, +8.5, +4.1, +12.5, -1.7, -13.2, -10.7, -3.1, +17.2, -18.7, -8.2, +4.1, -6.6, +8.9, +0.1 | **tie** |
| Forecast MAE | +7.6, -13.7, -9.1, -2.9, +5.5, -21.2, +8.5, +4.1, +12.5, -1.7, -13.2, -10.7, -3.1, +17.2, -18.7, -8.2, +4.1, -6.6, +8.9, +0.1 | **tie** |

## Paired comparison

| Metric | Even-mix mean | Bandit mean | Mean diff | % change | 95% t-CI | Bandit wins | Sign-flip p | d_z |
|---|---|---|---|---|---|---|---|---|
| Base CRPS | 1.136 | 1.094 | -0.04224 | -3.2% | [-0.102, +0.0174] | 12/20 | 0.148 | -0.34 |
| Forecast MASE | 2.241 | 2.19 | -0.05134 | -2.0% | [-0.161, +0.058] | 11/20 | 0.331 | -0.22 |
| Forecast MAE | 7670 | 7479 | -191.4 | -2.0% | [-583, +200] | 11/20 | 0.311 | -0.23 |

## Readout

- **Base CRPS**: team rule says **tie**; bandit is lower on average (-3.2%, better in 12/20 seeds; not significant at 0.05, sign-flip p=0.148).
- **Forecast MASE**: team rule says **tie**; bandit is lower on average (-2.0%, better in 11/20 seeds; not significant at 0.05, sign-flip p=0.331).
- **Forecast MAE**: team rule says **tie**; bandit is lower on average (-2.0%, better in 11/20 seeds; not significant at 0.05, sign-flip p=0.311).
- With n=20 the smallest attainable two-sided sign-flip p is 0.000.
- Data check (OK): max per-seed gap in sparse-context Chronos MAE between arms = 0 (should be ~0).

## Do fills help without the peek?

Chronos-2 forecasting from a context filled from its own week only, against forecasting from the gappy context (MAE, original units). Same team rule, per seed.

| Fill | Gappy context | Filled context | Per-seed % change | Verdict |
|---|---|---|---|---|
| CSDI fill, Bandit (forecast-only reward) | 7063.2 | 7478.7 | +3.8, +1.2, +7.9, +4.1, +11.5, -11.8, +8.6, +3.5, +18.1, +16.7, -8.3, -5.3, +10.8, +17.1, +3.3, -1.5, +13.4, +6.3, +13.2, +5.0 | tie |
| CSDI fill, CSDI even-mix (no bandit) | 7063.2 | 7670.1 | -3.5, +17.3, +18.7, +7.2, +5.6, +11.9, +0.1, -0.5, +5.0, +18.7, +5.6, +6.0, +14.4, -0.1, +27.1, +7.2, +8.9, +13.8, +4.0, +4.9 | tie |
| Straight-line fill | 7063.2 | 6392.7 | -14.1, -4.3, -9.5, -8.6, -7.2, -8.8, -9.9, -13.5, -3.8, -11.3, -3.4, -9.3, -13.4, -9.4, -10.0, -9.8, -15.4, -12.2, -2.0, -13.9 | tie |

## How big was the peek?

The old evaluation filled each context from the whole series, so it could use values from after the start point. Here the same model's forecasts with that fill (`*_peek`) against the week-only fill. Negative % means the peeking fill looked better.

| Fill | Week-only | Whole-series (peek) | Per-seed % change | Verdict |
|---|---|---|---|---|
| CSDI fill, Bandit (forecast-only reward) | 7478.7 | 7518.2 | +0.1, +0.8, +0.2, +1.1, -0.0, +0.2, +0.7, +0.8, -0.1, +0.6, +1.4, +1.5, +0.5, -0.3, +0.5, +0.1, +0.7, +0.5, +0.6, +0.9 | tie |
| CSDI fill, CSDI even-mix (no bandit) | 7670.1 | 7711.9 | +0.7, +0.3, +0.3, +0.5, +0.3, +0.3, +1.1, +0.2, +0.7, +0.3, +0.7, +1.1, +0.7, +0.9, +0.3, +1.1, +0.7, +0.3, +0.2, +0.5 | tie |
| Straight-line fill | 6392.7 | 6619.4 | +3.7, +3.1, +3.9, +2.2, +1.0, +4.0, +2.9, +2.9, +3.7, +4.0, +4.1, +3.6, +4.7, +4.5, +4.8, +3.5, +3.2, +3.8, +3.3, +4.2 | tie |

## Error by how recorded the last day was: Bandit (forecast-only reward)

Start points grouped by the share of the last day before them that was recorded, pooled over seeds. Forecast MAE, original units.

| Last day recorded | Start points | Gappy context | CSDI fill | Complete history | CSDI / complete |
|---|---|---|---|---|---|
| 0%-25% | 322 | 7024.6 | 7286.4 | 1585.6 | 4.60 |
| 25%-50% | 2106 | 7046.8 | 7428.1 | 1536.2 | 4.84 |
| 50%-75% | 732 | 7127.5 | 7708.8 | 1546.8 | 4.98 |

## Error by how recorded the last day was: CSDI even-mix (no bandit)

Start points grouped by the share of the last day before them that was recorded, pooled over seeds. Forecast MAE, original units.

| Last day recorded | Start points | Gappy context | CSDI fill | Complete history | CSDI / complete |
|---|---|---|---|---|---|
| 0%-25% | 322 | 7024.6 | 7473.5 | 1585.6 | 4.71 |
| 25%-50% | 2106 | 7046.8 | 7659.5 | 1536.2 | 4.99 |
| 50%-75% | 732 | 7127.5 | 7786.9 | 1546.8 | 5.03 |

## Can the reward tell mask families apart?

Each bandit round's reward (the drop in forecast error over that burst), minus a smooth trend over training (rewards shrink as the model improves, and families are tried at different times). If the families' means differ by less than noise, the bandit is mostly chasing noise.

| Family | Rounds | Mean reward vs trend | Standard error |
|---|---|---|---|
| bernoulli | 180 | -0.00995 | 0.022 |
| gap | 178 | +0.0162 | 0.0299 |
| historical | 146 | -0.0202 | 0.0282 |
| mix | 181 | -0.000228 | 0.0287 |
| uniform | 179 | +0.0106 | 0.0295 |

Kruskal-Wallis p = 0.864 over 864 rounds: the reward cannot tell the families apart at 0.05.

## Per-arm summary

| Arm | Metric | n | mean | sd | median | min | max |
|---|---|---|---|---|---|---|---|
| Bandit (forecast-only reward) | Base CRPS | 20 | 1.094 | 0.08754 | 1.093 | 0.9452 | 1.247 |
| Bandit (forecast-only reward) | Forecast MASE | 20 | 2.19 | 0.3002 | 2.193 | 1.565 | 2.872 |
| Bandit (forecast-only reward) | Forecast MAE | 20 | 7479 | 586.3 | 7436 | 6232 | 8276 |
| CSDI even-mix (no bandit) | Base CRPS | 20 | 1.136 | 0.09081 | 1.111 | 1.014 | 1.343 |
| CSDI even-mix (no bandit) | Forecast MASE | 20 | 2.241 | 0.2572 | 2.24 | 1.802 | 2.921 |
| CSDI even-mix (no bandit) | Forecast MAE | 20 | 7670 | 524.4 | 7562 | 6861 | 8894 |

## Per-seed values

| Seed | Base CRPS even-mix | Base CRPS bandit | MASE even-mix | MASE bandit | MAE even-mix | MAE bandit |
|---|---|---|---|---|---|---|
| 0 | 1.014 | 1.06 | 2.197 | 2.364 | 6861 | 7383 |
| 1 | 1.243 | 1.062 | 2.234 | 1.927 | 8229 | 7100 |
| 2 | 1.283 | 1.097 | 2.321 | 2.11 | 8327 | 7570 |
| 3 | 1.095 | 1.109 | 2.107 | 2.046 | 7593 | 7375 |
| 4 | 1.08 | 1.127 | 2.447 | 2.582 | 7531 | 7946 |
| 5 | 1.136 | 0.9452 | 2.442 | 1.925 | 7906 | 6232 |
| 6 | 1.014 | 1.089 | 2.155 | 2.338 | 7110 | 7713 |
| 7 | 1.087 | 1.061 | 2.259 | 2.351 | 7086 | 7374 |
| 8 | 1.149 | 1.247 | 1.957 | 2.2 | 7359 | 8276 |
| 9 | 1.274 | 1.247 | 2.921 | 2.872 | 8403 | 8262 |
| 10 | 1.093 | 0.9552 | 1.802 | 1.565 | 7387 | 6416 |
| 11 | 1.126 | 0.9841 | 2.031 | 1.815 | 7489 | 6690 |
| 12 | 1.179 | 1.144 | 2.433 | 2.357 | 8064 | 7813 |
| 13 | 1.041 | 1.197 | 1.84 | 2.157 | 7037 | 8248 |
| 14 | 1.343 | 1.035 | 2.271 | 1.846 | 8894 | 7228 |
| 15 | 1.15 | 1.001 | 2.246 | 2.063 | 7679 | 7053 |
| 16 | 1.089 | 1.164 | 2.455 | 2.555 | 7680 | 7994 |
| 17 | 1.181 | 1.098 | 2.498 | 2.333 | 8013 | 7483 |
| 18 | 1.074 | 1.194 | 2.024 | 2.205 | 7370 | 8026 |
| 19 | 1.077 | 1.068 | 2.185 | 2.186 | 7382 | 7389 |

## What the bandit chose (fraction of bursts per mask family)

| Seed | bernoulli | uniform | gap | historical | mix |
|---|---|---|---|---|---|
| 0 | 0.27 | 0.23 | 0.19 | 0.15 | 0.17 |
| 1 | 0.19 | 0.23 | 0.27 | 0.17 | 0.15 |
| 2 | 0.21 | 0.19 | 0.25 | 0.08 | 0.27 |
| 3 | 0.21 | 0.17 | 0.25 | 0.17 | 0.21 |
| 4 | 0.19 | 0.23 | 0.15 | 0.25 | 0.19 |
| 5 | 0.25 | 0.21 | 0.23 | 0.12 | 0.19 |
| 6 | 0.19 | 0.27 | 0.17 | 0.15 | 0.23 |
| 7 | 0.19 | 0.23 | 0.25 | 0.19 | 0.15 |
| 8 | 0.21 | 0.19 | 0.19 | 0.19 | 0.23 |
| 10 | 0.23 | 0.17 | 0.21 | 0.15 | 0.25 |
| 11 | 0.17 | 0.19 | 0.19 | 0.23 | 0.23 |
| 12 | 0.21 | 0.19 | 0.17 | 0.21 | 0.23 |
| 13 | 0.27 | 0.12 | 0.25 | 0.15 | 0.21 |
| 14 | 0.17 | 0.29 | 0.21 | 0.12 | 0.21 |
| 15 | 0.25 | 0.21 | 0.19 | 0.15 | 0.21 |
| 16 | 0.17 | 0.21 | 0.17 | 0.23 | 0.23 |
| 17 | 0.21 | 0.17 | 0.23 | 0.19 | 0.21 |
| 18 | 0.19 | 0.25 | 0.17 | 0.17 | 0.23 |
| **mean** | 0.21 | 0.21 | 0.21 | 0.17 | 0.21 |

Even-mix uses each of its 5 families 1/5 = 0.20 of the time by construction.

Figures: `fig_paired.png`, `fig_delta.png`, `fig_context.png`, `fig_tradeoff.png`, `fig_bandit.png`.
