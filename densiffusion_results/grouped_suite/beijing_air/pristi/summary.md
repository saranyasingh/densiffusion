# beijing_air, pristi

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%.

Settings id `14544e7e660a`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3288 | 33.92 | 5404 | 73.51 | 0.2451 |
| 0 | Grouped | 0.3299 | 33.85 | 5416 | 73.59 | 0.2582 |
| 0 | Re-paired | 0.3299 | 33.85 | 5416 | 73.59 | 0.2579 |
| 1 | One-shot | 0.3348 | 34.61 | 5493 | 74.12 | 0.258 |
| 1 | Grouped | 0.3311 | 33.99 | 5410 | 73.55 | 0.256 |
| 1 | Re-paired | 0.3311 | 33.99 | 5410 | 73.55 | 0.2571 |
| 2 | One-shot | 0.3251 | 33.47 | 5372 | 73.3 | 0.2531 |
| 2 | Grouped | 0.3267 | 33.51 | 5420 | 73.62 | 0.2574 |
| 2 | Re-paired | 0.3267 | 33.51 | 5420 | 73.62 | 0.2572 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.3% ± 1.2 | -0.2% ± 1.2 | +0.2% ± 1.6 | +0.1% ± 0.8 | +5.4% ± 2.6 |
| 0 | Re-paired | +0.3% ± 1.2 | -0.2% ± 1.2 | +0.2% ± 1.6 | +0.1% ± 0.8 | +5.2% ± 2.5 |
| 1 | Grouped | -1.1% ± 1.2 | -1.8% ± 1.2 | -1.5% ± 1.1 | -0.8% ± 0.5 | -0.8% ± 2.0 |
| 1 | Re-paired | -1.1% ± 1.2 | -1.8% ± 1.2 | -1.5% ± 1.1 | -0.8% ± 0.5 | -0.4% ± 2.1 |
| 2 | Grouped | +0.5% ± 1.1 | +0.1% ± 1.2 | +0.9% ± 1.2 | +0.4% ± 0.6 | +1.7% ± 2.0 |
| 2 | Re-paired | +0.5% ± 1.1 | +0.1% ± 1.2 | +0.9% ± 1.2 | +0.4% ± 0.6 | +1.6% ± 1.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 49.8% | 61.7% | +11.8 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 49.7% | 61.7% | +11.9 ± 1.7 | +0.1 ± 0.9 |
| 0 | 63,161 | Re-paired | 49.8% | 61.7% | +11.8 ± 1.6 | +0.0 ± 0.9 |
| 1 | 63,161 | One-shot | 49.9% | 62.3% | +12.4 ± 1.6 | n/a |
| 1 | 63,161 | Grouped | 50.0% | 61.3% | +11.3 ± 1.5 | -1.0 ± 0.6 |
| 1 | 63,161 | Re-paired | 49.9% | 61.3% | +11.4 ± 1.5 | -1.0 ± 0.6 |
| 2 | 63,161 | One-shot | 50.3% | 61.7% | +11.4 ± 1.5 | n/a |
| 2 | 63,161 | Grouped | 49.7% | 62.6% | +12.9 ± 1.6 | +1.5 ± 0.8 |
| 2 | 63,161 | Re-paired | 50.3% | 62.6% | +12.4 ± 1.6 | +1.0 ± 0.7 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 50.6% | 59.5% | +9.0 ± 2.8 | n/a |
| 0 | 5,051 | Grouped | 49.8% | 62.0% | +12.2 ± 2.7 | +3.3 ± 2.5 |
| 0 | 5,051 | Re-paired | 50.6% | 62.0% | +11.4 ± 2.5 | +2.5 ± 2.4 |
| 1 | 4,896 | One-shot | 50.0% | 59.4% | +9.4 ± 2.6 | n/a |
| 1 | 4,896 | Grouped | 49.5% | 59.3% | +9.8 ± 2.6 | +0.4 ± 1.6 |
| 1 | 4,896 | Re-paired | 50.0% | 59.3% | +9.3 ± 2.5 | -0.1 ± 1.6 |
| 2 | 5,777 | One-shot | 49.8% | 56.1% | +6.3 ± 2.9 | n/a |
| 2 | 5,777 | Grouped | 50.1% | 58.7% | +8.7 ± 2.7 | +2.4 ± 1.4 |
| 2 | 5,777 | Re-paired | 49.8% | 58.7% | +8.9 ± 3.0 | +2.6 ± 1.2 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 104,321 parameters.
