# beijing_air, pristi

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%.

Settings id `14544e7e660a`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3293 | 33.98 | 5411 | 73.56 | 0.2445 |
| 0 | Grouped | 0.3299 | 33.88 | 5420 | 73.62 | 0.2577 |
| 0 | Re-paired | 0.3299 | 33.88 | 5420 | 73.62 | 0.2575 |
| 1 | One-shot | 0.3351 | 34.67 | 5508 | 74.21 | 0.2581 |
| 1 | Grouped | 0.3322 | 34.11 | 5423 | 73.64 | 0.2576 |
| 1 | Re-paired | 0.3322 | 34.11 | 5423 | 73.64 | 0.2585 |
| 2 | One-shot | 0.3255 | 33.56 | 5396 | 73.45 | 0.2539 |
| 2 | Grouped | 0.3274 | 33.6 | 5440 | 73.75 | 0.258 |
| 2 | Re-paired | 0.3274 | 33.6 | 5440 | 73.75 | 0.2576 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.2% ± 1.2 | -0.3% ± 1.2 | +0.2% ± 1.6 | +0.1% ± 0.8 | +5.4% ± 2.7 |
| 0 | Re-paired | +0.2% ± 1.2 | -0.3% ± 1.2 | +0.2% ± 1.6 | +0.1% ± 0.8 | +5.3% ± 2.6 |
| 1 | Grouped | -0.9% ± 1.2 | -1.6% ± 1.2 | -1.5% ± 1.1 | -0.8% ± 0.6 | -0.2% ± 2.0 |
| 1 | Re-paired | -0.9% ± 1.2 | -1.6% ± 1.2 | -1.5% ± 1.1 | -0.8% ± 0.6 | +0.2% ± 2.1 |
| 2 | Grouped | +0.6% ± 1.1 | +0.1% ± 1.2 | +0.8% ± 1.2 | +0.4% ± 0.6 | +1.6% ± 2.0 |
| 2 | Re-paired | +0.6% ± 1.1 | +0.1% ± 1.2 | +0.8% ± 1.2 | +0.4% ± 0.6 | +1.5% ± 1.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 49.8% | 61.5% | +11.7 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 49.8% | 61.5% | +11.7 ± 1.7 | -0.0 ± 0.9 |
| 0 | 63,161 | Re-paired | 49.8% | 61.5% | +11.7 ± 1.6 | -0.1 ± 0.9 |
| 1 | 63,161 | One-shot | 50.0% | 62.2% | +12.3 ± 1.6 | n/a |
| 1 | 63,161 | Grouped | 50.1% | 61.5% | +11.4 ± 1.5 | -0.9 ± 0.6 |
| 1 | 63,161 | Re-paired | 50.0% | 61.5% | +11.5 ± 1.5 | -0.8 ± 0.6 |
| 2 | 63,161 | One-shot | 50.3% | 61.7% | +11.4 ± 1.6 | n/a |
| 2 | 63,161 | Grouped | 49.7% | 62.7% | +12.9 ± 1.6 | +1.5 ± 0.8 |
| 2 | 63,161 | Re-paired | 50.3% | 62.7% | +12.4 ± 1.6 | +1.0 ± 0.7 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 50.8% | 59.4% | +8.6 ± 2.8 | n/a |
| 0 | 5,051 | Grouped | 49.8% | 62.3% | +12.6 ± 2.7 | +3.9 ± 2.5 |
| 0 | 5,051 | Re-paired | 50.8% | 62.3% | +11.6 ± 2.5 | +2.9 ± 2.3 |
| 1 | 4,896 | One-shot | 49.7% | 59.2% | +9.5 ± 2.6 | n/a |
| 1 | 4,896 | Grouped | 49.6% | 59.9% | +10.3 ± 2.5 | +0.8 ± 1.6 |
| 1 | 4,896 | Re-paired | 49.7% | 59.9% | +10.2 ± 2.5 | +0.7 ± 1.5 |
| 2 | 5,777 | One-shot | 50.0% | 56.3% | +6.3 ± 2.8 | n/a |
| 2 | 5,777 | Grouped | 50.1% | 58.5% | +8.4 ± 2.6 | +2.1 ± 1.4 |
| 2 | 5,777 | Re-paired | 50.0% | 58.5% | +8.5 ± 2.8 | +2.2 ± 1.2 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 104,321 parameters.
