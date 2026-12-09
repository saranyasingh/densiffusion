# beijing_air, csdi

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%.

Settings id `e2aed2aaa16c`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4419 | 48.33 | 7243 | 85.1 | 0.4056 |
| 0 | Grouped | 0.4374 | 47.04 | 6916 | 83.16 | 0.3915 |
| 0 | Re-paired | 0.4374 | 47.04 | 6916 | 83.16 | 0.3933 |
| 1 | One-shot | 0.5854 | 63.23 | 1.592e+04 | 126.2 | 0.5723 |
| 1 | Grouped | 0.4663 | 50.68 | 8572 | 92.59 | 0.4206 |
| 1 | Re-paired | 0.4663 | 50.68 | 8572 | 92.59 | 0.4179 |
| 2 | One-shot | 0.4864 | 53.22 | 8506 | 92.23 | 0.4507 |
| 2 | Grouped | 0.4719 | 51.28 | 7976 | 89.31 | 0.4264 |
| 2 | Re-paired | 0.4719 | 51.28 | 7976 | 89.31 | 0.43 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.0% ± 2.7 | -2.7% ± 2.7 | -4.5% ± 4.3 | -2.3% ± 2.2 | -3.5% ± 3.6 |
| 0 | Re-paired | -1.0% ± 2.7 | -2.7% ± 2.7 | -4.5% ± 4.3 | -2.3% ± 2.2 | -3.0% ± 3.6 |
| 1 | Grouped | -20.3% ± 8.6 | -19.9% ± 8.5 | -46.2% ± 20.4 | -26.6% ± 13.9 | -26.5% ± 10.6 |
| 1 | Re-paired | -20.3% ± 8.6 | -19.9% ± 8.5 | -46.2% ± 20.4 | -26.6% ± 13.9 | -27.0% ± 10.4 |
| 2 | Grouped | -3.0% ± 2.4 | -3.6% ± 2.4 | -6.2% ± 3.1 | -3.2% ± 1.6 | -5.4% ± 2.8 |
| 2 | Re-paired | -3.0% ± 2.4 | -3.6% ± 2.4 | -6.2% ± 3.1 | -3.2% ± 1.6 | -4.6% ± 2.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 80.6% | 81.3% | +0.6 ± 1.4 | n/a |
| 0 | 63,161 | Grouped | 79.3% | 79.0% | -0.3 ± 1.2 | -1.0 ± 1.3 |
| 0 | 63,161 | Re-paired | 80.6% | 79.0% | -1.6 ± 1.5 | -2.2 ± 1.2 |
| 1 | 63,161 | One-shot | 80.6% | 84.1% | +3.5 ± 1.5 | n/a |
| 1 | 63,161 | Grouped | 79.0% | 80.8% | +1.7 ± 1.2 | -1.8 ± 1.6 |
| 1 | 63,161 | Re-paired | 80.6% | 80.8% | +0.2 ± 1.4 | -3.3 ± 1.3 |
| 2 | 63,161 | One-shot | 82.5% | 82.8% | +0.3 ± 1.4 | n/a |
| 2 | 63,161 | Grouped | 79.9% | 81.5% | +1.6 ± 1.3 | +1.3 ± 1.5 |
| 2 | 63,161 | Re-paired | 82.5% | 81.5% | -1.0 ± 1.4 | -1.3 ± 1.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 81.2% | 82.7% | +1.6 ± 1.6 | n/a |
| 0 | 5,051 | Grouped | 50.8% | 69.7% | +19.0 ± 3.6 | +17.4 ± 4.6 |
| 0 | 5,051 | Re-paired | 81.2% | 69.7% | -11.4 ± 3.6 | -13.0 ± 4.5 |
| 1 | 4,896 | One-shot | 83.1% | 85.8% | +2.7 ± 2.4 | n/a |
| 1 | 4,896 | Grouped | 48.1% | 67.9% | +19.8 ± 3.9 | +17.1 ± 5.1 |
| 1 | 4,896 | Re-paired | 83.1% | 67.9% | -15.1 ± 3.2 | -17.9 ± 4.1 |
| 2 | 5,777 | One-shot | 83.2% | 83.7% | +0.6 ± 2.3 | n/a |
| 2 | 5,777 | Grouped | 50.5% | 71.6% | +21.1 ± 3.3 | +20.5 ± 4.5 |
| 2 | 5,777 | Re-paired | 83.2% | 71.6% | -11.6 ± 3.1 | -12.2 ± 3.9 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 103,969 parameters.
