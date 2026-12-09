# beijing_air, sssd

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%.

Settings id `902fc819302c`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.5265 | 55.41 | 9764 | 98.81 | 0.5104 |
| 0 | Grouped | 0.4985 | 52.46 | 9082 | 95.3 | 0.4649 |
| 0 | Re-paired | 0.4985 | 52.46 | 9082 | 95.3 | 0.4661 |
| 1 | One-shot | 0.4426 | 47.6 | 7929 | 89.05 | 0.4153 |
| 1 | Grouped | 0.4211 | 45.22 | 7224 | 84.99 | 0.3863 |
| 1 | Re-paired | 0.4211 | 45.22 | 7224 | 84.99 | 0.3854 |
| 2 | One-shot | 0.5161 | 55.25 | 9973 | 99.87 | 0.4739 |
| 2 | Grouped | 0.5155 | 55.08 | 9794 | 98.96 | 0.4726 |
| 2 | Re-paired | 0.5155 | 55.08 | 9794 | 98.96 | 0.4749 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.3% ± 2.0 | -5.3% ± 2.0 | -7.0% ± 6.3 | -3.6% ± 3.2 | -8.9% ± 2.5 |
| 0 | Re-paired | -5.3% ± 2.0 | -5.3% ± 2.0 | -7.0% ± 6.3 | -3.6% ± 3.2 | -8.7% ± 2.6 |
| 1 | Grouped | -4.9% ± 2.5 | -5.0% ± 2.7 | -8.9% ± 3.3 | -4.6% ± 1.8 | -7.0% ± 3.0 |
| 1 | Re-paired | -4.9% ± 2.5 | -5.0% ± 2.7 | -8.9% ± 3.3 | -4.6% ± 1.8 | -7.2% ± 3.0 |
| 2 | Grouped | -0.1% ± 2.7 | -0.3% ± 2.7 | -1.8% ± 3.5 | -0.9% ± 1.8 | -0.3% ± 3.4 |
| 2 | Re-paired | -0.1% ± 2.7 | -0.3% ± 2.7 | -1.8% ± 3.5 | -0.9% ± 1.8 | +0.2% ± 3.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 74.2% | 88.1% | +13.9 ± 1.8 | n/a |
| 0 | 63,161 | Grouped | 72.7% | 82.4% | +9.7 ± 1.7 | -4.1 ± 1.7 |
| 0 | 63,161 | Re-paired | 74.2% | 82.4% | +8.2 ± 2.0 | -5.7 ± 1.4 |
| 1 | 63,161 | One-shot | 77.8% | 81.2% | +3.4 ± 1.5 | n/a |
| 1 | 63,161 | Grouped | 74.9% | 78.2% | +3.3 ± 1.6 | -0.1 ± 1.5 |
| 1 | 63,161 | Re-paired | 77.8% | 78.2% | +0.5 ± 1.6 | -2.9 ± 1.3 |
| 2 | 63,161 | One-shot | 71.4% | 78.9% | +7.4 ± 1.6 | n/a |
| 2 | 63,161 | Grouped | 69.1% | 79.1% | +10.0 ± 1.4 | +2.5 ± 1.6 |
| 2 | 63,161 | Re-paired | 71.4% | 79.1% | +7.7 ± 1.6 | +0.3 ± 1.4 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 75.2% | 82.5% | +7.3 ± 3.8 | n/a |
| 0 | 5,051 | Grouped | 50.4% | 53.4% | +3.0 ± 4.9 | -4.3 ± 5.7 |
| 0 | 5,051 | Re-paired | 75.2% | 53.4% | -21.8 ± 5.8 | -29.1 ± 5.6 |
| 1 | 4,896 | One-shot | 77.5% | 81.1% | +3.7 ± 2.2 | n/a |
| 1 | 4,896 | Grouped | 50.4% | 68.6% | +18.2 ± 3.7 | +14.5 ± 3.5 |
| 1 | 4,896 | Re-paired | 77.5% | 68.6% | -8.9 ± 3.7 | -12.5 ± 3.1 |
| 2 | 5,777 | One-shot | 70.8% | 78.5% | +7.7 ± 2.7 | n/a |
| 2 | 5,777 | Grouped | 49.3% | 69.0% | +19.8 ± 3.5 | +12.1 ± 4.1 |
| 2 | 5,777 | Re-paired | 70.8% | 69.0% | -1.8 ± 3.6 | -9.5 ± 3.8 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 80,972 parameters.
