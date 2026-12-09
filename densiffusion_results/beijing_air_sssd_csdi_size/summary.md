# beijing_air, SSSD, CSDI-size model

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; 64 wide, 4 layers, 8 heads; 12,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4052 | 43.38 | 7685 | 87.67 | 0.3742 |
| 0 | Grouped | 0.3926 | 41.77 | 6882 | 82.96 | 0.3463 |
| 0 | Re-paired | 0.3926 | 41.77 | 6882 | 82.96 | 0.3511 |
| 1 | One-shot | 0.4462 | 48.08 | 8078 | 89.88 | 0.4123 |
| 1 | Grouped | 0.4334 | 46.89 | 7542 | 86.85 | 0.3911 |
| 1 | Re-paired | 0.4334 | 46.89 | 7542 | 86.85 | 0.3957 |
| 2 | One-shot | 0.4306 | 45.43 | 8235 | 90.75 | 0.4046 |
| 2 | Grouped | 0.4531 | 47.44 | 8607 | 92.77 | 0.4217 |
| 2 | Re-paired | 0.4531 | 47.44 | 8607 | 92.77 | 0.4252 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.1% ± 3.2 | -3.7% ± 3.3 | -10.5% ± 8.0 | -5.4% ± 4.2 | -7.4% ± 3.3 |
| 0 | Re-paired | -3.1% ± 3.2 | -3.7% ± 3.3 | -10.5% ± 8.0 | -5.4% ± 4.2 | -6.2% ± 3.3 |
| 1 | Grouped | -2.9% ± 3.7 | -2.5% ± 3.6 | -6.6% ± 5.1 | -3.4% ± 2.7 | -5.1% ± 4.3 |
| 1 | Re-paired | -2.9% ± 3.7 | -2.5% ± 3.6 | -6.6% ± 5.1 | -3.4% ± 2.7 | -4.0% ± 4.3 |
| 2 | Grouped | +5.2% ± 3.7 | +4.4% ± 3.6 | +4.5% ± 5.7 | +2.2% ± 2.8 | +4.2% ± 4.2 |
| 2 | Re-paired | +5.2% ± 3.7 | +4.4% ± 3.6 | +4.5% ± 5.7 | +2.2% ± 2.8 | +5.1% ± 4.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 71.9% | 76.4% | +4.5 ± 1.6 | n/a |
| 0 | 63,161 | Grouped | 69.6% | 72.4% | +2.8 ± 1.5 | -1.7 ± 1.3 |
| 0 | 63,161 | Re-paired | 71.9% | 72.4% | +0.5 ± 1.6 | -4.0 ± 1.1 |
| 1 | 63,161 | One-shot | 70.9% | 74.4% | +3.5 ± 1.7 | n/a |
| 1 | 63,161 | Grouped | 68.7% | 73.0% | +4.2 ± 1.5 | +0.8 ± 1.4 |
| 1 | 63,161 | Re-paired | 70.9% | 73.0% | +2.0 ± 1.7 | -1.5 ± 1.3 |
| 2 | 63,161 | One-shot | 72.3% | 80.3% | +7.9 ± 2.0 | n/a |
| 2 | 63,161 | Grouped | 70.1% | 76.8% | +6.8 ± 1.5 | -1.2 ± 1.9 |
| 2 | 63,161 | Re-paired | 72.3% | 76.8% | +4.5 ± 1.8 | -3.4 ± 1.3 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 70.2% | 74.0% | +3.8 ± 2.5 | n/a |
| 0 | 5,051 | Grouped | 50.5% | 53.9% | +3.4 ± 4.4 | -0.4 ± 5.0 |
| 0 | 5,051 | Re-paired | 70.2% | 53.9% | -16.3 ± 4.1 | -20.1 ± 4.4 |
| 1 | 4,896 | One-shot | 70.3% | 75.6% | +5.3 ± 2.2 | n/a |
| 1 | 4,896 | Grouped | 49.4% | 63.2% | +13.8 ± 4.1 | +8.6 ± 4.6 |
| 1 | 4,896 | Re-paired | 70.3% | 63.2% | -7.0 ± 3.5 | -12.3 ± 3.8 |
| 2 | 5,777 | One-shot | 73.0% | 82.1% | +9.1 ± 2.6 | n/a |
| 2 | 5,777 | Grouped | 49.2% | 63.3% | +14.1 ± 4.3 | +5.0 ± 5.0 |
| 2 | 5,777 | Re-paired | 73.0% | 63.3% | -9.7 ± 3.9 | -18.8 ± 4.0 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 551,180 parameters.
