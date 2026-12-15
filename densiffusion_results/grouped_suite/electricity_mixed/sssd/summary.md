# electricity_mixed, sssd

LSTNet electricity, 8 clients; gap mask; scored on the last 15%.

Settings id `c553d9d9bc21`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1099 | 2557 | 2.903e+07 | 5388 | 0.07122 |
| 0 | Grouped | 0.1031 | 2393 | 3.161e+07 | 5622 | 0.071 |
| 0 | Re-paired | 0.1031 | 2393 | 3.161e+07 | 5622 | 0.07122 |
| 1 | One-shot | 0.1143 | 2699 | 3.378e+07 | 5812 | 0.07186 |
| 1 | Grouped | 0.1028 | 2415 | 2.768e+07 | 5262 | 0.06894 |
| 1 | Re-paired | 0.1028 | 2415 | 2.768e+07 | 5262 | 0.06928 |
| 2 | One-shot | 0.1918 | 4320 | 5.653e+07 | 7519 | 0.1468 |
| 2 | Grouped | 0.1438 | 3285 | 3.537e+07 | 5947 | 0.1137 |
| 2 | Re-paired | 0.1438 | 3285 | 3.537e+07 | 5947 | 0.1151 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -6.2% ± 3.7 | -6.4% ± 3.3 | +8.9% ± 11.6 | +4.3% ± 5.6 | -0.3% ± 7.1 |
| 0 | Re-paired | -6.2% ± 3.7 | -6.4% ± 3.3 | +8.9% ± 11.6 | +4.3% ± 5.6 | +0.0% ± 7.1 |
| 1 | Grouped | -10.1% ± 2.3 | -10.5% ± 2.3 | -18.0% ± 6.4 | -9.5% ± 3.6 | -4.1% ± 4.5 |
| 1 | Re-paired | -10.1% ± 2.3 | -10.5% ± 2.3 | -18.0% ± 6.4 | -9.5% ± 3.6 | -3.6% ± 4.6 |
| 2 | Grouped | -25.0% ± 2.6 | -24.0% ± 2.4 | -37.4% ± 5.5 | -20.9% ± 3.5 | -22.5% ± 3.9 |
| 2 | Re-paired | -25.0% ± 2.6 | -24.0% ± 2.4 | -37.4% ± 5.5 | -20.9% ± 3.5 | -21.6% ± 3.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 54.8% | 56.1% | +1.3 ± 1.2 | n/a |
| 0 | 20,084 | Grouped | 55.1% | 55.3% | +0.2 ± 1.2 | -1.1 ± 1.2 |
| 0 | 20,084 | Re-paired | 54.8% | 55.3% | +0.6 ± 1.3 | -0.7 ± 1.1 |
| 1 | 20,084 | One-shot | 53.4% | 56.8% | +3.4 ± 1.1 | n/a |
| 1 | 20,084 | Grouped | 53.8% | 56.3% | +2.5 ± 0.9 | -0.9 ± 1.0 |
| 1 | 20,084 | Re-paired | 53.4% | 56.3% | +2.8 ± 0.9 | -0.5 ± 0.7 |
| 2 | 20,084 | One-shot | 53.8% | 71.6% | +17.8 ± 2.0 | n/a |
| 2 | 20,084 | Grouped | 54.6% | 71.2% | +16.5 ± 1.8 | -1.3 ± 1.4 |
| 2 | 20,084 | Re-paired | 53.8% | 71.2% | +17.4 ± 1.8 | -0.4 ± 1.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 54.0% | 53.0% | -1.0 ± 5.9 | n/a |
| 0 | 623 | Grouped | 47.4% | 46.9% | -0.6 ± 3.7 | +0.5 ± 3.2 |
| 0 | 623 | Re-paired | 54.0% | 46.9% | -7.1 ± 5.2 | -6.1 ± 1.7 |
| 1 | 889 | One-shot | 52.4% | 58.6% | +6.2 ± 6.6 | n/a |
| 1 | 889 | Grouped | 52.1% | 53.5% | +1.4 ± 4.7 | -4.8 ± 9.6 |
| 1 | 889 | Re-paired | 52.4% | 53.5% | +1.2 ± 3.4 | -5.1 ± 6.7 |
| 2 | 350 | One-shot | 56.7% | 69.1% | +12.4 ± 5.7 | n/a |
| 2 | 350 | Grouped | 51.6% | 67.1% | +15.6 ± 7.7 | +3.1 ± 6.8 |
| 2 | 350 | Re-paired | 56.7% | 67.1% | +10.4 ± 6.6 | -2.0 ± 4.6 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 79,688 parameters.
