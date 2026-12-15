# traffic, csdi

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series.

Settings id `aacad9ef4915`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.5351 | 0.0536 | 0.008596 | 0.09272 | 0.4767 |
| 0 | Grouped | 0.5198 | 0.05234 | 0.0086 | 0.09273 | 0.4626 |
| 0 | Re-paired | 0.5198 | 0.05234 | 0.0086 | 0.09273 | 0.4658 |
| 1 | One-shot | 0.5608 | 0.05546 | 0.009712 | 0.09855 | 0.4726 |
| 1 | Grouped | 0.547 | 0.0546 | 0.009241 | 0.09613 | 0.4808 |
| 1 | Re-paired | 0.547 | 0.0546 | 0.009241 | 0.09613 | 0.4837 |
| 2 | One-shot | 0.6282 | 0.06187 | 0.01229 | 0.1109 | 0.5623 |
| 2 | Grouped | 0.5879 | 0.05798 | 0.00997 | 0.09985 | 0.5203 |
| 2 | Re-paired | 0.5879 | 0.05798 | 0.00997 | 0.09985 | 0.5254 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -2.9% ± 1.5 | -2.3% ± 1.3 | +0.0% ± 3.2 | +0.0% ± 1.6 | -3.0% ± 2.1 |
| 0 | Re-paired | -2.9% ± 1.5 | -2.3% ± 1.3 | +0.0% ± 3.2 | +0.0% ± 1.6 | -2.3% ± 2.0 |
| 1 | Grouped | -2.5% ± 1.4 | -1.6% ± 1.3 | -4.9% ± 2.5 | -2.5% ± 1.3 | +1.8% ± 1.8 |
| 1 | Re-paired | -2.5% ± 1.4 | -1.6% ± 1.3 | -4.9% ± 2.5 | -2.5% ± 1.3 | +2.4% ± 1.8 |
| 2 | Grouped | -6.4% ± 2.1 | -6.3% ± 2.0 | -18.9% ± 5.2 | -9.9% ± 2.9 | -7.5% ± 2.5 |
| 2 | Re-paired | -6.4% ± 2.1 | -6.3% ± 2.0 | -18.9% ± 5.2 | -9.9% ± 2.9 | -6.6% ± 2.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 82.7% | 82.3% | -0.3 ± 1.0 | n/a |
| 0 | 33,496 | Grouped | 83.6% | 83.3% | -0.3 ± 1.0 | -0.0 ± 1.0 |
| 0 | 33,496 | Re-paired | 82.7% | 83.3% | +0.6 ± 1.1 | +0.9 ± 0.8 |
| 1 | 33,496 | One-shot | 75.3% | 80.6% | +5.3 ± 0.9 | n/a |
| 1 | 33,496 | Grouped | 78.8% | 82.5% | +3.7 ± 1.1 | -1.6 ± 0.9 |
| 1 | 33,496 | Re-paired | 75.3% | 82.5% | +7.2 ± 1.0 | +1.9 ± 0.6 |
| 2 | 33,496 | One-shot | 74.3% | 79.9% | +5.6 ± 1.3 | n/a |
| 2 | 33,496 | Grouped | 77.5% | 81.6% | +4.1 ± 1.2 | -1.4 ± 1.0 |
| 2 | 33,496 | Re-paired | 74.3% | 81.6% | +7.3 ± 1.2 | +1.7 ± 0.8 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 85.0% | 78.7% | -6.4 ± 6.6 | n/a |
| 0 | 642 | Grouped | 48.1% | 68.8% | +20.8 ± 6.3 | +27.2 ± 6.7 |
| 0 | 642 | Re-paired | 85.0% | 68.8% | -16.2 ± 7.1 | -9.8 ± 5.8 |
| 1 | 357 | One-shot | 78.0% | 73.7% | -4.3 ± 5.1 | n/a |
| 1 | 357 | Grouped | 50.4% | 77.6% | +27.2 ± 6.5 | +31.5 ± 4.9 |
| 1 | 357 | Re-paired | 78.0% | 77.6% | -0.4 ± 7.1 | +3.9 ± 5.5 |
| 2 | 434 | One-shot | 76.6% | 73.7% | -2.9 ± 6.0 | n/a |
| 2 | 434 | Grouped | 52.2% | 68.2% | +16.0 ± 6.3 | +18.9 ± 9.8 |
| 2 | 434 | Re-paired | 76.6% | 68.2% | -8.4 ± 5.8 | -5.5 ± 7.4 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 103,905 parameters.
