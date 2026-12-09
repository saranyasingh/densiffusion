# electricity, csdi

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series.

Settings id `3d0d8298d735`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4028 | 5559 | 2.462e+08 | 1.569e+04 | 0.3729 |
| 0 | Grouped | 0.3874 | 5328 | 2.437e+08 | 1.561e+04 | 0.3656 |
| 0 | Re-paired | 0.3874 | 5328 | 2.437e+08 | 1.561e+04 | 0.3663 |
| 1 | One-shot | 0.4436 | 6006 | 2.814e+08 | 1.678e+04 | 0.4157 |
| 1 | Grouped | 0.4226 | 5747 | 2.705e+08 | 1.645e+04 | 0.403 |
| 1 | Re-paired | 0.4226 | 5747 | 2.705e+08 | 1.645e+04 | 0.4039 |
| 2 | One-shot | 0.3909 | 5436 | 2.238e+08 | 1.496e+04 | 0.3564 |
| 2 | Grouped | 0.3677 | 5118 | 2.186e+08 | 1.479e+04 | 0.3453 |
| 2 | Re-paired | 0.3677 | 5118 | 2.186e+08 | 1.479e+04 | 0.3462 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.8% ± 2.0 | -4.2% ± 1.8 | -1.0% ± 4.2 | -0.5% ± 2.1 | -1.9% ± 2.3 |
| 0 | Re-paired | -3.8% ± 2.0 | -4.2% ± 1.8 | -1.0% ± 4.2 | -0.5% ± 2.1 | -1.8% ± 2.3 |
| 1 | Grouped | -4.7% ± 1.7 | -4.3% ± 1.5 | -3.9% ± 3.4 | -2.0% ± 1.7 | -3.0% ± 1.8 |
| 1 | Re-paired | -4.7% ± 1.7 | -4.3% ± 1.5 | -3.9% ± 3.4 | -2.0% ± 1.7 | -2.8% ± 1.8 |
| 2 | Grouped | -5.9% ± 1.9 | -5.9% ± 1.7 | -2.3% ± 3.8 | -1.2% ± 1.9 | -3.1% ± 2.2 |
| 2 | Re-paired | -5.9% ± 1.9 | -5.9% ± 1.7 | -2.3% ± 3.8 | -1.2% ± 1.9 | -2.9% ± 2.2 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 74.0% | 77.6% | +3.6 ± 0.9 | n/a |
| 0 | 47,600 | Grouped | 73.5% | 78.4% | +5.0 ± 0.8 | +1.4 ± 0.9 |
| 0 | 47,600 | Re-paired | 74.0% | 78.4% | +4.4 ± 0.8 | +0.9 ± 0.7 |
| 1 | 47,600 | One-shot | 73.0% | 79.2% | +6.2 ± 0.8 | n/a |
| 1 | 47,600 | Grouped | 73.4% | 79.9% | +6.5 ± 0.7 | +0.3 ± 0.9 |
| 1 | 47,600 | Re-paired | 73.0% | 79.9% | +6.9 ± 0.7 | +0.7 ± 0.6 |
| 2 | 47,600 | One-shot | 73.9% | 78.0% | +4.1 ± 0.8 | n/a |
| 2 | 47,600 | Grouped | 74.4% | 78.6% | +4.3 ± 0.7 | +0.2 ± 0.8 |
| 2 | 47,600 | Re-paired | 73.9% | 78.6% | +4.7 ± 0.7 | +0.6 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 73.0% | 75.0% | +1.9 ± 2.5 | n/a |
| 0 | 875 | Grouped | 49.9% | 71.5% | +21.7 ± 6.9 | +19.7 ± 6.6 |
| 0 | 875 | Re-paired | 73.0% | 71.5% | -1.5 ± 7.1 | -3.4 ± 6.0 |
| 1 | 1,113 | One-shot | 72.5% | 81.0% | +8.5 ± 2.0 | n/a |
| 1 | 1,113 | Grouped | 50.0% | 75.8% | +25.9 ± 5.5 | +17.4 ± 7.0 |
| 1 | 1,113 | Re-paired | 72.5% | 75.8% | +3.4 ± 5.6 | -5.1 ± 6.8 |
| 2 | 861 | One-shot | 77.1% | 81.1% | +4.0 ± 2.9 | n/a |
| 2 | 861 | Grouped | 49.8% | 73.6% | +23.8 ± 4.5 | +19.8 ± 3.4 |
| 2 | 861 | Re-paired | 77.1% | 73.6% | -3.4 ± 6.2 | -7.4 ± 4.3 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 103,905 parameters.
