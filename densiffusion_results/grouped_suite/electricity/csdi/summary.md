# electricity, csdi

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series.

Settings id `3d0d8298d735`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4013 | 5544 | 2.449e+08 | 1.565e+04 | 0.3716 |
| 0 | Grouped | 0.3863 | 5315 | 2.427e+08 | 1.558e+04 | 0.3645 |
| 0 | Re-paired | 0.3863 | 5315 | 2.427e+08 | 1.558e+04 | 0.3651 |
| 1 | One-shot | 0.4425 | 5994 | 2.805e+08 | 1.675e+04 | 0.4146 |
| 1 | Grouped | 0.4219 | 5738 | 2.698e+08 | 1.643e+04 | 0.4023 |
| 1 | Re-paired | 0.4219 | 5738 | 2.698e+08 | 1.643e+04 | 0.4031 |
| 2 | One-shot | 0.3905 | 5430 | 2.234e+08 | 1.495e+04 | 0.3559 |
| 2 | Grouped | 0.3677 | 5117 | 2.187e+08 | 1.479e+04 | 0.3453 |
| 2 | Re-paired | 0.3677 | 5117 | 2.187e+08 | 1.479e+04 | 0.3462 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.7% ± 2.0 | -4.1% ± 1.8 | -0.9% ± 4.2 | -0.5% ± 2.1 | -1.9% ± 2.3 |
| 0 | Re-paired | -3.7% ± 2.0 | -4.1% ± 1.8 | -0.9% ± 4.2 | -0.5% ± 2.1 | -1.7% ± 2.3 |
| 1 | Grouped | -4.7% ± 1.7 | -4.3% ± 1.5 | -3.8% ± 3.4 | -1.9% ± 1.7 | -3.0% ± 1.8 |
| 1 | Re-paired | -4.7% ± 1.7 | -4.3% ± 1.5 | -3.8% ± 3.4 | -1.9% ± 1.7 | -2.8% ± 1.8 |
| 2 | Grouped | -5.8% ± 1.9 | -5.8% ± 1.7 | -2.1% ± 3.8 | -1.1% ± 1.9 | -3.0% ± 2.2 |
| 2 | Re-paired | -5.8% ± 1.9 | -5.8% ± 1.7 | -2.1% ± 3.8 | -1.1% ± 1.9 | -2.7% ± 2.2 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 74.1% | 77.6% | +3.5 ± 0.9 | n/a |
| 0 | 47,600 | Grouped | 73.5% | 78.5% | +5.0 ± 0.8 | +1.5 ± 0.9 |
| 0 | 47,600 | Re-paired | 74.1% | 78.5% | +4.4 ± 0.8 | +0.9 ± 0.7 |
| 1 | 47,600 | One-shot | 73.1% | 79.1% | +6.0 ± 0.8 | n/a |
| 1 | 47,600 | Grouped | 73.5% | 79.9% | +6.3 ± 0.7 | +0.3 ± 0.9 |
| 1 | 47,600 | Re-paired | 73.1% | 79.9% | +6.7 ± 0.7 | +0.7 ± 0.6 |
| 2 | 47,600 | One-shot | 74.0% | 78.0% | +4.0 ± 0.8 | n/a |
| 2 | 47,600 | Grouped | 74.4% | 78.6% | +4.2 ± 0.7 | +0.2 ± 0.8 |
| 2 | 47,600 | Re-paired | 74.0% | 78.6% | +4.6 ± 0.7 | +0.6 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 73.4% | 75.1% | +1.7 ± 2.5 | n/a |
| 0 | 875 | Grouped | 49.8% | 72.3% | +22.5 ± 6.9 | +20.8 ± 6.5 |
| 0 | 875 | Re-paired | 73.4% | 72.3% | -1.0 ± 7.3 | -2.7 ± 6.2 |
| 1 | 1,113 | One-shot | 72.4% | 81.0% | +8.5 ± 1.9 | n/a |
| 1 | 1,113 | Grouped | 50.3% | 75.5% | +25.2 ± 5.5 | +16.7 ± 6.9 |
| 1 | 1,113 | Re-paired | 72.4% | 75.5% | +3.1 ± 5.5 | -5.5 ± 6.8 |
| 2 | 861 | One-shot | 77.1% | 81.3% | +4.2 ± 2.9 | n/a |
| 2 | 861 | Grouped | 50.1% | 73.8% | +23.7 ± 4.5 | +19.5 ± 3.5 |
| 2 | 861 | Re-paired | 77.1% | 73.8% | -3.4 ± 6.2 | -7.5 ± 4.3 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 103,905 parameters.
