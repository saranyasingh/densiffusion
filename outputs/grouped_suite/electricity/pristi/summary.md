# electricity, pristi

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series.

Settings id `bfdab415f482`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1634 | 2192 | 5.347e+07 | 7312 | 0.1363 |
| 0 | Grouped | 0.1714 | 2224 | 5.331e+07 | 7302 | 0.1496 |
| 0 | Re-paired | 0.1714 | 2224 | 5.331e+07 | 7302 | 0.1497 |
| 1 | One-shot | 0.1455 | 1993 | 4.465e+07 | 6682 | 0.1145 |
| 1 | Grouped | 0.1555 | 2027 | 4.649e+07 | 6818 | 0.1327 |
| 1 | Re-paired | 0.1555 | 2027 | 4.649e+07 | 6818 | 0.1328 |
| 2 | One-shot | 0.1471 | 1951 | 4.516e+07 | 6720 | 0.1186 |
| 2 | Grouped | 0.1545 | 2017 | 4.428e+07 | 6654 | 0.1322 |
| 2 | Re-paired | 0.1545 | 2017 | 4.428e+07 | 6654 | 0.1323 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +4.9% ± 3.4 | +1.5% ± 3.0 | -0.3% ± 7.8 | -0.1% ± 3.9 | +9.8% ± 4.3 |
| 0 | Re-paired | +4.9% ± 3.4 | +1.5% ± 3.0 | -0.3% ± 7.8 | -0.1% ± 3.9 | +9.8% ± 4.4 |
| 1 | Grouped | +6.9% ± 4.2 | +1.7% ± 3.9 | +4.1% ± 10.9 | +2.0% ± 5.3 | +15.9% ± 5.7 |
| 1 | Re-paired | +6.9% ± 4.2 | +1.7% ± 3.9 | +4.1% ± 10.9 | +2.0% ± 5.3 | +16.0% ± 5.7 |
| 2 | Grouped | +5.0% ± 4.0 | +3.4% ± 3.4 | -1.9% ± 8.3 | -1.0% ± 4.2 | +11.5% ± 5.3 |
| 2 | Re-paired | +5.0% ± 4.0 | +3.4% ± 3.4 | -1.9% ± 8.3 | -1.0% ± 4.2 | +11.5% ± 5.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 50.3% | 59.3% | +9.0 ± 0.8 | n/a |
| 0 | 47,600 | Grouped | 49.9% | 62.8% | +12.9 ± 1.0 | +3.9 ± 0.8 |
| 0 | 47,600 | Re-paired | 50.3% | 62.8% | +12.5 ± 1.0 | +3.5 ± 0.8 |
| 1 | 47,600 | One-shot | 49.9% | 56.2% | +6.3 ± 0.6 | n/a |
| 1 | 47,600 | Grouped | 50.1% | 60.4% | +10.3 ± 0.9 | +4.0 ± 0.8 |
| 1 | 47,600 | Re-paired | 49.9% | 60.4% | +10.4 ± 0.9 | +4.1 ± 0.7 |
| 2 | 47,600 | One-shot | 50.2% | 55.5% | +5.2 ± 0.7 | n/a |
| 2 | 47,600 | Grouped | 49.8% | 59.3% | +9.5 ± 0.9 | +4.3 ± 1.0 |
| 2 | 47,600 | Re-paired | 50.2% | 59.3% | +9.1 ± 0.9 | +3.9 ± 0.9 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 48.2% | 62.2% | +13.9 ± 3.5 | n/a |
| 0 | 875 | Grouped | 49.2% | 63.7% | +14.5 ± 3.8 | +0.5 ± 3.1 |
| 0 | 875 | Re-paired | 48.2% | 63.7% | +15.4 ± 4.6 | +1.5 ± 3.1 |
| 1 | 1,113 | One-shot | 50.1% | 61.2% | +11.1 ± 3.0 | n/a |
| 1 | 1,113 | Grouped | 50.9% | 59.9% | +9.1 ± 5.5 | -2.0 ± 4.4 |
| 1 | 1,113 | Re-paired | 50.1% | 59.9% | +9.8 ± 5.5 | -1.3 ± 4.3 |
| 2 | 861 | One-shot | 50.9% | 56.4% | +5.5 ± 4.4 | n/a |
| 2 | 861 | Grouped | 51.7% | 59.7% | +8.0 ± 4.8 | +2.4 ± 4.4 |
| 2 | 861 | Re-paired | 50.9% | 59.7% | +8.8 ± 3.7 | +3.3 ± 4.1 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 104,257 parameters.
