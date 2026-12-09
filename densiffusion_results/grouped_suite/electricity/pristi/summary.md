# electricity, pristi

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series.

Settings id `bfdab415f482`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1641 | 2198 | 5.464e+07 | 7392 | 0.1372 |
| 0 | Grouped | 0.1719 | 2228 | 5.4e+07 | 7349 | 0.1505 |
| 0 | Re-paired | 0.1719 | 2228 | 5.4e+07 | 7349 | 0.1506 |
| 1 | One-shot | 0.146 | 2000 | 4.52e+07 | 6723 | 0.1148 |
| 1 | Grouped | 0.1565 | 2039 | 4.756e+07 | 6897 | 0.1336 |
| 1 | Re-paired | 0.1565 | 2039 | 4.756e+07 | 6897 | 0.1337 |
| 2 | One-shot | 0.147 | 1953 | 4.456e+07 | 6675 | 0.1187 |
| 2 | Grouped | 0.1527 | 1997 | 4.262e+07 | 6528 | 0.1302 |
| 2 | Re-paired | 0.1527 | 1997 | 4.262e+07 | 6528 | 0.1301 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +4.7% ± 3.4 | +1.3% ± 3.1 | -1.2% ± 8.1 | -0.6% ± 4.1 | +9.7% ± 4.4 |
| 0 | Re-paired | +4.7% ± 3.4 | +1.3% ± 3.1 | -1.2% ± 8.1 | -0.6% ± 4.1 | +9.8% ± 4.4 |
| 1 | Grouped | +7.2% ± 4.2 | +2.0% ± 3.8 | +5.2% ± 10.9 | +2.6% ± 5.3 | +16.3% ± 5.6 |
| 1 | Re-paired | +7.2% ± 4.2 | +2.0% ± 3.8 | +5.2% ± 10.9 | +2.6% ± 5.3 | +16.4% ± 5.6 |
| 2 | Grouped | +3.8% ± 3.9 | +2.3% ± 3.3 | -4.4% ± 8.1 | -2.2% ± 4.2 | +9.7% ± 5.2 |
| 2 | Re-paired | +3.8% ± 3.9 | +2.3% ± 3.3 | -4.4% ± 8.1 | -2.2% ± 4.2 | +9.6% ± 5.2 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 50.2% | 59.1% | +8.9 ± 0.7 | n/a |
| 0 | 47,600 | Grouped | 49.9% | 62.8% | +12.9 ± 1.0 | +4.0 ± 0.8 |
| 0 | 47,600 | Re-paired | 50.2% | 62.8% | +12.7 ± 1.0 | +3.7 ± 0.8 |
| 1 | 47,600 | One-shot | 49.9% | 56.1% | +6.2 ± 0.7 | n/a |
| 1 | 47,600 | Grouped | 50.1% | 60.1% | +10.0 ± 0.9 | +3.8 ± 0.8 |
| 1 | 47,600 | Re-paired | 49.9% | 60.1% | +10.2 ± 1.0 | +4.0 ± 0.8 |
| 2 | 47,600 | One-shot | 50.3% | 55.5% | +5.2 ± 0.6 | n/a |
| 2 | 47,600 | Grouped | 49.8% | 59.3% | +9.4 ± 0.9 | +4.2 ± 1.0 |
| 2 | 47,600 | Re-paired | 50.3% | 59.3% | +9.0 ± 0.9 | +3.8 ± 0.9 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 48.7% | 62.5% | +13.8 ± 3.0 | n/a |
| 0 | 875 | Grouped | 49.5% | 64.6% | +15.1 ± 4.1 | +1.3 ± 3.5 |
| 0 | 875 | Re-paired | 48.7% | 64.6% | +15.9 ± 4.7 | +2.1 ± 3.5 |
| 1 | 1,113 | One-shot | 49.7% | 62.4% | +12.7 ± 2.8 | n/a |
| 1 | 1,113 | Grouped | 50.5% | 59.3% | +8.8 ± 5.5 | -4.0 ± 4.5 |
| 1 | 1,113 | Re-paired | 49.7% | 59.3% | +9.6 ± 5.4 | -3.1 ± 4.3 |
| 2 | 861 | One-shot | 51.6% | 57.5% | +5.9 ± 4.0 | n/a |
| 2 | 861 | Grouped | 51.5% | 59.0% | +7.5 ± 5.2 | +1.6 ± 5.3 |
| 2 | 861 | Re-paired | 51.6% | 59.0% | +7.4 ± 4.0 | +1.5 ± 4.8 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 104,257 parameters.
