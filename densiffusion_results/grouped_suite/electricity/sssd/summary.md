# electricity, sssd

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series.

Settings id `38150ae12d54`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1783 | 2224 | 5.817e+07 | 7627 | 0.1524 |
| 0 | Grouped | 0.1678 | 2081 | 5.773e+07 | 7598 | 0.1434 |
| 0 | Re-paired | 0.1678 | 2081 | 5.773e+07 | 7598 | 0.1438 |
| 1 | One-shot | 0.1536 | 1955 | 4.323e+07 | 6575 | 0.1248 |
| 1 | Grouped | 0.1503 | 1885 | 4.647e+07 | 6817 | 0.1257 |
| 1 | Re-paired | 0.1503 | 1885 | 4.647e+07 | 6817 | 0.1255 |
| 2 | One-shot | 0.1556 | 1997 | 4.142e+07 | 6436 | 0.1226 |
| 2 | Grouped | 0.1523 | 1917 | 4.52e+07 | 6723 | 0.1231 |
| 2 | Re-paired | 0.1523 | 1917 | 4.52e+07 | 6723 | 0.1232 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.9% ± 2.0 | -6.4% ± 2.0 | -0.7% ± 4.3 | -0.4% ± 2.2 | -5.9% ± 2.5 |
| 0 | Re-paired | -5.9% ± 2.0 | -6.4% ± 2.0 | -0.7% ± 4.3 | -0.4% ± 2.2 | -5.6% ± 2.5 |
| 1 | Grouped | -2.2% ± 1.7 | -3.6% ± 1.4 | +7.5% ± 4.1 | +3.7% ± 2.0 | +0.7% ± 2.2 |
| 1 | Re-paired | -2.2% ± 1.7 | -3.6% ± 1.4 | +7.5% ± 4.1 | +3.7% ± 2.0 | +0.6% ± 2.2 |
| 2 | Grouped | -2.1% ± 2.5 | -4.0% ± 2.2 | +9.1% ± 5.0 | +4.5% ± 2.4 | +0.4% ± 3.6 |
| 2 | Re-paired | -2.1% ± 2.5 | -4.0% ± 2.2 | +9.1% ± 5.0 | +4.5% ± 2.4 | +0.5% ± 3.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 54.9% | 61.0% | +6.2 ± 0.8 | n/a |
| 0 | 47,600 | Grouped | 55.0% | 60.7% | +5.6 ± 0.7 | -0.6 ± 0.7 |
| 0 | 47,600 | Re-paired | 54.9% | 60.7% | +5.8 ± 0.7 | -0.4 ± 0.7 |
| 1 | 47,600 | One-shot | 56.2% | 60.7% | +4.5 ± 0.8 | n/a |
| 1 | 47,600 | Grouped | 55.4% | 61.6% | +6.1 ± 0.7 | +1.6 ± 0.7 |
| 1 | 47,600 | Re-paired | 56.2% | 61.6% | +5.4 ± 0.8 | +0.9 ± 0.5 |
| 2 | 47,600 | One-shot | 55.6% | 60.5% | +4.9 ± 1.0 | n/a |
| 2 | 47,600 | Grouped | 55.0% | 59.0% | +4.0 ± 0.7 | -1.0 ± 0.8 |
| 2 | 47,600 | Re-paired | 55.6% | 59.0% | +3.4 ± 0.7 | -1.5 ± 0.8 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 54.3% | 63.1% | +8.8 ± 3.1 | n/a |
| 0 | 875 | Grouped | 50.8% | 59.3% | +8.5 ± 3.2 | -0.3 ± 3.4 |
| 0 | 875 | Re-paired | 54.3% | 59.3% | +5.0 ± 2.1 | -3.8 ± 2.1 |
| 1 | 1,113 | One-shot | 57.5% | 59.6% | +2.1 ± 5.3 | n/a |
| 1 | 1,113 | Grouped | 48.8% | 59.4% | +10.6 ± 2.9 | +8.5 ± 5.3 |
| 1 | 1,113 | Re-paired | 57.5% | 59.4% | +1.9 ± 3.3 | -0.2 ± 4.0 |
| 2 | 861 | One-shot | 54.5% | 61.7% | +7.1 ± 5.8 | n/a |
| 2 | 861 | Grouped | 51.7% | 47.9% | -3.8 ± 3.6 | -11.0 ± 6.5 |
| 2 | 861 | Re-paired | 54.5% | 47.9% | -6.7 ± 3.3 | -13.8 ± 7.0 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 79,688 parameters.
