# electricity, PriSTI, CSDI-size model, spans

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_pristi_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1404 | 1785 | 3.484e+07 | 5903 | 0.1204 |
| 0 | Grouped | 0.1204 | 1526 | 2.66e+07 | 5157 | 0.1003 |
| 0 | Re-paired | 0.1204 | 1526 | 2.66e+07 | 5157 | 0.1002 |
| 1 | One-shot | 0.1501 | 1894 | 4.004e+07 | 6327 | 0.1302 |
| 1 | Grouped | 0.1261 | 1623 | 3.026e+07 | 5501 | 0.106 |
| 1 | Re-paired | 0.1261 | 1623 | 3.026e+07 | 5501 | 0.1064 |
| 2 | One-shot | 0.1658 | 2065 | 4.711e+07 | 6864 | 0.1477 |
| 2 | Grouped | 0.1314 | 1658 | 3.124e+07 | 5589 | 0.1125 |
| 2 | Re-paired | 0.1314 | 1658 | 3.124e+07 | 5589 | 0.1124 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -14.2% ± 3.1 | -14.5% ± 2.9 | -23.7% ± 5.0 | -12.6% ± 2.9 | -16.8% ± 3.7 |
| 0 | Re-paired | -14.2% ± 3.1 | -14.5% ± 2.9 | -23.7% ± 5.0 | -12.6% ± 2.9 | -16.8% ± 3.7 |
| 1 | Grouped | -16.0% ± 3.5 | -14.3% ± 3.3 | -24.4% ± 6.6 | -13.1% ± 3.8 | -18.6% ± 4.0 |
| 1 | Re-paired | -16.0% ± 3.5 | -14.3% ± 3.3 | -24.4% ± 6.6 | -13.1% ± 3.8 | -18.2% ± 4.0 |
| 2 | Grouped | -20.8% ± 3.0 | -19.7% ± 2.9 | -33.7% ± 4.6 | -18.6% ± 2.8 | -23.8% ± 3.4 |
| 2 | Re-paired | -20.8% ± 3.0 | -19.7% ± 2.9 | -33.7% ± 4.6 | -18.6% ± 2.8 | -23.9% ± 3.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 50.0% | 58.0% | +8.0 ± 0.9 | n/a |
| 0 | 47,600 | Grouped | 49.9% | 55.7% | +5.8 ± 0.7 | -2.2 ± 0.7 |
| 0 | 47,600 | Re-paired | 50.0% | 55.7% | +5.7 ± 0.6 | -2.3 ± 0.7 |
| 1 | 47,600 | One-shot | 50.2% | 58.7% | +8.5 ± 0.9 | n/a |
| 1 | 47,600 | Grouped | 50.2% | 56.9% | +6.8 ± 0.8 | -1.7 ± 0.8 |
| 1 | 47,600 | Re-paired | 50.2% | 56.9% | +6.7 ± 0.8 | -1.8 ± 0.7 |
| 2 | 47,600 | One-shot | 49.9% | 60.6% | +10.6 ± 1.0 | n/a |
| 2 | 47,600 | Grouped | 50.1% | 57.6% | +7.5 ± 0.7 | -3.2 ± 0.6 |
| 2 | 47,600 | Re-paired | 49.9% | 57.6% | +7.6 ± 0.7 | -3.0 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 0 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 0 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 1 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 1 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 1 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 2 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 2 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 2 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 363,713 parameters.
