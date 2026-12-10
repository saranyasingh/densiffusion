# electricity, PriSTI, CSDI-size model, spans_third

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_pristi_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 17.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1404 | 1785 | 3.484e+07 | 5903 | 0.1204 |
| 0 | Grouped | 0.1183 | 1500 | 2.615e+07 | 5114 | 0.09848 |
| 0 | Re-paired | 0.1183 | 1500 | 2.615e+07 | 5114 | 0.09849 |
| 1 | One-shot | 0.1501 | 1894 | 4.004e+07 | 6327 | 0.1302 |
| 1 | Grouped | 0.1239 | 1573 | 2.714e+07 | 5210 | 0.1044 |
| 1 | Re-paired | 0.1239 | 1573 | 2.714e+07 | 5210 | 0.1048 |
| 2 | One-shot | 0.1658 | 2065 | 4.711e+07 | 6864 | 0.1477 |
| 2 | Grouped | 0.1261 | 1589 | 2.802e+07 | 5294 | 0.1074 |
| 2 | Re-paired | 0.1261 | 1589 | 2.802e+07 | 5294 | 0.1074 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -15.7% ± 3.1 | -16.0% ± 2.8 | -24.9% ± 5.3 | -13.4% ± 3.1 | -18.2% ± 3.7 |
| 0 | Re-paired | -15.7% ± 3.1 | -16.0% ± 2.8 | -24.9% ± 5.3 | -13.4% ± 3.1 | -18.2% ± 3.7 |
| 1 | Grouped | -17.5% ± 3.5 | -17.0% ± 3.2 | -32.2% ± 6.2 | -17.7% ± 3.8 | -19.8% ± 4.0 |
| 1 | Re-paired | -17.5% ± 3.5 | -17.0% ± 3.2 | -32.2% ± 6.2 | -17.7% ± 3.8 | -19.5% ± 4.0 |
| 2 | Grouped | -23.9% ± 2.8 | -23.0% ± 2.6 | -40.5% ± 4.3 | -22.9% ± 2.8 | -27.3% ± 3.2 |
| 2 | Re-paired | -23.9% ± 2.8 | -23.0% ± 2.6 | -40.5% ± 4.3 | -22.9% ± 2.8 | -27.3% ± 3.2 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 50.0% | 58.0% | +8.0 ± 0.9 | n/a |
| 0 | 47,600 | Grouped | 50.0% | 55.7% | +5.7 ± 0.7 | -2.3 ± 0.7 |
| 0 | 47,600 | Re-paired | 50.0% | 55.7% | +5.7 ± 0.7 | -2.3 ± 0.7 |
| 1 | 47,600 | One-shot | 50.2% | 58.7% | +8.5 ± 0.9 | n/a |
| 1 | 47,600 | Grouped | 50.0% | 56.7% | +6.7 ± 0.7 | -1.8 ± 0.8 |
| 1 | 47,600 | Re-paired | 50.2% | 56.7% | +6.4 ± 0.7 | -2.1 ± 0.7 |
| 2 | 47,600 | One-shot | 49.9% | 60.6% | +10.6 ± 1.0 | n/a |
| 2 | 47,600 | Grouped | 50.0% | 57.8% | +7.8 ± 0.8 | -2.9 ± 0.7 |
| 2 | 47,600 | Re-paired | 49.9% | 57.8% | +7.8 ± 0.8 | -2.8 ± 0.6 |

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
