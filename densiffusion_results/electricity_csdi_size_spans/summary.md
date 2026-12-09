# electricity, CSDI-size model, spans

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.09438 | 1227 | 2.056e+07 | 4534 | 0.07602 |
| 0 | Grouped | 0.09189 | 1204 | 2.32e+07 | 4817 | 0.07283 |
| 0 | Re-paired | 0.09189 | 1204 | 2.32e+07 | 4817 | 0.07305 |
| 1 | One-shot | 0.102 | 1333 | 2.426e+07 | 4926 | 0.08002 |
| 1 | Grouped | 0.09658 | 1267 | 2.33e+07 | 4827 | 0.0763 |
| 1 | Re-paired | 0.09658 | 1267 | 2.33e+07 | 4827 | 0.0767 |
| 2 | One-shot | 0.09243 | 1195 | 1.858e+07 | 4310 | 0.07485 |
| 2 | Grouped | 0.08573 | 1120 | 1.816e+07 | 4261 | 0.06724 |
| 2 | Re-paired | 0.08573 | 1120 | 1.816e+07 | 4261 | 0.06738 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -2.6% ± 4.8 | -1.9% ± 4.7 | +12.9% ± 15.0 | +6.2% ± 7.0 | -4.2% ± 6.3 |
| 0 | Re-paired | -2.6% ± 4.8 | -1.9% ± 4.7 | +12.9% ± 15.0 | +6.2% ± 7.0 | -3.9% ± 6.4 |
| 1 | Grouped | -5.4% ± 3.5 | -4.9% ± 3.0 | -4.0% ± 9.8 | -2.0% ± 5.0 | -4.6% ± 4.7 |
| 1 | Re-paired | -5.4% ± 3.5 | -4.9% ± 3.0 | -4.0% ± 9.8 | -2.0% ± 5.0 | -4.1% ± 4.7 |
| 2 | Grouped | -7.2% ± 4.2 | -6.3% ± 4.3 | -2.2% ± 14.3 | -1.1% ± 7.2 | -10.2% ± 5.5 |
| 2 | Re-paired | -7.2% ± 4.2 | -6.3% ± 4.3 | -2.2% ± 14.3 | -1.1% ± 7.2 | -10.0% ± 5.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 57.5% | 59.2% | +1.7 ± 0.7 | n/a |
| 0 | 47,600 | Grouped | 58.3% | 57.0% | -1.2 ± 0.7 | -2.9 ± 0.7 |
| 0 | 47,600 | Re-paired | 57.5% | 57.0% | -0.5 ± 0.6 | -2.2 ± 0.6 |
| 1 | 47,600 | One-shot | 58.6% | 58.9% | +0.3 ± 0.7 | n/a |
| 1 | 47,600 | Grouped | 59.9% | 57.8% | -2.1 ± 0.6 | -2.4 ± 0.7 |
| 1 | 47,600 | Re-paired | 58.6% | 57.8% | -0.8 ± 0.7 | -1.1 ± 0.6 |
| 2 | 47,600 | One-shot | 57.4% | 58.8% | +1.4 ± 0.7 | n/a |
| 2 | 47,600 | Grouped | 57.3% | 57.4% | +0.1 ± 0.6 | -1.3 ± 0.7 |
| 2 | 47,600 | Re-paired | 57.4% | 57.4% | +0.0 ± 0.6 | -1.3 ± 0.6 |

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

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 413,633 parameters.
