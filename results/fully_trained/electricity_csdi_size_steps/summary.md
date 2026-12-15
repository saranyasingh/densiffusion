# electricity, CSDI-size model, steps

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_csdi_size`, sampled with --group-mode steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.09438 | 1227 | 2.056e+07 | 4534 | 0.07602 |
| 0 | Grouped | 0.09664 | 1238 | 2.253e+07 | 4746 | 0.07869 |
| 0 | Re-paired | 0.09664 | 1238 | 2.253e+07 | 4746 | 0.07885 |
| 1 | One-shot | 0.102 | 1333 | 2.426e+07 | 4926 | 0.08002 |
| 1 | Grouped | 0.09743 | 1261 | 2.391e+07 | 4890 | 0.07923 |
| 1 | Re-paired | 0.09743 | 1261 | 2.391e+07 | 4890 | 0.0793 |
| 2 | One-shot | 0.09243 | 1195 | 1.858e+07 | 4310 | 0.07485 |
| 2 | Grouped | 0.09023 | 1159 | 2.005e+07 | 4477 | 0.07281 |
| 2 | Re-paired | 0.09023 | 1159 | 2.005e+07 | 4477 | 0.073 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +2.4% ± 6.2 | +0.9% ± 5.6 | +9.6% ± 21.2 | +4.7% ± 10.1 | +3.5% ± 8.3 |
| 0 | Re-paired | +2.4% ± 6.2 | +0.9% ± 5.6 | +9.6% ± 21.2 | +4.7% ± 10.1 | +3.7% ± 8.3 |
| 1 | Grouped | -4.5% ± 5.2 | -5.4% ± 4.5 | -1.4% ± 18.6 | -0.7% ± 9.4 | -1.0% ± 7.0 |
| 1 | Re-paired | -4.5% ± 5.2 | -5.4% ± 4.5 | -1.4% ± 18.6 | -0.7% ± 9.4 | -0.9% ± 7.0 |
| 2 | Grouped | -2.4% ± 6.4 | -3.0% ± 5.8 | +7.9% ± 22.1 | +3.9% ± 10.6 | -2.7% ± 8.5 |
| 2 | Re-paired | -2.4% ± 6.4 | -3.0% ± 5.8 | +7.9% ± 22.1 | +3.9% ± 10.6 | -2.5% ± 8.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 57.5% | 59.2% | +1.7 ± 0.7 | n/a |
| 0 | 47,600 | Grouped | 57.0% | 57.2% | +0.2 ± 0.5 | -1.4 ± 0.8 |
| 0 | 47,600 | Re-paired | 57.5% | 57.2% | -0.3 ± 0.6 | -2.0 ± 0.7 |
| 1 | 47,600 | One-shot | 58.6% | 58.9% | +0.3 ± 0.7 | n/a |
| 1 | 47,600 | Grouped | 58.0% | 57.4% | -0.7 ± 0.5 | -0.9 ± 0.9 |
| 1 | 47,600 | Re-paired | 58.6% | 57.4% | -1.2 ± 0.6 | -1.5 ± 0.7 |
| 2 | 47,600 | One-shot | 57.4% | 58.8% | +1.4 ± 0.7 | n/a |
| 2 | 47,600 | Grouped | 56.8% | 57.9% | +1.2 ± 0.6 | -0.2 ± 0.8 |
| 2 | 47,600 | Re-paired | 57.4% | 57.9% | +0.6 ± 0.6 | -0.8 ± 0.8 |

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
