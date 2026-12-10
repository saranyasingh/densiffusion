# electricity, CSDI-size model, spans_third

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 17.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.09438 | 1227 | 2.056e+07 | 4534 | 0.07602 |
| 0 | Grouped | 0.09303 | 1202 | 2.428e+07 | 4927 | 0.07382 |
| 0 | Re-paired | 0.09303 | 1202 | 2.428e+07 | 4927 | 0.07423 |
| 1 | One-shot | 0.102 | 1333 | 2.426e+07 | 4926 | 0.08002 |
| 1 | Grouped | 0.1024 | 1323 | 2.633e+07 | 5131 | 0.0822 |
| 1 | Re-paired | 0.1024 | 1323 | 2.633e+07 | 5131 | 0.08264 |
| 2 | One-shot | 0.09243 | 1195 | 1.858e+07 | 4310 | 0.07485 |
| 2 | Grouped | 0.08343 | 1076 | 1.572e+07 | 3965 | 0.06513 |
| 2 | Re-paired | 0.08343 | 1076 | 1.572e+07 | 3965 | 0.06525 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.4% ± 5.0 | -2.1% ± 4.9 | +18.1% ± 20.9 | +8.7% ± 9.6 | -2.9% ± 6.6 |
| 0 | Re-paired | -1.4% ± 5.0 | -2.1% ± 4.9 | +18.1% ± 20.9 | +8.7% ± 9.6 | -2.4% ± 6.7 |
| 1 | Grouped | +0.4% ± 3.7 | -0.7% ± 3.1 | +8.5% ± 10.2 | +4.2% ± 4.9 | +2.7% ± 5.0 |
| 1 | Re-paired | +0.4% ± 3.7 | -0.7% ± 3.1 | +8.5% ± 10.2 | +4.2% ± 4.9 | +3.3% ± 4.9 |
| 2 | Grouped | -9.7% ± 3.8 | -10.0% ± 3.4 | -15.4% ± 7.1 | -8.0% ± 3.9 | -13.0% ± 4.9 |
| 2 | Re-paired | -9.7% ± 3.8 | -10.0% ± 3.4 | -15.4% ± 7.1 | -8.0% ± 3.9 | -12.8% ± 4.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 57.5% | 59.2% | +1.7 ± 0.7 | n/a |
| 0 | 47,600 | Grouped | 58.8% | 57.5% | -1.4 ± 0.6 | -3.1 ± 0.7 |
| 0 | 47,600 | Re-paired | 57.5% | 57.5% | -0.1 ± 0.6 | -1.7 ± 0.6 |
| 1 | 47,600 | One-shot | 58.6% | 58.9% | +0.3 ± 0.7 | n/a |
| 1 | 47,600 | Grouped | 59.2% | 58.5% | -0.7 ± 0.6 | -1.0 ± 0.7 |
| 1 | 47,600 | Re-paired | 58.6% | 58.5% | -0.1 ± 0.7 | -0.3 ± 0.5 |
| 2 | 47,600 | One-shot | 57.4% | 58.8% | +1.4 ± 0.7 | n/a |
| 2 | 47,600 | Grouped | 58.1% | 57.0% | -1.1 ± 0.6 | -2.4 ± 0.7 |
| 2 | 47,600 | Re-paired | 57.4% | 57.0% | -0.3 ± 0.6 | -1.7 ± 0.6 |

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
