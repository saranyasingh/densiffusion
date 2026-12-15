# electricity, CSDI-size model, below30

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_csdi_size`, sampled with --group-below 30.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.09438 | 1227 | 2.056e+07 | 4534 | 0.07602 |
| 0 | Grouped | 0.09048 | 1182 | 2.238e+07 | 4731 | 0.07163 |
| 0 | Re-paired | 0.09048 | 1182 | 2.238e+07 | 4731 | 0.07184 |
| 1 | One-shot | 0.102 | 1333 | 2.426e+07 | 4926 | 0.08002 |
| 1 | Grouped | 0.09448 | 1241 | 2.139e+07 | 4625 | 0.07356 |
| 1 | Re-paired | 0.09448 | 1241 | 2.139e+07 | 4625 | 0.0737 |
| 2 | One-shot | 0.09243 | 1195 | 1.858e+07 | 4310 | 0.07485 |
| 2 | Grouped | 0.0833 | 1084 | 1.523e+07 | 3903 | 0.06496 |
| 2 | Re-paired | 0.0833 | 1084 | 1.523e+07 | 3903 | 0.06514 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -4.1% ± 4.0 | -3.7% ± 4.0 | +8.9% ± 14.8 | +4.3% ± 7.1 | -5.8% ± 5.4 |
| 0 | Re-paired | -4.1% ± 4.0 | -3.7% ± 4.0 | +8.9% ± 14.8 | +4.3% ± 7.1 | -5.5% ± 5.4 |
| 1 | Grouped | -7.4% ± 2.4 | -6.9% ± 2.3 | -11.8% ± 5.3 | -6.1% ± 2.8 | -8.1% ± 3.2 |
| 1 | Re-paired | -7.4% ± 2.4 | -6.9% ± 2.3 | -11.8% ± 5.3 | -6.1% ± 2.8 | -7.9% ± 3.2 |
| 2 | Grouped | -9.9% ± 3.4 | -9.3% ± 3.2 | -18.0% ± 6.6 | -9.4% ± 3.6 | -13.2% ± 4.3 |
| 2 | Re-paired | -9.9% ± 3.4 | -9.3% ± 3.2 | -18.0% ± 6.6 | -9.4% ± 3.6 | -13.0% ± 4.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 57.5% | 59.2% | +1.7 ± 0.7 | n/a |
| 0 | 47,600 | Grouped | 57.8% | 57.6% | -0.2 ± 0.6 | -1.9 ± 0.7 |
| 0 | 47,600 | Re-paired | 57.5% | 57.6% | +0.0 ± 0.7 | -1.6 ± 0.5 |
| 1 | 47,600 | One-shot | 58.6% | 58.9% | +0.3 ± 0.7 | n/a |
| 1 | 47,600 | Grouped | 58.9% | 56.9% | -1.9 ± 0.6 | -2.2 ± 0.7 |
| 1 | 47,600 | Re-paired | 58.6% | 56.9% | -1.7 ± 0.7 | -1.9 ± 0.6 |
| 2 | 47,600 | One-shot | 57.4% | 58.8% | +1.4 ± 0.7 | n/a |
| 2 | 47,600 | Grouped | 57.4% | 57.4% | -0.0 ± 0.6 | -1.4 ± 0.7 |
| 2 | 47,600 | Re-paired | 57.4% | 57.4% | +0.0 ± 0.6 | -1.4 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 60.7% | 61.4% | +0.7 ± 3.7 | n/a |
| 0 | 875 | Grouped | 50.1% | 55.8% | +5.7 ± 5.0 | +5.0 ± 6.5 |
| 0 | 875 | Re-paired | 60.7% | 55.8% | -4.9 ± 5.3 | -5.6 ± 6.0 |
| 1 | 1,113 | One-shot | 58.6% | 61.3% | +2.7 ± 3.5 | n/a |
| 1 | 1,113 | Grouped | 49.2% | 47.6% | -1.6 ± 3.2 | -4.2 ± 4.5 |
| 1 | 1,113 | Re-paired | 58.6% | 47.6% | -11.0 ± 2.9 | -13.7 ± 3.3 |
| 2 | 861 | One-shot | 57.7% | 61.1% | +3.4 ± 2.6 | n/a |
| 2 | 861 | Grouped | 50.3% | 46.3% | -4.0 ± 3.3 | -7.4 ± 3.9 |
| 2 | 861 | Re-paired | 57.7% | 46.3% | -11.3 ± 4.6 | -14.8 ± 4.3 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 413,633 parameters.
