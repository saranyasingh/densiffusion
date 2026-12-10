# electricity_mixed, CSDI-size model, draws12

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.05924 | 1422 | 1.04e+07 | 3225 | 0.04017 |
| 0 | Grouped | 0.05696 | 1378 | 9.825e+06 | 3134 | 0.03713 |
| 0 | Re-paired | 0.05696 | 1378 | 9.825e+06 | 3134 | 0.03713 |
| 1 | One-shot | 0.05575 | 1348 | 9.762e+06 | 3124 | 0.03694 |
| 1 | Grouped | 0.05466 | 1339 | 9.885e+06 | 3144 | 0.03536 |
| 1 | Re-paired | 0.05466 | 1339 | 9.885e+06 | 3144 | 0.03535 |
| 2 | One-shot | 0.05545 | 1380 | 1.044e+07 | 3232 | 0.0361 |
| 2 | Grouped | 0.05324 | 1310 | 8.821e+06 | 2970 | 0.03144 |
| 2 | Re-paired | 0.05324 | 1310 | 8.821e+06 | 2970 | 0.03151 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.8% ± 2.1 | -3.2% ± 2.1 | -5.5% ± 9.1 | -2.8% ± 4.7 | -7.6% ± 3.6 |
| 0 | Re-paired | -3.8% ± 2.1 | -3.2% ± 2.1 | -5.5% ± 9.1 | -2.8% ± 4.7 | -7.6% ± 3.5 |
| 1 | Grouped | -2.0% ± 1.9 | -0.7% ± 2.2 | +1.3% ± 8.7 | +0.6% ± 4.3 | -4.3% ± 3.6 |
| 1 | Re-paired | -2.0% ± 1.9 | -0.7% ± 2.2 | +1.3% ± 8.7 | +0.6% ± 4.3 | -4.3% ± 3.4 |
| 2 | Grouped | -4.0% ± 2.3 | -5.0% ± 2.2 | -15.5% ± 7.6 | -8.1% ± 4.1 | -12.9% ± 3.6 |
| 2 | Re-paired | -4.0% ± 2.3 | -5.0% ± 2.2 | -15.5% ± 7.6 | -8.1% ± 4.1 | -12.7% ± 3.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 51.7% | 57.5% | +5.8 ± 1.1 | n/a |
| 0 | 20,084 | Grouped | 51.5% | 55.8% | +4.2 ± 1.0 | -1.6 ± 0.5 |
| 0 | 20,084 | Re-paired | 51.7% | 55.8% | +4.1 ± 0.9 | -1.8 ± 0.5 |
| 1 | 20,084 | One-shot | 51.9% | 55.8% | +4.0 ± 1.0 | n/a |
| 1 | 20,084 | Grouped | 51.8% | 55.0% | +3.2 ± 1.1 | -0.7 ± 0.5 |
| 1 | 20,084 | Re-paired | 51.9% | 55.0% | +3.1 ± 1.1 | -0.8 ± 0.5 |
| 2 | 20,084 | One-shot | 51.9% | 55.8% | +3.9 ± 0.8 | n/a |
| 2 | 20,084 | Grouped | 51.5% | 54.2% | +2.7 ± 0.8 | -1.2 ± 0.5 |
| 2 | 20,084 | Re-paired | 51.9% | 54.2% | +2.3 ± 0.8 | -1.6 ± 0.5 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 51.3% | 57.3% | +6.0 ± 2.2 | n/a |
| 0 | 623 | Grouped | 50.2% | 52.3% | +2.1 ± 2.5 | -3.9 ± 1.6 |
| 0 | 623 | Re-paired | 51.3% | 52.3% | +1.0 ± 2.4 | -5.0 ± 1.5 |
| 1 | 889 | One-shot | 53.2% | 56.6% | +3.4 ± 3.2 | n/a |
| 1 | 889 | Grouped | 49.3% | 54.1% | +4.8 ± 2.1 | +1.4 ± 2.9 |
| 1 | 889 | Re-paired | 53.2% | 54.1% | +0.9 ± 2.5 | -2.5 ± 2.2 |
| 2 | 350 | One-shot | 51.9% | 58.9% | +7.0 ± 2.0 | n/a |
| 2 | 350 | Grouped | 49.7% | 54.6% | +4.9 ± 3.5 | -2.1 ± 5.3 |
| 2 | 350 | Re-paired | 51.9% | 54.6% | +2.7 ± 1.8 | -4.3 ± 3.7 |

Scored: 54 windows, 5,781 cells, 12 draws per window. Model: 413,633 parameters.
