# electricity_mixed, CSDI-size model, cells

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_csdi_size`, sampled with --group-mode cells.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.06449 | 1468 | 1.049e+07 | 3238 | 0.04389 |
| 0 | Grouped | 0.08824 | 1976 | 2.409e+07 | 4908 | 0.06878 |
| 0 | Re-paired | 0.08824 | 1976 | 2.409e+07 | 4908 | 0.06862 |
| 1 | One-shot | 0.06128 | 1418 | 1.156e+07 | 3400 | 0.04115 |
| 1 | Grouped | 0.08746 | 1949 | 2.76e+07 | 5254 | 0.06849 |
| 1 | Re-paired | 0.08746 | 1949 | 2.76e+07 | 5254 | 0.0687 |
| 2 | One-shot | 0.05749 | 1351 | 8.983e+06 | 2997 | 0.03595 |
| 2 | Grouped | 0.08756 | 1963 | 2.458e+07 | 4958 | 0.06976 |
| 2 | Re-paired | 0.08756 | 1963 | 2.458e+07 | 4958 | 0.06949 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +36.8% ± 10.4 | +34.6% ± 9.4 | +129.7% ± 49.9 | +51.6% ± 16.5 | +56.7% ± 20.8 |
| 0 | Re-paired | +36.8% ± 10.4 | +34.6% ± 9.4 | +129.7% ± 49.9 | +51.6% ± 16.5 | +56.4% ± 20.8 |
| 1 | Grouped | +42.7% ± 10.8 | +37.5% ± 9.3 | +138.8% ± 50.4 | +54.5% ± 16.3 | +66.4% ± 21.5 |
| 1 | Re-paired | +42.7% ± 10.8 | +37.5% ± 9.3 | +138.8% ± 50.4 | +54.5% ± 16.3 | +67.0% ± 21.5 |
| 2 | Grouped | +52.3% ± 9.4 | +45.3% ± 7.8 | +173.7% ± 41.0 | +65.4% ± 12.4 | +94.0% ± 19.9 |
| 2 | Re-paired | +52.3% ± 9.4 | +45.3% ± 7.8 | +173.7% ± 41.0 | +65.4% ± 12.4 | +93.3% ± 19.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 51.6% | 58.0% | +6.4 ± 1.3 | n/a |
| 0 | 20,084 | Grouped | 50.6% | 61.0% | +10.4 ± 1.1 | +4.0 ± 1.8 |
| 0 | 20,084 | Re-paired | 51.6% | 61.0% | +9.4 ± 1.0 | +3.0 ± 1.7 |
| 1 | 20,084 | One-shot | 51.6% | 55.2% | +3.6 ± 1.0 | n/a |
| 1 | 20,084 | Grouped | 50.4% | 58.9% | +8.5 ± 1.3 | +4.8 ± 1.4 |
| 1 | 20,084 | Re-paired | 51.6% | 58.9% | +7.2 ± 1.3 | +3.6 ± 1.4 |
| 2 | 20,084 | One-shot | 51.8% | 54.5% | +2.8 ± 0.8 | n/a |
| 2 | 20,084 | Grouped | 50.6% | 61.5% | +10.9 ± 1.3 | +8.1 ± 1.6 |
| 2 | 20,084 | Re-paired | 51.8% | 61.5% | +9.8 ± 1.3 | +7.0 ± 1.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 13,444 | One-shot | 51.6% | 57.8% | +6.1 ± 1.3 | n/a |
| 0 | 13,444 | Grouped | 50.0% | 61.0% | +11.0 ± 1.2 | +4.8 ± 1.8 |
| 0 | 13,444 | Re-paired | 51.6% | 61.0% | +9.3 ± 1.0 | +3.2 ± 1.7 |
| 1 | 13,397 | One-shot | 51.6% | 55.1% | +3.6 ± 1.0 | n/a |
| 1 | 13,397 | Grouped | 49.8% | 59.2% | +9.4 ± 1.4 | +5.8 ± 1.5 |
| 1 | 13,397 | Re-paired | 51.6% | 59.2% | +7.6 ± 1.4 | +4.1 ± 1.5 |
| 2 | 13,317 | One-shot | 51.8% | 54.7% | +2.9 ± 0.8 | n/a |
| 2 | 13,317 | Grouped | 49.7% | 61.8% | +12.0 ± 1.4 | +9.1 ± 1.7 |
| 2 | 13,317 | Re-paired | 51.8% | 61.8% | +9.9 ± 1.4 | +7.0 ± 1.6 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 413,633 parameters.
