# electricity_mixed, CSDI-size model, below30

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_csdi_size`, sampled with --group-below 30.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.06449 | 1468 | 1.049e+07 | 3238 | 0.04389 |
| 0 | Grouped | 0.06188 | 1417 | 9.837e+06 | 3136 | 0.03881 |
| 0 | Re-paired | 0.06188 | 1417 | 9.837e+06 | 3136 | 0.03879 |
| 1 | One-shot | 0.06128 | 1418 | 1.156e+07 | 3400 | 0.04115 |
| 1 | Grouped | 0.05978 | 1392 | 1.001e+07 | 3163 | 0.03853 |
| 1 | Re-paired | 0.05978 | 1392 | 1.001e+07 | 3163 | 0.03847 |
| 2 | One-shot | 0.05749 | 1351 | 8.983e+06 | 2997 | 0.03595 |
| 2 | Grouped | 0.05663 | 1328 | 8.945e+06 | 2991 | 0.03376 |
| 2 | Re-paired | 0.05663 | 1328 | 8.945e+06 | 2991 | 0.03362 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -4.1% ± 3.4 | -3.5% ± 3.2 | -6.2% ± 11.6 | -3.1% ± 6.0 | -11.6% ± 5.2 |
| 0 | Re-paired | -4.1% ± 3.4 | -3.5% ± 3.2 | -6.2% ± 11.6 | -3.1% ± 6.0 | -11.6% ± 5.4 |
| 1 | Grouped | -2.4% ± 3.9 | -1.8% ± 4.0 | -13.4% ± 13.4 | -7.0% ± 7.2 | -6.4% ± 6.2 |
| 1 | Re-paired | -2.4% ± 3.9 | -1.8% ± 4.0 | -13.4% ± 13.4 | -7.0% ± 7.2 | -6.5% ± 6.1 |
| 2 | Grouped | -1.5% ± 1.9 | -1.7% ± 2.0 | -0.4% ± 6.1 | -0.2% ± 3.1 | -6.1% ± 3.0 |
| 2 | Re-paired | -1.5% ± 1.9 | -1.7% ± 2.0 | -0.4% ± 6.1 | -0.2% ± 3.1 | -6.5% ± 3.0 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 51.6% | 58.0% | +6.4 ± 1.3 | n/a |
| 0 | 20,084 | Grouped | 51.3% | 54.8% | +3.5 ± 0.8 | -2.9 ± 0.9 |
| 0 | 20,084 | Re-paired | 51.6% | 54.8% | +3.2 ± 0.9 | -3.2 ± 0.8 |
| 1 | 20,084 | One-shot | 51.6% | 55.2% | +3.6 ± 1.0 | n/a |
| 1 | 20,084 | Grouped | 50.9% | 54.7% | +3.8 ± 1.0 | +0.2 ± 0.8 |
| 1 | 20,084 | Re-paired | 51.6% | 54.7% | +3.1 ± 1.0 | -0.5 ± 0.7 |
| 2 | 20,084 | One-shot | 51.8% | 54.5% | +2.8 ± 0.8 | n/a |
| 2 | 20,084 | Grouped | 52.1% | 53.5% | +1.4 ± 0.7 | -1.4 ± 0.8 |
| 2 | 20,084 | Re-paired | 51.8% | 53.5% | +1.7 ± 0.6 | -1.1 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 51.7% | 57.8% | +6.1 ± 3.1 | n/a |
| 0 | 623 | Grouped | 48.7% | 55.9% | +7.1 ± 2.5 | +1.0 ± 2.8 |
| 0 | 623 | Re-paired | 51.7% | 55.9% | +4.2 ± 3.0 | -1.9 ± 1.7 |
| 1 | 889 | One-shot | 50.6% | 54.3% | +3.8 ± 3.1 | n/a |
| 1 | 889 | Grouped | 51.0% | 54.2% | +3.2 ± 2.2 | -0.6 ± 1.7 |
| 1 | 889 | Re-paired | 50.6% | 54.2% | +3.7 ± 2.6 | -0.1 ± 1.0 |
| 2 | 350 | One-shot | 52.6% | 59.4% | +6.9 ± 1.7 | n/a |
| 2 | 350 | Grouped | 52.1% | 53.7% | +1.6 ± 2.6 | -5.3 ± 3.0 |
| 2 | 350 | Re-paired | 52.6% | 53.7% | +1.1 ± 2.9 | -5.7 ± 1.8 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 413,633 parameters.
