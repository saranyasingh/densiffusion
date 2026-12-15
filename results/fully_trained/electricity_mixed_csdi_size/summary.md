# electricity_mixed, CSDI-size model

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; 64 wide, 4 layers, 8 heads; 9,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.06449 | 1468 | 1.049e+07 | 3238 | 0.04389 |
| 0 | Grouped | 0.06279 | 1443 | 1.092e+07 | 3305 | 0.04013 |
| 0 | Re-paired | 0.06279 | 1443 | 1.092e+07 | 3305 | 0.04025 |
| 1 | One-shot | 0.06128 | 1418 | 1.156e+07 | 3400 | 0.04115 |
| 1 | Grouped | 0.0612 | 1414 | 1.117e+07 | 3342 | 0.04031 |
| 1 | Re-paired | 0.0612 | 1414 | 1.117e+07 | 3342 | 0.04019 |
| 2 | One-shot | 0.05749 | 1351 | 8.983e+06 | 2997 | 0.03595 |
| 2 | Grouped | 0.05787 | 1350 | 9.676e+06 | 3111 | 0.03484 |
| 2 | Re-paired | 0.05787 | 1350 | 9.676e+06 | 3111 | 0.03461 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -2.6% ± 3.4 | -1.7% ± 3.2 | +4.2% ± 12.4 | +2.1% ± 6.1 | -8.6% ± 5.5 |
| 0 | Re-paired | -2.6% ± 3.4 | -1.7% ± 3.2 | +4.2% ± 12.4 | +2.1% ± 6.1 | -8.3% ± 5.5 |
| 1 | Grouped | -0.1% ± 2.5 | -0.3% ± 2.5 | -3.3% ± 7.6 | -1.7% ± 3.9 | -2.1% ± 4.6 |
| 1 | Re-paired | -0.1% ± 2.5 | -0.3% ± 2.5 | -3.3% ± 7.6 | -1.7% ± 3.9 | -2.3% ± 4.5 |
| 2 | Grouped | +0.7% ± 2.3 | -0.1% ± 2.2 | +7.7% ± 8.7 | +3.8% ± 4.2 | -3.1% ± 3.5 |
| 2 | Re-paired | +0.7% ± 2.3 | -0.1% ± 2.2 | +7.7% ± 8.7 | +3.8% ± 4.2 | -3.7% ± 3.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 51.6% | 58.0% | +6.4 ± 1.3 | n/a |
| 0 | 20,084 | Grouped | 51.9% | 54.7% | +2.8 ± 0.9 | -3.5 ± 1.0 |
| 0 | 20,084 | Re-paired | 51.6% | 54.7% | +3.1 ± 0.9 | -3.3 ± 0.9 |
| 1 | 20,084 | One-shot | 51.6% | 55.2% | +3.6 ± 1.0 | n/a |
| 1 | 20,084 | Grouped | 51.1% | 55.3% | +4.2 ± 1.0 | +0.6 ± 1.0 |
| 1 | 20,084 | Re-paired | 51.6% | 55.3% | +3.6 ± 1.0 | +0.0 ± 0.8 |
| 2 | 20,084 | One-shot | 51.8% | 54.5% | +2.8 ± 0.8 | n/a |
| 2 | 20,084 | Grouped | 52.5% | 53.2% | +0.7 ± 0.8 | -2.0 ± 0.7 |
| 2 | 20,084 | Re-paired | 51.8% | 53.2% | +1.4 ± 0.6 | -1.3 ± 0.5 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 51.7% | 57.8% | +6.1 ± 3.1 | n/a |
| 0 | 623 | Grouped | 51.8% | 53.8% | +2.0 ± 3.3 | -4.1 ± 3.8 |
| 0 | 623 | Re-paired | 51.7% | 53.8% | +2.1 ± 2.8 | -4.0 ± 2.9 |
| 1 | 889 | One-shot | 50.6% | 54.3% | +3.8 ± 3.1 | n/a |
| 1 | 889 | Grouped | 51.2% | 50.6% | -0.6 ± 2.4 | -4.4 ± 2.8 |
| 1 | 889 | Re-paired | 50.6% | 50.6% | +0.1 ± 2.5 | -3.7 ± 2.7 |
| 2 | 350 | One-shot | 52.6% | 59.4% | +6.9 ± 1.7 | n/a |
| 2 | 350 | Grouped | 50.9% | 55.7% | +4.9 ± 3.0 | -2.0 ± 2.5 |
| 2 | 350 | Re-paired | 52.6% | 55.7% | +3.1 ± 2.8 | -3.7 ± 2.0 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 413,633 parameters.
