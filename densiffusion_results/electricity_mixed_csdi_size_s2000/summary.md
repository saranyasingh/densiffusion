# electricity_mixed, CSDI-size model

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; 64 wide, 4 layers, 8 heads; 2,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.07202 | 1662 | 1.345e+07 | 3668 | 0.05207 |
| 0 | Grouped | 0.0681 | 1578 | 1.329e+07 | 3645 | 0.0461 |
| 0 | Re-paired | 0.0681 | 1578 | 1.329e+07 | 3645 | 0.04647 |
| 1 | One-shot | 0.07124 | 1664 | 1.43e+07 | 3782 | 0.05069 |
| 1 | Grouped | 0.06781 | 1571 | 1.341e+07 | 3662 | 0.04671 |
| 1 | Re-paired | 0.06781 | 1571 | 1.341e+07 | 3662 | 0.0464 |
| 2 | One-shot | 0.06472 | 1503 | 1.178e+07 | 3433 | 0.04182 |
| 2 | Grouped | 0.06472 | 1492 | 1.227e+07 | 3503 | 0.04059 |
| 2 | Re-paired | 0.06472 | 1492 | 1.227e+07 | 3503 | 0.04042 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.4% ± 4.0 | -5.0% ± 3.8 | -1.2% ± 12.1 | -0.6% ± 6.1 | -11.5% ± 6.2 |
| 0 | Re-paired | -5.4% ± 4.0 | -5.0% ± 3.8 | -1.2% ± 12.1 | -0.6% ± 6.1 | -10.7% ± 6.2 |
| 1 | Grouped | -4.8% ± 3.5 | -5.6% ± 3.2 | -6.2% ± 10.2 | -3.2% ± 5.2 | -7.9% ± 6.2 |
| 1 | Re-paired | -4.8% ± 3.5 | -5.6% ± 3.2 | -6.2% ± 10.2 | -3.2% ± 5.2 | -8.5% ± 6.2 |
| 2 | Grouped | +0.0% ± 2.2 | -0.7% ± 1.9 | +4.2% ± 6.7 | +2.1% ± 3.3 | -2.9% ± 3.8 |
| 2 | Re-paired | +0.0% ± 2.2 | -0.7% ± 1.9 | +4.2% ± 6.7 | +2.1% ± 3.3 | -3.3% ± 3.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 52.1% | 58.3% | +6.1 ± 1.5 | n/a |
| 0 | 20,084 | Grouped | 52.0% | 55.4% | +3.4 ± 1.1 | -2.7 ± 1.0 |
| 0 | 20,084 | Re-paired | 52.1% | 55.4% | +3.2 ± 1.1 | -2.9 ± 0.8 |
| 1 | 20,084 | One-shot | 52.4% | 57.0% | +4.6 ± 1.4 | n/a |
| 1 | 20,084 | Grouped | 52.2% | 55.6% | +3.5 ± 1.1 | -1.1 ± 1.0 |
| 1 | 20,084 | Re-paired | 52.4% | 55.6% | +3.2 ± 1.2 | -1.4 ± 0.9 |
| 2 | 20,084 | One-shot | 52.3% | 55.2% | +2.9 ± 1.1 | n/a |
| 2 | 20,084 | Grouped | 52.6% | 54.6% | +2.0 ± 1.0 | -1.0 ± 0.8 |
| 2 | 20,084 | Re-paired | 52.3% | 54.6% | +2.3 ± 1.0 | -0.7 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 51.5% | 56.5% | +5.0 ± 2.3 | n/a |
| 0 | 623 | Grouped | 49.3% | 54.3% | +5.0 ± 2.1 | +0.0 ± 1.9 |
| 0 | 623 | Re-paired | 51.5% | 54.3% | +2.7 ± 1.9 | -2.2 ± 1.8 |
| 1 | 889 | One-shot | 53.7% | 56.5% | +2.8 ± 4.3 | n/a |
| 1 | 889 | Grouped | 50.6% | 53.5% | +3.0 ± 2.0 | +0.2 ± 3.4 |
| 1 | 889 | Re-paired | 53.7% | 53.5% | -0.2 ± 1.5 | -2.9 ± 4.7 |
| 2 | 350 | One-shot | 51.6% | 56.9% | +5.3 ± 2.8 | n/a |
| 2 | 350 | Grouped | 48.0% | 51.4% | +3.4 ± 4.2 | -1.9 ± 6.9 |
| 2 | 350 | Re-paired | 51.6% | 51.4% | -0.1 ± 2.4 | -5.4 ± 5.0 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 413,633 parameters.
