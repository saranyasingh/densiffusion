# electricity_mixed, CSDI-size model

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; 64 wide, 4 layers, 8 heads; 9,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.05992 | 1370 | 1.007e+07 | 3173 | 0.03765 |
| 0 | Grouped | 0.05888 | 1355 | 1.006e+07 | 3172 | 0.03593 |
| 0 | Re-paired | 0.05888 | 1355 | 1.006e+07 | 3172 | 0.03588 |
| 1 | One-shot | 0.0601 | 1406 | 1.038e+07 | 3222 | 0.03916 |
| 1 | Grouped | 0.05836 | 1354 | 9.015e+06 | 3002 | 0.03693 |
| 1 | Re-paired | 0.05836 | 1354 | 9.015e+06 | 3002 | 0.03699 |
| 2 | One-shot | 0.0581 | 1359 | 9.374e+06 | 3062 | 0.03592 |
| 2 | Grouped | 0.0576 | 1338 | 9.027e+06 | 3005 | 0.03442 |
| 2 | Re-paired | 0.0576 | 1338 | 9.027e+06 | 3005 | 0.03462 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.7% ± 2.7 | -1.1% ± 2.5 | -0.1% ± 8.3 | -0.0% ± 4.2 | -4.6% ± 4.4 |
| 0 | Re-paired | -1.7% ± 2.7 | -1.1% ± 2.5 | -0.1% ± 8.3 | -0.0% ± 4.2 | -4.7% ± 4.5 |
| 1 | Grouped | -2.9% ± 3.2 | -3.7% ± 3.0 | -13.2% ± 10.6 | -6.8% ± 5.7 | -5.7% ± 5.3 |
| 1 | Re-paired | -2.9% ± 3.2 | -3.7% ± 3.0 | -13.2% ± 10.6 | -6.8% ± 5.7 | -5.5% ± 5.4 |
| 2 | Grouped | -0.9% ± 2.3 | -1.5% ± 2.4 | -3.7% ± 7.4 | -1.9% ± 3.8 | -4.2% ± 3.8 |
| 2 | Re-paired | -0.9% ± 2.3 | -1.5% ± 2.4 | -3.7% ± 7.4 | -1.9% ± 3.8 | -3.6% ± 3.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 52.3% | 53.6% | +1.3 ± 0.8 | n/a |
| 0 | 20,084 | Grouped | 51.6% | 52.2% | +0.6 ± 0.8 | -0.8 ± 0.7 |
| 0 | 20,084 | Re-paired | 52.3% | 52.2% | -0.1 ± 0.8 | -1.4 ± 0.5 |
| 1 | 20,084 | One-shot | 52.0% | 53.7% | +1.7 ± 0.8 | n/a |
| 1 | 20,084 | Grouped | 51.1% | 53.9% | +2.8 ± 0.9 | +1.1 ± 0.7 |
| 1 | 20,084 | Re-paired | 52.0% | 53.9% | +1.9 ± 1.0 | +0.2 ± 0.6 |
| 2 | 20,084 | One-shot | 51.8% | 52.4% | +0.6 ± 0.7 | n/a |
| 2 | 20,084 | Grouped | 51.5% | 51.9% | +0.4 ± 0.7 | -0.2 ± 0.7 |
| 2 | 20,084 | Re-paired | 51.8% | 51.9% | +0.1 ± 0.8 | -0.4 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 51.8% | 57.3% | +5.5 ± 2.5 | n/a |
| 0 | 623 | Grouped | 49.8% | 53.8% | +3.9 ± 2.3 | -1.6 ± 2.3 |
| 0 | 623 | Re-paired | 51.8% | 53.8% | +2.0 ± 2.7 | -3.5 ± 2.4 |
| 1 | 889 | One-shot | 52.5% | 51.3% | -1.2 ± 3.7 | n/a |
| 1 | 889 | Grouped | 51.5% | 53.4% | +1.9 ± 2.5 | +3.1 ± 3.3 |
| 1 | 889 | Re-paired | 52.5% | 53.4% | +0.9 ± 3.1 | +2.1 ± 2.5 |
| 2 | 350 | One-shot | 51.6% | 60.3% | +8.7 ± 2.6 | n/a |
| 2 | 350 | Grouped | 51.0% | 55.1% | +4.1 ± 1.9 | -4.6 ± 3.2 |
| 2 | 350 | Re-paired | 51.6% | 55.1% | +3.6 ± 2.6 | -5.1 ± 3.9 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 413,633 parameters.
