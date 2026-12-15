# electricity_mixed, SSSD, CSDI-size model

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; 64 wide, 4 layers, 8 heads; 10,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1177 | 2658 | 3.888e+07 | 6235 | 0.08936 |
| 0 | Grouped | 0.1095 | 2446 | 3.869e+07 | 6220 | 0.08379 |
| 0 | Re-paired | 0.1095 | 2446 | 3.869e+07 | 6220 | 0.08379 |
| 1 | One-shot | 0.1197 | 2750 | 3.891e+07 | 6238 | 0.08126 |
| 1 | Grouped | 0.1029 | 2357 | 2.825e+07 | 5315 | 0.07144 |
| 1 | Re-paired | 0.1029 | 2357 | 2.825e+07 | 5315 | 0.07195 |
| 2 | One-shot | 0.1332 | 3000 | 5.463e+07 | 7391 | 0.1063 |
| 2 | Grouped | 0.1126 | 2516 | 4.255e+07 | 6523 | 0.08786 |
| 2 | Re-paired | 0.1126 | 2516 | 4.255e+07 | 6523 | 0.08834 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -7.0% ± 3.8 | -8.0% ± 3.3 | -0.5% ± 9.1 | -0.2% ± 4.6 | -6.2% ± 5.4 |
| 0 | Re-paired | -7.0% ± 3.8 | -8.0% ± 3.3 | -0.5% ± 9.1 | -0.2% ± 4.6 | -6.2% ± 5.4 |
| 1 | Grouped | -14.0% ± 2.3 | -14.3% ± 2.2 | -27.4% ± 6.0 | -14.8% ± 3.5 | -12.1% ± 4.0 |
| 1 | Re-paired | -14.0% ± 2.3 | -14.3% ± 2.2 | -27.4% ± 6.0 | -14.8% ± 3.5 | -11.5% ± 4.0 |
| 2 | Grouped | -15.5% ± 2.4 | -16.1% ± 2.2 | -22.1% ± 4.1 | -11.7% ± 2.3 | -17.3% ± 3.5 |
| 2 | Re-paired | -15.5% ± 2.4 | -16.1% ± 2.2 | -22.1% ± 4.1 | -11.7% ± 2.3 | -16.9% ± 3.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 52.8% | 55.5% | +2.7 ± 1.1 | n/a |
| 0 | 20,084 | Grouped | 52.5% | 57.1% | +4.7 ± 1.4 | +2.0 ± 1.2 |
| 0 | 20,084 | Re-paired | 52.8% | 57.1% | +4.4 ± 1.4 | +1.7 ± 1.2 |
| 1 | 20,084 | One-shot | 52.9% | 58.4% | +5.4 ± 1.3 | n/a |
| 1 | 20,084 | Grouped | 52.9% | 57.3% | +4.5 ± 1.2 | -1.0 ± 1.0 |
| 1 | 20,084 | Re-paired | 52.9% | 57.3% | +4.4 ± 1.1 | -1.0 ± 0.8 |
| 2 | 20,084 | One-shot | 53.8% | 58.0% | +4.2 ± 1.3 | n/a |
| 2 | 20,084 | Grouped | 53.7% | 55.5% | +1.8 ± 1.1 | -2.4 ± 1.0 |
| 2 | 20,084 | Re-paired | 53.8% | 55.5% | +1.7 ± 1.1 | -2.4 ± 0.9 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 51.0% | 51.5% | +0.6 ± 4.5 | n/a |
| 0 | 623 | Grouped | 48.1% | 57.9% | +9.9 ± 4.9 | +9.3 ± 6.0 |
| 0 | 623 | Re-paired | 51.0% | 57.9% | +7.0 ± 6.2 | +6.4 ± 6.7 |
| 1 | 889 | One-shot | 50.6% | 58.3% | +7.6 ± 2.9 | n/a |
| 1 | 889 | Grouped | 50.8% | 51.6% | +0.8 ± 3.6 | -6.9 ± 4.8 |
| 1 | 889 | Re-paired | 50.6% | 51.6% | +1.0 ± 2.0 | -6.6 ± 3.2 |
| 2 | 350 | One-shot | 51.0% | 61.7% | +10.7 ± 4.1 | n/a |
| 2 | 350 | Grouped | 49.4% | 50.9% | +1.4 ± 2.4 | -9.3 ± 4.1 |
| 2 | 350 | Re-paired | 51.0% | 50.9% | -0.1 ± 3.5 | -10.9 ± 2.2 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 546,568 parameters.
