# electricity_mixed, SSSD, CSDI-size model

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; 64 wide, 4 layers, 8 heads; 10,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1177 | 2664 | 3.982e+07 | 6311 | 0.0852 |
| 0 | Grouped | 0.11 | 2462 | 3.883e+07 | 6232 | 0.08176 |
| 0 | Re-paired | 0.11 | 2462 | 3.883e+07 | 6232 | 0.08201 |
| 1 | One-shot | 0.1242 | 2834 | 4.52e+07 | 6723 | 0.08595 |
| 1 | Grouped | 0.1052 | 2389 | 3.319e+07 | 5761 | 0.07402 |
| 1 | Re-paired | 0.1052 | 2389 | 3.319e+07 | 5761 | 0.07453 |
| 2 | One-shot | 0.1263 | 2853 | 5.011e+07 | 7079 | 0.09791 |
| 2 | Grouped | 0.1098 | 2456 | 4.03e+07 | 6348 | 0.08381 |
| 2 | Re-paired | 0.1098 | 2456 | 4.03e+07 | 6348 | 0.08416 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -6.5% ± 3.6 | -7.6% ± 3.1 | -2.5% ± 8.6 | -1.3% ± 4.4 | -4.0% ± 5.8 |
| 0 | Re-paired | -6.5% ± 3.6 | -7.6% ± 3.1 | -2.5% ± 8.6 | -1.3% ± 4.4 | -3.7% ± 5.8 |
| 1 | Grouped | -15.3% ± 2.1 | -15.7% ± 2.0 | -26.6% ± 5.2 | -14.3% ± 3.0 | -13.9% ± 3.9 |
| 1 | Re-paired | -15.3% ± 2.1 | -15.7% ± 2.0 | -26.6% ± 5.2 | -14.3% ± 3.0 | -13.3% ± 3.9 |
| 2 | Grouped | -13.1% ± 2.3 | -13.9% ± 2.2 | -19.6% ± 4.4 | -10.3% ± 2.4 | -14.4% ± 3.5 |
| 2 | Re-paired | -13.1% ± 2.3 | -13.9% ± 2.2 | -19.6% ± 4.4 | -10.3% ± 2.4 | -14.0% ± 3.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 53.4% | 55.6% | +2.2 ± 1.2 | n/a |
| 0 | 20,084 | Grouped | 53.0% | 58.7% | +5.7 ± 1.5 | +3.5 ± 1.1 |
| 0 | 20,084 | Re-paired | 53.4% | 58.7% | +5.3 ± 1.5 | +3.1 ± 1.0 |
| 1 | 20,084 | One-shot | 53.0% | 59.3% | +6.3 ± 1.3 | n/a |
| 1 | 20,084 | Grouped | 52.7% | 57.7% | +5.0 ± 1.0 | -1.3 ± 1.2 |
| 1 | 20,084 | Re-paired | 53.0% | 57.7% | +4.7 ± 1.1 | -1.6 ± 1.0 |
| 2 | 20,084 | One-shot | 53.7% | 56.5% | +2.8 ± 1.2 | n/a |
| 2 | 20,084 | Grouped | 53.5% | 54.7% | +1.2 ± 1.0 | -1.7 ± 1.0 |
| 2 | 20,084 | Re-paired | 53.7% | 54.7% | +1.0 ± 1.0 | -1.9 ± 0.9 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 51.2% | 51.7% | +0.5 ± 4.9 | n/a |
| 0 | 623 | Grouped | 47.9% | 59.6% | +11.6 ± 5.1 | +11.2 ± 6.8 |
| 0 | 623 | Re-paired | 51.2% | 59.6% | +8.3 ± 6.7 | +7.9 ± 6.6 |
| 1 | 889 | One-shot | 50.1% | 63.3% | +13.3 ± 3.4 | n/a |
| 1 | 889 | Grouped | 49.9% | 53.8% | +3.8 ± 2.5 | -9.4 ± 4.5 |
| 1 | 889 | Re-paired | 50.1% | 53.8% | +3.7 ± 3.7 | -9.6 ± 3.6 |
| 2 | 350 | One-shot | 50.0% | 62.6% | +12.6 ± 4.2 | n/a |
| 2 | 350 | Grouped | 50.0% | 52.3% | +2.3 ± 3.3 | -10.3 ± 5.3 |
| 2 | 350 | Re-paired | 50.0% | 52.3% | +2.3 ± 2.7 | -10.3 ± 4.3 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 546,568 parameters.
