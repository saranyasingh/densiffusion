# electricity, SSSD, CSDI-size model

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 51,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1517 | 1815 | 3.823e+07 | 6183 | 0.1273 |
| 0 | Grouped | 0.1564 | 1877 | 4.199e+07 | 6480 | 0.1327 |
| 0 | Re-paired | 0.1564 | 1877 | 4.199e+07 | 6480 | 0.1328 |
| 1 | One-shot | 0.1375 | 1619 | 3.395e+07 | 5827 | 0.112 |
| 1 | Grouped | 0.1374 | 1616 | 3.372e+07 | 5807 | 0.1133 |
| 1 | Re-paired | 0.1374 | 1616 | 3.372e+07 | 5807 | 0.1132 |
| 2 | One-shot | 0.1518 | 1758 | 3.896e+07 | 6242 | 0.1343 |
| 2 | Grouped | 0.1534 | 1765 | 3.882e+07 | 6231 | 0.1344 |
| 2 | Re-paired | 0.1534 | 1765 | 3.882e+07 | 6231 | 0.1346 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +3.1% ± 1.4 | +3.4% ± 1.4 | +9.8% ± 2.6 | +4.8% ± 1.2 | +4.2% ± 1.7 |
| 0 | Re-paired | +3.1% ± 1.4 | +3.4% ± 1.4 | +9.8% ± 2.6 | +4.8% ± 1.2 | +4.3% ± 1.7 |
| 1 | Grouped | -0.1% ± 0.9 | -0.2% ± 0.9 | -0.7% ± 2.1 | -0.3% ± 1.0 | +1.1% ± 1.3 |
| 1 | Re-paired | -0.1% ± 0.9 | -0.2% ± 0.9 | -0.7% ± 2.1 | -0.3% ± 1.0 | +1.1% ± 1.3 |
| 2 | Grouped | +1.0% ± 1.2 | +0.4% ± 1.1 | -0.4% ± 2.2 | -0.2% ± 1.1 | +0.1% ± 1.3 |
| 2 | Re-paired | +1.0% ± 1.2 | +0.4% ± 1.1 | -0.4% ± 2.2 | -0.2% ± 1.1 | +0.2% ± 1.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 55.5% | 62.2% | +6.7 ± 0.9 | n/a |
| 0 | 47,600 | Grouped | 54.6% | 61.8% | +7.2 ± 0.8 | +0.5 ± 0.7 |
| 0 | 47,600 | Re-paired | 55.5% | 61.8% | +6.4 ± 0.8 | -0.4 ± 0.5 |
| 1 | 47,600 | One-shot | 56.2% | 57.9% | +1.7 ± 0.6 | n/a |
| 1 | 47,600 | Grouped | 56.2% | 59.5% | +3.3 ± 0.7 | +1.5 ± 0.6 |
| 1 | 47,600 | Re-paired | 56.2% | 59.5% | +3.3 ± 0.7 | +1.6 ± 0.5 |
| 2 | 47,600 | One-shot | 56.8% | 66.1% | +9.2 ± 0.9 | n/a |
| 2 | 47,600 | Grouped | 56.5% | 64.8% | +8.3 ± 0.8 | -1.0 ± 0.6 |
| 2 | 47,600 | Re-paired | 56.8% | 64.8% | +8.0 ± 0.9 | -1.3 ± 0.5 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 55.1% | 64.2% | +9.1 ± 3.8 | n/a |
| 0 | 875 | Grouped | 51.0% | 61.0% | +10.0 ± 5.3 | +0.9 ± 2.6 |
| 0 | 875 | Re-paired | 55.1% | 61.0% | +5.9 ± 4.4 | -3.2 ± 1.4 |
| 1 | 1,113 | One-shot | 57.1% | 53.9% | -3.1 ± 1.9 | n/a |
| 1 | 1,113 | Grouped | 50.0% | 56.3% | +6.3 ± 4.6 | +9.4 ± 4.0 |
| 1 | 1,113 | Re-paired | 57.1% | 56.3% | -0.7 ± 4.8 | +2.4 ± 3.9 |
| 2 | 861 | One-shot | 56.6% | 67.2% | +10.6 ± 4.3 | n/a |
| 2 | 861 | Grouped | 48.3% | 62.6% | +14.3 ± 3.1 | +3.7 ± 3.9 |
| 2 | 861 | Re-paired | 56.6% | 62.6% | +6.0 ± 2.9 | -4.6 ± 3.1 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 546,568 parameters.
