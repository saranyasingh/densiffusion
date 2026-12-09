# electricity, SSSD, CSDI-size model

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 51,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1463 | 1758 | 3.721e+07 | 6100 | 0.119 |
| 0 | Grouped | 0.1532 | 1848 | 4.263e+07 | 6529 | 0.1269 |
| 0 | Re-paired | 0.1532 | 1848 | 4.263e+07 | 6529 | 0.1272 |
| 1 | One-shot | 0.1313 | 1553 | 2.935e+07 | 5418 | 0.106 |
| 1 | Grouped | 0.1329 | 1567 | 3.027e+07 | 5502 | 0.1092 |
| 1 | Re-paired | 0.1329 | 1567 | 3.027e+07 | 5502 | 0.1092 |
| 2 | One-shot | 0.1513 | 1757 | 3.653e+07 | 6044 | 0.1335 |
| 2 | Grouped | 0.1552 | 1797 | 3.956e+07 | 6289 | 0.1365 |
| 2 | Re-paired | 0.1552 | 1797 | 3.956e+07 | 6289 | 0.1367 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +4.7% ± 1.7 | +5.1% ± 1.7 | +14.6% ± 4.0 | +7.0% ± 1.9 | +6.7% ± 2.3 |
| 0 | Re-paired | +4.7% ± 1.7 | +5.1% ± 1.7 | +14.6% ± 4.0 | +7.0% ± 1.9 | +6.9% ± 2.3 |
| 1 | Grouped | +1.2% ± 0.9 | +0.9% ± 0.9 | +3.1% ± 1.9 | +1.6% ± 0.9 | +3.0% ± 1.3 |
| 1 | Re-paired | +1.2% ± 0.9 | +0.9% ± 0.9 | +3.1% ± 1.9 | +1.6% ± 0.9 | +3.1% ± 1.3 |
| 2 | Grouped | +2.6% ± 1.1 | +2.2% ± 1.1 | +8.3% ± 2.4 | +4.1% ± 1.2 | +2.3% ± 1.3 |
| 2 | Re-paired | +2.6% ± 1.1 | +2.2% ± 1.1 | +8.3% ± 2.4 | +4.1% ± 1.2 | +2.4% ± 1.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 55.1% | 58.8% | +3.7 ± 0.7 | n/a |
| 0 | 47,600 | Grouped | 54.9% | 59.2% | +4.3 ± 0.7 | +0.5 ± 0.6 |
| 0 | 47,600 | Re-paired | 55.1% | 59.2% | +4.1 ± 0.7 | +0.4 ± 0.5 |
| 1 | 47,600 | One-shot | 56.0% | 58.0% | +2.0 ± 0.7 | n/a |
| 1 | 47,600 | Grouped | 56.4% | 59.6% | +3.2 ± 0.7 | +1.2 ± 0.6 |
| 1 | 47,600 | Re-paired | 56.0% | 59.6% | +3.6 ± 0.7 | +1.6 ± 0.4 |
| 2 | 47,600 | One-shot | 56.6% | 65.4% | +8.8 ± 0.9 | n/a |
| 2 | 47,600 | Grouped | 56.3% | 64.6% | +8.3 ± 0.8 | -0.4 ± 0.6 |
| 2 | 47,600 | Re-paired | 56.6% | 64.6% | +8.0 ± 0.9 | -0.7 ± 0.5 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 55.5% | 65.1% | +9.6 ± 3.5 | n/a |
| 0 | 875 | Grouped | 49.4% | 59.2% | +9.8 ± 5.1 | +0.2 ± 4.1 |
| 0 | 875 | Re-paired | 55.5% | 59.2% | +3.7 ± 4.7 | -5.9 ± 3.3 |
| 1 | 1,113 | One-shot | 56.6% | 57.2% | +0.6 ± 3.5 | n/a |
| 1 | 1,113 | Grouped | 50.0% | 61.6% | +11.6 ± 2.3 | +11.0 ± 3.9 |
| 1 | 1,113 | Re-paired | 56.6% | 61.6% | +5.0 ± 3.3 | +4.4 ± 2.8 |
| 2 | 861 | One-shot | 55.1% | 65.9% | +10.7 ± 3.9 | n/a |
| 2 | 861 | Grouped | 49.0% | 63.1% | +14.1 ± 3.2 | +3.4 ± 3.4 |
| 2 | 861 | Re-paired | 55.1% | 63.1% | +8.0 ± 3.6 | -2.8 ± 2.3 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 546,568 parameters.
