# electricity, CSDI-size model

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 51,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1044 | 1326 | 2.2e+07 | 4691 | 0.08605 |
| 0 | Grouped | 0.1059 | 1343 | 2.293e+07 | 4788 | 0.08808 |
| 0 | Re-paired | 0.1059 | 1343 | 2.293e+07 | 4788 | 0.08848 |
| 1 | One-shot | 0.08875 | 1169 | 1.751e+07 | 4184 | 0.06823 |
| 1 | Grouped | 0.09566 | 1225 | 1.96e+07 | 4427 | 0.07669 |
| 1 | Re-paired | 0.09566 | 1225 | 1.96e+07 | 4427 | 0.07683 |
| 2 | One-shot | 0.1341 | 1781 | 4.041e+07 | 6357 | 0.114 |
| 2 | Grouped | 0.1361 | 1799 | 4.192e+07 | 6475 | 0.1164 |
| 2 | Re-paired | 0.1361 | 1799 | 4.192e+07 | 6475 | 0.1166 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.4% ± 2.9 | +1.3% ± 2.7 | +4.2% ± 9.0 | +2.1% ± 4.4 | +2.4% ± 3.7 |
| 0 | Re-paired | +1.4% ± 2.9 | +1.3% ± 2.7 | +4.2% ± 9.0 | +2.1% ± 4.4 | +2.8% ± 3.7 |
| 1 | Grouped | +7.8% ± 3.4 | +4.8% ± 3.4 | +11.9% ± 10.0 | +5.8% ± 4.7 | +12.4% ± 4.9 |
| 1 | Re-paired | +7.8% ± 3.4 | +4.8% ± 3.4 | +11.9% ± 10.0 | +5.8% ± 4.7 | +12.6% ± 4.9 |
| 2 | Grouped | +1.5% ± 3.7 | +1.0% ± 4.0 | +3.7% ± 12.0 | +1.9% ± 5.9 | +2.1% ± 4.6 |
| 2 | Re-paired | +1.5% ± 3.7 | +1.0% ± 4.0 | +3.7% ± 12.0 | +1.9% ± 5.9 | +2.3% ± 4.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 58.0% | 58.9% | +0.9 ± 0.6 | n/a |
| 0 | 47,600 | Grouped | 58.5% | 59.6% | +1.1 ± 0.7 | +0.1 ± 0.7 |
| 0 | 47,600 | Re-paired | 58.0% | 59.6% | +1.6 ± 0.6 | +0.7 ± 0.5 |
| 1 | 47,600 | One-shot | 58.9% | 56.3% | -2.6 ± 0.6 | n/a |
| 1 | 47,600 | Grouped | 58.1% | 57.5% | -0.7 ± 0.7 | +2.0 ± 0.8 |
| 1 | 47,600 | Re-paired | 58.9% | 57.5% | -1.4 ± 0.7 | +1.2 ± 0.6 |
| 2 | 47,600 | One-shot | 62.4% | 62.2% | -0.2 ± 0.8 | n/a |
| 2 | 47,600 | Grouped | 62.0% | 62.5% | +0.6 ± 0.7 | +0.8 ± 0.9 |
| 2 | 47,600 | Re-paired | 62.4% | 62.5% | +0.1 ± 0.8 | +0.3 ± 0.7 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 61.9% | 63.8% | +1.8 ± 5.0 | n/a |
| 0 | 875 | Grouped | 51.9% | 52.8% | +0.9 ± 3.3 | -1.0 ± 5.8 |
| 0 | 875 | Re-paired | 61.9% | 52.8% | -9.1 ± 5.0 | -11.0 ± 4.1 |
| 1 | 1,113 | One-shot | 58.1% | 59.7% | +1.6 ± 2.5 | n/a |
| 1 | 1,113 | Grouped | 51.7% | 59.8% | +8.1 ± 2.1 | +6.6 ± 2.8 |
| 1 | 1,113 | Re-paired | 58.1% | 59.8% | +1.8 ± 2.9 | +0.2 ± 2.7 |
| 2 | 861 | One-shot | 62.0% | 59.1% | -2.9 ± 3.1 | n/a |
| 2 | 861 | Grouped | 50.4% | 58.3% | +7.9 ± 4.9 | +10.8 ± 4.6 |
| 2 | 861 | Re-paired | 62.0% | 58.3% | -3.7 ± 3.2 | -0.8 ± 3.9 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 413,633 parameters.
