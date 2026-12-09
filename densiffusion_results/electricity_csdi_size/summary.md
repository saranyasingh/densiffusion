# electricity, CSDI-size model

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 51,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.09438 | 1227 | 2.056e+07 | 4534 | 0.07602 |
| 0 | Grouped | 0.09404 | 1231 | 2.419e+07 | 4918 | 0.07542 |
| 0 | Re-paired | 0.09404 | 1231 | 2.419e+07 | 4918 | 0.07565 |
| 1 | One-shot | 0.102 | 1333 | 2.426e+07 | 4926 | 0.08002 |
| 1 | Grouped | 0.09661 | 1264 | 2.333e+07 | 4830 | 0.07604 |
| 1 | Re-paired | 0.09661 | 1264 | 2.333e+07 | 4830 | 0.07649 |
| 2 | One-shot | 0.09243 | 1195 | 1.858e+07 | 4310 | 0.07485 |
| 2 | Grouped | 0.08536 | 1113 | 1.773e+07 | 4210 | 0.06671 |
| 2 | Re-paired | 0.08536 | 1113 | 1.773e+07 | 4210 | 0.06686 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -0.4% ± 4.6 | +0.3% ± 4.6 | +17.7% ± 14.5 | +8.5% ± 6.7 | -0.8% ± 6.1 |
| 0 | Re-paired | -0.4% ± 4.6 | +0.3% ± 4.6 | +17.7% ± 14.5 | +8.5% ± 6.7 | -0.5% ± 6.2 |
| 1 | Grouped | -5.3% ± 3.5 | -5.2% ± 3.0 | -3.8% ± 9.8 | -1.9% ± 5.0 | -5.0% ± 4.7 |
| 1 | Re-paired | -5.3% ± 3.5 | -5.2% ± 3.0 | -3.8% ± 9.8 | -1.9% ± 5.0 | -4.4% ± 4.7 |
| 2 | Grouped | -7.7% ± 4.2 | -6.9% ± 4.3 | -4.6% ± 14.6 | -2.3% ± 7.4 | -10.9% ± 5.5 |
| 2 | Re-paired | -7.7% ± 4.2 | -6.9% ± 4.3 | -4.6% ± 14.6 | -2.3% ± 7.4 | -10.7% ± 5.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 57.5% | 59.2% | +1.7 ± 0.7 | n/a |
| 0 | 47,600 | Grouped | 58.2% | 57.4% | -0.8 ± 0.6 | -2.5 ± 0.7 |
| 0 | 47,600 | Re-paired | 57.5% | 57.4% | -0.1 ± 0.6 | -1.8 ± 0.6 |
| 1 | 47,600 | One-shot | 58.6% | 58.9% | +0.3 ± 0.7 | n/a |
| 1 | 47,600 | Grouped | 59.5% | 57.3% | -2.2 ± 0.6 | -2.5 ± 0.7 |
| 1 | 47,600 | Re-paired | 58.6% | 57.3% | -1.3 ± 0.7 | -1.6 ± 0.6 |
| 2 | 47,600 | One-shot | 57.4% | 58.8% | +1.4 ± 0.7 | n/a |
| 2 | 47,600 | Grouped | 57.0% | 57.1% | +0.1 ± 0.6 | -1.3 ± 0.7 |
| 2 | 47,600 | Re-paired | 57.4% | 57.1% | -0.3 ± 0.6 | -1.7 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 60.7% | 61.4% | +0.7 ± 3.7 | n/a |
| 0 | 875 | Grouped | 53.0% | 56.0% | +3.0 ± 2.9 | +2.3 ± 3.5 |
| 0 | 875 | Re-paired | 60.7% | 56.0% | -4.7 ± 3.7 | -5.4 ± 3.5 |
| 1 | 1,113 | One-shot | 58.6% | 61.3% | +2.7 ± 3.5 | n/a |
| 1 | 1,113 | Grouped | 47.2% | 46.8% | -0.4 ± 3.2 | -3.1 ± 4.8 |
| 1 | 1,113 | Re-paired | 58.6% | 46.8% | -11.8 ± 2.6 | -14.5 ± 3.5 |
| 2 | 861 | One-shot | 57.7% | 61.1% | +3.4 ± 2.6 | n/a |
| 2 | 861 | Grouped | 49.1% | 49.7% | +0.6 ± 3.5 | -2.8 ± 4.0 |
| 2 | 861 | Re-paired | 57.7% | 49.7% | -8.0 ± 4.9 | -11.4 ± 4.3 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 413,633 parameters.
