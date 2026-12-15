# traffic, sssd

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series.

Settings id `267b22b1d746`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3788 | 0.03684 | 0.005174 | 0.07193 | 0.3005 |
| 0 | Grouped | 0.3702 | 0.03613 | 0.004874 | 0.06982 | 0.2887 |
| 0 | Re-paired | 0.3702 | 0.03613 | 0.004874 | 0.06982 | 0.2911 |
| 1 | One-shot | 0.3742 | 0.03695 | 0.005211 | 0.07219 | 0.2762 |
| 1 | Grouped | 0.3501 | 0.03499 | 0.005046 | 0.07103 | 0.258 |
| 1 | Re-paired | 0.3501 | 0.03499 | 0.005046 | 0.07103 | 0.2597 |
| 2 | One-shot | 0.3313 | 0.03213 | 0.004302 | 0.06559 | 0.2615 |
| 2 | Grouped | 0.3308 | 0.03221 | 0.004409 | 0.0664 | 0.264 |
| 2 | Re-paired | 0.3308 | 0.03221 | 0.004409 | 0.0664 | 0.2652 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -2.3% ± 2.3 | -1.9% ± 2.1 | -5.8% ± 5.7 | -2.9% ± 2.9 | -3.9% ± 3.5 |
| 0 | Re-paired | -2.3% ± 2.3 | -1.9% ± 2.1 | -5.8% ± 5.7 | -2.9% ± 2.9 | -3.1% ± 3.4 |
| 1 | Grouped | -6.5% ± 2.6 | -5.3% ± 2.7 | -3.2% ± 4.4 | -1.6% ± 2.2 | -6.6% ± 4.1 |
| 1 | Re-paired | -6.5% ± 2.6 | -5.3% ± 2.7 | -3.2% ± 4.4 | -1.6% ± 2.2 | -6.0% ± 3.9 |
| 2 | Grouped | -0.2% ± 2.1 | +0.2% ± 2.1 | +2.5% ± 3.1 | +1.2% ± 1.5 | +0.9% ± 3.1 |
| 2 | Re-paired | -0.2% ± 2.1 | +0.2% ± 2.1 | +2.5% ± 3.1 | +1.2% ± 1.5 | +1.4% ± 3.2 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 67.5% | 69.4% | +1.9 ± 1.2 | n/a |
| 0 | 33,496 | Grouped | 68.5% | 69.9% | +1.5 ± 1.1 | -0.5 ± 1.1 |
| 0 | 33,496 | Re-paired | 67.5% | 69.9% | +2.5 ± 1.2 | +0.5 ± 0.9 |
| 1 | 33,496 | One-shot | 63.3% | 67.1% | +3.8 ± 1.3 | n/a |
| 1 | 33,496 | Grouped | 65.4% | 67.1% | +1.8 ± 1.3 | -2.0 ± 1.1 |
| 1 | 33,496 | Re-paired | 63.3% | 67.1% | +3.8 ± 1.2 | +0.1 ± 1.0 |
| 2 | 33,496 | One-shot | 67.1% | 67.0% | -0.1 ± 1.1 | n/a |
| 2 | 33,496 | Grouped | 68.0% | 68.6% | +0.6 ± 1.0 | +0.7 ± 1.1 |
| 2 | 33,496 | Re-paired | 67.1% | 68.6% | +1.5 ± 1.1 | +1.6 ± 0.9 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 63.9% | 62.6% | -1.2 ± 3.9 | n/a |
| 0 | 642 | Grouped | 48.6% | 53.6% | +5.0 ± 4.0 | +6.2 ± 5.1 |
| 0 | 642 | Re-paired | 63.9% | 53.6% | -10.3 ± 5.7 | -9.0 ± 5.9 |
| 1 | 357 | One-shot | 65.1% | 56.0% | -9.1 ± 4.7 | n/a |
| 1 | 357 | Grouped | 50.0% | 52.9% | +2.9 ± 8.2 | +12.0 ± 12.1 |
| 1 | 357 | Re-paired | 65.1% | 52.9% | -12.2 ± 5.1 | -3.1 ± 8.6 |
| 2 | 434 | One-shot | 70.7% | 72.1% | +1.4 ± 5.2 | n/a |
| 2 | 434 | Grouped | 52.9% | 59.4% | +6.6 ± 4.3 | +5.2 ± 8.0 |
| 2 | 434 | Re-paired | 70.7% | 59.4% | -11.3 ± 2.1 | -12.7 ± 4.4 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 79,688 parameters.
