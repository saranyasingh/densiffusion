# traffic, csdi

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series.

Settings id `aacad9ef4915`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.5341 | 0.0535 | 0.008476 | 0.09207 | 0.4756 |
| 0 | Grouped | 0.5181 | 0.0524 | 0.008677 | 0.09315 | 0.4605 |
| 0 | Re-paired | 0.5181 | 0.0524 | 0.008677 | 0.09315 | 0.4636 |
| 1 | One-shot | 0.5618 | 0.05556 | 0.009749 | 0.09874 | 0.4738 |
| 1 | Grouped | 0.5475 | 0.05463 | 0.009278 | 0.09632 | 0.482 |
| 1 | Re-paired | 0.5475 | 0.05463 | 0.009278 | 0.09632 | 0.4848 |
| 2 | One-shot | 0.6438 | 0.06352 | 0.01286 | 0.1134 | 0.579 |
| 2 | Grouped | 0.5963 | 0.0589 | 0.01036 | 0.1018 | 0.5301 |
| 2 | Re-paired | 0.5963 | 0.0589 | 0.01036 | 0.1018 | 0.5342 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.0% ± 1.4 | -2.0% ± 1.3 | +2.4% ± 4.3 | +1.2% ± 2.1 | -3.2% ± 2.0 |
| 0 | Re-paired | -3.0% ± 1.4 | -2.0% ± 1.3 | +2.4% ± 4.3 | +1.2% ± 2.1 | -2.5% ± 1.9 |
| 1 | Grouped | -2.5% ± 1.3 | -1.7% ± 1.3 | -4.8% ± 2.4 | -2.4% ± 1.2 | +1.7% ± 1.8 |
| 1 | Re-paired | -2.5% ± 1.3 | -1.7% ± 1.3 | -4.8% ± 2.4 | -2.4% ± 1.2 | +2.3% ± 1.8 |
| 2 | Grouped | -7.4% ± 2.3 | -7.3% ± 2.2 | -19.4% ± 6.1 | -10.2% ± 3.4 | -8.4% ± 2.7 |
| 2 | Re-paired | -7.4% ± 2.3 | -7.3% ± 2.2 | -19.4% ± 6.1 | -10.2% ± 3.4 | -7.7% ± 2.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 82.7% | 82.3% | -0.5 ± 1.0 | n/a |
| 0 | 33,496 | Grouped | 83.7% | 83.2% | -0.5 ± 1.0 | -0.0 ± 1.0 |
| 0 | 33,496 | Re-paired | 82.7% | 83.2% | +0.5 ± 1.1 | +1.0 ± 0.9 |
| 1 | 33,496 | One-shot | 75.7% | 81.0% | +5.2 ± 0.9 | n/a |
| 1 | 33,496 | Grouped | 79.1% | 82.6% | +3.5 ± 1.0 | -1.7 ± 0.9 |
| 1 | 33,496 | Re-paired | 75.7% | 82.6% | +6.9 ± 1.0 | +1.6 ± 0.6 |
| 2 | 33,496 | One-shot | 74.2% | 80.1% | +5.9 ± 1.4 | n/a |
| 2 | 33,496 | Grouped | 77.3% | 81.7% | +4.4 ± 1.2 | -1.5 ± 1.0 |
| 2 | 33,496 | Re-paired | 74.2% | 81.7% | +7.5 ± 1.3 | +1.6 ± 0.8 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 85.3% | 79.0% | -6.3 ± 6.5 | n/a |
| 0 | 642 | Grouped | 48.1% | 68.8% | +20.7 ± 6.3 | +27.0 ± 6.9 |
| 0 | 642 | Re-paired | 85.3% | 68.8% | -16.4 ± 6.7 | -10.1 ± 6.0 |
| 1 | 357 | One-shot | 77.6% | 70.3% | -7.3 ± 6.1 | n/a |
| 1 | 357 | Grouped | 49.9% | 77.9% | +28.0 ± 5.9 | +35.3 ± 3.9 |
| 1 | 357 | Re-paired | 77.6% | 77.9% | +0.3 ± 7.2 | +7.6 ± 5.4 |
| 2 | 434 | One-shot | 79.6% | 73.7% | -5.9 ± 5.3 | n/a |
| 2 | 434 | Grouped | 52.3% | 68.0% | +15.7 ± 6.5 | +21.5 ± 9.3 |
| 2 | 434 | Re-paired | 79.6% | 68.0% | -11.6 ± 5.8 | -5.8 ± 7.2 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 103,905 parameters.
