# traffic, SSSD, CSDI-size model

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 35,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.318 | 0.02939 | 0.003805 | 0.06168 | 0.2037 |
| 0 | Grouped | 0.3133 | 0.02881 | 0.003681 | 0.06067 | 0.1967 |
| 0 | Re-paired | 0.3133 | 0.02881 | 0.003681 | 0.06067 | 0.197 |
| 1 | One-shot | 0.2737 | 0.02477 | 0.003042 | 0.05515 | 0.1731 |
| 1 | Grouped | 0.2763 | 0.02527 | 0.003208 | 0.05664 | 0.183 |
| 1 | Re-paired | 0.2763 | 0.02527 | 0.003208 | 0.05664 | 0.1841 |
| 2 | One-shot | 0.2907 | 0.02644 | 0.003404 | 0.05834 | 0.1975 |
| 2 | Grouped | 0.307 | 0.02794 | 0.003648 | 0.0604 | 0.213 |
| 2 | Re-paired | 0.307 | 0.02794 | 0.003648 | 0.0604 | 0.2137 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.5% ± 2.8 | -2.0% ± 2.8 | -3.3% ± 4.7 | -1.6% ± 2.4 | -3.4% ± 4.2 |
| 0 | Re-paired | -1.5% ± 2.8 | -2.0% ± 2.8 | -3.3% ± 4.7 | -1.6% ± 2.4 | -3.2% ± 4.2 |
| 1 | Grouped | +0.9% ± 1.8 | +2.0% ± 1.7 | +5.5% ± 3.6 | +2.7% ± 1.7 | +5.7% ± 3.4 |
| 1 | Re-paired | +0.9% ± 1.8 | +2.0% ± 1.7 | +5.5% ± 3.6 | +2.7% ± 1.7 | +6.3% ± 3.4 |
| 2 | Grouped | +5.6% ± 2.1 | +5.7% ± 2.3 | +7.2% ± 3.7 | +3.5% ± 1.8 | +7.8% ± 2.8 |
| 2 | Re-paired | +5.6% ± 2.1 | +5.7% ± 2.3 | +7.2% ± 3.7 | +3.5% ± 1.8 | +8.2% ± 2.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 56.2% | 59.3% | +3.1 ± 1.0 | n/a |
| 0 | 33,496 | Grouped | 55.0% | 59.4% | +4.4 ± 1.1 | +1.3 ± 0.8 |
| 0 | 33,496 | Re-paired | 56.2% | 59.4% | +3.2 ± 1.1 | +0.1 ± 0.6 |
| 1 | 33,496 | One-shot | 58.2% | 61.2% | +3.0 ± 1.1 | n/a |
| 1 | 33,496 | Grouped | 58.5% | 61.8% | +3.3 ± 0.9 | +0.2 ± 0.9 |
| 1 | 33,496 | Re-paired | 58.2% | 61.8% | +3.6 ± 1.0 | +0.6 ± 0.7 |
| 2 | 33,496 | One-shot | 62.1% | 65.9% | +3.8 ± 1.3 | n/a |
| 2 | 33,496 | Grouped | 60.6% | 66.5% | +5.9 ± 1.3 | +2.2 ± 0.9 |
| 2 | 33,496 | Re-paired | 62.1% | 66.5% | +4.3 ± 1.5 | +0.6 ± 0.7 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 56.2% | 54.2% | -1.9 ± 8.0 | n/a |
| 0 | 642 | Grouped | 49.4% | 61.7% | +12.3 ± 5.6 | +14.3 ± 8.8 |
| 0 | 642 | Re-paired | 56.2% | 61.7% | +5.5 ± 3.3 | +7.5 ± 6.6 |
| 1 | 357 | One-shot | 60.6% | 60.5% | -0.1 ± 3.8 | n/a |
| 1 | 357 | Grouped | 49.7% | 56.9% | +7.1 ± 4.8 | +7.3 ± 7.8 |
| 1 | 357 | Re-paired | 60.6% | 56.9% | -3.8 ± 1.7 | -3.6 ± 4.9 |
| 2 | 434 | One-shot | 69.8% | 70.0% | +0.2 ± 2.1 | n/a |
| 2 | 434 | Grouped | 47.7% | 65.4% | +17.7 ± 4.5 | +17.5 ± 4.2 |
| 2 | 434 | Re-paired | 69.8% | 65.4% | -4.4 ± 4.8 | -4.6 ± 4.7 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 546,568 parameters.
