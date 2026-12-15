# electricity, PriSTI, CSDI-size model

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 51,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1404 | 1785 | 3.484e+07 | 5903 | 0.1204 |
| 0 | Grouped | 0.1219 | 1546 | 2.747e+07 | 5241 | 0.102 |
| 0 | Re-paired | 0.1219 | 1546 | 2.747e+07 | 5241 | 0.102 |
| 1 | One-shot | 0.1501 | 1894 | 4.004e+07 | 6327 | 0.1302 |
| 1 | Grouped | 0.1264 | 1629 | 3.101e+07 | 5569 | 0.1059 |
| 1 | Re-paired | 0.1264 | 1629 | 3.101e+07 | 5569 | 0.1064 |
| 2 | One-shot | 0.1658 | 2065 | 4.711e+07 | 6864 | 0.1477 |
| 2 | Grouped | 0.129 | 1628 | 2.959e+07 | 5440 | 0.1102 |
| 2 | Re-paired | 0.129 | 1628 | 2.959e+07 | 5440 | 0.1101 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -13.2% ± 3.0 | -13.4% ± 2.8 | -21.2% ± 5.0 | -11.2% ± 2.8 | -15.3% ± 3.6 |
| 0 | Re-paired | -13.2% ± 3.0 | -13.4% ± 2.8 | -21.2% ± 5.0 | -11.2% ± 2.8 | -15.4% ± 3.6 |
| 1 | Grouped | -15.8% ± 3.4 | -14.0% ± 3.3 | -22.5% ± 6.6 | -12.0% ± 3.8 | -18.6% ± 4.1 |
| 1 | Re-paired | -15.8% ± 3.4 | -14.0% ± 3.3 | -22.5% ± 6.6 | -12.0% ± 3.8 | -18.3% ± 4.1 |
| 2 | Grouped | -22.2% ± 3.0 | -21.2% ± 2.9 | -37.2% ± 4.8 | -20.7% ± 3.0 | -25.4% ± 3.4 |
| 2 | Re-paired | -22.2% ± 3.0 | -21.2% ± 2.9 | -37.2% ± 4.8 | -20.7% ± 3.0 | -25.4% ± 3.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 50.0% | 58.0% | +8.0 ± 0.9 | n/a |
| 0 | 47,600 | Grouped | 50.1% | 56.0% | +5.9 ± 0.7 | -2.0 ± 0.7 |
| 0 | 47,600 | Re-paired | 50.0% | 56.0% | +6.0 ± 0.7 | -2.0 ± 0.7 |
| 1 | 47,600 | One-shot | 50.2% | 58.7% | +8.5 ± 0.9 | n/a |
| 1 | 47,600 | Grouped | 50.1% | 56.6% | +6.5 ± 0.8 | -2.0 ± 0.8 |
| 1 | 47,600 | Re-paired | 50.2% | 56.6% | +6.4 ± 0.8 | -2.1 ± 0.8 |
| 2 | 47,600 | One-shot | 49.9% | 60.6% | +10.6 ± 1.0 | n/a |
| 2 | 47,600 | Grouped | 50.0% | 57.5% | +7.5 ± 0.7 | -3.2 ± 0.7 |
| 2 | 47,600 | Re-paired | 49.9% | 57.5% | +7.5 ± 0.7 | -3.1 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 48.3% | 57.7% | +9.4 ± 6.3 | n/a |
| 0 | 875 | Grouped | 49.0% | 63.5% | +14.6 ± 3.3 | +5.2 ± 5.0 |
| 0 | 875 | Re-paired | 48.3% | 63.5% | +15.2 ± 4.9 | +5.8 ± 3.2 |
| 1 | 1,113 | One-shot | 50.4% | 58.3% | +7.9 ± 3.3 | n/a |
| 1 | 1,113 | Grouped | 50.0% | 53.2% | +3.1 ± 3.5 | -4.8 ± 3.2 |
| 1 | 1,113 | Re-paired | 50.4% | 53.2% | +2.8 ± 3.9 | -5.1 ± 3.1 |
| 2 | 861 | One-shot | 49.1% | 62.5% | +13.4 ± 4.9 | n/a |
| 2 | 861 | Grouped | 51.9% | 59.6% | +7.7 ± 5.8 | -5.7 ± 4.5 |
| 2 | 861 | Re-paired | 49.1% | 59.6% | +10.5 ± 5.6 | -2.9 ± 3.7 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 363,713 parameters.
