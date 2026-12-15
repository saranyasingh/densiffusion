# traffic, pristi

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series.

Settings id `290e797ac271`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4015 | 0.04047 | 0.005337 | 0.07305 | 0.3167 |
| 0 | Grouped | 0.3865 | 0.0385 | 0.004845 | 0.06961 | 0.3016 |
| 0 | Re-paired | 0.3865 | 0.0385 | 0.004845 | 0.06961 | 0.301 |
| 1 | One-shot | 0.4073 | 0.04081 | 0.005533 | 0.07438 | 0.3143 |
| 1 | Grouped | 0.3935 | 0.0393 | 0.005335 | 0.07304 | 0.3068 |
| 1 | Re-paired | 0.3935 | 0.0393 | 0.005335 | 0.07304 | 0.3083 |
| 2 | One-shot | 0.4198 | 0.04203 | 0.005815 | 0.07626 | 0.3343 |
| 2 | Grouped | 0.4193 | 0.04145 | 0.005693 | 0.07545 | 0.3235 |
| 2 | Re-paired | 0.4193 | 0.04145 | 0.005693 | 0.07545 | 0.3211 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.7% ± 1.7 | -4.9% ± 1.6 | -9.2% ± 4.1 | -4.7% ± 2.1 | -4.8% ± 2.9 |
| 0 | Re-paired | -3.7% ± 1.7 | -4.9% ± 1.6 | -9.2% ± 4.1 | -4.7% ± 2.1 | -5.0% ± 2.8 |
| 1 | Grouped | -3.4% ± 1.3 | -3.7% ± 1.4 | -3.6% ± 2.4 | -1.8% ± 1.2 | -2.4% ± 2.3 |
| 1 | Re-paired | -3.4% ± 1.3 | -3.7% ± 1.4 | -3.6% ± 2.4 | -1.8% ± 1.2 | -1.9% ± 2.2 |
| 2 | Grouped | -0.1% ± 2.0 | -1.4% ± 1.9 | -2.1% ± 3.3 | -1.1% ± 1.6 | -3.2% ± 2.8 |
| 2 | Re-paired | -0.1% ± 2.0 | -1.4% ± 1.9 | -2.1% ± 3.3 | -1.1% ± 1.6 | -3.9% ± 2.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 50.0% | 64.6% | +14.6 ± 1.2 | n/a |
| 0 | 33,496 | Grouped | 50.3% | 65.6% | +15.4 ± 1.2 | +0.8 ± 1.0 |
| 0 | 33,496 | Re-paired | 50.0% | 65.6% | +15.6 ± 1.2 | +1.0 ± 0.9 |
| 1 | 33,496 | One-shot | 50.1% | 63.8% | +13.7 ± 1.0 | n/a |
| 1 | 33,496 | Grouped | 50.0% | 65.9% | +15.8 ± 1.2 | +2.1 ± 1.0 |
| 1 | 33,496 | Re-paired | 50.1% | 65.9% | +15.8 ± 1.2 | +2.1 ± 0.9 |
| 2 | 33,496 | One-shot | 50.0% | 64.1% | +14.2 ± 1.2 | n/a |
| 2 | 33,496 | Grouped | 50.0% | 65.8% | +15.8 ± 1.3 | +1.6 ± 0.8 |
| 2 | 33,496 | Re-paired | 50.0% | 65.8% | +15.9 ± 1.4 | +1.7 ± 0.8 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 48.9% | 51.7% | +2.8 ± 4.6 | n/a |
| 0 | 642 | Grouped | 49.8% | 52.3% | +2.5 ± 4.7 | -0.3 ± 4.1 |
| 0 | 642 | Re-paired | 48.9% | 52.3% | +3.4 ± 4.7 | +0.6 ± 4.1 |
| 1 | 357 | One-shot | 47.2% | 64.7% | +17.5 ± 9.9 | n/a |
| 1 | 357 | Grouped | 50.7% | 61.9% | +11.2 ± 13.0 | -6.3 ± 5.0 |
| 1 | 357 | Re-paired | 47.2% | 61.9% | +14.7 ± 12.1 | -2.8 ± 4.9 |
| 2 | 434 | One-shot | 50.1% | 56.5% | +6.3 ± 9.0 | n/a |
| 2 | 434 | Grouped | 47.2% | 66.8% | +19.6 ± 7.0 | +13.2 ± 3.1 |
| 2 | 434 | Re-paired | 50.1% | 66.8% | +16.7 ± 9.2 | +10.4 ± 2.5 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 104,257 parameters.
