# traffic, pristi

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series.

Settings id `290e797ac271`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4029 | 0.04061 | 0.005358 | 0.0732 | 0.3163 |
| 0 | Grouped | 0.3868 | 0.03852 | 0.004863 | 0.06974 | 0.3019 |
| 0 | Re-paired | 0.3868 | 0.03852 | 0.004863 | 0.06974 | 0.3 |
| 1 | One-shot | 0.4073 | 0.04081 | 0.005533 | 0.07438 | 0.3143 |
| 1 | Grouped | 0.3935 | 0.0393 | 0.005335 | 0.07304 | 0.3068 |
| 1 | Re-paired | 0.3935 | 0.0393 | 0.005335 | 0.07304 | 0.3083 |
| 2 | One-shot | 0.4182 | 0.04189 | 0.005776 | 0.076 | 0.3321 |
| 2 | Grouped | 0.4186 | 0.04138 | 0.005688 | 0.07542 | 0.3226 |
| 2 | Re-paired | 0.4186 | 0.04138 | 0.005688 | 0.07542 | 0.3202 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -4.0% ± 1.7 | -5.2% ± 1.6 | -9.2% ± 4.3 | -4.7% ± 2.2 | -4.6% ± 2.9 |
| 0 | Re-paired | -4.0% ± 1.7 | -5.2% ± 1.6 | -9.2% ± 4.3 | -4.7% ± 2.2 | -5.2% ± 2.8 |
| 1 | Grouped | -3.4% ± 1.3 | -3.7% ± 1.4 | -3.6% ± 2.4 | -1.8% ± 1.2 | -2.4% ± 2.3 |
| 1 | Re-paired | -3.4% ± 1.3 | -3.7% ± 1.4 | -3.6% ± 2.4 | -1.8% ± 1.2 | -1.9% ± 2.2 |
| 2 | Grouped | +0.1% ± 2.0 | -1.2% ± 1.9 | -1.5% ± 3.3 | -0.8% ± 1.7 | -2.9% ± 2.8 |
| 2 | Re-paired | +0.1% ± 2.0 | -1.2% ± 1.9 | -1.5% ± 3.3 | -0.8% ± 1.7 | -3.6% ± 2.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 50.1% | 64.6% | +14.6 ± 1.2 | n/a |
| 0 | 33,496 | Grouped | 50.3% | 65.8% | +15.5 ± 1.2 | +1.0 ± 0.9 |
| 0 | 33,496 | Re-paired | 50.1% | 65.8% | +15.8 ± 1.2 | +1.2 ± 0.9 |
| 1 | 33,496 | One-shot | 50.1% | 63.8% | +13.7 ± 1.0 | n/a |
| 1 | 33,496 | Grouped | 50.0% | 65.9% | +15.8 ± 1.2 | +2.1 ± 1.0 |
| 1 | 33,496 | Re-paired | 50.1% | 65.9% | +15.8 ± 1.2 | +2.1 ± 0.9 |
| 2 | 33,496 | One-shot | 50.0% | 64.0% | +14.0 ± 1.1 | n/a |
| 2 | 33,496 | Grouped | 50.1% | 65.7% | +15.6 ± 1.3 | +1.6 ± 0.9 |
| 2 | 33,496 | Re-paired | 50.0% | 65.7% | +15.6 ± 1.3 | +1.6 ± 0.8 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 49.1% | 51.1% | +1.9 ± 5.0 | n/a |
| 0 | 642 | Grouped | 50.0% | 52.6% | +2.6 ± 4.7 | +0.7 ± 4.4 |
| 0 | 642 | Re-paired | 49.1% | 52.6% | +3.5 ± 5.0 | +1.6 ± 4.5 |
| 1 | 357 | One-shot | 47.2% | 64.7% | +17.5 ± 9.9 | n/a |
| 1 | 357 | Grouped | 50.7% | 61.9% | +11.2 ± 13.0 | -6.3 ± 5.0 |
| 1 | 357 | Re-paired | 47.2% | 61.9% | +14.7 ± 12.1 | -2.8 ± 4.9 |
| 2 | 434 | One-shot | 49.5% | 58.1% | +8.5 ± 8.6 | n/a |
| 2 | 434 | Grouped | 47.2% | 64.7% | +17.5 ± 6.7 | +9.0 ± 3.6 |
| 2 | 434 | Re-paired | 49.5% | 64.7% | +15.2 ± 8.1 | +6.7 ± 3.7 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 104,257 parameters.
