# electricity_mixed, csdi

LSTNet electricity, 8 clients; gap mask; scored on the last 15%.

Settings id `d17cd39e045f`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.07831 | 1853 | 1.6e+07 | 4000 | 0.05782 |
| 0 | Grouped | 0.07424 | 1754 | 1.593e+07 | 3992 | 0.05088 |
| 0 | Re-paired | 0.07424 | 1754 | 1.593e+07 | 3992 | 0.05125 |
| 1 | One-shot | 0.09755 | 2275 | 2.264e+07 | 4758 | 0.07879 |
| 1 | Grouped | 0.08315 | 1950 | 1.713e+07 | 4139 | 0.06183 |
| 1 | Re-paired | 0.08315 | 1950 | 1.713e+07 | 4139 | 0.06174 |
| 2 | One-shot | 0.07627 | 1786 | 1.522e+07 | 3901 | 0.05521 |
| 2 | Grouped | 0.07369 | 1723 | 1.555e+07 | 3943 | 0.04992 |
| 2 | Re-paired | 0.07369 | 1723 | 1.555e+07 | 3943 | 0.04996 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.2% ± 3.9 | -5.3% ± 3.6 | -0.4% ± 10.8 | -0.2% ± 5.4 | -12.0% ± 5.9 |
| 0 | Re-paired | -5.2% ± 3.9 | -5.3% ± 3.6 | -0.4% ± 10.8 | -0.2% ± 5.4 | -11.4% ± 6.1 |
| 1 | Grouped | -14.8% ± 4.1 | -14.3% ± 3.7 | -24.3% ± 9.2 | -13.0% ± 5.3 | -21.5% ± 5.3 |
| 1 | Re-paired | -14.8% ± 4.1 | -14.3% ± 3.7 | -24.3% ± 9.2 | -13.0% ± 5.3 | -21.6% ± 5.3 |
| 2 | Grouped | -3.4% ± 2.9 | -3.5% ± 2.6 | +2.2% ± 8.2 | +1.1% ± 4.0 | -9.6% ± 4.9 |
| 2 | Re-paired | -3.4% ± 2.9 | -3.5% ± 2.6 | +2.2% ± 8.2 | +1.1% ± 4.0 | -9.5% ± 4.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 52.8% | 57.7% | +4.8 ± 1.4 | n/a |
| 0 | 20,084 | Grouped | 53.0% | 55.1% | +2.1 ± 1.2 | -2.7 ± 1.0 |
| 0 | 20,084 | Re-paired | 52.8% | 55.1% | +2.3 ± 1.2 | -2.5 ± 1.0 |
| 1 | 20,084 | One-shot | 53.7% | 65.0% | +11.3 ± 1.8 | n/a |
| 1 | 20,084 | Grouped | 53.3% | 60.7% | +7.4 ± 1.5 | -3.8 ± 1.2 |
| 1 | 20,084 | Re-paired | 53.7% | 60.7% | +7.0 ± 1.5 | -4.3 ± 1.1 |
| 2 | 20,084 | One-shot | 54.0% | 61.3% | +7.3 ± 1.2 | n/a |
| 2 | 20,084 | Grouped | 54.4% | 56.1% | +1.7 ± 1.0 | -5.6 ± 0.9 |
| 2 | 20,084 | Re-paired | 54.0% | 56.1% | +2.1 ± 1.1 | -5.3 ± 0.8 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 52.3% | 56.8% | +4.5 ± 2.6 | n/a |
| 0 | 623 | Grouped | 49.5% | 54.6% | +5.1 ± 2.2 | +0.6 ± 4.4 |
| 0 | 623 | Re-paired | 52.3% | 54.6% | +2.2 ± 4.1 | -2.2 ± 5.9 |
| 1 | 889 | One-shot | 54.2% | 59.1% | +4.9 ± 4.7 | n/a |
| 1 | 889 | Grouped | 51.1% | 51.2% | +0.1 ± 2.8 | -4.8 ± 4.0 |
| 1 | 889 | Re-paired | 54.2% | 51.2% | -3.0 ± 1.9 | -7.9 ± 3.8 |
| 2 | 350 | One-shot | 51.3% | 61.4% | +10.1 ± 1.4 | n/a |
| 2 | 350 | Grouped | 48.3% | 52.9% | +4.6 ± 1.9 | -5.6 ± 2.5 |
| 2 | 350 | Re-paired | 51.3% | 52.9% | +1.6 ± 1.1 | -8.6 ± 2.1 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 103,905 parameters.
