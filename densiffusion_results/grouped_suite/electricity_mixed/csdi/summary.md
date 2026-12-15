# electricity_mixed, csdi

LSTNet electricity, 8 clients; gap mask; scored on the last 15%.

Settings id `d17cd39e045f`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.07816 | 1849 | 1.591e+07 | 3989 | 0.05758 |
| 0 | Grouped | 0.07421 | 1753 | 1.596e+07 | 3995 | 0.05077 |
| 0 | Re-paired | 0.07421 | 1753 | 1.596e+07 | 3995 | 0.05114 |
| 1 | One-shot | 0.09775 | 2279 | 2.271e+07 | 4765 | 0.07901 |
| 1 | Grouped | 0.08318 | 1950 | 1.713e+07 | 4139 | 0.0619 |
| 1 | Re-paired | 0.08318 | 1950 | 1.713e+07 | 4139 | 0.0618 |
| 2 | One-shot | 0.07615 | 1784 | 1.516e+07 | 3894 | 0.05506 |
| 2 | Grouped | 0.07366 | 1723 | 1.555e+07 | 3943 | 0.04984 |
| 2 | Re-paired | 0.07366 | 1723 | 1.555e+07 | 3943 | 0.04986 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.1% ± 3.9 | -5.2% ± 3.6 | +0.3% ± 10.8 | +0.1% ± 5.4 | -11.8% ± 5.9 |
| 0 | Re-paired | -5.1% ± 3.9 | -5.2% ± 3.6 | +0.3% ± 10.8 | +0.1% ± 5.4 | -11.2% ± 6.1 |
| 1 | Grouped | -14.9% ± 4.0 | -14.4% ± 3.7 | -24.6% ± 9.1 | -13.1% ± 5.2 | -21.7% ± 5.2 |
| 1 | Re-paired | -14.9% ± 4.0 | -14.4% ± 3.7 | -24.6% ± 9.1 | -13.1% ± 5.2 | -21.8% ± 5.3 |
| 2 | Grouped | -3.3% ± 2.9 | -3.4% ± 2.5 | +2.5% ± 8.2 | +1.3% ± 4.0 | -9.5% ± 4.9 |
| 2 | Re-paired | -3.3% ± 2.9 | -3.4% ± 2.5 | +2.5% ± 8.2 | +1.3% ± 4.0 | -9.5% ± 4.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 52.9% | 57.6% | +4.7 ± 1.4 | n/a |
| 0 | 20,084 | Grouped | 53.1% | 55.3% | +2.2 ± 1.2 | -2.5 ± 0.9 |
| 0 | 20,084 | Re-paired | 52.9% | 55.3% | +2.4 ± 1.2 | -2.3 ± 0.9 |
| 1 | 20,084 | One-shot | 53.7% | 65.1% | +11.4 ± 1.8 | n/a |
| 1 | 20,084 | Grouped | 53.3% | 60.7% | +7.4 ± 1.5 | -4.0 ± 1.2 |
| 1 | 20,084 | Re-paired | 53.7% | 60.7% | +7.0 ± 1.5 | -4.4 ± 1.1 |
| 2 | 20,084 | One-shot | 54.0% | 61.3% | +7.3 ± 1.1 | n/a |
| 2 | 20,084 | Grouped | 54.4% | 56.1% | +1.7 ± 1.0 | -5.6 ± 0.9 |
| 2 | 20,084 | Re-paired | 54.0% | 56.1% | +2.1 ± 1.0 | -5.2 ± 0.8 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 52.4% | 57.3% | +4.9 ± 2.7 | n/a |
| 0 | 623 | Grouped | 50.0% | 54.6% | +4.6 ± 2.6 | -0.3 ± 5.0 |
| 0 | 623 | Re-paired | 52.4% | 54.6% | +2.2 ± 4.3 | -2.7 ± 6.1 |
| 1 | 889 | One-shot | 54.0% | 59.2% | +5.2 ± 4.7 | n/a |
| 1 | 889 | Grouped | 51.0% | 51.0% | -0.1 ± 2.8 | -5.2 ± 4.0 |
| 1 | 889 | Re-paired | 54.0% | 51.0% | -3.0 ± 1.9 | -8.2 ± 3.8 |
| 2 | 350 | One-shot | 51.4% | 62.6% | +11.1 ± 1.5 | n/a |
| 2 | 350 | Grouped | 49.3% | 53.1% | +3.9 ± 1.4 | -7.3 ± 1.4 |
| 2 | 350 | Re-paired | 51.4% | 53.1% | +1.7 ± 1.0 | -9.4 ± 2.2 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 103,905 parameters.
