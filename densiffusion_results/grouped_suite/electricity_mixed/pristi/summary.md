# electricity_mixed, pristi

LSTNet electricity, 8 clients; gap mask; scored on the last 15%.

Settings id `97eaa8a9f360`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.09565 | 2257 | 2.309e+07 | 4806 | 0.07201 |
| 0 | Grouped | 0.08317 | 1973 | 2.056e+07 | 4534 | 0.0566 |
| 0 | Re-paired | 0.08317 | 1973 | 2.056e+07 | 4534 | 0.05672 |
| 1 | One-shot | 0.1024 | 2420 | 2.866e+07 | 5354 | 0.07803 |
| 1 | Grouped | 0.08613 | 2044 | 2.063e+07 | 4542 | 0.05996 |
| 1 | Re-paired | 0.08613 | 2044 | 2.063e+07 | 4542 | 0.05923 |
| 2 | One-shot | 0.08947 | 2130 | 1.984e+07 | 4454 | 0.06489 |
| 2 | Grouped | 0.08 | 1886 | 1.799e+07 | 4241 | 0.05369 |
| 2 | Re-paired | 0.08 | 1886 | 1.799e+07 | 4241 | 0.05378 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -13.0% ± 4.4 | -12.6% ± 4.4 | -11.0% ± 13.2 | -5.6% ± 7.0 | -21.4% ± 7.4 |
| 0 | Re-paired | -13.0% ± 4.4 | -12.6% ± 4.4 | -11.0% ± 13.2 | -5.6% ± 7.0 | -21.2% ± 7.5 |
| 1 | Grouped | -15.9% ± 3.9 | -15.5% ± 3.7 | -28.0% ± 9.8 | -15.2% ± 5.8 | -23.2% ± 5.3 |
| 1 | Re-paired | -15.9% ± 3.9 | -15.5% ± 3.7 | -28.0% ± 9.8 | -15.2% ± 5.8 | -24.1% ± 5.5 |
| 2 | Grouped | -10.6% ± 4.5 | -11.5% ± 4.2 | -9.3% ± 12.1 | -4.8% ± 6.3 | -17.3% ± 7.7 |
| 2 | Re-paired | -10.6% ± 4.5 | -11.5% ± 4.2 | -9.3% ± 12.1 | -4.8% ± 6.3 | -17.1% ± 7.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 49.9% | 61.2% | +11.3 ± 1.6 | n/a |
| 0 | 20,084 | Grouped | 50.0% | 55.9% | +5.9 ± 1.3 | -5.4 ± 1.3 |
| 0 | 20,084 | Re-paired | 49.9% | 55.9% | +6.0 ± 1.3 | -5.3 ± 1.3 |
| 1 | 20,084 | One-shot | 50.1% | 60.7% | +10.6 ± 1.5 | n/a |
| 1 | 20,084 | Grouped | 49.7% | 55.6% | +6.0 ± 1.3 | -4.6 ± 1.2 |
| 1 | 20,084 | Re-paired | 50.1% | 55.6% | +5.5 ± 1.2 | -5.0 ± 1.1 |
| 2 | 20,084 | One-shot | 50.3% | 59.1% | +8.8 ± 1.6 | n/a |
| 2 | 20,084 | Grouped | 50.5% | 54.1% | +3.7 ± 1.2 | -5.1 ± 1.6 |
| 2 | 20,084 | Re-paired | 50.3% | 54.1% | +3.8 ± 1.2 | -4.9 ± 1.5 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 49.0% | 58.6% | +9.6 ± 3.1 | n/a |
| 0 | 623 | Grouped | 50.3% | 52.2% | +1.8 ± 1.9 | -7.8 ± 3.6 |
| 0 | 623 | Re-paired | 49.0% | 52.2% | +3.2 ± 2.1 | -6.4 ± 4.5 |
| 1 | 889 | One-shot | 49.3% | 64.3% | +15.1 ± 7.2 | n/a |
| 1 | 889 | Grouped | 50.3% | 60.1% | +9.8 ± 5.3 | -5.3 ± 2.8 |
| 1 | 889 | Re-paired | 49.3% | 60.1% | +10.8 ± 5.1 | -4.3 ± 2.6 |
| 2 | 350 | One-shot | 47.7% | 54.9% | +7.1 ± 3.2 | n/a |
| 2 | 350 | Grouped | 50.7% | 50.6% | -0.1 ± 5.3 | -7.3 ± 5.7 |
| 2 | 350 | Re-paired | 47.7% | 50.6% | +2.9 ± 5.6 | -4.3 ± 6.0 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 104,257 parameters.
