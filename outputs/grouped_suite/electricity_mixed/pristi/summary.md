# electricity_mixed, pristi

LSTNet electricity, 8 clients; gap mask; scored on the last 15%.

Settings id `97eaa8a9f360`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.09492 | 2237 | 2.267e+07 | 4762 | 0.07121 |
| 0 | Grouped | 0.08288 | 1965 | 2.045e+07 | 4522 | 0.05626 |
| 0 | Re-paired | 0.08288 | 1965 | 2.045e+07 | 4522 | 0.05638 |
| 1 | One-shot | 0.1027 | 2429 | 2.863e+07 | 5351 | 0.07805 |
| 1 | Grouped | 0.08643 | 2051 | 2.069e+07 | 4549 | 0.06018 |
| 1 | Re-paired | 0.08643 | 2051 | 2.069e+07 | 4549 | 0.05955 |
| 2 | One-shot | 0.0898 | 2136 | 1.988e+07 | 4458 | 0.06524 |
| 2 | Grouped | 0.07982 | 1881 | 1.784e+07 | 4224 | 0.05337 |
| 2 | Re-paired | 0.07982 | 1881 | 1.784e+07 | 4224 | 0.05333 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -12.7% ± 4.4 | -12.2% ± 4.3 | -9.8% ± 13.3 | -5.0% ± 7.0 | -21.0% ± 7.5 |
| 0 | Re-paired | -12.7% ± 4.4 | -12.2% ± 4.3 | -9.8% ± 13.3 | -5.0% ± 7.0 | -20.8% ± 7.5 |
| 1 | Grouped | -15.9% ± 3.8 | -15.5% ± 3.7 | -27.7% ± 9.6 | -15.0% ± 5.6 | -22.9% ± 5.3 |
| 1 | Re-paired | -15.9% ± 3.8 | -15.5% ± 3.7 | -27.7% ± 9.6 | -15.0% ± 5.6 | -23.7% ± 5.4 |
| 2 | Grouped | -11.1% ± 4.5 | -11.9% ± 4.3 | -10.2% ± 12.2 | -5.3% ± 6.4 | -18.2% ± 7.7 |
| 2 | Re-paired | -11.1% ± 4.5 | -11.9% ± 4.3 | -10.2% ± 12.2 | -5.3% ± 6.4 | -18.3% ± 7.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 50.0% | 60.7% | +10.8 ± 1.6 | n/a |
| 0 | 20,084 | Grouped | 50.0% | 55.8% | +5.7 ± 1.3 | -5.0 ± 1.3 |
| 0 | 20,084 | Re-paired | 50.0% | 55.8% | +5.8 ± 1.3 | -5.0 ± 1.3 |
| 1 | 20,084 | One-shot | 50.1% | 60.6% | +10.4 ± 1.5 | n/a |
| 1 | 20,084 | Grouped | 49.7% | 55.4% | +5.7 ± 1.3 | -4.7 ± 1.1 |
| 1 | 20,084 | Re-paired | 50.1% | 55.4% | +5.3 ± 1.2 | -5.1 ± 1.1 |
| 2 | 20,084 | One-shot | 50.4% | 59.2% | +8.8 ± 1.6 | n/a |
| 2 | 20,084 | Grouped | 50.5% | 54.2% | +3.8 ± 1.1 | -5.1 ± 1.6 |
| 2 | 20,084 | Re-paired | 50.4% | 54.2% | +3.8 ± 1.1 | -5.0 ± 1.5 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 49.4% | 58.7% | +9.4 ± 2.3 | n/a |
| 0 | 623 | Grouped | 50.8% | 52.8% | +2.0 ± 1.7 | -7.4 ± 2.9 |
| 0 | 623 | Re-paired | 49.4% | 52.8% | +3.5 ± 2.2 | -5.9 ± 4.1 |
| 1 | 889 | One-shot | 48.7% | 64.5% | +15.7 ± 7.3 | n/a |
| 1 | 889 | Grouped | 50.3% | 60.2% | +9.9 ± 5.1 | -5.8 ± 2.9 |
| 1 | 889 | Re-paired | 48.7% | 60.2% | +11.5 ± 5.1 | -4.3 ± 2.6 |
| 2 | 350 | One-shot | 47.7% | 54.0% | +6.3 ± 4.7 | n/a |
| 2 | 350 | Grouped | 50.3% | 52.6% | +2.3 ± 6.5 | -4.0 ± 6.7 |
| 2 | 350 | Re-paired | 47.7% | 52.6% | +4.9 ± 6.7 | -1.4 ± 6.7 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 104,257 parameters.
