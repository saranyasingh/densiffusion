# electricity_mixed, CSDI-size model, steps

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_csdi_size`, sampled with --group-mode steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.06449 | 1468 | 1.049e+07 | 3238 | 0.04389 |
| 0 | Grouped | 0.06071 | 1417 | 1.051e+07 | 3241 | 0.03627 |
| 0 | Re-paired | 0.06071 | 1417 | 1.051e+07 | 3241 | 0.03628 |
| 1 | One-shot | 0.06128 | 1418 | 1.156e+07 | 3400 | 0.04115 |
| 1 | Grouped | 0.05912 | 1374 | 1.061e+07 | 3257 | 0.03831 |
| 1 | Re-paired | 0.05912 | 1374 | 1.061e+07 | 3257 | 0.03844 |
| 2 | One-shot | 0.05749 | 1351 | 8.983e+06 | 2997 | 0.03595 |
| 2 | Grouped | 0.05834 | 1362 | 9.731e+06 | 3119 | 0.03472 |
| 2 | Re-paired | 0.05834 | 1362 | 9.731e+06 | 3119 | 0.03457 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.9% ± 3.0 | -3.5% ± 3.0 | +0.2% ± 10.5 | +0.1% ± 5.3 | -17.4% ± 4.9 |
| 0 | Re-paired | -5.9% ± 3.0 | -3.5% ± 3.0 | +0.2% ± 10.5 | +0.1% ± 5.3 | -17.3% ± 4.9 |
| 1 | Grouped | -3.5% ± 3.3 | -3.1% ± 3.5 | -8.2% ± 10.6 | -4.2% ± 5.6 | -6.9% ± 5.6 |
| 1 | Re-paired | -3.5% ± 3.3 | -3.1% ± 3.5 | -8.2% ± 10.6 | -4.2% ± 5.6 | -6.6% ± 5.5 |
| 2 | Grouped | +1.5% ± 2.2 | +0.8% ± 1.9 | +8.3% ± 7.0 | +4.1% ± 3.4 | -3.4% ± 3.9 |
| 2 | Re-paired | +1.5% ± 2.2 | +0.8% ± 1.9 | +8.3% ± 7.0 | +4.1% ± 3.4 | -3.8% ± 4.0 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 51.6% | 58.0% | +6.4 ± 1.3 | n/a |
| 0 | 20,084 | Grouped | 51.2% | 54.0% | +2.7 ± 0.7 | -3.6 ± 1.1 |
| 0 | 20,084 | Re-paired | 51.6% | 54.0% | +2.3 ± 0.7 | -4.1 ± 1.0 |
| 1 | 20,084 | One-shot | 51.6% | 55.2% | +3.6 ± 1.0 | n/a |
| 1 | 20,084 | Grouped | 51.8% | 53.8% | +1.9 ± 0.9 | -1.7 ± 0.8 |
| 1 | 20,084 | Re-paired | 51.6% | 53.8% | +2.1 ± 0.9 | -1.5 ± 0.6 |
| 2 | 20,084 | One-shot | 51.8% | 54.5% | +2.8 ± 0.8 | n/a |
| 2 | 20,084 | Grouped | 51.6% | 52.8% | +1.2 ± 0.8 | -1.6 ± 0.8 |
| 2 | 20,084 | Re-paired | 51.8% | 52.8% | +1.1 ± 0.7 | -1.7 ± 0.7 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 0 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 0 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 1 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 1 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 1 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 2 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 2 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 2 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 413,633 parameters.
