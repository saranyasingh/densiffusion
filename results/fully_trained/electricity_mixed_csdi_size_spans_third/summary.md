# electricity_mixed, CSDI-size model, spans_third

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 17.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.06449 | 1468 | 1.049e+07 | 3238 | 0.04389 |
| 0 | Grouped | 0.06107 | 1385 | 9.621e+06 | 3102 | 0.03926 |
| 0 | Re-paired | 0.06107 | 1385 | 9.621e+06 | 3102 | 0.03937 |
| 1 | One-shot | 0.06128 | 1418 | 1.156e+07 | 3400 | 0.04115 |
| 1 | Grouped | 0.05916 | 1343 | 9.897e+06 | 3146 | 0.03809 |
| 1 | Re-paired | 0.05916 | 1343 | 9.897e+06 | 3146 | 0.03816 |
| 2 | One-shot | 0.05749 | 1351 | 8.983e+06 | 2997 | 0.03595 |
| 2 | Grouped | 0.05749 | 1323 | 8.859e+06 | 2976 | 0.03394 |
| 2 | Re-paired | 0.05749 | 1323 | 8.859e+06 | 2976 | 0.03384 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.3% ± 2.7 | -5.7% ± 2.6 | -8.3% ± 10.6 | -4.2% ± 5.5 | -10.5% ± 4.0 |
| 0 | Re-paired | -5.3% ± 2.7 | -5.7% ± 2.6 | -8.3% ± 10.6 | -4.2% ± 5.5 | -10.3% ± 4.0 |
| 1 | Grouped | -3.5% ± 2.0 | -5.3% ± 2.2 | -14.4% ± 7.1 | -7.5% ± 3.8 | -7.4% ± 3.2 |
| 1 | Re-paired | -3.5% ± 2.0 | -5.3% ± 2.2 | -14.4% ± 7.1 | -7.5% ± 3.8 | -7.3% ± 3.1 |
| 2 | Grouped | -0.0% ± 1.9 | -2.1% ± 1.7 | -1.4% ± 5.0 | -0.7% ± 2.5 | -5.6% ± 3.2 |
| 2 | Re-paired | -0.0% ± 1.9 | -2.1% ± 1.7 | -1.4% ± 5.0 | -0.7% ± 2.5 | -5.9% ± 3.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 51.6% | 58.0% | +6.4 ± 1.3 | n/a |
| 0 | 20,084 | Grouped | 51.6% | 55.5% | +3.9 ± 1.0 | -2.5 ± 0.8 |
| 0 | 20,084 | Re-paired | 51.6% | 55.5% | +3.8 ± 1.0 | -2.5 ± 0.7 |
| 1 | 20,084 | One-shot | 51.6% | 55.2% | +3.6 ± 1.0 | n/a |
| 1 | 20,084 | Grouped | 51.6% | 55.0% | +3.4 ± 1.0 | -0.2 ± 0.9 |
| 1 | 20,084 | Re-paired | 51.6% | 55.0% | +3.4 ± 1.0 | -0.2 ± 0.6 |
| 2 | 20,084 | One-shot | 51.8% | 54.5% | +2.8 ± 0.8 | n/a |
| 2 | 20,084 | Grouped | 51.8% | 53.3% | +1.5 ± 0.8 | -1.3 ± 0.8 |
| 2 | 20,084 | Re-paired | 51.8% | 53.3% | +1.5 ± 0.8 | -1.3 ± 0.6 |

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
