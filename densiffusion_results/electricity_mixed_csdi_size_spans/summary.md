# electricity_mixed, CSDI-size model, spans

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.06449 | 1468 | 1.049e+07 | 3238 | 0.04389 |
| 0 | Grouped | 0.06195 | 1432 | 1.062e+07 | 3259 | 0.03963 |
| 0 | Re-paired | 0.06195 | 1432 | 1.062e+07 | 3259 | 0.03975 |
| 1 | One-shot | 0.06128 | 1418 | 1.156e+07 | 3400 | 0.04115 |
| 1 | Grouped | 0.06021 | 1396 | 1.058e+07 | 3252 | 0.03911 |
| 1 | Re-paired | 0.06021 | 1396 | 1.058e+07 | 3252 | 0.03916 |
| 2 | One-shot | 0.05749 | 1351 | 8.983e+06 | 2997 | 0.03595 |
| 2 | Grouped | 0.0582 | 1357 | 9.714e+06 | 3117 | 0.03526 |
| 2 | Re-paired | 0.0582 | 1357 | 9.714e+06 | 3117 | 0.03505 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.9% ± 3.2 | -2.4% ± 3.1 | +1.3% ± 11.9 | +0.6% ± 5.9 | -9.7% ± 5.1 |
| 0 | Re-paired | -3.9% ± 3.2 | -2.4% ± 3.1 | +1.3% ± 11.9 | +0.6% ± 5.9 | -9.4% ± 5.0 |
| 1 | Grouped | -1.8% ± 2.6 | -1.5% ± 2.8 | -8.5% ± 8.8 | -4.3% ± 4.6 | -5.0% ± 4.6 |
| 1 | Re-paired | -1.8% ± 2.6 | -1.5% ± 2.8 | -8.5% ± 8.8 | -4.3% ± 4.6 | -4.8% ± 4.5 |
| 2 | Grouped | +1.2% ± 2.3 | +0.4% ± 2.2 | +8.1% ± 8.7 | +4.0% ± 4.2 | -1.9% ± 3.6 |
| 2 | Re-paired | +1.2% ± 2.3 | +0.4% ± 2.2 | +8.1% ± 8.7 | +4.0% ± 4.2 | -2.5% ± 3.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 51.6% | 58.0% | +6.4 ± 1.3 | n/a |
| 0 | 20,084 | Grouped | 51.9% | 54.7% | +2.8 ± 1.0 | -3.6 ± 1.0 |
| 0 | 20,084 | Re-paired | 51.6% | 54.7% | +3.0 ± 0.9 | -3.3 ± 0.9 |
| 1 | 20,084 | One-shot | 51.6% | 55.2% | +3.6 ± 1.0 | n/a |
| 1 | 20,084 | Grouped | 51.2% | 55.8% | +4.6 ± 1.1 | +1.0 ± 0.9 |
| 1 | 20,084 | Re-paired | 51.6% | 55.8% | +4.1 ± 1.0 | +0.5 ± 0.8 |
| 2 | 20,084 | One-shot | 51.8% | 54.5% | +2.8 ± 0.8 | n/a |
| 2 | 20,084 | Grouped | 52.7% | 53.4% | +0.7 ± 0.8 | -2.1 ± 0.7 |
| 2 | 20,084 | Re-paired | 51.8% | 53.4% | +1.6 ± 0.7 | -1.2 ± 0.5 |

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
