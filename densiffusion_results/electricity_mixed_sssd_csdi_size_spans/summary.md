# electricity_mixed, SSSD, CSDI-size model, spans

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_sssd_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1177 | 2658 | 3.888e+07 | 6235 | 0.08936 |
| 0 | Grouped | 0.1097 | 2451 | 3.936e+07 | 6274 | 0.08441 |
| 0 | Re-paired | 0.1097 | 2451 | 3.936e+07 | 6274 | 0.08437 |
| 1 | One-shot | 0.1197 | 2750 | 3.891e+07 | 6238 | 0.08126 |
| 1 | Grouped | 0.1053 | 2413 | 2.907e+07 | 5391 | 0.07151 |
| 1 | Re-paired | 0.1053 | 2413 | 2.907e+07 | 5391 | 0.0721 |
| 2 | One-shot | 0.1332 | 3000 | 5.463e+07 | 7391 | 0.1063 |
| 2 | Grouped | 0.1134 | 2532 | 4.286e+07 | 6547 | 0.08912 |
| 2 | Re-paired | 0.1134 | 2532 | 4.286e+07 | 6547 | 0.08964 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -6.7% ± 3.7 | -7.8% ± 3.3 | +1.2% ± 8.8 | +0.6% ± 4.4 | -5.5% ± 5.3 |
| 0 | Re-paired | -6.7% ± 3.7 | -7.8% ± 3.3 | +1.2% ± 8.8 | +0.6% ± 4.4 | -5.6% ± 5.2 |
| 1 | Grouped | -12.0% ± 2.3 | -12.3% ± 2.2 | -25.3% ± 6.4 | -13.6% ± 3.7 | -12.0% ± 4.2 |
| 1 | Re-paired | -12.0% ± 2.3 | -12.3% ± 2.2 | -25.3% ± 6.4 | -13.6% ± 3.7 | -11.3% ± 4.2 |
| 2 | Grouped | -14.9% ± 2.4 | -15.6% ± 2.2 | -21.5% ± 4.0 | -11.4% ± 2.3 | -16.1% ± 3.4 |
| 2 | Re-paired | -14.9% ± 2.4 | -15.6% ± 2.2 | -21.5% ± 4.0 | -11.4% ± 2.3 | -15.6% ± 3.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 52.8% | 55.5% | +2.7 ± 1.1 | n/a |
| 0 | 20,084 | Grouped | 52.3% | 56.6% | +4.3 ± 1.3 | +1.5 ± 1.1 |
| 0 | 20,084 | Re-paired | 52.8% | 56.6% | +3.8 ± 1.3 | +1.1 ± 1.0 |
| 1 | 20,084 | One-shot | 52.9% | 58.4% | +5.4 ± 1.3 | n/a |
| 1 | 20,084 | Grouped | 53.1% | 58.0% | +5.0 ± 1.2 | -0.5 ± 0.9 |
| 1 | 20,084 | Re-paired | 52.9% | 58.0% | +5.1 ± 1.2 | -0.3 ± 0.7 |
| 2 | 20,084 | One-shot | 53.8% | 58.0% | +4.2 ± 1.3 | n/a |
| 2 | 20,084 | Grouped | 53.7% | 55.9% | +2.2 ± 1.1 | -2.0 ± 1.0 |
| 2 | 20,084 | Re-paired | 53.8% | 55.9% | +2.1 ± 1.2 | -2.1 ± 1.0 |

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

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 546,568 parameters.
