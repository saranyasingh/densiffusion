# electricity_mixed, SSSD, CSDI-size model, spans_third

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_sssd_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 67.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1177 | 2658 | 3.888e+07 | 6235 | 0.08936 |
| 0 | Grouped | 0.1109 | 2482 | 4.18e+07 | 6465 | 0.0862 |
| 0 | Re-paired | 0.1109 | 2482 | 4.18e+07 | 6465 | 0.08626 |
| 1 | One-shot | 0.1197 | 2750 | 3.891e+07 | 6238 | 0.08126 |
| 1 | Grouped | 0.1054 | 2425 | 3.096e+07 | 5564 | 0.072 |
| 1 | Re-paired | 0.1054 | 2425 | 3.096e+07 | 5564 | 0.07223 |
| 2 | One-shot | 0.1332 | 3000 | 5.463e+07 | 7391 | 0.1063 |
| 2 | Grouped | 0.1129 | 2531 | 4.281e+07 | 6543 | 0.08865 |
| 2 | Re-paired | 0.1129 | 2531 | 4.281e+07 | 6543 | 0.08914 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.7% ± 3.9 | -6.6% ± 3.4 | +7.5% ± 9.7 | +3.7% ± 4.7 | -3.5% ± 5.7 |
| 0 | Re-paired | -5.7% ± 3.9 | -6.6% ± 3.4 | +7.5% ± 9.7 | +3.7% ± 4.7 | -3.5% ± 5.6 |
| 1 | Grouped | -11.9% ± 2.3 | -11.8% ± 2.1 | -20.4% ± 5.9 | -10.8% ± 3.3 | -11.4% ± 4.2 |
| 1 | Re-paired | -11.9% ± 2.3 | -11.8% ± 2.1 | -20.4% ± 5.9 | -10.8% ± 3.3 | -11.1% ± 4.2 |
| 2 | Grouped | -15.2% ± 2.6 | -15.6% ± 2.4 | -21.6% ± 4.1 | -11.5% ± 2.3 | -16.6% ± 3.7 |
| 2 | Re-paired | -15.2% ± 2.6 | -15.6% ± 2.4 | -21.6% ± 4.1 | -11.5% ± 2.3 | -16.1% ± 3.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 52.8% | 55.5% | +2.7 ± 1.1 | n/a |
| 0 | 20,084 | Grouped | 52.9% | 57.1% | +4.3 ± 1.3 | +1.6 ± 1.2 |
| 0 | 20,084 | Re-paired | 52.8% | 57.1% | +4.3 ± 1.4 | +1.6 ± 1.1 |
| 1 | 20,084 | One-shot | 52.9% | 58.4% | +5.4 ± 1.3 | n/a |
| 1 | 20,084 | Grouped | 53.2% | 58.5% | +5.2 ± 1.3 | -0.2 ± 0.9 |
| 1 | 20,084 | Re-paired | 52.9% | 58.5% | +5.6 ± 1.3 | +0.1 ± 0.8 |
| 2 | 20,084 | One-shot | 53.8% | 58.0% | +4.2 ± 1.3 | n/a |
| 2 | 20,084 | Grouped | 54.1% | 56.2% | +2.2 ± 1.0 | -2.0 ± 1.1 |
| 2 | 20,084 | Re-paired | 53.8% | 56.2% | +2.4 ± 1.1 | -1.7 ± 1.0 |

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
