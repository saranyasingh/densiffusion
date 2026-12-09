# electricity_mixed, PriSTI, CSDI-size model, draws12

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_pristi_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.07492 | 1825 | 1.766e+07 | 4203 | 0.05807 |
| 0 | Grouped | 0.06419 | 1571 | 1.245e+07 | 3528 | 0.04514 |
| 0 | Re-paired | 0.06419 | 1571 | 1.245e+07 | 3528 | 0.04531 |
| 1 | One-shot | 0.06985 | 1696 | 1.606e+07 | 4007 | 0.05023 |
| 1 | Grouped | 0.06313 | 1544 | 1.353e+07 | 3678 | 0.04203 |
| 1 | Re-paired | 0.06313 | 1544 | 1.353e+07 | 3678 | 0.04187 |
| 2 | One-shot | 0.07721 | 1884 | 1.959e+07 | 4426 | 0.06083 |
| 2 | Grouped | 0.06408 | 1581 | 1.259e+07 | 3548 | 0.04334 |
| 2 | Re-paired | 0.06408 | 1581 | 1.259e+07 | 3548 | 0.04329 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -14.3% ± 4.1 | -14.0% ± 3.8 | -29.5% ± 13.2 | -16.1% ± 7.8 | -22.3% ± 6.0 |
| 0 | Re-paired | -14.3% ± 4.1 | -14.0% ± 3.8 | -29.5% ± 13.2 | -16.1% ± 7.8 | -22.0% ± 6.0 |
| 1 | Grouped | -9.6% ± 2.8 | -9.0% ± 2.4 | -15.7% ± 9.3 | -8.2% ± 5.0 | -16.3% ± 4.6 |
| 1 | Re-paired | -9.6% ± 2.8 | -9.0% ± 2.4 | -15.7% ± 9.3 | -8.2% ± 5.0 | -16.7% ± 4.6 |
| 2 | Grouped | -17.0% ± 3.8 | -16.1% ± 3.3 | -35.8% ± 10.0 | -19.9% ± 6.2 | -28.8% ± 4.5 |
| 2 | Re-paired | -17.0% ± 3.8 | -16.1% ± 3.3 | -35.8% ± 10.0 | -19.9% ± 6.2 | -28.8% ± 4.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 50.1% | 60.4% | +10.4 ± 1.2 | n/a |
| 0 | 20,084 | Grouped | 50.0% | 56.0% | +6.0 ± 1.0 | -4.4 ± 1.0 |
| 0 | 20,084 | Re-paired | 50.1% | 56.0% | +6.0 ± 1.0 | -4.4 ± 1.0 |
| 1 | 20,084 | One-shot | 50.4% | 58.0% | +7.6 ± 0.9 | n/a |
| 1 | 20,084 | Grouped | 50.2% | 54.5% | +4.3 ± 0.9 | -3.3 ± 0.8 |
| 1 | 20,084 | Re-paired | 50.4% | 54.5% | +4.1 ± 0.9 | -3.5 ± 0.8 |
| 2 | 20,084 | One-shot | 50.2% | 59.9% | +9.7 ± 1.3 | n/a |
| 2 | 20,084 | Grouped | 49.8% | 54.9% | +5.0 ± 1.0 | -4.7 ± 0.8 |
| 2 | 20,084 | Re-paired | 50.2% | 54.9% | +4.6 ± 1.0 | -5.1 ± 0.8 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 50.9% | 58.7% | +7.8 ± 3.3 | n/a |
| 0 | 623 | Grouped | 50.6% | 55.1% | +4.4 ± 2.1 | -3.4 ± 2.9 |
| 0 | 623 | Re-paired | 50.9% | 55.1% | +4.1 ± 1.8 | -3.7 ± 3.0 |
| 1 | 889 | One-shot | 50.7% | 61.0% | +10.3 ± 3.5 | n/a |
| 1 | 889 | Grouped | 50.0% | 60.1% | +10.1 ± 4.0 | -0.2 ± 2.1 |
| 1 | 889 | Re-paired | 50.7% | 60.1% | +9.4 ± 3.9 | -0.9 ± 2.2 |
| 2 | 350 | One-shot | 49.4% | 60.3% | +10.9 ± 3.5 | n/a |
| 2 | 350 | Grouped | 49.2% | 53.7% | +4.5 ± 2.0 | -6.4 ± 2.3 |
| 2 | 350 | Re-paired | 49.4% | 53.7% | +4.3 ± 2.9 | -6.6 ± 1.3 |

Scored: 54 windows, 5,781 cells, 12 draws per window. Model: 363,713 parameters.
