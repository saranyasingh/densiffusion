# electricity_mixed, PriSTI, CSDI-size model, spans_third

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_pristi_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 17.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.0831 | 1917 | 1.957e+07 | 4424 | 0.06336 |
| 0 | Grouped | 0.06901 | 1583 | 1.344e+07 | 3666 | 0.04654 |
| 0 | Re-paired | 0.06901 | 1583 | 1.344e+07 | 3666 | 0.04665 |
| 1 | One-shot | 0.07774 | 1810 | 1.818e+07 | 4264 | 0.05564 |
| 1 | Grouped | 0.07076 | 1603 | 1.437e+07 | 3791 | 0.04822 |
| 1 | Re-paired | 0.07076 | 1603 | 1.437e+07 | 3791 | 0.04793 |
| 2 | One-shot | 0.08093 | 1889 | 1.872e+07 | 4327 | 0.05943 |
| 2 | Grouped | 0.06968 | 1619 | 1.346e+07 | 3668 | 0.04582 |
| 2 | Re-paired | 0.06968 | 1619 | 1.346e+07 | 3668 | 0.04582 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -17.0% ± 4.5 | -17.4% ± 4.4 | -31.4% ± 14.5 | -17.1% ± 8.8 | -26.5% ± 6.6 |
| 0 | Re-paired | -17.0% ± 4.5 | -17.4% ± 4.4 | -31.4% ± 14.5 | -17.1% ± 8.8 | -26.4% ± 6.5 |
| 1 | Grouped | -9.0% ± 3.4 | -11.4% ± 3.1 | -21.0% ± 9.7 | -11.1% ± 5.5 | -13.3% ± 5.3 |
| 1 | Re-paired | -9.0% ± 3.4 | -11.4% ± 3.1 | -21.0% ± 9.7 | -11.1% ± 5.5 | -13.9% ± 5.3 |
| 2 | Grouped | -13.9% ± 3.8 | -14.3% ± 3.9 | -28.1% ± 11.3 | -15.2% ± 6.7 | -22.9% ± 5.2 |
| 2 | Re-paired | -13.9% ± 3.8 | -14.3% ± 3.9 | -28.1% ± 11.3 | -15.2% ± 6.7 | -22.9% ± 5.2 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 50.3% | 60.0% | +9.7 ± 1.3 | n/a |
| 0 | 20,084 | Grouped | 49.9% | 54.7% | +4.8 ± 0.9 | -4.9 ± 1.2 |
| 0 | 20,084 | Re-paired | 50.3% | 54.7% | +4.4 ± 1.0 | -5.3 ± 1.2 |
| 1 | 20,084 | One-shot | 49.9% | 57.5% | +7.6 ± 1.1 | n/a |
| 1 | 20,084 | Grouped | 50.1% | 55.0% | +4.9 ± 1.0 | -2.7 ± 0.8 |
| 1 | 20,084 | Re-paired | 49.9% | 55.0% | +5.1 ± 0.9 | -2.5 ± 0.8 |
| 2 | 20,084 | One-shot | 50.4% | 58.7% | +8.3 ± 1.2 | n/a |
| 2 | 20,084 | Grouped | 50.2% | 54.6% | +4.4 ± 1.0 | -3.9 ± 0.9 |
| 2 | 20,084 | Re-paired | 50.4% | 54.6% | +4.2 ± 1.1 | -4.1 ± 0.8 |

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

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 363,713 parameters.
