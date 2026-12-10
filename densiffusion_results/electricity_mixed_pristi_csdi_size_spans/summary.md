# electricity_mixed, PriSTI, CSDI-size model, spans

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_pristi_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.0831 | 1917 | 1.957e+07 | 4424 | 0.06336 |
| 0 | Grouped | 0.07111 | 1650 | 1.474e+07 | 3840 | 0.04841 |
| 0 | Re-paired | 0.07111 | 1650 | 1.474e+07 | 3840 | 0.04815 |
| 1 | One-shot | 0.07774 | 1810 | 1.818e+07 | 4264 | 0.05564 |
| 1 | Grouped | 0.07019 | 1636 | 1.458e+07 | 3818 | 0.04767 |
| 1 | Re-paired | 0.07019 | 1636 | 1.458e+07 | 3818 | 0.04737 |
| 2 | One-shot | 0.08093 | 1889 | 1.872e+07 | 4327 | 0.05943 |
| 2 | Grouped | 0.07049 | 1642 | 1.461e+07 | 3823 | 0.04727 |
| 2 | Re-paired | 0.07049 | 1642 | 1.461e+07 | 3823 | 0.04685 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -14.4% ± 4.4 | -14.0% ± 4.4 | -24.7% ± 15.0 | -13.2% ± 8.7 | -23.6% ± 6.4 |
| 0 | Re-paired | -14.4% ± 4.4 | -14.0% ± 4.4 | -24.7% ± 15.0 | -13.2% ± 8.7 | -24.0% ± 6.4 |
| 1 | Grouped | -9.7% ± 3.1 | -9.6% ± 3.1 | -19.8% ± 8.6 | -10.4% ± 4.8 | -14.3% ± 4.8 |
| 1 | Re-paired | -9.7% ± 3.1 | -9.6% ± 3.1 | -19.8% ± 8.6 | -10.4% ± 4.8 | -14.9% ± 4.8 |
| 2 | Grouped | -12.9% ± 3.8 | -13.1% ± 3.9 | -21.9% ± 13.7 | -11.7% ± 7.8 | -20.5% ± 5.5 |
| 2 | Re-paired | -12.9% ± 3.8 | -13.1% ± 3.9 | -21.9% ± 13.7 | -11.7% ± 7.8 | -21.2% ± 5.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 50.3% | 60.0% | +9.7 ± 1.3 | n/a |
| 0 | 20,084 | Grouped | 50.2% | 54.9% | +4.7 ± 1.0 | -5.0 ± 1.5 |
| 0 | 20,084 | Re-paired | 50.3% | 54.9% | +4.5 ± 1.0 | -5.2 ± 1.3 |
| 1 | 20,084 | One-shot | 49.9% | 57.5% | +7.6 ± 1.1 | n/a |
| 1 | 20,084 | Grouped | 49.4% | 55.6% | +6.2 ± 1.1 | -1.4 ± 1.0 |
| 1 | 20,084 | Re-paired | 49.9% | 55.6% | +5.7 ± 1.0 | -1.9 ± 0.9 |
| 2 | 20,084 | One-shot | 50.4% | 58.7% | +8.3 ± 1.2 | n/a |
| 2 | 20,084 | Grouped | 50.1% | 53.9% | +3.8 ± 1.0 | -4.5 ± 1.0 |
| 2 | 20,084 | Re-paired | 50.4% | 53.9% | +3.6 ± 1.0 | -4.7 ± 0.9 |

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
