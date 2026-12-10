# electricity, CSDI-size model, draws12

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.0881 | 1199 | 2.069e+07 | 4549 | 0.07088 |
| 0 | Grouped | 0.08645 | 1165 | 2.13e+07 | 4615 | 0.06897 |
| 0 | Re-paired | 0.08645 | 1165 | 2.13e+07 | 4615 | 0.06887 |
| 1 | One-shot | 0.09678 | 1310 | 2.393e+07 | 4892 | 0.07599 |
| 1 | Grouped | 0.0896 | 1223 | 2.007e+07 | 4480 | 0.07014 |
| 1 | Re-paired | 0.0896 | 1223 | 2.007e+07 | 4480 | 0.07025 |
| 2 | One-shot | 0.08435 | 1139 | 1.737e+07 | 4168 | 0.06812 |
| 2 | Grouped | 0.07874 | 1071 | 1.642e+07 | 4052 | 0.06173 |
| 2 | Re-paired | 0.07874 | 1071 | 1.642e+07 | 4052 | 0.06173 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.9% ± 4.2 | -2.8% ± 3.5 | +2.9% ± 9.5 | +1.4% ± 4.7 | -2.7% ± 5.6 |
| 0 | Re-paired | -1.9% ± 4.2 | -2.8% ± 3.5 | +2.9% ± 9.5 | +1.4% ± 4.7 | -2.8% ± 5.6 |
| 1 | Grouped | -7.4% ± 1.9 | -6.7% ± 2.0 | -16.1% ± 5.2 | -8.4% ± 2.9 | -7.7% ± 2.6 |
| 1 | Re-paired | -7.4% ± 1.9 | -6.7% ± 2.0 | -16.1% ± 5.2 | -8.4% ± 2.9 | -7.5% ± 2.6 |
| 2 | Grouped | -6.7% ± 3.8 | -6.0% ± 3.7 | -5.5% ± 13.9 | -2.8% ± 7.2 | -9.4% ± 4.9 |
| 2 | Re-paired | -6.7% ± 3.8 | -6.0% ± 3.7 | -5.5% ± 13.9 | -2.8% ± 7.2 | -9.4% ± 5.0 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 57.5% | 59.0% | +1.5 ± 0.7 | n/a |
| 0 | 47,600 | Grouped | 58.0% | 57.7% | -0.3 ± 0.6 | -1.7 ± 0.6 |
| 0 | 47,600 | Re-paired | 57.5% | 57.7% | +0.2 ± 0.6 | -1.3 ± 0.5 |
| 1 | 47,600 | One-shot | 58.7% | 58.7% | +0.0 ± 0.7 | n/a |
| 1 | 47,600 | Grouped | 58.7% | 57.0% | -1.7 ± 0.6 | -1.7 ± 0.5 |
| 1 | 47,600 | Re-paired | 58.7% | 57.0% | -1.6 ± 0.6 | -1.7 ± 0.4 |
| 2 | 47,600 | One-shot | 57.3% | 58.9% | +1.5 ± 0.7 | n/a |
| 2 | 47,600 | Grouped | 57.7% | 57.2% | -0.5 ± 0.6 | -2.0 ± 0.6 |
| 2 | 47,600 | Re-paired | 57.3% | 57.2% | -0.1 ± 0.6 | -1.6 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 58.4% | 59.8% | +1.4 ± 1.9 | n/a |
| 0 | 875 | Grouped | 49.5% | 53.7% | +4.2 ± 3.0 | +2.8 ± 2.7 |
| 0 | 875 | Re-paired | 58.4% | 53.7% | -4.6 ± 4.2 | -6.1 ± 3.5 |
| 1 | 1,113 | One-shot | 57.4% | 59.5% | +2.1 ± 2.6 | n/a |
| 1 | 1,113 | Grouped | 49.9% | 45.4% | -4.5 ± 3.0 | -6.6 ± 4.6 |
| 1 | 1,113 | Re-paired | 57.4% | 45.4% | -12.0 ± 2.3 | -14.1 ± 3.8 |
| 2 | 861 | One-shot | 57.5% | 63.5% | +6.1 ± 2.3 | n/a |
| 2 | 861 | Grouped | 49.5% | 48.3% | -1.2 ± 3.2 | -7.3 ± 3.4 |
| 2 | 861 | Re-paired | 57.5% | 48.3% | -9.1 ± 3.4 | -15.2 ± 3.2 |

Scored: 124 windows, 13,743 cells, 12 draws per window. Model: 413,633 parameters.
