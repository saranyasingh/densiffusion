# electricity, PriSTI, CSDI-size model, draws12

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_pristi_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1324 | 1752 | 3.418e+07 | 5846 | 0.115 |
| 0 | Grouped | 0.1123 | 1489 | 2.515e+07 | 5015 | 0.09444 |
| 0 | Re-paired | 0.1123 | 1489 | 2.515e+07 | 5015 | 0.09456 |
| 1 | One-shot | 0.1389 | 1831 | 3.712e+07 | 6093 | 0.1211 |
| 1 | Grouped | 0.116 | 1557 | 2.752e+07 | 5246 | 0.09842 |
| 1 | Re-paired | 0.116 | 1557 | 2.752e+07 | 5246 | 0.09854 |
| 2 | One-shot | 0.153 | 1982 | 4.392e+07 | 6627 | 0.1369 |
| 2 | Grouped | 0.1181 | 1562 | 2.724e+07 | 5219 | 0.1007 |
| 2 | Re-paired | 0.1181 | 1562 | 2.724e+07 | 5219 | 0.1007 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -15.2% ± 2.8 | -15.0% ± 2.7 | -26.4% ± 4.6 | -14.2% ± 2.7 | -17.9% ± 3.3 |
| 0 | Re-paired | -15.2% ± 2.8 | -15.0% ± 2.7 | -26.4% ± 4.6 | -14.2% ± 2.7 | -17.8% ± 3.3 |
| 1 | Grouped | -16.5% ± 2.9 | -15.0% ± 2.7 | -25.9% ± 5.0 | -13.9% ± 2.9 | -18.7% ± 3.4 |
| 1 | Re-paired | -16.5% ± 2.9 | -15.0% ± 2.7 | -25.9% ± 5.0 | -13.9% ± 2.9 | -18.6% ± 3.4 |
| 2 | Grouped | -22.8% ± 2.8 | -21.2% ± 2.7 | -38.0% ± 4.5 | -21.3% ± 2.8 | -26.4% ± 3.2 |
| 2 | Re-paired | -22.8% ± 2.8 | -21.2% ± 2.7 | -38.0% ± 4.5 | -21.3% ± 2.8 | -26.5% ± 3.2 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 50.0% | 58.8% | +8.8 ± 0.9 | n/a |
| 0 | 47,600 | Grouped | 50.1% | 56.0% | +5.9 ± 0.6 | -2.9 ± 0.7 |
| 0 | 47,600 | Re-paired | 50.0% | 56.0% | +6.0 ± 0.7 | -2.8 ± 0.7 |
| 1 | 47,600 | One-shot | 50.2% | 59.0% | +8.8 ± 0.9 | n/a |
| 1 | 47,600 | Grouped | 50.1% | 56.8% | +6.7 ± 0.8 | -2.1 ± 0.7 |
| 1 | 47,600 | Re-paired | 50.2% | 56.8% | +6.7 ± 0.8 | -2.2 ± 0.7 |
| 2 | 47,600 | One-shot | 50.0% | 60.9% | +10.8 ± 1.0 | n/a |
| 2 | 47,600 | Grouped | 49.9% | 58.1% | +8.2 ± 0.8 | -2.6 ± 0.6 |
| 2 | 47,600 | Re-paired | 50.0% | 58.1% | +8.1 ± 0.8 | -2.8 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 50.4% | 57.6% | +7.2 ± 6.5 | n/a |
| 0 | 875 | Grouped | 50.2% | 62.5% | +12.3 ± 5.0 | +5.1 ± 2.5 |
| 0 | 875 | Re-paired | 50.4% | 62.5% | +12.1 ± 5.1 | +4.9 ± 2.7 |
| 1 | 1,113 | One-shot | 50.7% | 57.4% | +6.7 ± 3.5 | n/a |
| 1 | 1,113 | Grouped | 51.0% | 53.0% | +2.0 ± 3.6 | -4.8 ± 3.9 |
| 1 | 1,113 | Re-paired | 50.7% | 53.0% | +2.3 ± 3.9 | -4.4 ± 3.8 |
| 2 | 861 | One-shot | 49.4% | 60.4% | +11.0 ± 5.1 | n/a |
| 2 | 861 | Grouped | 50.3% | 59.3% | +9.1 ± 4.7 | -1.9 ± 3.2 |
| 2 | 861 | Re-paired | 49.4% | 59.3% | +9.9 ± 5.2 | -1.0 ± 3.1 |

Scored: 124 windows, 13,743 cells, 12 draws per window. Model: 363,713 parameters.
