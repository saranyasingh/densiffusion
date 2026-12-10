# electricity, SSSD, CSDI-size model, draws12

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_sssd_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1459 | 1787 | 3.756e+07 | 6129 | 0.1222 |
| 0 | Grouped | 0.1515 | 1862 | 4.222e+07 | 6498 | 0.1288 |
| 0 | Re-paired | 0.1515 | 1862 | 4.222e+07 | 6498 | 0.1286 |
| 1 | One-shot | 0.134 | 1613 | 3.425e+07 | 5853 | 0.1097 |
| 1 | Grouped | 0.134 | 1606 | 3.336e+07 | 5776 | 0.1108 |
| 1 | Re-paired | 0.134 | 1606 | 3.336e+07 | 5776 | 0.1108 |
| 2 | One-shot | 0.1496 | 1753 | 3.879e+07 | 6228 | 0.1325 |
| 2 | Grouped | 0.1506 | 1761 | 3.853e+07 | 6207 | 0.1322 |
| 2 | Re-paired | 0.1506 | 1761 | 3.853e+07 | 6207 | 0.1323 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +3.8% ± 1.3 | +4.2% ± 1.3 | +12.4% ± 2.8 | +6.0% ± 1.3 | +5.4% ± 1.6 |
| 0 | Re-paired | +3.8% ± 1.3 | +4.2% ± 1.3 | +12.4% ± 2.8 | +6.0% ± 1.3 | +5.2% ± 1.6 |
| 1 | Grouped | -0.0% ± 0.9 | -0.4% ± 0.9 | -2.6% ± 1.9 | -1.3% ± 1.0 | +1.1% ± 1.2 |
| 1 | Re-paired | -0.0% ± 0.9 | -0.4% ± 0.9 | -2.6% ± 1.9 | -1.3% ± 1.0 | +1.1% ± 1.2 |
| 2 | Grouped | +0.7% ± 1.0 | +0.4% ± 1.0 | -0.7% ± 2.1 | -0.3% ± 1.0 | -0.2% ± 1.1 |
| 2 | Re-paired | +0.7% ± 1.0 | +0.4% ± 1.0 | -0.7% ± 2.1 | -0.3% ± 1.0 | -0.2% ± 1.1 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 55.7% | 61.9% | +6.2 ± 0.8 | n/a |
| 0 | 47,600 | Grouped | 54.8% | 61.8% | +7.0 ± 0.7 | +0.8 ± 0.5 |
| 0 | 47,600 | Re-paired | 55.7% | 61.8% | +6.1 ± 0.8 | -0.1 ± 0.4 |
| 1 | 47,600 | One-shot | 56.5% | 58.3% | +1.7 ± 0.7 | n/a |
| 1 | 47,600 | Grouped | 56.3% | 59.6% | +3.3 ± 0.7 | +1.6 ± 0.5 |
| 1 | 47,600 | Re-paired | 56.5% | 59.6% | +3.1 ± 0.7 | +1.4 ± 0.4 |
| 2 | 47,600 | One-shot | 56.7% | 66.0% | +9.3 ± 0.9 | n/a |
| 2 | 47,600 | Grouped | 57.0% | 64.5% | +7.5 ± 0.9 | -1.8 ± 0.5 |
| 2 | 47,600 | Re-paired | 56.7% | 64.5% | +7.8 ± 0.8 | -1.5 ± 0.4 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 56.7% | 63.7% | +7.0 ± 5.2 | n/a |
| 0 | 875 | Grouped | 50.3% | 62.1% | +11.7 ± 4.8 | +4.7 ± 2.8 |
| 0 | 875 | Re-paired | 56.7% | 62.1% | +5.4 ± 4.5 | -1.6 ± 2.4 |
| 1 | 1,113 | One-shot | 55.7% | 55.2% | -0.5 ± 2.0 | n/a |
| 1 | 1,113 | Grouped | 50.0% | 58.4% | +8.4 ± 4.1 | +8.8 ± 4.0 |
| 1 | 1,113 | Re-paired | 55.7% | 58.4% | +2.7 ± 3.8 | +3.2 ± 3.7 |
| 2 | 861 | One-shot | 56.6% | 69.3% | +12.8 ± 4.5 | n/a |
| 2 | 861 | Grouped | 49.4% | 63.8% | +14.4 ± 4.2 | +1.6 ± 4.0 |
| 2 | 861 | Re-paired | 56.6% | 63.8% | +7.2 ± 3.1 | -5.6 ± 2.6 |

Scored: 124 windows, 13,743 cells, 12 draws per window. Model: 546,568 parameters.
