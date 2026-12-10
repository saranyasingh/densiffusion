# electricity, SSSD, CSDI-size model, spans

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_sssd_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1517 | 1815 | 3.823e+07 | 6183 | 0.1273 |
| 0 | Grouped | 0.155 | 1856 | 4.133e+07 | 6429 | 0.1309 |
| 0 | Re-paired | 0.155 | 1856 | 4.133e+07 | 6429 | 0.1311 |
| 1 | One-shot | 0.1375 | 1619 | 3.395e+07 | 5826 | 0.112 |
| 1 | Grouped | 0.1374 | 1616 | 3.386e+07 | 5819 | 0.1131 |
| 1 | Re-paired | 0.1374 | 1616 | 3.386e+07 | 5819 | 0.1131 |
| 2 | One-shot | 0.1518 | 1758 | 3.897e+07 | 6242 | 0.1343 |
| 2 | Grouped | 0.1516 | 1747 | 3.817e+07 | 6178 | 0.1327 |
| 2 | Re-paired | 0.1516 | 1747 | 3.817e+07 | 6178 | 0.1328 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +2.2% ± 1.4 | +2.3% ± 1.4 | +8.1% ± 2.6 | +4.0% ± 1.3 | +2.8% ± 1.7 |
| 0 | Re-paired | +2.2% ± 1.4 | +2.3% ± 1.4 | +8.1% ± 2.6 | +4.0% ± 1.3 | +2.9% ± 1.7 |
| 1 | Grouped | -0.1% ± 0.9 | -0.2% ± 0.9 | -0.2% ± 2.0 | -0.1% ± 1.0 | +0.9% ± 1.2 |
| 1 | Re-paired | -0.1% ± 0.9 | -0.2% ± 0.9 | -0.2% ± 2.0 | -0.1% ± 1.0 | +0.9% ± 1.2 |
| 2 | Grouped | -0.1% ± 1.0 | -0.7% ± 0.9 | -2.1% ± 1.8 | -1.0% ± 0.9 | -1.2% ± 1.1 |
| 2 | Re-paired | -0.1% ± 1.0 | -0.7% ± 0.9 | -2.1% ± 1.8 | -1.0% ± 0.9 | -1.1% ± 1.1 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 55.5% | 62.2% | +6.7 ± 0.9 | n/a |
| 0 | 47,600 | Grouped | 54.9% | 61.8% | +6.9 ± 0.8 | +0.2 ± 0.7 |
| 0 | 47,600 | Re-paired | 55.5% | 61.8% | +6.3 ± 0.8 | -0.4 ± 0.5 |
| 1 | 47,600 | One-shot | 56.2% | 57.9% | +1.8 ± 0.6 | n/a |
| 1 | 47,600 | Grouped | 56.4% | 59.4% | +3.0 ± 0.8 | +1.3 ± 0.6 |
| 1 | 47,600 | Re-paired | 56.2% | 59.4% | +3.2 ± 0.7 | +1.5 ± 0.4 |
| 2 | 47,600 | One-shot | 56.8% | 66.1% | +9.3 ± 0.9 | n/a |
| 2 | 47,600 | Grouped | 57.0% | 65.0% | +8.1 ± 0.8 | -1.2 ± 0.6 |
| 2 | 47,600 | Re-paired | 56.8% | 65.0% | +8.2 ± 0.9 | -1.0 ± 0.4 |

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

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 546,568 parameters.
