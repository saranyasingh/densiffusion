# electricity, SSSD, CSDI-size model, spans_third

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_sssd_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 67.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1517 | 1815 | 3.823e+07 | 6183 | 0.1273 |
| 0 | Grouped | 0.1556 | 1869 | 4.246e+07 | 6516 | 0.1313 |
| 0 | Re-paired | 0.1556 | 1869 | 4.246e+07 | 6516 | 0.1313 |
| 1 | One-shot | 0.1375 | 1619 | 3.395e+07 | 5826 | 0.112 |
| 1 | Grouped | 0.1373 | 1615 | 3.406e+07 | 5836 | 0.1132 |
| 1 | Re-paired | 0.1373 | 1615 | 3.406e+07 | 5836 | 0.1133 |
| 2 | One-shot | 0.1518 | 1758 | 3.897e+07 | 6242 | 0.1343 |
| 2 | Grouped | 0.1524 | 1757 | 3.872e+07 | 6223 | 0.1334 |
| 2 | Re-paired | 0.1524 | 1757 | 3.872e+07 | 6223 | 0.1335 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +2.6% ± 1.5 | +3.0% ± 1.4 | +11.0% ± 3.1 | +5.4% ± 1.5 | +3.1% ± 1.9 |
| 0 | Re-paired | +2.6% ± 1.5 | +3.0% ± 1.4 | +11.0% ± 3.1 | +5.4% ± 1.5 | +3.1% ± 1.8 |
| 1 | Grouped | -0.2% ± 0.9 | -0.2% ± 1.0 | +0.3% ± 2.2 | +0.2% ± 1.1 | +1.1% ± 1.2 |
| 1 | Re-paired | -0.2% ± 0.9 | -0.2% ± 1.0 | +0.3% ± 2.2 | +0.2% ± 1.1 | +1.1% ± 1.2 |
| 2 | Grouped | +0.4% ± 0.9 | -0.0% ± 0.9 | -0.6% ± 1.8 | -0.3% ± 0.9 | -0.7% ± 1.1 |
| 2 | Re-paired | +0.4% ± 0.9 | -0.0% ± 0.9 | -0.6% ± 1.8 | -0.3% ± 0.9 | -0.6% ± 1.1 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 55.5% | 62.2% | +6.7 ± 0.9 | n/a |
| 0 | 47,600 | Grouped | 55.1% | 61.7% | +6.6 ± 0.7 | -0.2 ± 0.6 |
| 0 | 47,600 | Re-paired | 55.5% | 61.7% | +6.3 ± 0.8 | -0.5 ± 0.5 |
| 1 | 47,600 | One-shot | 56.2% | 57.9% | +1.8 ± 0.6 | n/a |
| 1 | 47,600 | Grouped | 56.7% | 59.3% | +2.6 ± 0.8 | +0.9 ± 0.6 |
| 1 | 47,600 | Re-paired | 56.2% | 59.3% | +3.1 ± 0.7 | +1.4 ± 0.4 |
| 2 | 47,600 | One-shot | 56.8% | 66.1% | +9.3 ± 0.9 | n/a |
| 2 | 47,600 | Grouped | 56.4% | 64.7% | +8.3 ± 0.8 | -1.0 ± 0.6 |
| 2 | 47,600 | Re-paired | 56.8% | 64.7% | +7.8 ± 0.9 | -1.4 ± 0.4 |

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
