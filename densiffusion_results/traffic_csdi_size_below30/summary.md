# traffic, CSDI-size model, below30

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; the checkpoints of `traffic_csdi_size`, sampled with --group-below 30.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3925 | 0.03849 | 0.005303 | 0.07282 | 0.3503 |
| 0 | Grouped | 0.3827 | 0.03817 | 0.00544 | 0.07375 | 0.3375 |
| 0 | Re-paired | 0.3827 | 0.03817 | 0.00544 | 0.07375 | 0.3391 |
| 1 | One-shot | 0.3414 | 0.03384 | 0.004747 | 0.0689 | 0.2869 |
| 1 | Grouped | 0.3406 | 0.03417 | 0.004715 | 0.06867 | 0.2915 |
| 1 | Re-paired | 0.3406 | 0.03417 | 0.004715 | 0.06867 | 0.292 |
| 2 | One-shot | 0.3291 | 0.03331 | 0.004767 | 0.06904 | 0.2775 |
| 2 | Grouped | 0.352 | 0.0351 | 0.004956 | 0.0704 | 0.302 |
| 2 | Re-paired | 0.352 | 0.0351 | 0.004956 | 0.0704 | 0.3046 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -2.5% ± 2.1 | -0.8% ± 2.0 | +2.6% ± 4.2 | +1.3% ± 2.1 | -3.7% ± 2.7 |
| 0 | Re-paired | -2.5% ± 2.1 | -0.8% ± 2.0 | +2.6% ± 4.2 | +1.3% ± 2.1 | -3.2% ± 2.6 |
| 1 | Grouped | -0.2% ± 2.5 | +1.0% ± 2.5 | -0.7% ± 5.5 | -0.3% ± 2.8 | +1.6% ± 3.2 |
| 1 | Re-paired | -0.2% ± 2.5 | +1.0% ± 2.5 | -0.7% ± 5.5 | -0.3% ± 2.8 | +1.8% ± 3.2 |
| 2 | Grouped | +6.9% ± 3.7 | +5.4% ± 3.7 | +4.0% ± 7.2 | +2.0% ± 3.5 | +8.8% ± 4.3 |
| 2 | Re-paired | +6.9% ± 3.7 | +5.4% ± 3.7 | +4.0% ± 7.2 | +2.0% ± 3.5 | +9.8% ± 4.2 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 75.2% | 78.5% | +3.3 ± 1.2 | n/a |
| 0 | 33,496 | Grouped | 77.4% | 77.6% | +0.2 ± 1.2 | -3.1 ± 1.1 |
| 0 | 33,496 | Re-paired | 75.2% | 77.6% | +2.4 ± 1.3 | -0.9 ± 1.0 |
| 1 | 33,496 | One-shot | 76.0% | 74.6% | -1.5 ± 1.1 | n/a |
| 1 | 33,496 | Grouped | 77.3% | 74.4% | -2.9 ± 1.2 | -1.4 ± 1.2 |
| 1 | 33,496 | Re-paired | 76.0% | 74.4% | -1.6 ± 1.1 | -0.1 ± 1.0 |
| 2 | 33,496 | One-shot | 75.7% | 75.1% | -0.6 ± 1.0 | n/a |
| 2 | 33,496 | Grouped | 77.6% | 77.5% | -0.1 ± 1.0 | +0.6 ± 1.2 |
| 2 | 33,496 | Re-paired | 75.7% | 77.5% | +1.7 ± 1.0 | +2.4 ± 0.9 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 74.4% | 71.2% | -3.2 ± 5.6 | n/a |
| 0 | 642 | Grouped | 47.4% | 74.1% | +26.8 ± 3.5 | +30.0 ± 4.9 |
| 0 | 642 | Re-paired | 74.4% | 74.1% | -0.2 ± 4.9 | +3.0 ± 3.6 |
| 1 | 357 | One-shot | 71.3% | 59.9% | -11.3 ± 6.1 | n/a |
| 1 | 357 | Grouped | 46.8% | 70.6% | +23.8 ± 5.3 | +35.2 ± 7.2 |
| 1 | 357 | Re-paired | 71.3% | 70.6% | -0.7 ± 6.1 | +10.6 ± 8.7 |
| 2 | 434 | One-shot | 76.7% | 69.1% | -7.6 ± 3.6 | n/a |
| 2 | 434 | Grouped | 46.2% | 63.8% | +17.6 ± 7.5 | +25.2 ± 7.8 |
| 2 | 434 | Re-paired | 76.7% | 63.8% | -12.9 ± 4.4 | -5.3 ± 4.1 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 413,633 parameters.
