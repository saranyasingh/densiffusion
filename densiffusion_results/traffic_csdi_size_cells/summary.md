# traffic, CSDI-size model, cells

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; the checkpoints of `traffic_csdi_size`, sampled with --group-mode cells.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3925 | 0.03849 | 0.005303 | 0.07282 | 0.3503 |
| 0 | Grouped | 0.4505 | 0.04187 | 0.006023 | 0.07761 | 0.3967 |
| 0 | Re-paired | 0.4505 | 0.04187 | 0.006023 | 0.07761 | 0.3906 |
| 1 | One-shot | 0.3414 | 0.03384 | 0.004747 | 0.0689 | 0.2869 |
| 1 | Grouped | 0.4166 | 0.03887 | 0.005571 | 0.07464 | 0.3598 |
| 1 | Re-paired | 0.4166 | 0.03887 | 0.005571 | 0.07464 | 0.3519 |
| 2 | One-shot | 0.3291 | 0.03331 | 0.004767 | 0.06904 | 0.2775 |
| 2 | Grouped | 0.418 | 0.03889 | 0.005645 | 0.07513 | 0.3623 |
| 2 | Re-paired | 0.418 | 0.03889 | 0.005645 | 0.07513 | 0.3566 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +14.8% ± 4.0 | +8.8% ± 3.5 | +13.6% ± 9.9 | +6.6% ± 4.6 | +13.2% ± 4.9 |
| 0 | Re-paired | +14.8% ± 4.0 | +8.8% ± 3.5 | +13.6% ± 9.9 | +6.6% ± 4.6 | +11.5% ± 4.8 |
| 1 | Grouped | +22.1% ± 4.1 | +14.9% ± 3.7 | +17.4% ± 6.7 | +8.3% ± 3.1 | +25.4% ± 5.5 |
| 1 | Re-paired | +22.1% ± 4.1 | +14.9% ± 3.7 | +17.4% ± 6.7 | +8.3% ± 3.1 | +22.6% ± 5.4 |
| 2 | Grouped | +27.0% ± 4.3 | +16.8% ± 3.7 | +18.4% ± 6.9 | +8.8% ± 3.1 | +30.5% ± 5.4 |
| 2 | Re-paired | +27.0% ± 4.3 | +16.8% ± 3.7 | +18.4% ± 6.9 | +8.8% ± 3.1 | +28.5% ± 5.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 75.2% | 78.5% | +3.3 ± 1.2 | n/a |
| 0 | 33,496 | Grouped | 56.0% | 76.9% | +20.9 ± 1.2 | +17.6 ± 1.6 |
| 0 | 33,496 | Re-paired | 75.2% | 76.9% | +1.7 ± 1.2 | -1.6 ± 1.4 |
| 1 | 33,496 | One-shot | 76.0% | 74.6% | -1.5 ± 1.1 | n/a |
| 1 | 33,496 | Grouped | 55.6% | 74.4% | +18.8 ± 1.2 | +20.2 ± 1.6 |
| 1 | 33,496 | Re-paired | 76.0% | 74.4% | -1.7 ± 1.2 | -0.2 ± 1.3 |
| 2 | 33,496 | One-shot | 75.7% | 75.1% | -0.6 ± 1.0 | n/a |
| 2 | 33,496 | Grouped | 55.6% | 74.6% | +19.0 ± 1.2 | +19.7 ± 1.4 |
| 2 | 33,496 | Re-paired | 75.7% | 74.6% | -1.2 ± 1.2 | -0.5 ± 1.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,439 | One-shot | 75.4% | 78.6% | +3.2 ± 1.2 | n/a |
| 0 | 22,439 | Grouped | 50.0% | 75.3% | +25.4 ± 1.3 | +22.1 ± 1.8 |
| 0 | 22,439 | Re-paired | 75.4% | 75.3% | -0.0 ± 1.3 | -3.3 ± 1.5 |
| 1 | 22,367 | One-shot | 76.0% | 74.8% | -1.3 ± 1.1 | n/a |
| 1 | 22,367 | Grouped | 49.6% | 73.1% | +23.4 ± 1.3 | +24.7 ± 1.6 |
| 1 | 22,367 | Re-paired | 76.0% | 73.1% | -3.0 ± 1.3 | -1.7 ± 1.3 |
| 2 | 22,384 | One-shot | 75.7% | 75.2% | -0.6 ± 1.0 | n/a |
| 2 | 22,384 | Grouped | 49.7% | 73.0% | +23.3 ± 1.3 | +23.9 ± 1.5 |
| 2 | 22,384 | Re-paired | 75.7% | 73.0% | -2.7 ± 1.4 | -2.2 ± 1.3 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 413,633 parameters.
