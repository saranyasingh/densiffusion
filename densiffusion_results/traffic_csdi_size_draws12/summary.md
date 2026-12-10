# traffic, CSDI-size model, draws12

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; the checkpoints of `traffic_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3456 | 0.03545 | 0.004789 | 0.0692 | 0.3046 |
| 0 | Grouped | 0.3397 | 0.0352 | 0.00488 | 0.06986 | 0.2967 |
| 0 | Re-paired | 0.3397 | 0.0352 | 0.00488 | 0.06986 | 0.2984 |
| 1 | One-shot | 0.3098 | 0.03213 | 0.00437 | 0.06611 | 0.2663 |
| 1 | Grouped | 0.2952 | 0.03084 | 0.004235 | 0.06508 | 0.2493 |
| 1 | Re-paired | 0.2952 | 0.03084 | 0.004235 | 0.06508 | 0.2509 |
| 2 | One-shot | 0.301 | 0.03155 | 0.004343 | 0.0659 | 0.2564 |
| 2 | Grouped | 0.3109 | 0.03287 | 0.004747 | 0.0689 | 0.2659 |
| 2 | Re-paired | 0.3109 | 0.03287 | 0.004747 | 0.0689 | 0.2651 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.7% ± 1.5 | -0.7% ± 1.8 | +1.9% ± 3.1 | +0.9% ± 1.5 | -2.6% ± 2.0 |
| 0 | Re-paired | -1.7% ± 1.5 | -0.7% ± 1.8 | +1.9% ± 3.1 | +0.9% ± 1.5 | -2.0% ± 1.9 |
| 1 | Grouped | -4.7% ± 2.1 | -4.0% ± 2.2 | -3.1% ± 4.0 | -1.6% ± 2.0 | -6.4% ± 2.7 |
| 1 | Re-paired | -4.7% ± 2.1 | -4.0% ± 2.2 | -3.1% ± 4.0 | -1.6% ± 2.0 | -5.8% ± 2.5 |
| 2 | Grouped | +3.3% ± 1.8 | +4.2% ± 2.0 | +9.3% ± 3.5 | +4.5% ± 1.7 | +3.7% ± 2.5 |
| 2 | Re-paired | +3.3% ± 1.8 | +4.2% ± 2.0 | +9.3% ± 3.5 | +4.5% ± 1.7 | +3.4% ± 2.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 76.5% | 77.7% | +1.2 ± 1.2 | n/a |
| 0 | 33,496 | Grouped | 79.1% | 79.1% | -0.0 ± 1.1 | -1.2 ± 0.9 |
| 0 | 33,496 | Re-paired | 76.5% | 79.1% | +2.6 ± 1.1 | +1.4 ± 0.8 |
| 1 | 33,496 | One-shot | 76.4% | 74.4% | -2.0 ± 1.1 | n/a |
| 1 | 33,496 | Grouped | 77.8% | 73.4% | -4.4 ± 0.9 | -2.4 ± 1.1 |
| 1 | 33,496 | Re-paired | 76.4% | 73.4% | -3.1 ± 1.0 | -1.1 ± 1.0 |
| 2 | 33,496 | One-shot | 75.4% | 76.1% | +0.6 ± 0.9 | n/a |
| 2 | 33,496 | Grouped | 77.7% | 76.3% | -1.4 ± 0.9 | -2.0 ± 0.9 |
| 2 | 33,496 | Re-paired | 75.4% | 76.3% | +0.9 ± 0.9 | +0.2 ± 0.7 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 76.7% | 73.2% | -3.5 ± 6.4 | n/a |
| 0 | 642 | Grouped | 50.6% | 70.6% | +19.9 ± 5.2 | +23.4 ± 5.5 |
| 0 | 642 | Re-paired | 76.7% | 70.6% | -6.1 ± 4.6 | -2.6 ± 5.0 |
| 1 | 357 | One-shot | 75.0% | 57.7% | -17.3 ± 3.9 | n/a |
| 1 | 357 | Grouped | 50.4% | 72.3% | +21.8 ± 5.3 | +39.2 ± 6.1 |
| 1 | 357 | Re-paired | 75.0% | 72.3% | -2.8 ± 4.6 | +14.6 ± 5.2 |
| 2 | 434 | One-shot | 76.9% | 77.9% | +1.0 ± 5.5 | n/a |
| 2 | 434 | Grouped | 53.4% | 74.4% | +21.0 ± 4.6 | +20.1 ± 8.0 |
| 2 | 434 | Re-paired | 76.9% | 74.4% | -2.5 ± 4.7 | -3.5 ± 8.3 |

Scored: 86 windows, 9,714 cells, 12 draws per window. Model: 413,633 parameters.
