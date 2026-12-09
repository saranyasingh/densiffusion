# electricity, CSDI-size model

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 2,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4291 | 5773 | 2.888e+08 | 1.699e+04 | 0.4114 |
| 0 | Grouped | 0.4044 | 5539 | 2.735e+08 | 1.654e+04 | 0.3875 |
| 0 | Re-paired | 0.4044 | 5539 | 2.735e+08 | 1.654e+04 | 0.3874 |
| 1 | One-shot | 0.5001 | 6556 | 3.757e+08 | 1.938e+04 | 0.4829 |
| 1 | Grouped | 0.4534 | 6091 | 3.358e+08 | 1.832e+04 | 0.437 |
| 1 | Re-paired | 0.4534 | 6091 | 3.358e+08 | 1.832e+04 | 0.4387 |
| 2 | One-shot | 0.4133 | 5669 | 2.681e+08 | 1.637e+04 | 0.393 |
| 2 | Grouped | 0.3853 | 5371 | 2.49e+08 | 1.578e+04 | 0.3675 |
| 2 | Re-paired | 0.3853 | 5371 | 2.49e+08 | 1.578e+04 | 0.3687 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.8% ± 2.4 | -4.0% ± 2.1 | -5.3% ± 4.4 | -2.7% ± 2.3 | -5.8% ± 2.7 |
| 0 | Re-paired | -5.8% ± 2.4 | -4.0% ± 2.1 | -5.3% ± 4.4 | -2.7% ± 2.3 | -5.8% ± 2.7 |
| 1 | Grouped | -9.3% ± 2.3 | -7.1% ± 2.0 | -10.6% ± 6.9 | -5.5% ± 3.7 | -9.5% ± 2.4 |
| 1 | Re-paired | -9.3% ± 2.3 | -7.1% ± 2.0 | -10.6% ± 6.9 | -5.5% ± 3.7 | -9.2% ± 2.4 |
| 2 | Grouped | -6.8% ± 2.3 | -5.3% ± 1.8 | -7.1% ± 4.2 | -3.6% ± 2.2 | -6.5% ± 2.5 |
| 2 | Re-paired | -6.8% ± 2.3 | -5.3% ± 1.8 | -7.1% ± 4.2 | -3.6% ± 2.2 | -6.2% ± 2.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 73.6% | 80.5% | +6.9 ± 1.0 | n/a |
| 0 | 47,600 | Grouped | 73.3% | 79.6% | +6.3 ± 0.9 | -0.6 ± 1.0 |
| 0 | 47,600 | Re-paired | 73.6% | 79.6% | +6.0 ± 0.9 | -0.9 ± 0.7 |
| 1 | 47,600 | One-shot | 71.6% | 81.2% | +9.6 ± 1.0 | n/a |
| 1 | 47,600 | Grouped | 72.6% | 80.7% | +8.1 ± 0.9 | -1.5 ± 0.9 |
| 1 | 47,600 | Re-paired | 71.6% | 80.7% | +9.1 ± 0.9 | -0.5 ± 0.6 |
| 2 | 47,600 | One-shot | 74.3% | 79.7% | +5.4 ± 0.8 | n/a |
| 2 | 47,600 | Grouped | 75.0% | 79.5% | +4.5 ± 0.8 | -0.9 ± 0.9 |
| 2 | 47,600 | Re-paired | 74.3% | 79.5% | +5.2 ± 0.8 | -0.2 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 875 | One-shot | 77.4% | 82.3% | +4.9 ± 3.7 | n/a |
| 0 | 875 | Grouped | 50.3% | 75.2% | +24.9 ± 7.7 | +19.9 ± 10.5 |
| 0 | 875 | Re-paired | 77.4% | 75.2% | -2.2 ± 6.1 | -7.1 ± 8.4 |
| 1 | 1,113 | One-shot | 70.9% | 83.3% | +12.4 ± 2.7 | n/a |
| 1 | 1,113 | Grouped | 49.3% | 81.2% | +31.9 ± 2.3 | +19.6 ± 3.1 |
| 1 | 1,113 | Re-paired | 70.9% | 81.2% | +10.3 ± 2.8 | -2.1 ± 2.5 |
| 2 | 861 | One-shot | 77.5% | 83.7% | +6.2 ± 3.1 | n/a |
| 2 | 861 | Grouped | 50.2% | 76.4% | +26.2 ± 4.6 | +20.0 ± 5.7 |
| 2 | 861 | Re-paired | 77.5% | 76.4% | -1.1 ± 4.6 | -7.3 ± 4.6 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 413,633 parameters.
