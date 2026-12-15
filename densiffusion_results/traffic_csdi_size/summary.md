# traffic, CSDI-size model

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 35,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3925 | 0.03849 | 0.005303 | 0.07282 | 0.3503 |
| 0 | Grouped | 0.3798 | 0.03764 | 0.005212 | 0.07219 | 0.3368 |
| 0 | Re-paired | 0.3798 | 0.03764 | 0.005212 | 0.07219 | 0.3385 |
| 1 | One-shot | 0.3414 | 0.03384 | 0.004747 | 0.0689 | 0.2869 |
| 1 | Grouped | 0.3428 | 0.03419 | 0.004822 | 0.06944 | 0.295 |
| 1 | Re-paired | 0.3428 | 0.03419 | 0.004822 | 0.06944 | 0.2955 |
| 2 | One-shot | 0.3291 | 0.03331 | 0.004767 | 0.06904 | 0.2775 |
| 2 | Grouped | 0.3357 | 0.03315 | 0.004585 | 0.06771 | 0.2856 |
| 2 | Re-paired | 0.3357 | 0.03315 | 0.004585 | 0.06771 | 0.2882 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.2% ± 2.3 | -2.2% ± 2.2 | -1.7% ± 3.4 | -0.9% ± 1.7 | -3.9% ± 3.1 |
| 0 | Re-paired | -3.2% ± 2.3 | -2.2% ± 2.2 | -1.7% ± 3.4 | -0.9% ± 1.7 | -3.4% ± 3.0 |
| 1 | Grouped | +0.4% ± 3.0 | +1.0% ± 3.0 | +1.6% ± 6.2 | +0.8% ± 3.1 | +2.8% ± 3.7 |
| 1 | Re-paired | +0.4% ± 3.0 | +1.0% ± 3.0 | +1.6% ± 6.2 | +0.8% ± 3.1 | +3.0% ± 3.7 |
| 2 | Grouped | +2.0% ± 3.4 | -0.5% ± 3.4 | -3.8% ± 6.5 | -1.9% ± 3.3 | +2.9% ± 4.0 |
| 2 | Re-paired | +2.0% ± 3.4 | -0.5% ± 3.4 | -3.8% ± 6.5 | -1.9% ± 3.3 | +3.8% ± 3.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 75.2% | 78.5% | +3.3 ± 1.2 | n/a |
| 0 | 33,496 | Grouped | 78.8% | 78.6% | -0.2 ± 1.1 | -3.5 ± 1.3 |
| 0 | 33,496 | Re-paired | 75.2% | 78.6% | +3.4 ± 1.2 | +0.1 ± 1.1 |
| 1 | 33,496 | One-shot | 76.0% | 74.6% | -1.5 ± 1.1 | n/a |
| 1 | 33,496 | Grouped | 78.1% | 74.3% | -3.8 ± 1.3 | -2.3 ± 1.4 |
| 1 | 33,496 | Re-paired | 76.0% | 74.3% | -1.8 ± 1.1 | -0.3 ± 1.0 |
| 2 | 33,496 | One-shot | 75.7% | 75.1% | -0.6 ± 1.0 | n/a |
| 2 | 33,496 | Grouped | 76.7% | 76.5% | -0.2 ± 1.1 | +0.4 ± 1.2 |
| 2 | 33,496 | Re-paired | 75.7% | 76.5% | +0.7 ± 1.1 | +1.4 ± 1.0 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 74.4% | 71.2% | -3.2 ± 5.6 | n/a |
| 0 | 642 | Grouped | 53.9% | 70.1% | +16.2 ± 3.9 | +19.4 ± 6.6 |
| 0 | 642 | Re-paired | 74.4% | 70.1% | -4.3 ± 4.1 | -1.1 ± 5.7 |
| 1 | 357 | One-shot | 71.3% | 59.9% | -11.3 ± 6.1 | n/a |
| 1 | 357 | Grouped | 52.1% | 73.1% | +21.0 ± 9.2 | +32.4 ± 13.4 |
| 1 | 357 | Re-paired | 71.3% | 73.1% | +1.8 ± 6.9 | +13.2 ± 10.2 |
| 2 | 434 | One-shot | 76.7% | 69.1% | -7.6 ± 3.6 | n/a |
| 2 | 434 | Grouped | 47.4% | 69.4% | +22.0 ± 8.1 | +29.6 ± 8.9 |
| 2 | 434 | Re-paired | 76.7% | 69.4% | -7.4 ± 4.6 | +0.2 ± 4.7 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 413,633 parameters.
