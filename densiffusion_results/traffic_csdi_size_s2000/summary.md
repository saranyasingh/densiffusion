# traffic, CSDI-size model

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 2,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.5428 | 0.05429 | 0.008708 | 0.09331 | 0.4887 |
| 0 | Grouped | 0.5344 | 0.05385 | 0.00864 | 0.09295 | 0.4847 |
| 0 | Re-paired | 0.5344 | 0.05385 | 0.00864 | 0.09295 | 0.488 |
| 1 | One-shot | 0.5291 | 0.05292 | 0.008948 | 0.0946 | 0.4678 |
| 1 | Grouped | 0.5265 | 0.05296 | 0.008771 | 0.09365 | 0.4738 |
| 1 | Re-paired | 0.5265 | 0.05296 | 0.008771 | 0.09365 | 0.4759 |
| 2 | One-shot | 0.5277 | 0.05255 | 0.008787 | 0.09374 | 0.4711 |
| 2 | Grouped | 0.536 | 0.05358 | 0.008781 | 0.09371 | 0.4751 |
| 2 | Re-paired | 0.536 | 0.05358 | 0.008781 | 0.09371 | 0.4785 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.5% ± 1.8 | -0.8% ± 1.7 | -0.8% ± 5.4 | -0.4% ± 2.7 | -0.8% ± 2.4 |
| 0 | Re-paired | -1.5% ± 1.8 | -0.8% ± 1.7 | -0.8% ± 5.4 | -0.4% ± 2.7 | -0.2% ± 2.3 |
| 1 | Grouped | -0.5% ± 1.9 | +0.1% ± 1.7 | -2.0% ± 3.1 | -1.0% ± 1.6 | +1.3% ± 2.3 |
| 1 | Re-paired | -0.5% ± 1.9 | +0.1% ± 1.7 | -2.0% ± 3.1 | -1.0% ± 1.6 | +1.7% ± 2.2 |
| 2 | Grouped | +1.6% ± 1.8 | +2.0% ± 1.8 | -0.1% ± 3.3 | -0.0% ± 1.7 | +0.8% ± 2.3 |
| 2 | Re-paired | +1.6% ± 1.8 | +2.0% ± 1.8 | -0.1% ± 3.3 | -0.0% ± 1.7 | +1.6% ± 2.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 79.0% | 82.3% | +3.3 ± 1.1 | n/a |
| 0 | 33,496 | Grouped | 82.7% | 84.1% | +1.5 ± 1.0 | -1.9 ± 1.0 |
| 0 | 33,496 | Re-paired | 79.0% | 84.1% | +5.2 ± 1.0 | +1.8 ± 0.7 |
| 1 | 33,496 | One-shot | 81.2% | 83.6% | +2.4 ± 0.9 | n/a |
| 1 | 33,496 | Grouped | 83.8% | 84.7% | +0.9 ± 0.9 | -1.5 ± 0.8 |
| 1 | 33,496 | Re-paired | 81.2% | 84.7% | +3.5 ± 1.0 | +1.0 ± 0.6 |
| 2 | 33,496 | One-shot | 76.8% | 80.8% | +4.0 ± 1.1 | n/a |
| 2 | 33,496 | Grouped | 81.0% | 83.0% | +2.0 ± 1.1 | -2.0 ± 0.9 |
| 2 | 33,496 | Re-paired | 76.8% | 83.0% | +6.2 ± 1.1 | +2.2 ± 0.8 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 82.5% | 79.3% | -3.2 ± 4.4 | n/a |
| 0 | 642 | Grouped | 52.6% | 68.8% | +16.3 ± 5.4 | +19.5 ± 6.3 |
| 0 | 642 | Re-paired | 82.5% | 68.8% | -13.6 ± 5.3 | -10.4 ± 5.0 |
| 1 | 357 | One-shot | 82.4% | 81.5% | -0.8 ± 4.7 | n/a |
| 1 | 357 | Grouped | 54.2% | 78.7% | +24.5 ± 6.4 | +25.4 ± 5.1 |
| 1 | 357 | Re-paired | 82.4% | 78.7% | -3.6 ± 5.7 | -2.8 ± 4.8 |
| 2 | 434 | One-shot | 81.3% | 77.4% | -3.9 ± 4.5 | n/a |
| 2 | 434 | Grouped | 52.2% | 68.9% | +16.7 ± 11.6 | +20.6 ± 9.3 |
| 2 | 434 | Re-paired | 81.3% | 68.9% | -12.4 ± 8.9 | -8.5 ± 6.8 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 413,633 parameters.
