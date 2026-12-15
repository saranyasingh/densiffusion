# traffic, CSDI-size model

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 35,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4695 | 0.04403 | 0.007278 | 0.08531 | 0.4388 |
| 0 | Grouped | 0.393 | 0.03774 | 0.006359 | 0.07975 | 0.3615 |
| 0 | Re-paired | 0.393 | 0.03774 | 0.006359 | 0.07975 | 0.3625 |
| 1 | One-shot | 0.4535 | 0.04259 | 0.007101 | 0.08427 | 0.4263 |
| 1 | Grouped | 0.4126 | 0.03954 | 0.006316 | 0.07947 | 0.3782 |
| 1 | Re-paired | 0.4126 | 0.03954 | 0.006316 | 0.07947 | 0.3807 |
| 2 | One-shot | 0.3953 | 0.03803 | 0.005908 | 0.07686 | 0.3649 |
| 2 | Grouped | 0.3682 | 0.03563 | 0.005425 | 0.07366 | 0.3314 |
| 2 | Re-paired | 0.3682 | 0.03563 | 0.005425 | 0.07366 | 0.3332 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -16.3% ± 2.5 | -14.3% ± 2.3 | -12.6% ± 3.8 | -6.5% ± 2.0 | -17.6% ± 3.2 |
| 0 | Re-paired | -16.3% ± 2.5 | -14.3% ± 2.3 | -12.6% ± 3.8 | -6.5% ± 2.0 | -17.4% ± 3.1 |
| 1 | Grouped | -9.0% ± 2.4 | -7.2% ± 2.2 | -11.1% ± 3.5 | -5.7% ± 1.9 | -11.3% ± 2.8 |
| 1 | Re-paired | -9.0% ± 2.4 | -7.2% ± 2.2 | -11.1% ± 3.5 | -5.7% ± 1.9 | -10.7% ± 2.7 |
| 2 | Grouped | -6.9% ± 2.4 | -6.3% ± 2.3 | -8.2% ± 3.1 | -4.2% ± 1.6 | -9.2% ± 3.1 |
| 2 | Re-paired | -6.9% ± 2.4 | -6.3% ± 2.3 | -8.2% ± 3.1 | -4.2% ± 1.6 | -8.7% ± 3.0 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 76.2% | 85.1% | +8.9 ± 1.4 | n/a |
| 0 | 33,496 | Grouped | 77.7% | 81.2% | +3.5 ± 1.1 | -5.4 ± 1.4 |
| 0 | 33,496 | Re-paired | 76.2% | 81.2% | +5.0 ± 1.5 | -3.9 ± 1.1 |
| 1 | 33,496 | One-shot | 78.5% | 84.0% | +5.5 ± 1.2 | n/a |
| 1 | 33,496 | Grouped | 80.2% | 81.9% | +1.7 ± 1.3 | -3.8 ± 1.3 |
| 1 | 33,496 | Re-paired | 78.5% | 81.9% | +3.4 ± 1.2 | -2.1 ± 0.9 |
| 2 | 33,496 | One-shot | 75.0% | 78.8% | +3.8 ± 1.1 | n/a |
| 2 | 33,496 | Grouped | 78.2% | 77.8% | -0.4 ± 1.3 | -4.2 ± 1.4 |
| 2 | 33,496 | Re-paired | 75.0% | 77.8% | +2.7 ± 1.1 | -1.0 ± 1.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 71.9% | 87.4% | +15.5 ± 4.8 | n/a |
| 0 | 642 | Grouped | 44.9% | 68.2% | +23.4 ± 7.6 | +7.9 ± 8.5 |
| 0 | 642 | Re-paired | 71.9% | 68.2% | -3.7 ± 6.7 | -19.2 ± 6.6 |
| 1 | 357 | One-shot | 72.7% | 77.0% | +4.3 ± 6.4 | n/a |
| 1 | 357 | Grouped | 51.0% | 65.0% | +14.0 ± 7.5 | +9.7 ± 10.5 |
| 1 | 357 | Re-paired | 72.7% | 65.0% | -7.7 ± 7.1 | -12.0 ± 7.5 |
| 2 | 434 | One-shot | 75.5% | 83.9% | +8.4 ± 4.4 | n/a |
| 2 | 434 | Grouped | 52.4% | 61.8% | +9.3 ± 7.9 | +0.9 ± 8.3 |
| 2 | 434 | Re-paired | 75.5% | 61.8% | -13.7 ± 9.0 | -22.1 ± 10.2 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 413,633 parameters.
