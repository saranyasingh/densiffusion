# traffic, PriSTI, CSDI-size model

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 35,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.2506 | 0.025 | 0.00333 | 0.05771 | 0.1561 |
| 0 | Grouped | 0.2435 | 0.02441 | 0.003456 | 0.05879 | 0.1486 |
| 0 | Re-paired | 0.2435 | 0.02441 | 0.003456 | 0.05879 | 0.1498 |
| 1 | One-shot | 0.253 | 0.02528 | 0.003582 | 0.05985 | 0.1477 |
| 1 | Grouped | 0.2459 | 0.02455 | 0.003607 | 0.06006 | 0.1487 |
| 1 | Re-paired | 0.2459 | 0.02455 | 0.003607 | 0.06006 | 0.148 |
| 2 | One-shot | 0.2615 | 0.02648 | 0.003739 | 0.06115 | 0.1536 |
| 2 | Grouped | 0.2532 | 0.02539 | 0.003572 | 0.05976 | 0.1536 |
| 2 | Re-paired | 0.2532 | 0.02539 | 0.003572 | 0.05976 | 0.1548 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -2.9% ± 1.7 | -2.4% ± 1.8 | +3.8% ± 5.0 | +1.9% ± 2.5 | -4.8% ± 2.8 |
| 0 | Re-paired | -2.9% ± 1.7 | -2.4% ± 1.8 | +3.8% ± 5.0 | +1.9% ± 2.5 | -4.1% ± 2.9 |
| 1 | Grouped | -2.8% ± 1.6 | -2.9% ± 1.6 | +0.7% ± 3.4 | +0.3% ± 1.7 | +0.7% ± 3.1 |
| 1 | Re-paired | -2.8% ± 1.6 | -2.9% ± 1.6 | +0.7% ± 3.4 | +0.3% ± 1.7 | +0.2% ± 3.0 |
| 2 | Grouped | -3.2% ± 1.7 | -4.1% ± 1.7 | -4.5% ± 6.3 | -2.3% ± 3.2 | +0.0% ± 3.7 |
| 2 | Re-paired | -3.2% ± 1.7 | -4.1% ± 1.7 | -4.5% ± 6.3 | -2.3% ± 3.2 | +0.8% ± 3.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 50.1% | 55.7% | +5.6 ± 0.7 | n/a |
| 0 | 33,496 | Grouped | 49.7% | 55.0% | +5.3 ± 0.7 | -0.3 ± 0.6 |
| 0 | 33,496 | Re-paired | 50.1% | 55.0% | +4.8 ± 0.6 | -0.7 ± 0.5 |
| 1 | 33,496 | One-shot | 50.2% | 55.4% | +5.2 ± 0.7 | n/a |
| 1 | 33,496 | Grouped | 49.8% | 55.2% | +5.4 ± 0.7 | +0.2 ± 0.6 |
| 1 | 33,496 | Re-paired | 50.2% | 55.2% | +5.1 ± 0.7 | -0.1 ± 0.5 |
| 2 | 33,496 | One-shot | 50.3% | 54.2% | +4.0 ± 0.7 | n/a |
| 2 | 33,496 | Grouped | 49.9% | 54.9% | +5.0 ± 0.7 | +1.1 ± 0.6 |
| 2 | 33,496 | Re-paired | 50.3% | 54.9% | +4.7 ± 0.7 | +0.7 ± 0.4 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 49.3% | 48.3% | -1.0 ± 4.2 | n/a |
| 0 | 642 | Grouped | 48.5% | 52.8% | +4.3 ± 4.1 | +5.3 ± 2.9 |
| 0 | 642 | Re-paired | 49.3% | 52.8% | +3.5 ± 3.8 | +4.5 ± 1.9 |
| 1 | 357 | One-shot | 49.9% | 44.5% | -5.3 ± 3.6 | n/a |
| 1 | 357 | Grouped | 50.1% | 49.0% | -1.1 ± 2.5 | +4.2 ± 4.1 |
| 1 | 357 | Re-paired | 49.9% | 49.0% | -0.8 ± 3.5 | +4.5 ± 3.8 |
| 2 | 434 | One-shot | 49.7% | 48.4% | -1.3 ± 4.7 | n/a |
| 2 | 434 | Grouped | 51.5% | 50.2% | -1.3 ± 2.2 | +0.0 ± 3.9 |
| 2 | 434 | Re-paired | 49.7% | 50.2% | +0.6 ± 3.1 | +1.8 ± 3.3 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 363,713 parameters.
