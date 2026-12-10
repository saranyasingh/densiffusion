# pems_bay_block, PriSTI, CSDI-size model

PEMS-BAY, 325 traffic sensors, 5 minutes; block-missing mask of PriSTI; scored on the last 15%; 64 wide, 4 layers, 8 heads; 200 epochs of training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.02844 | 2.089 | 31.54 | 5.616 | 0.01539 |
| 0 | Grouped | 0.02834 | 2.088 | 31.85 | 5.644 | 0.01545 |
| 0 | Re-paired | 0.02834 | 2.088 | 31.85 | 5.644 | 0.01537 |
| 1 | One-shot | 0.0284 | 2.074 | 32.08 | 5.664 | 0.01558 |
| 1 | Grouped | 0.0284 | 2.089 | 32.43 | 5.694 | 0.0154 |
| 1 | Re-paired | 0.0284 | 2.089 | 32.43 | 5.694 | 0.01546 |
| 2 | One-shot | 0.0286 | 2.101 | 32.37 | 5.69 | 0.01549 |
| 2 | Grouped | 0.02821 | 2.083 | 31.57 | 5.619 | 0.0155 |
| 2 | Re-paired | 0.02821 | 2.083 | 31.57 | 5.619 | 0.01561 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -0.4% ± 0.8 | -0.1% ± 0.7 | +1.0% ± 1.6 | +0.5% ± 0.8 | +0.4% ± 1.7 |
| 0 | Re-paired | -0.4% ± 0.8 | -0.1% ± 0.7 | +1.0% ± 1.6 | +0.5% ± 0.8 | -0.2% ± 1.7 |
| 1 | Grouped | +0.0% ± 0.8 | +0.8% ± 0.8 | +1.1% ± 1.9 | +0.5% ± 0.9 | -1.1% ± 1.8 |
| 1 | Re-paired | +0.0% ± 0.8 | +0.8% ± 0.8 | +1.1% ± 1.9 | +0.5% ± 0.9 | -0.8% ± 1.7 |
| 2 | Grouped | -1.4% ± 0.7 | -0.8% ± 0.7 | -2.5% ± 1.6 | -1.2% ± 0.8 | +0.1% ± 1.7 |
| 2 | Re-paired | -1.4% ± 0.7 | -0.8% ± 0.7 | -2.5% ± 1.6 | -1.2% ± 0.8 | +0.8% ± 1.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 3,472,298 | One-shot | 50.0% | 51.2% | +1.2 ± 0.1 | n/a |
| 0 | 3,472,298 | Grouped | 50.0% | 51.1% | +1.1 ± 0.1 | -0.0 ± 0.1 |
| 0 | 3,472,298 | Re-paired | 50.0% | 51.1% | +1.2 ± 0.1 | -0.0 ± 0.1 |
| 1 | 3,472,298 | One-shot | 50.0% | 51.1% | +1.2 ± 0.1 | n/a |
| 1 | 3,472,298 | Grouped | 50.0% | 51.1% | +1.1 ± 0.1 | -0.1 ± 0.1 |
| 1 | 3,472,298 | Re-paired | 50.0% | 51.1% | +1.2 ± 0.1 | -0.0 ± 0.1 |
| 2 | 3,472,298 | One-shot | 50.0% | 51.2% | +1.2 ± 0.1 | n/a |
| 2 | 3,472,298 | Grouped | 50.0% | 51.2% | +1.1 ± 0.1 | -0.1 ± 0.1 |
| 2 | 3,472,298 | Re-paired | 50.0% | 51.2% | +1.2 ± 0.1 | -0.0 ± 0.1 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 1,412,476 | One-shot | 50.0% | 50.8% | +0.8 ± 0.1 | n/a |
| 0 | 1,412,476 | Grouped | 50.0% | 50.8% | +0.8 ± 0.1 | -0.0 ± 0.1 |
| 0 | 1,412,476 | Re-paired | 50.0% | 50.8% | +0.8 ± 0.1 | +0.0 ± 0.1 |
| 1 | 1,409,384 | One-shot | 50.0% | 50.7% | +0.7 ± 0.1 | n/a |
| 1 | 1,409,384 | Grouped | 50.0% | 50.7% | +0.6 ± 0.1 | -0.1 ± 0.1 |
| 1 | 1,409,384 | Re-paired | 50.0% | 50.7% | +0.7 ± 0.1 | -0.0 ± 0.1 |
| 2 | 1,403,484 | One-shot | 49.9% | 50.8% | +0.8 ± 0.1 | n/a |
| 2 | 1,403,484 | Grouped | 50.0% | 50.8% | +0.7 ± 0.1 | -0.1 ± 0.1 |
| 2 | 1,403,484 | Re-paired | 49.9% | 50.8% | +0.8 ± 0.1 | -0.0 ± 0.1 |

Scored: 325 windows, 233,023 cells, 4 draws per window. Model: 368,785 parameters.
