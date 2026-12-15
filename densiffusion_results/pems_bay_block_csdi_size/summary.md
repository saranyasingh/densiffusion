# pems_bay_block, CSDI-size model

PEMS-BAY, 325 traffic sensors, 5 minutes; block-missing mask of PriSTI; scored on the last 15%; 64 wide, 4 layers, 8 heads; 200 epochs of training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.01414 | 1.055 | 6.105 | 2.471 | 0.004456 |
| 0 | Grouped | 0.01407 | 1.051 | 6.124 | 2.475 | 0.00441 |
| 0 | Re-paired | 0.01407 | 1.051 | 6.124 | 2.475 | 0.004406 |
| 1 | One-shot | 0.01395 | 1.041 | 6.196 | 2.489 | 0.004316 |
| 1 | Grouped | 0.0139 | 1.039 | 5.881 | 2.425 | 0.004288 |
| 1 | Re-paired | 0.0139 | 1.039 | 5.881 | 2.425 | 0.004287 |
| 2 | One-shot | 0.01374 | 1.028 | 5.53 | 2.352 | 0.004235 |
| 2 | Grouped | 0.01383 | 1.034 | 5.557 | 2.357 | 0.00411 |
| 2 | Re-paired | 0.01383 | 1.034 | 5.557 | 2.357 | 0.00409 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -0.5% ± 0.6 | -0.4% ± 0.5 | +0.3% ± 2.7 | +0.2% ± 1.3 | -1.0% ± 1.9 |
| 0 | Re-paired | -0.5% ± 0.6 | -0.4% ± 0.5 | +0.3% ± 2.7 | +0.2% ± 1.3 | -1.1% ± 1.9 |
| 1 | Grouped | -0.4% ± 0.7 | -0.2% ± 0.6 | -5.1% ± 4.5 | -2.6% ± 2.3 | -0.7% ± 2.0 |
| 1 | Re-paired | -0.4% ± 0.7 | -0.2% ± 0.6 | -5.1% ± 4.5 | -2.6% ± 2.3 | -0.7% ± 2.0 |
| 2 | Grouped | +0.6% ± 0.6 | +0.6% ± 0.6 | +0.5% ± 2.9 | +0.3% ± 1.5 | -3.0% ± 1.7 |
| 2 | Re-paired | +0.6% ± 0.6 | +0.6% ± 0.6 | +0.5% ± 2.9 | +0.3% ± 1.5 | -3.4% ± 1.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 3,472,298 | One-shot | 50.0% | 50.1% | +0.1 ± 0.0 | n/a |
| 0 | 3,472,298 | Grouped | 50.0% | 50.1% | +0.1 ± 0.0 | -0.0 ± 0.0 |
| 0 | 3,472,298 | Re-paired | 50.0% | 50.1% | +0.1 ± 0.0 | -0.0 ± 0.0 |
| 1 | 3,472,298 | One-shot | 50.1% | 50.2% | +0.1 ± 0.0 | n/a |
| 1 | 3,472,298 | Grouped | 50.1% | 50.2% | +0.1 ± 0.0 | +0.0 ± 0.0 |
| 1 | 3,472,298 | Re-paired | 50.1% | 50.2% | +0.1 ± 0.0 | -0.0 ± 0.0 |
| 2 | 3,472,298 | One-shot | 50.1% | 50.1% | +0.0 ± 0.0 | n/a |
| 2 | 3,472,298 | Grouped | 50.0% | 50.1% | +0.1 ± 0.0 | +0.1 ± 0.0 |
| 2 | 3,472,298 | Re-paired | 50.1% | 50.1% | +0.1 ± 0.0 | +0.1 ± 0.0 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 1,412,476 | One-shot | 50.0% | 50.1% | +0.1 ± 0.1 | n/a |
| 0 | 1,412,476 | Grouped | 50.0% | 50.0% | +0.0 ± 0.1 | -0.1 ± 0.1 |
| 0 | 1,412,476 | Re-paired | 50.0% | 50.0% | +0.0 ± 0.1 | -0.1 ± 0.0 |
| 1 | 1,409,384 | One-shot | 50.1% | 50.1% | +0.0 ± 0.1 | n/a |
| 1 | 1,409,384 | Grouped | 50.0% | 50.1% | +0.1 ± 0.1 | +0.1 ± 0.1 |
| 1 | 1,409,384 | Re-paired | 50.1% | 50.1% | +0.0 ± 0.1 | -0.0 ± 0.1 |
| 2 | 1,403,484 | One-shot | 50.0% | 50.0% | -0.0 ± 0.1 | n/a |
| 2 | 1,403,484 | Grouped | 50.0% | 50.1% | +0.1 ± 0.1 | +0.1 ± 0.1 |
| 2 | 1,403,484 | Re-paired | 50.0% | 50.1% | +0.0 ± 0.1 | +0.1 ± 0.1 |

Scored: 325 windows, 233,023 cells, 4 draws per window. Model: 418,705 parameters.
