# beijing_air, PriSTI, CSDI-size model

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; 64 wide, 4 layers, 8 heads; 12,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3234 | 33.79 | 5443 | 73.78 | 0.2445 |
| 0 | Grouped | 0.3212 | 33.56 | 5416 | 73.59 | 0.2504 |
| 0 | Re-paired | 0.3212 | 33.56 | 5416 | 73.59 | 0.2507 |
| 1 | One-shot | 0.3235 | 33.89 | 5417 | 73.6 | 0.2528 |
| 1 | Grouped | 0.3124 | 32.56 | 5201 | 72.11 | 0.2457 |
| 1 | Re-paired | 0.3124 | 32.56 | 5201 | 72.11 | 0.2441 |
| 2 | One-shot | 0.3315 | 35.28 | 5457 | 73.87 | 0.2579 |
| 2 | Grouped | 0.3288 | 34.72 | 5508 | 74.22 | 0.2599 |
| 2 | Re-paired | 0.3288 | 34.72 | 5508 | 74.22 | 0.259 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -0.7% ± 1.1 | -0.7% ± 1.0 | -0.5% ± 1.5 | -0.3% ± 0.7 | +2.4% ± 2.2 |
| 0 | Re-paired | -0.7% ± 1.1 | -0.7% ± 1.0 | -0.5% ± 1.5 | -0.3% ± 0.7 | +2.5% ± 2.2 |
| 1 | Grouped | -3.4% ± 1.3 | -3.9% ± 1.4 | -4.0% ± 2.0 | -2.0% ± 1.0 | -2.8% ± 2.3 |
| 1 | Re-paired | -3.4% ± 1.3 | -3.9% ± 1.4 | -4.0% ± 2.0 | -2.0% ± 1.0 | -3.5% ± 2.4 |
| 2 | Grouped | -0.8% ± 1.3 | -1.6% ± 1.3 | +0.9% ± 2.0 | +0.5% ± 1.0 | +0.8% ± 1.8 |
| 2 | Re-paired | -0.8% ± 1.3 | -1.6% ± 1.3 | +0.9% ± 2.0 | +0.5% ± 1.0 | +0.4% ± 1.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 49.9% | 62.3% | +12.4 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 49.8% | 61.9% | +12.1 ± 1.6 | -0.3 ± 0.8 |
| 0 | 63,161 | Re-paired | 49.9% | 61.9% | +12.0 ± 1.6 | -0.4 ± 0.7 |
| 1 | 63,161 | One-shot | 50.0% | 62.3% | +12.3 ± 1.4 | n/a |
| 1 | 63,161 | Grouped | 50.0% | 61.5% | +11.6 ± 1.5 | -0.7 ± 0.6 |
| 1 | 63,161 | Re-paired | 50.0% | 61.5% | +11.5 ± 1.5 | -0.7 ± 0.6 |
| 2 | 63,161 | One-shot | 50.1% | 62.6% | +12.5 ± 1.4 | n/a |
| 2 | 63,161 | Grouped | 49.8% | 62.6% | +12.8 ± 1.4 | +0.3 ± 0.6 |
| 2 | 63,161 | Re-paired | 50.1% | 62.6% | +12.5 ± 1.5 | +0.0 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 50.2% | 63.4% | +13.2 ± 2.7 | n/a |
| 0 | 5,051 | Grouped | 49.4% | 65.9% | +16.4 ± 2.8 | +3.2 ± 1.8 |
| 0 | 5,051 | Re-paired | 50.2% | 65.9% | +15.7 ± 2.7 | +2.4 ± 1.6 |
| 1 | 4,896 | One-shot | 50.2% | 61.8% | +11.6 ± 2.6 | n/a |
| 1 | 4,896 | Grouped | 49.6% | 61.3% | +11.7 ± 2.7 | +0.1 ± 1.9 |
| 1 | 4,896 | Re-paired | 50.2% | 61.3% | +11.1 ± 2.8 | -0.5 ± 1.9 |
| 2 | 5,777 | One-shot | 49.8% | 60.4% | +10.6 ± 2.4 | n/a |
| 2 | 5,777 | Grouped | 49.6% | 60.0% | +10.4 ± 2.4 | -0.2 ± 1.7 |
| 2 | 5,777 | Re-paired | 49.8% | 60.0% | +10.1 ± 2.5 | -0.4 ± 1.7 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 363,777 parameters.
