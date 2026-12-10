# beijing_air, PriSTI, CSDI-size model, spans

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; the checkpoints of `beijing_air_pristi_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3234 | 33.79 | 5443 | 73.78 | 0.2445 |
| 0 | Grouped | 0.3192 | 33.39 | 5359 | 73.2 | 0.247 |
| 0 | Re-paired | 0.3192 | 33.39 | 5359 | 73.2 | 0.2481 |
| 1 | One-shot | 0.3235 | 33.89 | 5417 | 73.6 | 0.2528 |
| 1 | Grouped | 0.3136 | 32.74 | 5250 | 72.46 | 0.2441 |
| 1 | Re-paired | 0.3136 | 32.74 | 5250 | 72.46 | 0.2427 |
| 2 | One-shot | 0.3315 | 35.28 | 5457 | 73.87 | 0.2579 |
| 2 | Grouped | 0.3326 | 35.18 | 5559 | 74.56 | 0.2586 |
| 2 | Re-paired | 0.3326 | 35.18 | 5559 | 74.56 | 0.2572 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.3% ± 1.2 | -1.2% ± 1.1 | -1.6% ± 1.6 | -0.8% ± 0.8 | +1.0% ± 2.4 |
| 0 | Re-paired | -1.3% ± 1.2 | -1.2% ± 1.1 | -1.6% ± 1.6 | -0.8% ± 0.8 | +1.5% ± 2.4 |
| 1 | Grouped | -3.0% ± 1.4 | -3.4% ± 1.4 | -3.1% ± 1.8 | -1.6% ± 0.9 | -3.5% ± 2.5 |
| 1 | Re-paired | -3.0% ± 1.4 | -3.4% ± 1.4 | -3.1% ± 1.8 | -1.6% ± 0.9 | -4.0% ± 2.5 |
| 2 | Grouped | +0.3% ± 1.3 | -0.3% ± 1.4 | +1.9% ± 2.2 | +0.9% ± 1.1 | +0.3% ± 1.8 |
| 2 | Re-paired | +0.3% ± 1.3 | -0.3% ± 1.4 | +1.9% ± 2.2 | +0.9% ± 1.1 | -0.2% ± 1.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 49.9% | 62.3% | +12.4 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 50.2% | 62.4% | +12.2 ± 1.7 | -0.2 ± 0.8 |
| 0 | 63,161 | Re-paired | 49.9% | 62.4% | +12.5 ± 1.6 | +0.1 ± 0.7 |
| 1 | 63,161 | One-shot | 50.0% | 62.3% | +12.3 ± 1.4 | n/a |
| 1 | 63,161 | Grouped | 50.0% | 61.5% | +11.5 ± 1.5 | -0.8 ± 0.7 |
| 1 | 63,161 | Re-paired | 50.0% | 61.5% | +11.6 ± 1.5 | -0.7 ± 0.6 |
| 2 | 63,161 | One-shot | 50.1% | 62.6% | +12.5 ± 1.4 | n/a |
| 2 | 63,161 | Grouped | 49.8% | 62.0% | +12.2 ± 1.5 | -0.3 ± 0.6 |
| 2 | 63,161 | Re-paired | 50.1% | 62.0% | +11.9 ± 1.5 | -0.6 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 0 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 0 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 1 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 1 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 1 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 2 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 2 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 2 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 363,777 parameters.
