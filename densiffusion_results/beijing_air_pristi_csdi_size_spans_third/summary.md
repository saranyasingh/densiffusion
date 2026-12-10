# beijing_air, PriSTI, CSDI-size model, spans_third

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; the checkpoints of `beijing_air_pristi_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 17.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3234 | 33.79 | 5443 | 73.78 | 0.2445 |
| 0 | Grouped | 0.3124 | 32.44 | 5277 | 72.64 | 0.2482 |
| 0 | Re-paired | 0.3124 | 32.44 | 5277 | 72.64 | 0.2474 |
| 1 | One-shot | 0.3235 | 33.89 | 5417 | 73.6 | 0.2528 |
| 1 | Grouped | 0.3028 | 31.42 | 5068 | 71.19 | 0.2382 |
| 1 | Re-paired | 0.3028 | 31.42 | 5068 | 71.19 | 0.238 |
| 2 | One-shot | 0.3315 | 35.28 | 5457 | 73.87 | 0.2579 |
| 2 | Grouped | 0.328 | 34.22 | 5414 | 73.58 | 0.2578 |
| 2 | Re-paired | 0.328 | 34.22 | 5414 | 73.58 | 0.2574 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.4% ± 1.7 | -4.0% ± 1.5 | -3.1% ± 2.1 | -1.5% ± 1.1 | +1.5% ± 2.5 |
| 0 | Re-paired | -3.4% ± 1.7 | -4.0% ± 1.5 | -3.1% ± 2.1 | -1.5% ± 1.1 | +1.2% ± 2.5 |
| 1 | Grouped | -6.4% ± 2.0 | -7.3% ± 2.1 | -6.4% ± 3.7 | -3.3% ± 1.9 | -5.8% ± 2.9 |
| 1 | Re-paired | -6.4% ± 2.0 | -7.3% ± 2.1 | -6.4% ± 3.7 | -3.3% ± 1.9 | -5.9% ± 3.0 |
| 2 | Grouped | -1.1% ± 1.7 | -3.0% ± 1.7 | -0.8% ± 2.5 | -0.4% ± 1.2 | -0.0% ± 2.4 |
| 2 | Re-paired | -1.1% ± 1.7 | -3.0% ± 1.7 | -0.8% ± 2.5 | -0.4% ± 1.2 | -0.2% ± 2.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 49.9% | 62.3% | +12.4 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 50.3% | 62.5% | +12.3 ± 1.6 | -0.2 ± 0.6 |
| 0 | 63,161 | Re-paired | 49.9% | 62.5% | +12.6 ± 1.6 | +0.2 ± 0.6 |
| 1 | 63,161 | One-shot | 50.0% | 62.3% | +12.3 ± 1.4 | n/a |
| 1 | 63,161 | Grouped | 50.2% | 62.3% | +12.1 ± 1.5 | -0.1 ± 0.6 |
| 1 | 63,161 | Re-paired | 50.0% | 62.3% | +12.3 ± 1.5 | +0.0 ± 0.6 |
| 2 | 63,161 | One-shot | 50.1% | 62.6% | +12.5 ± 1.4 | n/a |
| 2 | 63,161 | Grouped | 49.6% | 62.7% | +13.1 ± 1.5 | +0.6 ± 0.7 |
| 2 | 63,161 | Re-paired | 50.1% | 62.7% | +12.6 ± 1.5 | +0.1 ± 0.6 |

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
