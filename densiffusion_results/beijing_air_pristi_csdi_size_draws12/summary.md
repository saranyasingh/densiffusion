# beijing_air, PriSTI, CSDI-size model, draws12

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; the checkpoints of `beijing_air_pristi_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.2961 | 31.93 | 5169 | 71.9 | 0.241 |
| 0 | Grouped | 0.2931 | 31.72 | 5251 | 72.47 | 0.2362 |
| 0 | Re-paired | 0.2931 | 31.72 | 5251 | 72.47 | 0.2361 |
| 1 | One-shot | 0.2889 | 31.23 | 5025 | 70.89 | 0.2328 |
| 1 | Grouped | 0.2871 | 30.89 | 5029 | 70.92 | 0.2299 |
| 1 | Re-paired | 0.2871 | 30.89 | 5029 | 70.92 | 0.2294 |
| 2 | One-shot | 0.3026 | 32.95 | 5232 | 72.34 | 0.2468 |
| 2 | Grouped | 0.3016 | 32.58 | 5198 | 72.1 | 0.2484 |
| 2 | Re-paired | 0.3016 | 32.58 | 5198 | 72.1 | 0.2484 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.0% ± 1.2 | -0.7% ± 1.0 | +1.6% ± 2.1 | +0.8% ± 1.1 | -2.0% ± 1.8 |
| 0 | Re-paired | -1.0% ± 1.2 | -0.7% ± 1.0 | +1.6% ± 2.1 | +0.8% ± 1.1 | -2.0% ± 1.8 |
| 1 | Grouped | -0.6% ± 0.9 | -1.1% ± 1.0 | +0.1% ± 0.8 | +0.0% ± 0.4 | -1.3% ± 1.8 |
| 1 | Re-paired | -0.6% ± 0.9 | -1.1% ± 1.0 | +0.1% ± 0.8 | +0.0% ± 0.4 | -1.5% ± 1.8 |
| 2 | Grouped | -0.3% ± 0.9 | -1.1% ± 1.1 | -0.7% ± 1.5 | -0.3% ± 0.8 | +0.7% ± 2.0 |
| 2 | Re-paired | -0.3% ± 0.9 | -1.1% ± 1.1 | -0.7% ± 1.5 | -0.3% ± 0.8 | +0.7% ± 1.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 50.1% | 65.3% | +15.2 ± 1.6 | n/a |
| 0 | 63,161 | Grouped | 50.0% | 64.1% | +14.1 ± 1.6 | -1.1 ± 0.6 |
| 0 | 63,161 | Re-paired | 50.1% | 64.1% | +14.0 ± 1.6 | -1.2 ± 0.6 |
| 1 | 63,161 | One-shot | 50.1% | 64.4% | +14.3 ± 1.5 | n/a |
| 1 | 63,161 | Grouped | 50.1% | 63.5% | +13.4 ± 1.5 | -0.9 ± 0.5 |
| 1 | 63,161 | Re-paired | 50.1% | 63.5% | +13.4 ± 1.5 | -0.9 ± 0.5 |
| 2 | 63,161 | One-shot | 50.0% | 65.5% | +15.5 ± 1.6 | n/a |
| 2 | 63,161 | Grouped | 50.0% | 64.8% | +14.8 ± 1.6 | -0.6 ± 0.6 |
| 2 | 63,161 | Re-paired | 50.0% | 64.8% | +14.8 ± 1.6 | -0.7 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 49.7% | 69.4% | +19.6 ± 3.0 | n/a |
| 0 | 5,051 | Grouped | 49.5% | 66.0% | +16.4 ± 2.7 | -3.2 ± 1.7 |
| 0 | 5,051 | Re-paired | 49.7% | 66.0% | +16.2 ± 2.8 | -3.4 ± 1.5 |
| 1 | 4,896 | One-shot | 49.7% | 63.7% | +14.0 ± 2.8 | n/a |
| 1 | 4,896 | Grouped | 50.3% | 63.1% | +12.8 ± 2.6 | -1.2 ± 1.6 |
| 1 | 4,896 | Re-paired | 49.7% | 63.1% | +13.3 ± 2.6 | -0.7 ± 1.4 |
| 2 | 5,777 | One-shot | 50.3% | 63.9% | +13.6 ± 2.5 | n/a |
| 2 | 5,777 | Grouped | 49.7% | 62.2% | +12.5 ± 2.8 | -1.1 ± 1.2 |
| 2 | 5,777 | Re-paired | 50.3% | 62.2% | +11.9 ± 2.7 | -1.7 ± 1.2 |

Scored: 72 windows, 12,171 cells, 12 draws per window. Model: 363,777 parameters.
