# aqi36, pristi

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows.

Settings id `9f0e3053a2f1`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.2025 | 16.85 | 878.9 | 29.65 | 0.1346 |
| 0 | Grouped | 0.2034 | 16.92 | 896.7 | 29.94 | 0.133 |
| 0 | Re-paired | 0.2034 | 16.92 | 896.7 | 29.94 | 0.1335 |
| 1 | One-shot | 0.2006 | 16.77 | 887.9 | 29.8 | 0.1283 |
| 1 | Grouped | 0.1997 | 16.71 | 875.2 | 29.58 | 0.131 |
| 1 | Re-paired | 0.1997 | 16.71 | 875.2 | 29.58 | 0.1305 |
| 2 | One-shot | 0.1988 | 16.67 | 877.4 | 29.62 | 0.1304 |
| 2 | Grouped | 0.2011 | 16.76 | 888.8 | 29.81 | 0.1338 |
| 2 | Re-paired | 0.2011 | 16.76 | 888.8 | 29.81 | 0.1344 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.4% ± 1.1 | +0.4% ± 1.0 | +2.0% ± 2.6 | +1.0% ± 1.3 | -1.2% ± 2.2 |
| 0 | Re-paired | +0.4% ± 1.1 | +0.4% ± 1.0 | +2.0% ± 2.6 | +1.0% ± 1.3 | -0.8% ± 2.2 |
| 1 | Grouped | -0.5% ± 1.3 | -0.4% ± 1.1 | -1.4% ± 3.0 | -0.7% ± 1.5 | +2.1% ± 3.0 |
| 1 | Re-paired | -0.5% ± 1.3 | -0.4% ± 1.1 | -1.4% ± 3.0 | -0.7% ± 1.5 | +1.8% ± 3.0 |
| 2 | Grouped | +1.2% ± 1.4 | +0.5% ± 1.4 | +1.3% ± 3.1 | +0.6% ± 1.6 | +2.6% ± 2.8 |
| 2 | Re-paired | +1.2% ± 1.4 | +0.5% ± 1.4 | +1.3% ± 3.1 | +0.6% ± 1.6 | +3.0% ± 2.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 49.9% | 56.2% | +6.3 ± 1.3 | n/a |
| 0 | 237,166 | Grouped | 50.0% | 55.7% | +5.6 ± 1.1 | -0.6 ± 0.4 |
| 0 | 237,166 | Re-paired | 49.9% | 55.7% | +5.7 ± 1.1 | -0.5 ± 0.4 |
| 1 | 237,166 | One-shot | 50.1% | 55.5% | +5.4 ± 1.1 | n/a |
| 1 | 237,166 | Grouped | 49.9% | 55.1% | +5.2 ± 1.0 | -0.2 ± 0.3 |
| 1 | 237,166 | Re-paired | 50.1% | 55.1% | +5.0 ± 1.0 | -0.4 ± 0.3 |
| 2 | 237,166 | One-shot | 49.9% | 55.3% | +5.4 ± 1.1 | n/a |
| 2 | 237,166 | Grouped | 50.1% | 55.7% | +5.6 ± 1.1 | +0.2 ± 0.3 |
| 2 | 237,166 | Re-paired | 49.9% | 55.7% | +5.7 ± 1.1 | +0.4 ± 0.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 49.9% | 54.4% | +4.6 ± 1.2 | n/a |
| 0 | 22,416 | Grouped | 49.9% | 55.0% | +5.1 ± 1.1 | +0.6 ± 0.8 |
| 0 | 22,416 | Re-paired | 49.9% | 55.0% | +5.2 ± 1.2 | +0.6 ± 0.7 |
| 1 | 18,842 | One-shot | 50.1% | 53.6% | +3.5 ± 1.3 | n/a |
| 1 | 18,842 | Grouped | 49.7% | 54.3% | +4.6 ± 1.4 | +1.1 ± 0.6 |
| 1 | 18,842 | Re-paired | 50.1% | 54.3% | +4.2 ± 1.4 | +0.7 ± 0.6 |
| 2 | 21,221 | One-shot | 49.5% | 52.5% | +3.0 ± 1.1 | n/a |
| 2 | 21,221 | Grouped | 50.3% | 53.0% | +2.7 ± 1.4 | -0.3 ± 0.9 |
| 2 | 21,221 | Re-paired | 49.5% | 53.0% | +3.6 ± 1.4 | +0.6 ± 0.8 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 104,705 parameters.
