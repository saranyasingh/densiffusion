# aqi36, pristi

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows.

Settings id `9f0e3053a2f1`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.2025 | 16.85 | 879.7 | 29.66 | 0.1346 |
| 0 | Grouped | 0.2033 | 16.92 | 897 | 29.95 | 0.1326 |
| 0 | Re-paired | 0.2033 | 16.92 | 897 | 29.95 | 0.133 |
| 1 | One-shot | 0.2004 | 16.76 | 886.7 | 29.78 | 0.1278 |
| 1 | Grouped | 0.1994 | 16.69 | 872.6 | 29.54 | 0.1305 |
| 1 | Re-paired | 0.1994 | 16.69 | 872.6 | 29.54 | 0.1301 |
| 2 | One-shot | 0.1986 | 16.66 | 875.8 | 29.59 | 0.1306 |
| 2 | Grouped | 0.2012 | 16.77 | 888.6 | 29.81 | 0.134 |
| 2 | Re-paired | 0.2012 | 16.77 | 888.6 | 29.81 | 0.1346 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.4% ± 1.1 | +0.4% ± 1.1 | +2.0% ± 2.6 | +1.0% ± 1.3 | -1.5% ± 2.1 |
| 0 | Re-paired | +0.4% ± 1.1 | +0.4% ± 1.1 | +2.0% ± 2.6 | +1.0% ± 1.3 | -1.2% ± 2.1 |
| 1 | Grouped | -0.5% ± 1.2 | -0.4% ± 1.1 | -1.6% ± 3.0 | -0.8% ± 1.5 | +2.1% ± 3.0 |
| 1 | Re-paired | -0.5% ± 1.2 | -0.4% ± 1.1 | -1.6% ± 3.0 | -0.8% ± 1.5 | +1.8% ± 2.9 |
| 2 | Grouped | +1.3% ± 1.4 | +0.6% ± 1.4 | +1.5% ± 3.1 | +0.7% ± 1.6 | +2.6% ± 2.8 |
| 2 | Re-paired | +1.3% ± 1.4 | +0.6% ± 1.4 | +1.5% ± 3.1 | +0.7% ± 1.6 | +3.1% ± 2.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 49.9% | 56.1% | +6.2 ± 1.3 | n/a |
| 0 | 237,166 | Grouped | 50.0% | 55.7% | +5.7 ± 1.1 | -0.5 ± 0.4 |
| 0 | 237,166 | Re-paired | 49.9% | 55.7% | +5.8 ± 1.1 | -0.4 ± 0.4 |
| 1 | 237,166 | One-shot | 50.1% | 55.5% | +5.4 ± 1.1 | n/a |
| 1 | 237,166 | Grouped | 49.9% | 55.2% | +5.2 ± 1.0 | -0.1 ± 0.3 |
| 1 | 237,166 | Re-paired | 50.1% | 55.2% | +5.1 ± 1.0 | -0.3 ± 0.3 |
| 2 | 237,166 | One-shot | 49.9% | 55.2% | +5.3 ± 1.1 | n/a |
| 2 | 237,166 | Grouped | 50.1% | 55.7% | +5.6 ± 1.1 | +0.2 ± 0.3 |
| 2 | 237,166 | Re-paired | 49.9% | 55.7% | +5.7 ± 1.1 | +0.4 ± 0.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 49.8% | 54.2% | +4.4 ± 1.2 | n/a |
| 0 | 22,416 | Grouped | 49.8% | 55.0% | +5.1 ± 1.1 | +0.7 ± 0.8 |
| 0 | 22,416 | Re-paired | 49.8% | 55.0% | +5.2 ± 1.2 | +0.7 ± 0.7 |
| 1 | 18,842 | One-shot | 50.1% | 53.6% | +3.5 ± 1.3 | n/a |
| 1 | 18,842 | Grouped | 49.7% | 54.5% | +4.8 ± 1.4 | +1.3 ± 0.7 |
| 1 | 18,842 | Re-paired | 50.1% | 54.5% | +4.4 ± 1.4 | +0.9 ± 0.7 |
| 2 | 21,221 | One-shot | 49.6% | 52.4% | +2.8 ± 1.2 | n/a |
| 2 | 21,221 | Grouped | 50.4% | 53.1% | +2.7 ± 1.5 | -0.1 ± 0.9 |
| 2 | 21,221 | Re-paired | 49.6% | 53.1% | +3.5 ± 1.4 | +0.7 ± 0.8 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 104,705 parameters.
