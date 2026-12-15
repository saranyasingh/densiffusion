# aqi36, PriSTI, CSDI-size model

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; 64 wide, 4 layers, 8 heads; 70,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1841 | 15.95 | 860.1 | 29.33 | 0.1258 |
| 0 | Grouped | 0.187 | 16.07 | 874.4 | 29.57 | 0.1258 |
| 0 | Re-paired | 0.187 | 16.07 | 874.4 | 29.57 | 0.1262 |
| 1 | One-shot | 0.1934 | 16.61 | 978.1 | 31.28 | 0.135 |
| 1 | Grouped | 0.1895 | 16.34 | 900.8 | 30.01 | 0.1329 |
| 1 | Re-paired | 0.1895 | 16.34 | 900.8 | 30.01 | 0.1321 |
| 2 | One-shot | 0.191 | 16.56 | 956.9 | 30.93 | 0.1343 |
| 2 | Grouped | 0.1934 | 16.71 | 938.5 | 30.64 | 0.1363 |
| 2 | Re-paired | 0.1934 | 16.71 | 938.5 | 30.64 | 0.138 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.6% ± 1.8 | +0.7% ± 1.8 | +1.7% ± 5.0 | +0.8% ± 2.5 | -0.1% ± 2.8 |
| 0 | Re-paired | +1.6% ± 1.8 | +0.7% ± 1.8 | +1.7% ± 5.0 | +0.8% ± 2.5 | +0.3% ± 2.9 |
| 1 | Grouped | -2.0% ± 2.5 | -1.6% ± 2.6 | -7.9% ± 7.2 | -4.0% ± 3.8 | -1.6% ± 4.6 |
| 1 | Re-paired | -2.0% ± 2.5 | -1.6% ± 2.6 | -7.9% ± 7.2 | -4.0% ± 3.8 | -2.2% ± 4.4 |
| 2 | Grouped | +1.3% ± 3.0 | +0.9% ± 3.3 | -1.9% ± 7.8 | -1.0% ± 3.9 | +1.5% ± 4.5 |
| 2 | Re-paired | +1.3% ± 3.0 | +0.9% ± 3.3 | -1.9% ± 7.8 | -1.0% ± 3.9 | +2.7% ± 4.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 49.9% | 55.8% | +5.9 ± 1.2 | n/a |
| 0 | 237,166 | Grouped | 49.9% | 55.5% | +5.6 ± 0.9 | -0.3 ± 0.4 |
| 0 | 237,166 | Re-paired | 49.9% | 55.5% | +5.6 ± 0.9 | -0.3 ± 0.4 |
| 1 | 237,166 | One-shot | 50.1% | 56.3% | +6.2 ± 1.2 | n/a |
| 1 | 237,166 | Grouped | 49.9% | 56.2% | +6.3 ± 1.1 | +0.0 ± 0.5 |
| 1 | 237,166 | Re-paired | 50.1% | 56.2% | +6.1 ± 1.0 | -0.1 ± 0.4 |
| 2 | 237,166 | One-shot | 49.9% | 55.8% | +5.9 ± 1.1 | n/a |
| 2 | 237,166 | Grouped | 50.0% | 56.3% | +6.3 ± 1.1 | +0.4 ± 0.3 |
| 2 | 237,166 | Re-paired | 49.9% | 56.3% | +6.5 ± 1.1 | +0.5 ± 0.3 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 49.9% | 54.6% | +4.8 ± 1.4 | n/a |
| 0 | 22,416 | Grouped | 49.5% | 54.1% | +4.5 ± 1.2 | -0.2 ± 1.0 |
| 0 | 22,416 | Re-paired | 49.9% | 54.1% | +4.2 ± 1.2 | -0.6 ± 0.8 |
| 1 | 18,842 | One-shot | 49.8% | 54.5% | +4.7 ± 1.3 | n/a |
| 1 | 18,842 | Grouped | 49.7% | 54.7% | +5.0 ± 1.5 | +0.4 ± 1.3 |
| 1 | 18,842 | Re-paired | 49.8% | 54.7% | +4.9 ± 1.5 | +0.2 ± 1.2 |
| 2 | 21,221 | One-shot | 49.6% | 54.0% | +4.4 ± 1.3 | n/a |
| 2 | 21,221 | Grouped | 49.9% | 52.9% | +2.9 ± 1.5 | -1.4 ± 1.0 |
| 2 | 21,221 | Re-paired | 49.6% | 52.9% | +3.2 ± 1.4 | -1.1 ± 0.8 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 364,161 parameters.
