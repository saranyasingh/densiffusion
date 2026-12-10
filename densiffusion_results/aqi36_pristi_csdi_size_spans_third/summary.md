# aqi36, PriSTI, CSDI-size model, spans_third

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; the checkpoints of `aqi36_pristi_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 17.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1841 | 15.95 | 860.1 | 29.33 | 0.1258 |
| 0 | Grouped | 0.1866 | 15.94 | 878.7 | 29.64 | 0.1289 |
| 0 | Re-paired | 0.1866 | 15.94 | 878.7 | 29.64 | 0.1295 |
| 1 | One-shot | 0.1934 | 16.61 | 978.1 | 31.28 | 0.135 |
| 1 | Grouped | 0.1858 | 15.87 | 860.4 | 29.33 | 0.1285 |
| 1 | Re-paired | 0.1858 | 15.87 | 860.4 | 29.33 | 0.1277 |
| 2 | One-shot | 0.191 | 16.56 | 956.9 | 30.93 | 0.1343 |
| 2 | Grouped | 0.1866 | 16.01 | 887.4 | 29.79 | 0.1299 |
| 2 | Re-paired | 0.1866 | 16.01 | 887.4 | 29.79 | 0.1307 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.3% ± 2.0 | -0.1% ± 2.1 | +2.2% ± 5.4 | +1.1% ± 2.7 | +2.4% ± 2.8 |
| 0 | Re-paired | +1.3% ± 2.0 | -0.1% ± 2.1 | +2.2% ± 5.4 | +1.1% ± 2.7 | +2.9% ± 2.9 |
| 1 | Grouped | -3.9% ± 2.4 | -4.5% ± 2.3 | -12.0% ± 6.4 | -6.2% ± 3.4 | -4.8% ± 4.1 |
| 1 | Re-paired | -3.9% ± 2.4 | -4.5% ± 2.3 | -12.0% ± 6.4 | -6.2% ± 3.4 | -5.4% ± 4.2 |
| 2 | Grouped | -2.3% ± 2.0 | -3.4% ± 2.1 | -7.3% ± 5.1 | -3.7% ± 2.6 | -3.3% ± 3.6 |
| 2 | Re-paired | -2.3% ± 2.0 | -3.4% ± 2.1 | -7.3% ± 5.1 | -3.7% ± 2.6 | -2.7% ± 3.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 49.9% | 55.8% | +5.9 ± 1.2 | n/a |
| 0 | 237,166 | Grouped | 50.0% | 56.0% | +6.0 ± 1.1 | +0.1 ± 0.2 |
| 0 | 237,166 | Re-paired | 49.9% | 56.0% | +6.1 ± 1.1 | +0.2 ± 0.2 |
| 1 | 237,166 | One-shot | 50.1% | 56.3% | +6.2 ± 1.2 | n/a |
| 1 | 237,166 | Grouped | 49.9% | 56.4% | +6.5 ± 1.2 | +0.2 ± 0.4 |
| 1 | 237,166 | Re-paired | 50.1% | 56.4% | +6.4 ± 1.2 | +0.1 ± 0.4 |
| 2 | 237,166 | One-shot | 49.9% | 55.8% | +5.9 ± 1.1 | n/a |
| 2 | 237,166 | Grouped | 50.0% | 56.2% | +6.2 ± 1.1 | +0.3 ± 0.4 |
| 2 | 237,166 | Re-paired | 49.9% | 56.2% | +6.3 ± 1.1 | +0.4 ± 0.4 |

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

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 364,161 parameters.
