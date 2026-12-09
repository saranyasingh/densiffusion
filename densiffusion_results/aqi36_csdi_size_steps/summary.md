# aqi36, CSDI-size model, steps

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; the checkpoints of `aqi36_csdi_size`, sampled with --group-mode steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1175 | 9.876 | 340.1 | 18.44 | 0.06123 |
| 0 | Grouped | 0.1328 | 11.18 | 414.4 | 20.36 | 0.07251 |
| 0 | Re-paired | 0.1328 | 11.18 | 414.4 | 20.36 | 0.07419 |
| 1 | One-shot | 0.121 | 10.21 | 395.8 | 19.89 | 0.06677 |
| 1 | Grouped | 0.1386 | 11.64 | 543 | 23.3 | 0.08232 |
| 1 | Re-paired | 0.1386 | 11.64 | 543 | 23.3 | 0.08442 |
| 2 | One-shot | 0.1241 | 10.31 | 400.1 | 20 | 0.06868 |
| 2 | Grouped | 0.1348 | 11.28 | 469 | 21.66 | 0.07524 |
| 2 | Re-paired | 0.1348 | 11.28 | 469 | 21.66 | 0.07735 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +13.0% ± 5.5 | +13.2% ± 5.8 | +21.8% ± 11.0 | +10.4% ± 5.0 | +18.4% ± 12.3 |
| 0 | Re-paired | +13.0% ± 5.5 | +13.2% ± 5.8 | +21.8% ± 11.0 | +10.4% ± 5.0 | +21.2% ± 12.0 |
| 1 | Grouped | +14.6% ± 11.4 | +13.9% ± 10.1 | +37.2% ± 39.5 | +17.1% ± 16.8 | +23.3% ± 26.2 |
| 1 | Re-paired | +14.6% ± 11.4 | +13.9% ± 10.1 | +37.2% ± 39.5 | +17.1% ± 16.8 | +26.4% ± 27.0 |
| 2 | Grouped | +8.6% ± 5.4 | +9.3% ± 4.7 | +17.2% ± 15.1 | +8.3% ± 7.0 | +9.5% ± 11.9 |
| 2 | Re-paired | +8.6% ± 5.4 | +9.3% ± 4.7 | +17.2% ± 15.1 | +8.3% ± 7.0 | +12.6% ± 13.1 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 53.5% | 54.9% | +1.5 ± 0.8 | n/a |
| 0 | 237,166 | Grouped | 54.4% | 56.4% | +2.0 ± 0.9 | +0.5 ± 1.0 |
| 0 | 237,166 | Re-paired | 53.5% | 56.4% | +2.9 ± 1.1 | +1.5 ± 0.9 |
| 1 | 237,166 | One-shot | 55.9% | 55.7% | -0.2 ± 0.6 | n/a |
| 1 | 237,166 | Grouped | 55.3% | 56.3% | +1.1 ± 1.0 | +1.3 ± 0.9 |
| 1 | 237,166 | Re-paired | 55.9% | 56.3% | +0.4 ± 1.4 | +0.6 ± 1.0 |
| 2 | 237,166 | One-shot | 55.0% | 55.4% | +0.4 ± 0.7 | n/a |
| 2 | 237,166 | Grouped | 55.0% | 56.0% | +1.1 ± 0.7 | +0.6 ± 0.7 |
| 2 | 237,166 | Re-paired | 55.0% | 56.0% | +1.0 ± 0.8 | +0.6 ± 0.6 |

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

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 414,081 parameters.
