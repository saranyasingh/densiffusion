# aqi36, CSDI-size model, spans

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; the checkpoints of `aqi36_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1175 | 9.876 | 340.1 | 18.44 | 0.06123 |
| 0 | Grouped | 0.116 | 9.779 | 348.4 | 18.67 | 0.05816 |
| 0 | Re-paired | 0.116 | 9.779 | 348.4 | 18.67 | 0.05875 |
| 1 | One-shot | 0.121 | 10.21 | 395.8 | 19.89 | 0.06677 |
| 1 | Grouped | 0.1193 | 10.06 | 366.9 | 19.15 | 0.06438 |
| 1 | Re-paired | 0.1193 | 10.06 | 366.9 | 19.15 | 0.06499 |
| 2 | One-shot | 0.1241 | 10.31 | 400.1 | 20 | 0.06868 |
| 2 | Grouped | 0.1129 | 9.614 | 332.5 | 18.23 | 0.05639 |
| 2 | Re-paired | 0.1129 | 9.614 | 332.5 | 18.23 | 0.05645 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.3% ± 1.7 | -1.0% ± 1.8 | +2.4% ± 3.3 | +1.2% ± 1.6 | -5.0% ± 4.8 |
| 0 | Re-paired | -1.3% ± 1.7 | -1.0% ± 1.8 | +2.4% ± 3.3 | +1.2% ± 1.6 | -4.0% ± 5.8 |
| 1 | Grouped | -1.4% ± 2.4 | -1.5% ± 2.2 | -7.3% ± 6.2 | -3.7% ± 3.2 | -3.6% ± 5.8 |
| 1 | Re-paired | -1.4% ± 2.4 | -1.5% ± 2.2 | -7.3% ± 6.2 | -3.7% ± 3.2 | -2.7% ± 6.9 |
| 2 | Grouped | -9.0% ± 4.3 | -6.8% ± 3.3 | -16.9% ± 8.3 | -8.8% ± 4.5 | -17.9% ± 8.8 |
| 2 | Re-paired | -9.0% ± 4.3 | -6.8% ± 3.3 | -16.9% ± 8.3 | -8.8% ± 4.5 | -17.8% ± 9.2 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 53.5% | 54.9% | +1.5 ± 0.8 | n/a |
| 0 | 237,166 | Grouped | 54.6% | 54.8% | +0.2 ± 0.4 | -1.3 ± 0.7 |
| 0 | 237,166 | Re-paired | 53.5% | 54.8% | +1.3 ± 0.9 | -0.1 ± 0.6 |
| 1 | 237,166 | One-shot | 55.9% | 55.7% | -0.2 ± 0.6 | n/a |
| 1 | 237,166 | Grouped | 55.1% | 55.5% | +0.5 ± 0.4 | +0.7 ± 0.6 |
| 1 | 237,166 | Re-paired | 55.9% | 55.5% | -0.4 ± 0.8 | -0.1 ± 0.4 |
| 2 | 237,166 | One-shot | 55.0% | 55.4% | +0.4 ± 0.7 | n/a |
| 2 | 237,166 | Grouped | 54.8% | 54.6% | -0.3 ± 0.7 | -0.7 ± 0.6 |
| 2 | 237,166 | Re-paired | 55.0% | 54.6% | -0.5 ± 0.5 | -0.9 ± 0.6 |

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
