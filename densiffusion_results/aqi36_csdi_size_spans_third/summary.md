# aqi36, CSDI-size model, spans_third

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; the checkpoints of `aqi36_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 17.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1175 | 9.876 | 340.1 | 18.44 | 0.06123 |
| 0 | Grouped | 0.116 | 9.706 | 340.9 | 18.46 | 0.05994 |
| 0 | Re-paired | 0.116 | 9.706 | 340.9 | 18.46 | 0.06045 |
| 1 | One-shot | 0.121 | 10.21 | 395.8 | 19.89 | 0.06677 |
| 1 | Grouped | 0.1221 | 10.06 | 367.3 | 19.16 | 0.06727 |
| 1 | Re-paired | 0.1221 | 10.06 | 367.3 | 19.16 | 0.06727 |
| 2 | One-shot | 0.1241 | 10.31 | 400.1 | 20 | 0.06868 |
| 2 | Grouped | 0.1216 | 10.06 | 430.6 | 20.75 | 0.06812 |
| 2 | Re-paired | 0.1216 | 10.06 | 430.6 | 20.75 | 0.06934 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.3% ± 2.3 | -1.7% ± 1.7 | +0.2% ± 3.3 | +0.1% ± 1.6 | -2.1% ± 5.5 |
| 0 | Re-paired | -1.3% ± 2.3 | -1.7% ± 1.7 | +0.2% ± 3.3 | +0.1% ± 1.6 | -1.3% ± 7.1 |
| 1 | Grouped | +0.9% ± 1.8 | -1.5% ± 1.5 | -7.2% ± 3.0 | -3.7% ± 1.5 | +0.8% ± 5.5 |
| 1 | Re-paired | +0.9% ± 1.8 | -1.5% ± 1.5 | -7.2% ± 3.0 | -3.7% ± 1.5 | +0.8% ± 5.6 |
| 2 | Grouped | -2.0% ± 3.5 | -2.4% ± 3.0 | +7.6% ± 14.5 | +3.7% ± 7.0 | -0.8% ± 9.4 |
| 2 | Re-paired | -2.0% ± 3.5 | -2.4% ± 3.0 | +7.6% ± 14.5 | +3.7% ± 7.0 | +1.0% ± 9.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 53.5% | 54.9% | +1.5 ± 0.8 | n/a |
| 0 | 237,166 | Grouped | 55.6% | 55.6% | +0.0 ± 0.5 | -1.4 ± 0.7 |
| 0 | 237,166 | Re-paired | 53.5% | 55.6% | +2.1 ± 0.8 | +0.7 ± 0.4 |
| 1 | 237,166 | One-shot | 55.9% | 55.7% | -0.2 ± 0.6 | n/a |
| 1 | 237,166 | Grouped | 55.4% | 55.4% | +0.1 ± 0.9 | +0.3 ± 0.9 |
| 1 | 237,166 | Re-paired | 55.9% | 55.4% | -0.5 ± 0.9 | -0.3 ± 0.5 |
| 2 | 237,166 | One-shot | 55.0% | 55.4% | +0.4 ± 0.7 | n/a |
| 2 | 237,166 | Grouped | 55.1% | 55.7% | +0.6 ± 0.9 | +0.2 ± 0.5 |
| 2 | 237,166 | Re-paired | 55.0% | 55.7% | +0.7 ± 0.9 | +0.3 ± 0.4 |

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
