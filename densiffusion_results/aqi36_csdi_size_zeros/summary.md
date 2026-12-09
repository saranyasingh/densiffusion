# aqi36, CSDI-size model

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; 64 wide, 4 layers, 8 heads; 70,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1242 | 10.53 | 389.6 | 19.74 | 0.0685 |
| 0 | Grouped | 0.1258 | 10.62 | 413.7 | 20.34 | 0.0699 |
| 0 | Re-paired | 0.1258 | 10.62 | 413.7 | 20.34 | 0.07216 |
| 1 | One-shot | 0.1215 | 10.18 | 402.5 | 20.06 | 0.06689 |
| 1 | Grouped | 0.1224 | 10.26 | 396.4 | 19.91 | 0.06793 |
| 1 | Re-paired | 0.1224 | 10.26 | 396.4 | 19.91 | 0.06908 |
| 2 | One-shot | 0.1249 | 10.51 | 387.6 | 19.69 | 0.06614 |
| 2 | Grouped | 0.1198 | 10.1 | 367.6 | 19.17 | 0.0624 |
| 2 | Re-paired | 0.1198 | 10.1 | 367.6 | 19.17 | 0.06217 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.3% ± 2.6 | +0.8% ± 2.5 | +6.2% ± 4.2 | +3.0% ± 2.0 | +2.1% ± 3.4 |
| 0 | Re-paired | +1.3% ± 2.6 | +0.8% ± 2.5 | +6.2% ± 4.2 | +3.0% ± 2.0 | +5.3% ± 4.6 |
| 1 | Grouped | +0.7% ± 1.9 | +0.8% ± 1.6 | -1.5% ± 5.6 | -0.8% ± 2.8 | +1.5% ± 6.0 |
| 1 | Re-paired | +0.7% ± 1.9 | +0.8% ± 1.6 | -1.5% ± 5.6 | -0.8% ± 2.8 | +3.3% ± 5.5 |
| 2 | Grouped | -4.0% ± 2.6 | -3.9% ± 2.5 | -5.2% ± 6.6 | -2.6% ± 3.4 | -5.7% ± 6.6 |
| 2 | Re-paired | -4.0% ± 2.6 | -3.9% ± 2.5 | -5.2% ± 6.6 | -2.6% ± 3.4 | -6.0% ± 6.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 53.8% | 56.1% | +2.3 ± 0.9 | n/a |
| 0 | 237,166 | Grouped | 55.0% | 55.9% | +0.9 ± 0.6 | -1.4 ± 0.7 |
| 0 | 237,166 | Re-paired | 53.8% | 55.9% | +2.1 ± 0.8 | -0.2 ± 0.5 |
| 1 | 237,166 | One-shot | 55.0% | 55.7% | +0.6 ± 0.5 | n/a |
| 1 | 237,166 | Grouped | 54.6% | 55.6% | +1.0 ± 0.5 | +0.3 ± 0.3 |
| 1 | 237,166 | Re-paired | 55.0% | 55.6% | +0.6 ± 0.6 | -0.1 ± 0.3 |
| 2 | 237,166 | One-shot | 55.7% | 55.9% | +0.3 ± 0.8 | n/a |
| 2 | 237,166 | Grouped | 53.8% | 55.3% | +1.5 ± 0.8 | +1.2 ± 0.8 |
| 2 | 237,166 | Re-paired | 55.7% | 55.3% | -0.3 ± 1.0 | -0.6 ± 0.5 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 53.4% | 54.8% | +1.5 ± 0.8 | n/a |
| 0 | 22,416 | Grouped | 50.4% | 54.1% | +3.7 ± 1.2 | +2.2 ± 1.1 |
| 0 | 22,416 | Re-paired | 53.4% | 54.1% | +0.7 ± 0.7 | -0.8 ± 0.7 |
| 1 | 18,842 | One-shot | 53.3% | 54.4% | +1.1 ± 1.0 | n/a |
| 1 | 18,842 | Grouped | 49.9% | 53.2% | +3.3 ± 1.3 | +2.2 ± 0.9 |
| 1 | 18,842 | Re-paired | 53.3% | 53.2% | -0.1 ± 1.0 | -1.2 ± 0.7 |
| 2 | 21,221 | One-shot | 53.5% | 54.1% | +0.5 ± 0.8 | n/a |
| 2 | 21,221 | Grouped | 50.6% | 52.9% | +2.3 ± 1.2 | +1.8 ± 0.7 |
| 2 | 21,221 | Re-paired | 53.5% | 52.9% | -0.7 ± 0.7 | -1.2 ± 0.5 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 414,081 parameters.
