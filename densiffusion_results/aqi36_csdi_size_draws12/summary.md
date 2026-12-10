# aqi36, CSDI-size model, draws12

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; the checkpoints of `aqi36_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1064 | 9.434 | 334.6 | 18.29 | 0.05621 |
| 0 | Grouped | 0.1114 | 9.822 | 364.9 | 19.1 | 0.06254 |
| 0 | Re-paired | 0.1114 | 9.822 | 364.9 | 19.1 | 0.06222 |
| 1 | One-shot | 0.1089 | 9.619 | 344.5 | 18.56 | 0.05953 |
| 1 | Grouped | 0.1158 | 10.24 | 405.8 | 20.14 | 0.06787 |
| 1 | Re-paired | 0.1158 | 10.24 | 405.8 | 20.14 | 0.06817 |
| 2 | One-shot | 0.1061 | 9.424 | 332.7 | 18.24 | 0.05523 |
| 2 | Grouped | 0.1135 | 9.902 | 392.1 | 19.8 | 0.06396 |
| 2 | Re-paired | 0.1135 | 9.902 | 392.1 | 19.8 | 0.06381 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +4.7% ± 2.6 | +4.1% ± 2.8 | +9.1% ± 8.9 | +4.4% ± 4.3 | +11.3% ± 7.9 |
| 0 | Re-paired | +4.7% ± 2.6 | +4.1% ± 2.8 | +9.1% ± 8.9 | +4.4% ± 4.3 | +10.7% ± 7.5 |
| 1 | Grouped | +6.4% ± 4.8 | +6.5% ± 4.6 | +17.8% ± 17.1 | +8.5% ± 7.9 | +14.0% ± 11.5 |
| 1 | Re-paired | +6.4% ± 4.8 | +6.5% ± 4.6 | +17.8% ± 17.1 | +8.5% ± 7.9 | +14.5% ± 11.5 |
| 2 | Grouped | +7.0% ± 4.1 | +5.1% ± 3.9 | +17.9% ± 15.4 | +8.6% ± 7.1 | +15.8% ± 11.0 |
| 2 | Re-paired | +7.0% ± 4.1 | +5.1% ± 3.9 | +17.9% ± 15.4 | +8.6% ± 7.1 | +15.5% ± 10.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 55.3% | 55.4% | +0.1 ± 0.3 | n/a |
| 0 | 237,166 | Grouped | 54.6% | 56.1% | +1.5 ± 0.7 | +1.3 ± 0.7 |
| 0 | 237,166 | Re-paired | 55.3% | 56.1% | +0.8 ± 0.6 | +0.7 ± 0.6 |
| 1 | 237,166 | One-shot | 54.8% | 55.6% | +0.8 ± 0.6 | n/a |
| 1 | 237,166 | Grouped | 54.5% | 56.2% | +1.7 ± 0.8 | +0.9 ± 0.4 |
| 1 | 237,166 | Re-paired | 54.8% | 56.2% | +1.5 ± 0.8 | +0.6 ± 0.4 |
| 2 | 237,166 | One-shot | 54.8% | 55.0% | +0.2 ± 0.4 | n/a |
| 2 | 237,166 | Grouped | 54.1% | 55.3% | +1.2 ± 0.6 | +1.0 ± 0.7 |
| 2 | 237,166 | Re-paired | 54.8% | 55.3% | +0.5 ± 0.6 | +0.3 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 53.6% | 53.9% | +0.3 ± 0.7 | n/a |
| 0 | 22,416 | Grouped | 50.4% | 53.1% | +2.7 ± 1.0 | +2.5 ± 0.8 |
| 0 | 22,416 | Re-paired | 53.6% | 53.1% | -0.4 ± 0.8 | -0.7 ± 0.7 |
| 1 | 18,842 | One-shot | 53.4% | 54.2% | +0.8 ± 0.8 | n/a |
| 1 | 18,842 | Grouped | 49.8% | 53.4% | +3.6 ± 1.5 | +2.8 ± 1.2 |
| 1 | 18,842 | Re-paired | 53.4% | 53.4% | -0.0 ± 0.8 | -0.8 ± 0.8 |
| 2 | 21,221 | One-shot | 53.8% | 52.9% | -0.9 ± 0.9 | n/a |
| 2 | 21,221 | Grouped | 49.8% | 53.1% | +3.2 ± 1.5 | +4.1 ± 1.4 |
| 2 | 21,221 | Re-paired | 53.8% | 53.1% | -0.7 ± 0.9 | +0.2 ± 0.8 |

Scored: 82 windows, 20,434 cells, 12 draws per window. Model: 414,081 parameters.
