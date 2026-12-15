# aqi36, CSDI-size model

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; 64 wide, 4 layers, 8 heads; 2,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1662 | 14.18 | 630.6 | 25.11 | 0.1077 |
| 0 | Grouped | 0.1728 | 14.63 | 651.1 | 25.52 | 0.1149 |
| 0 | Re-paired | 0.1728 | 14.63 | 651.1 | 25.52 | 0.1148 |
| 1 | One-shot | 0.1508 | 12.81 | 535.9 | 23.15 | 0.09334 |
| 1 | Grouped | 0.1579 | 13.38 | 561.7 | 23.7 | 0.09879 |
| 1 | Re-paired | 0.1579 | 13.38 | 561.7 | 23.7 | 0.09935 |
| 2 | One-shot | 0.1611 | 13.51 | 641 | 25.32 | 0.1032 |
| 2 | Grouped | 0.1734 | 14.48 | 739.8 | 27.2 | 0.1174 |
| 2 | Re-paired | 0.1734 | 14.48 | 739.8 | 27.2 | 0.1186 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +4.0% ± 3.4 | +3.2% ± 3.4 | +3.3% ± 8.0 | +1.6% ± 3.9 | +6.6% ± 6.3 |
| 0 | Re-paired | +4.0% ± 3.4 | +3.2% ± 3.4 | +3.3% ± 8.0 | +1.6% ± 3.9 | +6.5% ± 5.9 |
| 1 | Grouped | +4.7% ± 2.8 | +4.5% ± 2.4 | +4.8% ± 7.1 | +2.4% ± 3.5 | +5.8% ± 4.7 |
| 1 | Re-paired | +4.7% ± 2.8 | +4.5% ± 2.4 | +4.8% ± 7.1 | +2.4% ± 3.5 | +6.4% ± 5.6 |
| 2 | Grouped | +7.6% ± 2.6 | +7.2% ± 2.3 | +15.4% ± 5.8 | +7.4% ± 2.7 | +13.8% ± 4.5 |
| 2 | Re-paired | +7.6% ± 2.6 | +7.2% ± 2.3 | +15.4% ± 5.8 | +7.4% ± 2.7 | +14.9% ± 4.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 57.9% | 60.9% | +3.0 ± 1.4 | n/a |
| 0 | 237,166 | Grouped | 56.8% | 61.6% | +4.7 ± 1.3 | +1.8 ± 1.1 |
| 0 | 237,166 | Re-paired | 57.9% | 61.6% | +3.7 ± 1.2 | +0.7 ± 0.8 |
| 1 | 237,166 | One-shot | 56.3% | 58.7% | +2.5 ± 0.8 | n/a |
| 1 | 237,166 | Grouped | 55.4% | 59.8% | +4.4 ± 1.0 | +2.0 ± 0.7 |
| 1 | 237,166 | Re-paired | 56.3% | 59.8% | +3.5 ± 1.0 | +1.1 ± 0.5 |
| 2 | 237,166 | One-shot | 55.9% | 59.2% | +3.3 ± 1.2 | n/a |
| 2 | 237,166 | Grouped | 55.4% | 60.6% | +5.3 ± 1.4 | +2.0 ± 0.8 |
| 2 | 237,166 | Re-paired | 55.9% | 60.6% | +4.8 ± 1.3 | +1.5 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 58.0% | 57.6% | -0.4 ± 1.3 | n/a |
| 0 | 22,416 | Grouped | 49.7% | 61.6% | +11.9 ± 2.5 | +12.2 ± 3.1 |
| 0 | 22,416 | Re-paired | 58.0% | 61.6% | +3.6 ± 1.6 | +4.0 ± 2.1 |
| 1 | 18,842 | One-shot | 54.7% | 56.7% | +2.0 ± 1.0 | n/a |
| 1 | 18,842 | Grouped | 49.6% | 57.8% | +8.2 ± 1.8 | +6.2 ± 1.7 |
| 1 | 18,842 | Re-paired | 54.7% | 57.8% | +3.2 ± 1.3 | +1.2 ± 1.1 |
| 2 | 21,221 | One-shot | 54.5% | 55.4% | +0.9 ± 1.7 | n/a |
| 2 | 21,221 | Grouped | 49.9% | 60.0% | +10.1 ± 2.5 | +9.2 ± 2.7 |
| 2 | 21,221 | Re-paired | 54.5% | 60.0% | +5.5 ± 2.1 | +4.6 ± 2.2 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 414,081 parameters.
