# aqi36, csdi

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows.

Settings id `3f55e672ba38`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.2664 | 22.71 | 1520 | 38.99 | 0.1912 |
| 0 | Grouped | 0.2841 | 23.86 | 1613 | 40.16 | 0.2115 |
| 0 | Re-paired | 0.2841 | 23.86 | 1613 | 40.16 | 0.2141 |
| 1 | One-shot | 0.2737 | 23.39 | 1637 | 40.46 | 0.1987 |
| 1 | Grouped | 0.2846 | 24.24 | 1661 | 40.76 | 0.2153 |
| 1 | Re-paired | 0.2846 | 24.24 | 1661 | 40.76 | 0.2168 |
| 2 | One-shot | 0.2923 | 24.76 | 1833 | 42.82 | 0.2173 |
| 2 | Grouped | 0.3178 | 26.6 | 2017 | 44.91 | 0.2508 |
| 2 | Re-paired | 0.3178 | 26.6 | 2017 | 44.91 | 0.2515 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +6.7% ± 3.2 | +5.0% ± 3.0 | +6.1% ± 4.9 | +3.0% ± 2.4 | +10.6% ± 5.6 |
| 0 | Re-paired | +6.7% ± 3.2 | +5.0% ± 3.0 | +6.1% ± 4.9 | +3.0% ± 2.4 | +12.0% ± 5.3 |
| 1 | Grouped | +4.0% ± 2.7 | +3.6% ± 2.7 | +1.5% ± 5.9 | +0.7% ± 2.9 | +8.3% ± 4.7 |
| 1 | Re-paired | +4.0% ± 2.7 | +3.6% ± 2.7 | +1.5% ± 5.9 | +0.7% ± 2.9 | +9.1% ± 4.6 |
| 2 | Grouped | +8.7% ± 2.0 | +7.4% ± 2.0 | +10.0% ± 3.8 | +4.9% ± 1.8 | +15.4% ± 3.8 |
| 2 | Re-paired | +8.7% ± 2.0 | +7.4% ± 2.0 | +10.0% ± 3.8 | +4.9% ± 1.8 | +15.7% ± 3.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 60.7% | 64.2% | +3.5 ± 1.4 | n/a |
| 0 | 237,166 | Grouped | 59.1% | 65.3% | +6.2 ± 1.3 | +2.7 ± 1.0 |
| 0 | 237,166 | Re-paired | 60.7% | 65.3% | +4.6 ± 1.3 | +1.1 ± 0.6 |
| 1 | 237,166 | One-shot | 62.4% | 65.1% | +2.7 ± 1.0 | n/a |
| 1 | 237,166 | Grouped | 61.1% | 66.2% | +5.1 ± 1.2 | +2.4 ± 0.9 |
| 1 | 237,166 | Re-paired | 62.4% | 66.2% | +3.9 ± 1.0 | +1.2 ± 0.7 |
| 2 | 237,166 | One-shot | 62.3% | 64.7% | +2.4 ± 1.4 | n/a |
| 2 | 237,166 | Grouped | 60.1% | 67.7% | +7.6 ± 1.3 | +5.2 ± 0.8 |
| 2 | 237,166 | Re-paired | 62.3% | 67.7% | +5.4 ± 1.2 | +2.9 ± 0.8 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 60.9% | 64.5% | +3.7 ± 2.1 | n/a |
| 0 | 22,416 | Grouped | 50.1% | 65.6% | +15.5 ± 2.6 | +11.8 ± 2.2 |
| 0 | 22,416 | Re-paired | 60.9% | 65.6% | +4.7 ± 2.2 | +1.0 ± 1.1 |
| 1 | 18,842 | One-shot | 60.7% | 64.6% | +3.9 ± 1.5 | n/a |
| 1 | 18,842 | Grouped | 49.7% | 66.2% | +16.5 ± 2.9 | +12.6 ± 2.3 |
| 1 | 18,842 | Re-paired | 60.7% | 66.2% | +5.5 ± 1.5 | +1.6 ± 1.2 |
| 2 | 21,221 | One-shot | 62.7% | 63.9% | +1.2 ± 1.6 | n/a |
| 2 | 21,221 | Grouped | 50.3% | 67.8% | +17.5 ± 2.6 | +16.3 ± 2.4 |
| 2 | 21,221 | Re-paired | 62.7% | 67.8% | +5.1 ± 2.1 | +3.9 ± 2.2 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 104,353 parameters.
