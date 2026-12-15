# aqi36, SSSD, CSDI-size model

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; 64 wide, 4 layers, 8 heads; 70,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1943 | 15.61 | 1084 | 32.92 | 0.124 |
| 0 | Grouped | 0.2096 | 16.72 | 1172 | 34.23 | 0.1362 |
| 0 | Re-paired | 0.2096 | 16.72 | 1172 | 34.23 | 0.136 |
| 1 | One-shot | 0.1796 | 14.56 | 943.6 | 30.72 | 0.1101 |
| 1 | Grouped | 0.2042 | 16.36 | 1064 | 32.61 | 0.1318 |
| 1 | Re-paired | 0.2042 | 16.36 | 1064 | 32.61 | 0.1328 |
| 2 | One-shot | 0.1903 | 15.27 | 1153 | 33.95 | 0.1216 |
| 2 | Grouped | 0.2095 | 16.56 | 1269 | 35.63 | 0.1378 |
| 2 | Re-paired | 0.2095 | 16.56 | 1269 | 35.63 | 0.1377 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +7.9% ± 5.2 | +7.1% ± 4.5 | +8.1% ± 9.7 | +4.0% ± 4.7 | +9.8% ± 8.7 |
| 0 | Re-paired | +7.9% ± 5.2 | +7.1% ± 4.5 | +8.1% ± 9.7 | +4.0% ± 4.7 | +9.7% ± 8.5 |
| 1 | Grouped | +13.7% ± 3.9 | +12.4% ± 3.7 | +12.7% ± 6.5 | +6.2% ± 3.0 | +19.7% ± 8.3 |
| 1 | Re-paired | +13.7% ± 3.9 | +12.4% ± 3.7 | +12.7% ± 6.5 | +6.2% ± 3.0 | +20.6% ± 8.2 |
| 2 | Grouped | +10.1% ± 4.6 | +8.4% ± 4.5 | +10.1% ± 7.0 | +4.9% ± 3.3 | +13.4% ± 7.6 |
| 2 | Re-paired | +10.1% ± 4.6 | +8.4% ± 4.5 | +10.1% ± 7.0 | +4.9% ± 3.3 | +13.3% ± 7.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 56.8% | 57.7% | +0.9 ± 1.5 | n/a |
| 0 | 237,166 | Grouped | 54.8% | 58.9% | +4.2 ± 1.8 | +3.3 ± 1.0 |
| 0 | 237,166 | Re-paired | 56.8% | 58.9% | +2.2 ± 1.5 | +1.3 ± 0.7 |
| 1 | 237,166 | One-shot | 57.2% | 57.9% | +0.7 ± 1.8 | n/a |
| 1 | 237,166 | Grouped | 55.2% | 59.3% | +4.1 ± 1.6 | +3.4 ± 0.9 |
| 1 | 237,166 | Re-paired | 57.2% | 59.3% | +2.2 ± 1.8 | +1.5 ± 0.5 |
| 2 | 237,166 | One-shot | 55.8% | 57.6% | +1.7 ± 1.6 | n/a |
| 2 | 237,166 | Grouped | 55.6% | 59.4% | +3.8 ± 1.9 | +2.1 ± 1.1 |
| 2 | 237,166 | Re-paired | 55.8% | 59.4% | +3.6 ± 1.5 | +1.8 ± 0.8 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 55.5% | 55.9% | +0.4 ± 1.5 | n/a |
| 0 | 22,416 | Grouped | 50.5% | 58.3% | +7.8 ± 2.0 | +7.4 ± 1.9 |
| 0 | 22,416 | Re-paired | 55.5% | 58.3% | +2.7 ± 1.6 | +2.3 ± 1.2 |
| 1 | 18,842 | One-shot | 56.2% | 54.2% | -2.0 ± 1.5 | n/a |
| 1 | 18,842 | Grouped | 50.5% | 58.4% | +7.9 ± 1.9 | +9.9 ± 1.7 |
| 1 | 18,842 | Re-paired | 56.2% | 58.4% | +2.2 ± 1.4 | +4.2 ± 1.0 |
| 2 | 21,221 | One-shot | 54.6% | 55.9% | +1.4 ± 1.5 | n/a |
| 2 | 21,221 | Grouped | 50.7% | 59.6% | +8.9 ± 2.4 | +7.6 ± 1.6 |
| 2 | 21,221 | Re-paired | 54.6% | 59.6% | +5.1 ± 1.9 | +3.7 ± 1.3 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 578,852 parameters.
