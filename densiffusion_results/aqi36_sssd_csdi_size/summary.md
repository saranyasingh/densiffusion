# aqi36, SSSD, CSDI-size model

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; 64 wide, 4 layers, 8 heads; 70,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1891 | 15.22 | 996.6 | 31.57 | 0.1201 |
| 0 | Grouped | 0.2048 | 16.36 | 1082 | 32.89 | 0.1334 |
| 0 | Re-paired | 0.2048 | 16.36 | 1082 | 32.89 | 0.1335 |
| 1 | One-shot | 0.1828 | 14.75 | 993.1 | 31.51 | 0.1134 |
| 1 | Grouped | 0.2077 | 16.57 | 1155 | 33.98 | 0.1354 |
| 1 | Re-paired | 0.2077 | 16.57 | 1155 | 33.98 | 0.1357 |
| 2 | One-shot | 0.1903 | 15.29 | 1130 | 33.62 | 0.1217 |
| 2 | Grouped | 0.2112 | 16.74 | 1279 | 35.76 | 0.1399 |
| 2 | Re-paired | 0.2112 | 16.74 | 1279 | 35.76 | 0.1406 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +8.3% ± 5.3 | +7.5% ± 4.5 | +8.5% ± 11.6 | +4.2% ± 5.6 | +11.1% ± 9.1 |
| 0 | Re-paired | +8.3% ± 5.3 | +7.5% ± 4.5 | +8.5% ± 11.6 | +4.2% ± 5.6 | +11.2% ± 8.7 |
| 1 | Grouped | +13.6% ± 2.8 | +12.3% ± 2.6 | +16.3% ± 3.2 | +7.8% ± 1.5 | +19.4% ± 6.4 |
| 1 | Re-paired | +13.6% ± 2.8 | +12.3% ± 2.6 | +16.3% ± 3.2 | +7.8% ± 1.5 | +19.7% ± 6.1 |
| 2 | Grouped | +11.0% ± 5.4 | +9.5% ± 5.2 | +13.2% ± 9.8 | +6.4% ± 4.6 | +15.0% ± 8.9 |
| 2 | Re-paired | +11.0% ± 5.4 | +9.5% ± 5.2 | +13.2% ± 9.8 | +6.4% ± 4.6 | +15.6% ± 9.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 56.8% | 57.9% | +1.1 ± 1.5 | n/a |
| 0 | 237,166 | Grouped | 54.7% | 59.6% | +4.8 ± 1.6 | +3.7 ± 1.0 |
| 0 | 237,166 | Re-paired | 56.8% | 59.6% | +2.8 ± 1.5 | +1.6 ± 0.6 |
| 1 | 237,166 | One-shot | 56.9% | 58.2% | +1.3 ± 1.5 | n/a |
| 1 | 237,166 | Grouped | 55.3% | 59.4% | +4.1 ± 1.4 | +2.8 ± 0.7 |
| 1 | 237,166 | Re-paired | 56.9% | 59.4% | +2.5 ± 1.5 | +1.2 ± 0.5 |
| 2 | 237,166 | One-shot | 55.7% | 57.6% | +1.9 ± 1.5 | n/a |
| 2 | 237,166 | Grouped | 55.4% | 59.6% | +4.2 ± 1.9 | +2.3 ± 1.0 |
| 2 | 237,166 | Re-paired | 55.7% | 59.6% | +3.8 ± 1.5 | +1.9 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 56.0% | 55.2% | -0.8 ± 1.6 | n/a |
| 0 | 22,416 | Grouped | 50.5% | 61.4% | +10.9 ± 2.1 | +11.6 ± 2.4 |
| 0 | 22,416 | Re-paired | 56.0% | 61.4% | +5.4 ± 1.4 | +6.1 ± 1.6 |
| 1 | 18,842 | One-shot | 55.6% | 54.7% | -0.9 ± 1.1 | n/a |
| 1 | 18,842 | Grouped | 50.4% | 58.8% | +8.4 ± 2.1 | +9.3 ± 1.6 |
| 1 | 18,842 | Re-paired | 55.6% | 58.8% | +3.2 ± 1.4 | +4.1 ± 1.0 |
| 2 | 21,221 | One-shot | 54.8% | 56.4% | +1.6 ± 1.5 | n/a |
| 2 | 21,221 | Grouped | 50.4% | 59.0% | +8.5 ± 2.3 | +7.0 ± 1.5 |
| 2 | 21,221 | Re-paired | 54.8% | 59.0% | +4.2 ± 2.1 | +2.6 ± 1.5 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 578,852 parameters.
