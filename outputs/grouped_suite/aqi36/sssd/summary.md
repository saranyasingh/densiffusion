# aqi36, sssd

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows.

Settings id `b8d74bd01b25`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 1.111 | 100.4 | 1.785e+04 | 133.6 | 0.5716 |
| 0 | Grouped | 1.055 | 95.31 | 1.654e+04 | 128.6 | 0.5701 |
| 0 | Re-paired | 1.055 | 95.31 | 1.654e+04 | 128.6 | 0.5757 |
| 1 | One-shot | 1.092 | 98.07 | 1.717e+04 | 131 | 0.5812 |
| 1 | Grouped | 1.057 | 95.19 | 1.663e+04 | 129 | 0.5771 |
| 1 | Re-paired | 1.057 | 95.19 | 1.663e+04 | 129 | 0.5815 |
| 2 | One-shot | 1.143 | 102.6 | 1.882e+04 | 137.2 | 0.5878 |
| 2 | Grouped | 1.096 | 98.49 | 1.746e+04 | 132.1 | 0.5822 |
| 2 | Re-paired | 1.096 | 98.49 | 1.746e+04 | 132.1 | 0.5915 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.0% ± 1.0 | -5.1% ± 1.1 | -7.3% ± 2.2 | -3.7% ± 1.2 | -0.3% ± 2.9 |
| 0 | Re-paired | -5.0% ± 1.0 | -5.1% ± 1.1 | -7.3% ± 2.2 | -3.7% ± 1.2 | +0.7% ± 3.0 |
| 1 | Grouped | -3.2% ± 1.0 | -2.9% ± 1.1 | -3.2% ± 2.1 | -1.6% ± 1.0 | -0.7% ± 2.4 |
| 1 | Re-paired | -3.2% ± 1.0 | -2.9% ± 1.1 | -3.2% ± 2.1 | -1.6% ± 1.0 | +0.0% ± 2.4 |
| 2 | Grouped | -4.1% ± 1.2 | -4.0% ± 1.3 | -7.2% ± 2.4 | -3.7% ± 1.2 | -1.0% ± 2.9 |
| 2 | Re-paired | -4.1% ± 1.2 | -4.0% ± 1.3 | -7.2% ± 2.4 | -3.7% ± 1.2 | +0.6% ± 2.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 51.3% | 56.7% | +5.3 ± 1.0 | n/a |
| 0 | 237,166 | Grouped | 51.3% | 57.8% | +6.4 ± 1.1 | +1.1 ± 0.6 |
| 0 | 237,166 | Re-paired | 51.3% | 57.8% | +6.5 ± 1.1 | +1.1 ± 0.6 |
| 1 | 237,166 | One-shot | 51.5% | 57.3% | +5.8 ± 1.0 | n/a |
| 1 | 237,166 | Grouped | 51.4% | 58.3% | +6.9 ± 1.2 | +1.1 ± 0.4 |
| 1 | 237,166 | Re-paired | 51.5% | 58.3% | +6.8 ± 1.2 | +1.0 ± 0.4 |
| 2 | 237,166 | One-shot | 51.1% | 56.5% | +5.4 ± 1.1 | n/a |
| 2 | 237,166 | Grouped | 51.1% | 57.5% | +6.4 ± 1.0 | +1.0 ± 0.4 |
| 2 | 237,166 | Re-paired | 51.1% | 57.5% | +6.4 ± 1.0 | +1.0 ± 0.4 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 50.7% | 54.9% | +4.2 ± 1.0 | n/a |
| 0 | 22,416 | Grouped | 50.0% | 60.5% | +10.6 ± 1.3 | +6.4 ± 1.2 |
| 0 | 22,416 | Re-paired | 50.7% | 60.5% | +9.8 ± 1.3 | +5.6 ± 1.1 |
| 1 | 18,842 | One-shot | 51.3% | 56.0% | +4.8 ± 1.2 | n/a |
| 1 | 18,842 | Grouped | 49.6% | 60.4% | +10.8 ± 1.6 | +6.0 ± 1.2 |
| 1 | 18,842 | Re-paired | 51.3% | 60.4% | +9.1 ± 1.5 | +4.3 ± 1.0 |
| 2 | 21,221 | One-shot | 50.6% | 56.2% | +5.7 ± 1.6 | n/a |
| 2 | 21,221 | Grouped | 49.8% | 59.6% | +9.7 ± 1.8 | +4.1 ± 1.4 |
| 2 | 21,221 | Re-paired | 50.6% | 59.6% | +9.0 ± 1.7 | +3.4 ± 1.2 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 88,676 parameters.
