# beijing_air, CSDI-size model

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; 64 wide, 4 layers, 8 heads; 2,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3792 | 40.08 | 7236 | 85.06 | 0.3416 |
| 0 | Grouped | 0.3463 | 36.27 | 5695 | 75.46 | 0.2912 |
| 0 | Re-paired | 0.3463 | 36.27 | 5695 | 75.46 | 0.2948 |
| 1 | One-shot | 0.499 | 53.92 | 9274 | 96.3 | 0.4718 |
| 1 | Grouped | 0.4096 | 43.77 | 6737 | 82.08 | 0.3541 |
| 1 | Re-paired | 0.4096 | 43.77 | 6737 | 82.08 | 0.3561 |
| 2 | One-shot | 0.5604 | 61.27 | 1.367e+04 | 116.9 | 0.5387 |
| 2 | Grouped | 0.4401 | 47.42 | 7943 | 89.13 | 0.3866 |
| 2 | Re-paired | 0.4401 | 47.42 | 7943 | 89.13 | 0.3878 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -8.7% ± 4.4 | -9.5% ± 4.8 | -21.3% ± 13.2 | -11.3% ± 7.4 | -14.8% ± 6.5 |
| 0 | Re-paired | -8.7% ± 4.4 | -9.5% ± 4.8 | -21.3% ± 13.2 | -11.3% ± 7.4 | -13.7% ± 6.2 |
| 1 | Grouped | -17.9% ± 4.8 | -18.8% ± 4.5 | -27.4% ± 11.0 | -14.8% ± 6.5 | -24.9% ± 6.3 |
| 1 | Re-paired | -17.9% ± 4.8 | -18.8% ± 4.5 | -27.4% ± 11.0 | -14.8% ± 6.5 | -24.5% ± 6.3 |
| 2 | Grouped | -21.5% ± 5.9 | -22.6% ± 5.8 | -41.9% ± 16.1 | -23.8% ± 10.6 | -28.2% ± 8.0 |
| 2 | Re-paired | -21.5% ± 5.9 | -22.6% ± 5.8 | -41.9% ± 16.1 | -23.8% ± 10.6 | -28.0% ± 7.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 71.6% | 76.3% | +4.7 ± 1.9 | n/a |
| 0 | 63,161 | Grouped | 69.2% | 71.6% | +2.4 ± 1.5 | -2.2 ± 1.5 |
| 0 | 63,161 | Re-paired | 71.6% | 71.6% | +0.0 ± 1.7 | -4.7 ± 1.3 |
| 1 | 63,161 | One-shot | 75.6% | 83.4% | +7.8 ± 1.8 | n/a |
| 1 | 63,161 | Grouped | 76.1% | 77.8% | +1.7 ± 1.4 | -6.1 ± 1.5 |
| 1 | 63,161 | Re-paired | 75.6% | 77.8% | +2.2 ± 1.7 | -5.6 ± 1.4 |
| 2 | 63,161 | One-shot | 74.7% | 86.2% | +11.5 ± 2.2 | n/a |
| 2 | 63,161 | Grouped | 73.9% | 78.5% | +4.6 ± 1.8 | -6.9 ± 2.0 |
| 2 | 63,161 | Re-paired | 74.7% | 78.5% | +3.8 ± 1.9 | -7.6 ± 1.5 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 72.7% | 77.1% | +4.3 ± 3.2 | n/a |
| 0 | 5,051 | Grouped | 50.2% | 58.6% | +8.5 ± 3.9 | +4.1 ± 6.2 |
| 0 | 5,051 | Re-paired | 72.7% | 58.6% | -14.1 ± 3.4 | -18.4 ± 5.4 |
| 1 | 4,896 | One-shot | 77.5% | 82.6% | +5.1 ± 2.9 | n/a |
| 1 | 4,896 | Grouped | 48.0% | 61.7% | +13.7 ± 4.1 | +8.6 ± 6.2 |
| 1 | 4,896 | Re-paired | 77.5% | 61.7% | -15.8 ± 3.6 | -20.9 ± 5.4 |
| 2 | 5,777 | One-shot | 77.6% | 86.6% | +9.0 ± 3.1 | n/a |
| 2 | 5,777 | Grouped | 51.2% | 60.1% | +8.9 ± 3.7 | -0.1 ± 6.3 |
| 2 | 5,777 | Re-paired | 77.6% | 60.1% | -17.5 ± 2.9 | -26.6 ± 4.8 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 413,697 parameters.
