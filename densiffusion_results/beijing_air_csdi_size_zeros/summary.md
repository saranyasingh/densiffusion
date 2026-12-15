# beijing_air, CSDI-size model

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; 64 wide, 4 layers, 8 heads; 12,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.2889 | 29.99 | 4786 | 69.18 | 0.2374 |
| 0 | Grouped | 0.292 | 30.17 | 4648 | 68.18 | 0.2451 |
| 0 | Re-paired | 0.292 | 30.17 | 4648 | 68.18 | 0.2444 |
| 1 | One-shot | 0.2925 | 30.54 | 4598 | 67.81 | 0.2444 |
| 1 | Grouped | 0.3023 | 31.22 | 4936 | 70.26 | 0.2526 |
| 1 | Re-paired | 0.3023 | 31.22 | 4936 | 70.26 | 0.2543 |
| 2 | One-shot | 0.2812 | 29.22 | 4681 | 68.42 | 0.231 |
| 2 | Grouped | 0.2948 | 30.22 | 4743 | 68.87 | 0.2391 |
| 2 | Re-paired | 0.2948 | 30.22 | 4743 | 68.87 | 0.2405 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.1% ± 3.7 | +0.6% ± 3.6 | -2.9% ± 3.8 | -1.5% ± 1.9 | +3.2% ± 5.9 |
| 0 | Re-paired | +1.1% ± 3.7 | +0.6% ± 3.6 | -2.9% ± 3.8 | -1.5% ± 1.9 | +3.0% ± 5.9 |
| 1 | Grouped | +3.4% ± 3.3 | +2.2% ± 3.1 | +7.3% ± 6.9 | +3.6% ± 3.4 | +3.3% ± 5.0 |
| 1 | Re-paired | +3.4% ± 3.3 | +2.2% ± 3.1 | +7.3% ± 6.9 | +3.6% ± 3.4 | +4.0% ± 4.9 |
| 2 | Grouped | +4.8% ± 3.5 | +3.4% ± 3.3 | +1.3% ± 5.5 | +0.7% ± 2.7 | +3.5% ± 4.4 |
| 2 | Re-paired | +4.8% ± 3.5 | +3.4% ± 3.3 | +1.3% ± 5.5 | +0.7% ± 2.7 | +4.1% ± 4.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 69.0% | 70.0% | +1.0 ± 1.8 | n/a |
| 0 | 63,161 | Grouped | 68.1% | 68.3% | +0.2 ± 1.6 | -0.7 ± 1.7 |
| 0 | 63,161 | Re-paired | 69.0% | 68.3% | -0.7 ± 1.7 | -1.7 ± 1.4 |
| 1 | 63,161 | One-shot | 71.7% | 69.9% | -1.8 ± 1.6 | n/a |
| 1 | 63,161 | Grouped | 69.6% | 68.9% | -0.7 ± 1.4 | +1.1 ± 1.5 |
| 1 | 63,161 | Re-paired | 71.7% | 68.9% | -2.8 ± 1.7 | -1.0 ± 1.3 |
| 2 | 63,161 | One-shot | 70.2% | 71.5% | +1.4 ± 2.1 | n/a |
| 2 | 63,161 | Grouped | 67.0% | 68.6% | +1.6 ± 1.5 | +0.2 ± 1.8 |
| 2 | 63,161 | Re-paired | 70.2% | 68.6% | -1.6 ± 1.8 | -2.9 ± 1.3 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 69.5% | 72.8% | +3.3 ± 2.7 | n/a |
| 0 | 5,051 | Grouped | 48.0% | 62.4% | +14.4 ± 4.3 | +11.0 ± 5.4 |
| 0 | 5,051 | Re-paired | 69.5% | 62.4% | -7.1 ± 3.6 | -10.5 ± 4.8 |
| 1 | 4,896 | One-shot | 72.5% | 70.8% | -1.8 ± 2.5 | n/a |
| 1 | 4,896 | Grouped | 51.7% | 62.2% | +10.4 ± 3.8 | +12.2 ± 5.0 |
| 1 | 4,896 | Re-paired | 72.5% | 62.2% | -10.4 ± 3.4 | -8.6 ± 4.2 |
| 2 | 5,777 | One-shot | 69.2% | 69.4% | +0.2 ± 3.3 | n/a |
| 2 | 5,777 | Grouped | 48.9% | 60.1% | +11.2 ± 3.8 | +11.0 ± 5.2 |
| 2 | 5,777 | Re-paired | 69.2% | 60.1% | -9.1 ± 3.7 | -9.3 ± 4.9 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 413,697 parameters.
