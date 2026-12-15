# beijing_air, CSDI-size model

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; 64 wide, 4 layers, 8 heads; 12,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3086 | 31.88 | 5022 | 70.86 | 0.2625 |
| 0 | Grouped | 0.2993 | 30.64 | 4758 | 68.98 | 0.237 |
| 0 | Re-paired | 0.2993 | 30.64 | 4758 | 68.98 | 0.2412 |
| 1 | One-shot | 0.3093 | 31.79 | 4908 | 70.05 | 0.2638 |
| 1 | Grouped | 0.3149 | 32.5 | 5199 | 72.11 | 0.2559 |
| 1 | Re-paired | 0.3149 | 32.5 | 5199 | 72.11 | 0.2559 |
| 2 | One-shot | 0.3138 | 32.59 | 5132 | 71.64 | 0.2721 |
| 2 | Grouped | 0.3146 | 32.15 | 5083 | 71.3 | 0.2527 |
| 2 | Re-paired | 0.3146 | 32.15 | 5083 | 71.3 | 0.2525 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.0% ± 2.8 | -3.9% ± 3.1 | -5.2% ± 3.6 | -2.7% ± 1.8 | -9.7% ± 5.0 |
| 0 | Re-paired | -3.0% ± 2.8 | -3.9% ± 3.1 | -5.2% ± 3.6 | -2.7% ± 1.8 | -8.1% ± 4.7 |
| 1 | Grouped | +1.8% ± 3.2 | +2.2% ± 3.2 | +5.9% ± 6.4 | +2.9% ± 3.1 | -3.0% ± 4.4 |
| 1 | Re-paired | +1.8% ± 3.2 | +2.2% ± 3.2 | +5.9% ± 6.4 | +2.9% ± 3.1 | -3.0% ± 4.5 |
| 2 | Grouped | +0.2% ± 2.3 | -1.4% ± 2.4 | -1.0% ± 3.0 | -0.5% ± 1.5 | -7.1% ± 4.0 |
| 2 | Re-paired | +0.2% ± 2.3 | -1.4% ± 2.4 | -1.0% ± 3.0 | -0.5% ± 1.5 | -7.2% ± 4.0 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 68.4% | 72.8% | +4.5 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 67.9% | 68.2% | +0.2 ± 1.5 | -4.2 ± 1.5 |
| 0 | 63,161 | Re-paired | 68.4% | 68.2% | -0.2 ± 1.6 | -4.7 ± 1.3 |
| 1 | 63,161 | One-shot | 66.9% | 72.1% | +5.2 ± 1.9 | n/a |
| 1 | 63,161 | Grouped | 67.1% | 69.9% | +2.8 ± 1.7 | -2.4 ± 1.3 |
| 1 | 63,161 | Re-paired | 66.9% | 69.9% | +3.0 ± 1.8 | -2.2 ± 1.1 |
| 2 | 63,161 | One-shot | 69.8% | 73.7% | +3.8 ± 2.2 | n/a |
| 2 | 63,161 | Grouped | 65.9% | 68.4% | +2.5 ± 1.7 | -1.3 ± 2.1 |
| 2 | 63,161 | Re-paired | 69.8% | 68.4% | -1.4 ± 2.0 | -5.2 ± 1.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 68.9% | 72.6% | +3.7 ± 3.2 | n/a |
| 0 | 5,051 | Grouped | 51.0% | 49.6% | -1.5 ± 4.7 | -5.1 ± 6.5 |
| 0 | 5,051 | Re-paired | 68.9% | 49.6% | -19.4 ± 4.2 | -23.0 ± 5.8 |
| 1 | 4,896 | One-shot | 69.3% | 72.0% | +2.7 ± 3.1 | n/a |
| 1 | 4,896 | Grouped | 48.7% | 51.1% | +2.5 ± 4.1 | -0.2 ± 5.6 |
| 1 | 4,896 | Re-paired | 69.3% | 51.1% | -18.2 ± 4.0 | -20.9 ± 5.4 |
| 2 | 5,777 | One-shot | 70.0% | 73.0% | +2.9 ± 3.2 | n/a |
| 2 | 5,777 | Grouped | 50.0% | 49.3% | -0.7 ± 3.9 | -3.6 ± 5.5 |
| 2 | 5,777 | Re-paired | 70.0% | 49.3% | -20.7 ± 4.3 | -23.7 ± 5.2 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 413,697 parameters.
