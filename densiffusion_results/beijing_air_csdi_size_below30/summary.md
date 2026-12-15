# beijing_air, CSDI-size model, below30

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; the checkpoints of `beijing_air_csdi_size`, sampled with --group-below 30.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3086 | 31.88 | 5022 | 70.86 | 0.2625 |
| 0 | Grouped | 0.3124 | 32.1 | 5025 | 70.89 | 0.2555 |
| 0 | Re-paired | 0.3124 | 32.1 | 5025 | 70.89 | 0.26 |
| 1 | One-shot | 0.3093 | 31.79 | 4908 | 70.05 | 0.2638 |
| 1 | Grouped | 0.3076 | 31.78 | 4992 | 70.65 | 0.2493 |
| 1 | Re-paired | 0.3076 | 31.78 | 4992 | 70.65 | 0.2481 |
| 2 | One-shot | 0.3138 | 32.59 | 5132 | 71.64 | 0.2721 |
| 2 | Grouped | 0.3168 | 32.33 | 5042 | 71.01 | 0.2586 |
| 2 | Re-paired | 0.3168 | 32.33 | 5042 | 71.01 | 0.2598 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.2% ± 2.2 | +0.7% ± 2.4 | +0.1% ± 2.2 | +0.0% ± 1.1 | -2.7% ± 3.5 |
| 0 | Re-paired | +1.2% ± 2.2 | +0.7% ± 2.4 | +0.1% ± 2.2 | +0.0% ± 1.1 | -0.9% ± 3.7 |
| 1 | Grouped | -0.6% ± 3.0 | -0.1% ± 3.3 | +1.7% ± 3.2 | +0.9% ± 1.6 | -5.5% ± 4.7 |
| 1 | Re-paired | -0.6% ± 3.0 | -0.1% ± 3.3 | +1.7% ± 3.2 | +0.9% ± 1.6 | -5.9% ± 4.6 |
| 2 | Grouped | +1.0% ± 2.6 | -0.8% ± 2.7 | -1.8% ± 2.4 | -0.9% ± 1.2 | -5.0% ± 4.1 |
| 2 | Re-paired | +1.0% ± 2.6 | -0.8% ± 2.7 | -1.8% ± 2.4 | -0.9% ± 1.2 | -4.5% ± 4.1 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 68.4% | 72.8% | +4.5 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 67.5% | 68.3% | +0.9 ± 1.5 | -3.6 ± 1.3 |
| 0 | 63,161 | Re-paired | 68.4% | 68.3% | -0.0 ± 1.7 | -4.5 ± 1.2 |
| 1 | 63,161 | One-shot | 66.9% | 72.1% | +5.2 ± 1.9 | n/a |
| 1 | 63,161 | Grouped | 65.9% | 69.7% | +3.8 ± 1.9 | -1.5 ± 1.4 |
| 1 | 63,161 | Re-paired | 66.9% | 69.7% | +2.8 ± 2.0 | -2.4 ± 1.3 |
| 2 | 63,161 | One-shot | 69.8% | 73.7% | +3.8 ± 2.2 | n/a |
| 2 | 63,161 | Grouped | 66.0% | 70.2% | +4.2 ± 1.7 | +0.3 ± 2.1 |
| 2 | 63,161 | Re-paired | 69.8% | 70.2% | +0.4 ± 2.0 | -3.5 ± 1.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 68.9% | 72.6% | +3.7 ± 3.2 | n/a |
| 0 | 5,051 | Grouped | 53.0% | 49.4% | -3.6 ± 4.7 | -7.2 ± 6.9 |
| 0 | 5,051 | Re-paired | 68.9% | 49.4% | -19.5 ± 4.3 | -23.2 ± 6.2 |
| 1 | 4,896 | One-shot | 69.3% | 72.0% | +2.7 ± 3.1 | n/a |
| 1 | 4,896 | Grouped | 50.7% | 50.4% | -0.3 ± 3.8 | -2.9 ± 5.3 |
| 1 | 4,896 | Re-paired | 69.3% | 50.4% | -18.9 ± 4.3 | -21.6 ± 5.4 |
| 2 | 5,777 | One-shot | 70.0% | 73.0% | +2.9 ± 3.2 | n/a |
| 2 | 5,777 | Grouped | 48.4% | 51.2% | +2.8 ± 4.7 | -0.1 ± 6.4 |
| 2 | 5,777 | Re-paired | 70.0% | 51.2% | -18.8 ± 5.0 | -21.8 ± 6.0 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 413,697 parameters.
