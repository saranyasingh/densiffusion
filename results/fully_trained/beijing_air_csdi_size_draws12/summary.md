# beijing_air, CSDI-size model, draws12

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; the checkpoints of `beijing_air_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.2936 | 31.41 | 4877 | 69.84 | 0.2536 |
| 0 | Grouped | 0.2798 | 29.66 | 4712 | 68.64 | 0.2294 |
| 0 | Re-paired | 0.2798 | 29.66 | 4712 | 68.64 | 0.2281 |
| 1 | One-shot | 0.2857 | 30.31 | 4699 | 68.55 | 0.2463 |
| 1 | Grouped | 0.2903 | 30.73 | 4997 | 70.69 | 0.2374 |
| 1 | Re-paired | 0.2903 | 30.73 | 4997 | 70.69 | 0.2356 |
| 2 | One-shot | 0.2914 | 30.87 | 4833 | 69.52 | 0.2562 |
| 2 | Grouped | 0.2927 | 30.91 | 4923 | 70.16 | 0.2362 |
| 2 | Re-paired | 0.2927 | 30.91 | 4923 | 70.16 | 0.2366 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -4.7% ± 2.9 | -5.6% ± 2.9 | -3.4% ± 3.7 | -1.7% ± 1.9 | -9.5% ± 4.9 |
| 0 | Re-paired | -4.7% ± 2.9 | -5.6% ± 2.9 | -3.4% ± 3.7 | -1.7% ± 1.9 | -10.1% ± 5.0 |
| 1 | Grouped | +1.6% ± 2.6 | +1.4% ± 2.4 | +6.3% ± 7.3 | +3.1% ± 3.5 | -3.6% ± 4.0 |
| 1 | Re-paired | +1.6% ± 2.6 | +1.4% ± 2.4 | +6.3% ± 7.3 | +3.1% ± 3.5 | -4.3% ± 4.2 |
| 2 | Grouped | +0.5% ± 2.7 | +0.1% ± 2.8 | +1.8% ± 4.5 | +0.9% ± 2.2 | -7.8% ± 4.5 |
| 2 | Re-paired | +0.5% ± 2.7 | +0.1% ± 2.8 | +1.8% ± 4.5 | +0.9% ± 2.2 | -7.7% ± 4.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 68.9% | 73.1% | +4.2 ± 1.5 | n/a |
| 0 | 63,161 | Grouped | 67.3% | 69.2% | +1.9 ± 1.4 | -2.4 ± 1.3 |
| 0 | 63,161 | Re-paired | 68.9% | 69.2% | +0.3 ± 1.4 | -3.9 ± 1.3 |
| 1 | 63,161 | One-shot | 67.3% | 73.3% | +6.0 ± 1.9 | n/a |
| 1 | 63,161 | Grouped | 66.6% | 70.3% | +3.7 ± 1.6 | -2.3 ± 1.3 |
| 1 | 63,161 | Re-paired | 67.3% | 70.3% | +3.0 ± 1.7 | -3.0 ± 1.2 |
| 2 | 63,161 | One-shot | 67.9% | 74.9% | +7.0 ± 1.8 | n/a |
| 2 | 63,161 | Grouped | 66.7% | 68.9% | +2.1 ± 1.8 | -4.8 ± 1.8 |
| 2 | 63,161 | Re-paired | 67.9% | 68.9% | +0.9 ± 1.8 | -6.0 ± 1.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 69.2% | 75.4% | +6.3 ± 2.6 | n/a |
| 0 | 5,051 | Grouped | 49.4% | 53.7% | +4.3 ± 3.8 | -2.0 ± 5.4 |
| 0 | 5,051 | Re-paired | 69.2% | 53.7% | -15.5 ± 3.5 | -21.7 ± 5.0 |
| 1 | 4,896 | One-shot | 68.6% | 72.3% | +3.7 ± 3.2 | n/a |
| 1 | 4,896 | Grouped | 49.5% | 50.4% | +0.8 ± 4.5 | -2.8 ± 6.5 |
| 1 | 4,896 | Re-paired | 68.6% | 50.4% | -18.2 ± 3.9 | -21.9 ± 5.8 |
| 2 | 5,777 | One-shot | 70.9% | 75.1% | +4.2 ± 3.2 | n/a |
| 2 | 5,777 | Grouped | 49.8% | 50.4% | +0.6 ± 4.1 | -3.6 ± 6.8 |
| 2 | 5,777 | Re-paired | 70.9% | 50.4% | -20.6 ± 4.2 | -24.7 ± 6.8 |

Scored: 72 windows, 12,171 cells, 12 draws per window. Model: 413,697 parameters.
