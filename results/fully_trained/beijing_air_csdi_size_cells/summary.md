# beijing_air, CSDI-size model, cells

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; the checkpoints of `beijing_air_csdi_size`, sampled with --group-mode cells.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3086 | 31.88 | 5022 | 70.86 | 0.2625 |
| 0 | Grouped | 0.5621 | 55.55 | 8438 | 91.86 | 0.5563 |
| 0 | Re-paired | 0.5621 | 55.55 | 8438 | 91.86 | 0.546 |
| 1 | One-shot | 0.3093 | 31.79 | 4908 | 70.05 | 0.2638 |
| 1 | Grouped | 0.555 | 54.73 | 8262 | 90.9 | 0.5499 |
| 1 | Re-paired | 0.555 | 54.73 | 8262 | 90.9 | 0.5412 |
| 2 | One-shot | 0.3138 | 32.59 | 5132 | 71.64 | 0.2721 |
| 2 | Grouped | 0.5625 | 55.52 | 8424 | 91.78 | 0.5567 |
| 2 | Re-paired | 0.5625 | 55.52 | 8424 | 91.78 | 0.546 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +82.1% ± 32.5 | +74.3% ± 27.1 | +68.0% ± 69.5 | +29.6% ± 26.8 | +111.9% ± 48.7 |
| 0 | Re-paired | +82.1% ± 32.5 | +74.3% ± 27.1 | +68.0% ± 69.5 | +29.6% ± 26.8 | +108.0% ± 47.4 |
| 1 | Grouped | +79.4% ± 32.6 | +72.1% ± 27.4 | +68.4% ± 73.0 | +29.8% ± 28.1 | +108.5% ± 49.0 |
| 1 | Re-paired | +79.4% ± 32.6 | +72.1% ± 27.4 | +68.4% ± 73.0 | +29.8% ± 28.1 | +105.2% ± 47.9 |
| 2 | Grouped | +79.2% ± 32.4 | +70.4% ± 27.2 | +64.1% ± 70.9 | +28.1% ± 27.7 | +104.6% ± 46.4 |
| 2 | Re-paired | +79.2% ± 32.4 | +70.4% ± 27.2 | +64.1% ± 70.9 | +28.1% ± 27.7 | +100.7% ± 45.2 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 68.4% | 72.8% | +4.5 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 53.1% | 85.3% | +32.2 ± 1.6 | +27.7 ± 2.1 |
| 0 | 63,161 | Re-paired | 68.4% | 85.3% | +17.0 ± 2.2 | +12.5 ± 2.4 |
| 1 | 63,161 | One-shot | 66.9% | 72.1% | +5.2 ± 1.9 | n/a |
| 1 | 63,161 | Grouped | 52.5% | 85.5% | +33.0 ± 1.6 | +27.8 ± 2.1 |
| 1 | 63,161 | Re-paired | 66.9% | 85.5% | +18.6 ± 2.3 | +13.4 ± 2.4 |
| 2 | 63,161 | One-shot | 69.8% | 73.7% | +3.8 ± 2.2 | n/a |
| 2 | 63,161 | Grouped | 52.9% | 84.7% | +31.8 ± 1.6 | +27.9 ± 2.3 |
| 2 | 63,161 | Re-paired | 69.8% | 84.7% | +14.9 ± 2.4 | +11.0 ± 2.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 42,156 | One-shot | 68.5% | 72.8% | +4.3 ± 1.7 | n/a |
| 0 | 42,156 | Grouped | 50.2% | 85.4% | +35.3 ± 1.7 | +31.0 ± 2.2 |
| 0 | 42,156 | Re-paired | 68.5% | 85.4% | +16.9 ± 2.2 | +12.6 ± 2.4 |
| 1 | 42,222 | One-shot | 67.0% | 72.1% | +5.1 ± 1.9 | n/a |
| 1 | 42,222 | Grouped | 49.8% | 85.5% | +35.7 ± 1.6 | +30.6 ± 2.2 |
| 1 | 42,222 | Re-paired | 67.0% | 85.5% | +18.5 ± 2.3 | +13.4 ± 2.4 |
| 2 | 42,157 | One-shot | 69.8% | 73.5% | +3.7 ± 2.2 | n/a |
| 2 | 42,157 | Grouped | 49.9% | 84.6% | +34.7 ± 1.7 | +31.0 ± 2.3 |
| 2 | 42,157 | Re-paired | 69.8% | 84.6% | +14.8 ± 2.4 | +11.2 ± 2.3 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 413,697 parameters.
