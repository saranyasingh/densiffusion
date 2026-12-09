# beijing_air, CSDI-size model, spans

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; the checkpoints of `beijing_air_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3086 | 31.88 | 5022 | 70.86 | 0.2625 |
| 0 | Grouped | 0.3002 | 30.85 | 4832 | 69.52 | 0.2521 |
| 0 | Re-paired | 0.3002 | 30.85 | 4832 | 69.52 | 0.2587 |
| 1 | One-shot | 0.3093 | 31.79 | 4908 | 70.05 | 0.2638 |
| 1 | Grouped | 0.3087 | 32.47 | 5006 | 70.75 | 0.2665 |
| 1 | Re-paired | 0.3087 | 32.47 | 5006 | 70.75 | 0.267 |
| 2 | One-shot | 0.3138 | 32.59 | 5132 | 71.64 | 0.2721 |
| 2 | Grouped | 0.3119 | 31.78 | 4995 | 70.68 | 0.2683 |
| 2 | Re-paired | 0.3119 | 31.78 | 4995 | 70.68 | 0.269 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -2.7% ± 2.8 | -3.2% ± 3.1 | -3.8% ± 3.2 | -1.9% ± 1.6 | -3.9% ± 4.0 |
| 0 | Re-paired | -2.7% ± 2.8 | -3.2% ± 3.1 | -3.8% ± 3.2 | -1.9% ± 1.6 | -1.4% ± 3.9 |
| 1 | Grouped | -0.2% ± 3.0 | +2.1% ± 3.3 | +2.0% ± 3.6 | +1.0% ± 1.8 | +1.0% ± 4.0 |
| 1 | Re-paired | -0.2% ± 3.0 | +2.1% ± 3.3 | +2.0% ± 3.6 | +1.0% ± 1.8 | +1.2% ± 4.1 |
| 2 | Grouped | -0.6% ± 2.4 | -2.5% ± 2.6 | -2.7% ± 2.5 | -1.3% ± 1.3 | -1.4% ± 3.7 |
| 2 | Re-paired | -0.6% ± 2.4 | -2.5% ± 2.6 | -2.7% ± 2.5 | -1.3% ± 1.3 | -1.1% ± 3.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 68.4% | 72.8% | +4.5 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 69.9% | 70.9% | +1.0 ± 1.7 | -3.5 ± 1.4 |
| 0 | 63,161 | Re-paired | 68.4% | 70.9% | +2.6 ± 1.7 | -1.9 ± 1.1 |
| 1 | 63,161 | One-shot | 66.9% | 72.1% | +5.2 ± 1.9 | n/a |
| 1 | 63,161 | Grouped | 69.3% | 72.7% | +3.4 ± 1.8 | -1.8 ± 1.3 |
| 1 | 63,161 | Re-paired | 66.9% | 72.7% | +5.8 ± 1.8 | +0.6 ± 1.0 |
| 2 | 63,161 | One-shot | 69.8% | 73.7% | +3.8 ± 2.2 | n/a |
| 2 | 63,161 | Grouped | 67.7% | 71.9% | +4.2 ± 1.9 | +0.3 ± 1.7 |
| 2 | 63,161 | Re-paired | 69.8% | 71.9% | +2.1 ± 2.1 | -1.7 ± 1.4 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 0 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 0 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 1 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 1 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 1 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 2 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 2 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 2 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 413,697 parameters.
