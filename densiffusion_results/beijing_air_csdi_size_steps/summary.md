# beijing_air, CSDI-size model, steps

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; the checkpoints of `beijing_air_csdi_size`, sampled with --group-mode steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3086 | 31.88 | 5022 | 70.86 | 0.2625 |
| 0 | Grouped | 0.3048 | 32.05 | 4888 | 69.91 | 0.2612 |
| 0 | Re-paired | 0.3048 | 32.05 | 4888 | 69.91 | 0.264 |
| 1 | One-shot | 0.3093 | 31.79 | 4908 | 70.05 | 0.2638 |
| 1 | Grouped | 0.3046 | 32.02 | 4789 | 69.21 | 0.264 |
| 1 | Re-paired | 0.3046 | 32.02 | 4789 | 69.21 | 0.267 |
| 2 | One-shot | 0.3138 | 32.59 | 5132 | 71.64 | 0.2721 |
| 2 | Grouped | 0.3062 | 32.26 | 5034 | 70.95 | 0.2641 |
| 2 | Re-paired | 0.3062 | 32.26 | 5034 | 70.95 | 0.2669 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.2% ± 6.1 | +0.6% ± 5.9 | -2.7% ± 13.0 | -1.3% ± 6.6 | -0.5% ± 8.2 |
| 0 | Re-paired | -1.2% ± 6.1 | +0.6% ± 5.9 | -2.7% ± 13.0 | -1.3% ± 6.6 | +0.6% ± 8.4 |
| 1 | Grouped | -1.5% ± 4.4 | +0.7% ± 4.5 | -2.4% ± 6.7 | -1.2% ± 3.4 | +0.1% ± 6.4 |
| 1 | Re-paired | -1.5% ± 4.4 | +0.7% ± 4.5 | -2.4% ± 6.7 | -1.2% ± 3.4 | +1.2% ± 6.5 |
| 2 | Grouped | -2.4% ± 5.4 | -1.0% ± 5.5 | -1.9% ± 11.1 | -1.0% ± 5.6 | -2.9% ± 7.2 |
| 2 | Re-paired | -2.4% ± 5.4 | -1.0% ± 5.5 | -1.9% ± 11.1 | -1.0% ± 5.6 | -1.9% ± 7.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 68.4% | 72.8% | +4.5 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 69.8% | 70.3% | +0.4 ± 1.1 | -4.0 ± 1.8 |
| 0 | 63,161 | Re-paired | 68.4% | 70.3% | +1.9 ± 1.4 | -2.6 ± 1.5 |
| 1 | 63,161 | One-shot | 66.9% | 72.1% | +5.2 ± 1.9 | n/a |
| 1 | 63,161 | Grouped | 68.6% | 70.9% | +2.2 ± 1.2 | -3.0 ± 1.9 |
| 1 | 63,161 | Re-paired | 66.9% | 70.9% | +4.0 ± 1.8 | -1.2 ± 1.7 |
| 2 | 63,161 | One-shot | 69.8% | 73.7% | +3.8 ± 2.2 | n/a |
| 2 | 63,161 | Grouped | 69.1% | 69.7% | +0.6 ± 1.2 | -3.2 ± 2.4 |
| 2 | 63,161 | Re-paired | 69.8% | 69.7% | -0.1 ± 1.8 | -4.0 ± 1.8 |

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
