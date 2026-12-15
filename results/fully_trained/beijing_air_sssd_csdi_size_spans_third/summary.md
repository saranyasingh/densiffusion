# beijing_air, SSSD, CSDI-size model, spans_third

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; the checkpoints of `beijing_air_sssd_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 67.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4108 | 43.68 | 7997 | 89.43 | 0.3817 |
| 0 | Grouped | 0.3852 | 41.04 | 7169 | 84.67 | 0.3538 |
| 0 | Re-paired | 0.3852 | 41.04 | 7169 | 84.67 | 0.3561 |
| 1 | One-shot | 0.4749 | 51.15 | 8506 | 92.23 | 0.4435 |
| 1 | Grouped | 0.4394 | 48.07 | 7640 | 87.41 | 0.4056 |
| 1 | Re-paired | 0.4394 | 48.07 | 7640 | 87.41 | 0.4133 |
| 2 | One-shot | 0.4299 | 45.1 | 8234 | 90.74 | 0.4042 |
| 2 | Grouped | 0.4438 | 46.26 | 8463 | 92 | 0.4189 |
| 2 | Re-paired | 0.4438 | 46.26 | 8463 | 92 | 0.424 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -6.2% ± 2.4 | -6.0% ± 2.5 | -10.4% ± 7.4 | -5.3% ± 3.9 | -7.3% ± 2.8 |
| 0 | Re-paired | -6.2% ± 2.4 | -6.0% ± 2.5 | -10.4% ± 7.4 | -5.3% ± 3.9 | -6.7% ± 2.8 |
| 1 | Grouped | -7.5% ± 3.3 | -6.0% ± 3.6 | -10.2% ± 4.3 | -5.2% ± 2.3 | -8.5% ± 3.8 |
| 1 | Re-paired | -7.5% ± 3.3 | -6.0% ± 3.6 | -10.2% ± 4.3 | -5.2% ± 2.3 | -6.8% ± 3.8 |
| 2 | Grouped | +3.2% ± 3.4 | +2.6% ± 3.1 | +2.8% ± 4.4 | +1.4% ± 2.2 | +3.7% ± 4.0 |
| 2 | Re-paired | +3.2% ± 3.4 | +2.6% ± 3.1 | +2.8% ± 4.4 | +1.4% ± 2.2 | +4.9% ± 4.0 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 70.9% | 77.5% | +6.6 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 71.6% | 76.4% | +4.8 ± 1.6 | -1.8 ± 1.4 |
| 0 | 63,161 | Re-paired | 70.9% | 76.4% | +5.5 ± 1.7 | -1.1 ± 1.1 |
| 1 | 63,161 | One-shot | 71.3% | 75.4% | +4.2 ± 1.6 | n/a |
| 1 | 63,161 | Grouped | 71.7% | 74.4% | +2.8 ± 1.4 | -1.4 ± 1.4 |
| 1 | 63,161 | Re-paired | 71.3% | 74.4% | +3.2 ± 1.7 | -1.0 ± 1.1 |
| 2 | 63,161 | One-shot | 71.8% | 80.4% | +8.6 ± 2.0 | n/a |
| 2 | 63,161 | Grouped | 71.5% | 79.3% | +7.7 ± 1.8 | -0.9 ± 1.8 |
| 2 | 63,161 | Re-paired | 71.8% | 79.3% | +7.5 ± 1.9 | -1.1 ± 1.1 |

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

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 551,180 parameters.
