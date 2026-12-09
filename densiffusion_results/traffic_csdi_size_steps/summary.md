# traffic, CSDI-size model, steps

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; the checkpoints of `traffic_csdi_size`, sampled with --group-mode steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3925 | 0.03849 | 0.005303 | 0.07282 | 0.3503 |
| 0 | Grouped | 0.398 | 0.03882 | 0.006076 | 0.07795 | 0.3639 |
| 0 | Re-paired | 0.398 | 0.03882 | 0.006076 | 0.07795 | 0.3663 |
| 1 | One-shot | 0.3414 | 0.03384 | 0.004747 | 0.0689 | 0.2869 |
| 1 | Grouped | 0.3413 | 0.03321 | 0.005156 | 0.0718 | 0.3018 |
| 1 | Re-paired | 0.3413 | 0.03321 | 0.005156 | 0.0718 | 0.3026 |
| 2 | One-shot | 0.3291 | 0.03331 | 0.004767 | 0.06904 | 0.2775 |
| 2 | Grouped | 0.3615 | 0.03527 | 0.005434 | 0.07372 | 0.3239 |
| 2 | Re-paired | 0.3615 | 0.03527 | 0.005434 | 0.07372 | 0.3269 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.4% ± 3.8 | +0.8% ± 3.3 | +14.6% ± 9.5 | +7.0% ± 4.5 | +3.9% ± 4.6 |
| 0 | Re-paired | +1.4% ± 3.8 | +0.8% ± 3.3 | +14.6% ± 9.5 | +7.0% ± 4.5 | +4.6% ± 4.6 |
| 1 | Grouped | -0.0% ± 3.1 | -1.9% ± 3.1 | +8.6% ± 5.7 | +4.2% ± 2.8 | +5.2% ± 4.2 |
| 1 | Re-paired | -0.0% ± 3.1 | -1.9% ± 3.1 | +8.6% ± 5.7 | +4.2% ± 2.8 | +5.5% ± 4.2 |
| 2 | Grouped | +9.8% ± 3.2 | +5.9% ± 2.8 | +14.0% ± 6.2 | +6.8% ± 2.9 | +16.7% ± 4.6 |
| 2 | Re-paired | +9.8% ± 3.2 | +5.9% ± 2.8 | +14.0% ± 6.2 | +6.8% ± 2.9 | +17.8% ± 4.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 75.2% | 78.5% | +3.3 ± 1.2 | n/a |
| 0 | 33,496 | Grouped | 81.2% | 82.0% | +0.7 ± 1.0 | -2.6 ± 1.3 |
| 0 | 33,496 | Re-paired | 75.2% | 82.0% | +6.8 ± 1.2 | +3.4 ± 1.2 |
| 1 | 33,496 | One-shot | 76.0% | 74.6% | -1.5 ± 1.1 | n/a |
| 1 | 33,496 | Grouped | 79.3% | 76.8% | -2.5 ± 1.0 | -1.0 ± 1.3 |
| 1 | 33,496 | Re-paired | 76.0% | 76.8% | +0.8 ± 1.1 | +2.2 ± 1.1 |
| 2 | 33,496 | One-shot | 75.7% | 75.1% | -0.6 ± 1.0 | n/a |
| 2 | 33,496 | Grouped | 80.9% | 80.9% | -0.1 ± 0.9 | +0.6 ± 1.3 |
| 2 | 33,496 | Re-paired | 75.7% | 80.9% | +5.1 ± 1.0 | +5.8 ± 1.0 |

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

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 413,633 parameters.
