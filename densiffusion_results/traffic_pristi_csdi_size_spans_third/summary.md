# traffic, PriSTI, CSDI-size model, spans_third

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; the checkpoints of `traffic_pristi_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 17.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.2506 | 0.025 | 0.00333 | 0.05771 | 0.1561 |
| 0 | Grouped | 0.2399 | 0.02374 | 0.003226 | 0.0568 | 0.1457 |
| 0 | Re-paired | 0.2399 | 0.02374 | 0.003226 | 0.0568 | 0.1451 |
| 1 | One-shot | 0.253 | 0.02528 | 0.003582 | 0.05985 | 0.1477 |
| 1 | Grouped | 0.2433 | 0.02395 | 0.003465 | 0.05886 | 0.1454 |
| 1 | Re-paired | 0.2433 | 0.02395 | 0.003465 | 0.05886 | 0.1458 |
| 2 | One-shot | 0.2615 | 0.02648 | 0.003739 | 0.06115 | 0.1536 |
| 2 | Grouped | 0.2537 | 0.02535 | 0.003628 | 0.06024 | 0.1538 |
| 2 | Re-paired | 0.2537 | 0.02535 | 0.003628 | 0.06024 | 0.1535 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -4.3% ± 1.8 | -5.1% ± 1.8 | -3.1% ± 6.1 | -1.6% ± 3.1 | -6.7% ± 3.0 |
| 0 | Re-paired | -4.3% ± 1.8 | -5.1% ± 1.8 | -3.1% ± 6.1 | -1.6% ± 3.1 | -7.1% ± 3.1 |
| 1 | Grouped | -3.8% ± 1.4 | -5.2% ± 1.4 | -3.3% ± 3.3 | -1.7% ± 1.7 | -1.5% ± 2.6 |
| 1 | Re-paired | -3.8% ± 1.4 | -5.2% ± 1.4 | -3.3% ± 3.3 | -1.7% ± 1.7 | -1.3% ± 2.5 |
| 2 | Grouped | -3.0% ± 1.8 | -4.3% ± 1.8 | -3.0% ± 7.1 | -1.5% ± 3.6 | +0.2% ± 3.5 |
| 2 | Re-paired | -3.0% ± 1.8 | -4.3% ± 1.8 | -3.0% ± 7.1 | -1.5% ± 3.6 | -0.1% ± 3.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 50.1% | 55.7% | +5.6 ± 0.7 | n/a |
| 0 | 33,496 | Grouped | 50.3% | 55.3% | +5.1 ± 0.7 | -0.5 ± 0.6 |
| 0 | 33,496 | Re-paired | 50.1% | 55.3% | +5.2 ± 0.6 | -0.4 ± 0.5 |
| 1 | 33,496 | One-shot | 50.2% | 55.4% | +5.2 ± 0.7 | n/a |
| 1 | 33,496 | Grouped | 50.3% | 56.2% | +5.9 ± 0.7 | +0.7 ± 0.6 |
| 1 | 33,496 | Re-paired | 50.2% | 56.2% | +6.0 ± 0.7 | +0.8 ± 0.5 |
| 2 | 33,496 | One-shot | 50.3% | 54.2% | +4.0 ± 0.7 | n/a |
| 2 | 33,496 | Grouped | 50.3% | 54.7% | +4.4 ± 0.7 | +0.5 ± 0.6 |
| 2 | 33,496 | Re-paired | 50.3% | 54.7% | +4.4 ± 0.7 | +0.5 ± 0.5 |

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

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 363,713 parameters.
