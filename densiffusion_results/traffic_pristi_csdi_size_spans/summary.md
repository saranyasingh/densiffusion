# traffic, PriSTI, CSDI-size model, spans

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; the checkpoints of `traffic_pristi_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.2506 | 0.025 | 0.00333 | 0.05771 | 0.1561 |
| 0 | Grouped | 0.2445 | 0.02449 | 0.003467 | 0.05888 | 0.149 |
| 0 | Re-paired | 0.2445 | 0.02449 | 0.003467 | 0.05888 | 0.1501 |
| 1 | One-shot | 0.253 | 0.02528 | 0.003582 | 0.05985 | 0.1477 |
| 1 | Grouped | 0.2457 | 0.02456 | 0.0036 | 0.06 | 0.1486 |
| 1 | Re-paired | 0.2457 | 0.02456 | 0.0036 | 0.06 | 0.1479 |
| 2 | One-shot | 0.2615 | 0.02648 | 0.003739 | 0.06115 | 0.1536 |
| 2 | Grouped | 0.2537 | 0.02545 | 0.003568 | 0.05973 | 0.1539 |
| 2 | Re-paired | 0.2537 | 0.02545 | 0.003568 | 0.05973 | 0.1551 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -2.4% ± 1.7 | -2.0% ± 1.8 | +4.1% ± 5.0 | +2.0% ± 2.5 | -4.6% ± 2.8 |
| 0 | Re-paired | -2.4% ± 1.7 | -2.0% ± 1.8 | +4.1% ± 5.0 | +2.0% ± 2.5 | -3.9% ± 2.9 |
| 1 | Grouped | -2.9% ± 1.6 | -2.8% ± 1.6 | +0.5% ± 3.4 | +0.3% ± 1.7 | +0.6% ± 3.0 |
| 1 | Re-paired | -2.9% ± 1.6 | -2.8% ± 1.6 | +0.5% ± 3.4 | +0.3% ± 1.7 | +0.1% ± 3.0 |
| 2 | Grouped | -3.0% ± 1.7 | -3.9% ± 1.7 | -4.6% ± 6.3 | -2.3% ± 3.2 | +0.2% ± 3.7 |
| 2 | Re-paired | -3.0% ± 1.7 | -3.9% ± 1.7 | -4.6% ± 6.3 | -2.3% ± 3.2 | +1.0% ± 3.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 50.1% | 55.7% | +5.6 ± 0.7 | n/a |
| 0 | 33,496 | Grouped | 49.8% | 54.9% | +5.1 ± 0.7 | -0.4 ± 0.6 |
| 0 | 33,496 | Re-paired | 50.1% | 54.9% | +4.8 ± 0.7 | -0.8 ± 0.5 |
| 1 | 33,496 | One-shot | 50.2% | 55.4% | +5.2 ± 0.7 | n/a |
| 1 | 33,496 | Grouped | 49.8% | 55.3% | +5.5 ± 0.7 | +0.3 ± 0.6 |
| 1 | 33,496 | Re-paired | 50.2% | 55.3% | +5.1 ± 0.7 | -0.1 ± 0.5 |
| 2 | 33,496 | One-shot | 50.3% | 54.2% | +4.0 ± 0.7 | n/a |
| 2 | 33,496 | Grouped | 49.9% | 55.0% | +5.2 ± 0.7 | +1.2 ± 0.6 |
| 2 | 33,496 | Re-paired | 50.3% | 55.0% | +4.8 ± 0.7 | +0.8 ± 0.5 |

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
