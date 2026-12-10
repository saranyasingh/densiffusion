# physionet, PriSTI, CSDI-size model, spans_third

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; the checkpoints of `physionet_pristi_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 17.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.525 | 0.4594 | 0.5791 | 0.761 | 0.5441 |
| 0 | Grouped | 0.5089 | 0.4394 | 0.5409 | 0.7355 | 0.5297 |
| 0 | Re-paired | 0.5089 | 0.4394 | 0.5409 | 0.7355 | 0.5308 |
| 1 | One-shot | 0.5162 | 0.4507 | 0.5568 | 0.7462 | 0.5314 |
| 1 | Grouped | 0.5046 | 0.4344 | 0.53 | 0.728 | 0.5228 |
| 1 | Re-paired | 0.5046 | 0.4344 | 0.53 | 0.728 | 0.5217 |
| 2 | One-shot | 0.5203 | 0.4541 | 0.5662 | 0.7524 | 0.5384 |
| 2 | Grouped | 0.5055 | 0.4357 | 0.5318 | 0.7292 | 0.5236 |
| 2 | Re-paired | 0.5055 | 0.4357 | 0.5318 | 0.7292 | 0.5244 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.1% ± 0.3 | -4.4% ± 0.3 | -6.6% ± 0.7 | -3.4% ± 0.4 | -2.6% ± 0.5 |
| 0 | Re-paired | -3.1% ± 0.3 | -4.4% ± 0.3 | -6.6% ± 0.7 | -3.4% ± 0.4 | -2.4% ± 0.4 |
| 1 | Grouped | -2.3% ± 0.3 | -3.6% ± 0.3 | -4.8% ± 0.7 | -2.4% ± 0.3 | -1.6% ± 0.4 |
| 1 | Re-paired | -2.3% ± 0.3 | -3.6% ± 0.3 | -4.8% ± 0.7 | -2.4% ± 0.3 | -1.8% ± 0.4 |
| 2 | Grouped | -2.8% ± 0.3 | -4.0% ± 0.3 | -6.1% ± 0.7 | -3.1% ± 0.3 | -2.7% ± 0.4 |
| 2 | Re-paired | -2.8% ± 0.3 | -4.0% ± 0.3 | -6.1% ± 0.7 | -3.1% ± 0.3 | -2.6% ± 0.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 50.0% | 53.4% | +3.4 ± 0.2 | n/a |
| 0 | 198,779 | Grouped | 50.1% | 53.5% | +3.3 ± 0.2 | -0.1 ± 0.2 |
| 0 | 198,779 | Re-paired | 50.0% | 53.5% | +3.5 ± 0.2 | +0.1 ± 0.1 |
| 1 | 198,779 | One-shot | 50.0% | 53.2% | +3.2 ± 0.2 | n/a |
| 1 | 198,779 | Grouped | 50.0% | 53.4% | +3.4 ± 0.2 | +0.2 ± 0.2 |
| 1 | 198,779 | Re-paired | 50.0% | 53.4% | +3.4 ± 0.2 | +0.2 ± 0.1 |
| 2 | 198,779 | One-shot | 49.9% | 53.2% | +3.3 ± 0.2 | n/a |
| 2 | 198,779 | Grouped | 50.0% | 53.4% | +3.5 ± 0.2 | +0.2 ± 0.2 |
| 2 | 198,779 | Re-paired | 49.9% | 53.4% | +3.5 ± 0.2 | +0.2 ± 0.1 |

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

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 364,145 parameters.
