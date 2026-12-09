# physionet, CSDI-size model, spans

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; the checkpoints of `physionet_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3974 | 0.3454 | 0.411 | 0.6411 | 0.3914 |
| 0 | Grouped | 0.398 | 0.346 | 0.4164 | 0.6453 | 0.3927 |
| 0 | Re-paired | 0.398 | 0.346 | 0.4164 | 0.6453 | 0.394 |
| 1 | One-shot | 0.3939 | 0.3419 | 0.4121 | 0.642 | 0.393 |
| 1 | Grouped | 0.3964 | 0.3437 | 0.4129 | 0.6426 | 0.3986 |
| 1 | Re-paired | 0.3964 | 0.3437 | 0.4129 | 0.6426 | 0.3999 |
| 2 | One-shot | 0.3867 | 0.3368 | 0.3927 | 0.6266 | 0.3873 |
| 2 | Grouped | 0.3882 | 0.3377 | 0.3946 | 0.6282 | 0.3881 |
| 2 | Re-paired | 0.3882 | 0.3377 | 0.3946 | 0.6282 | 0.3888 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.2% ± 0.3 | +0.2% ± 0.3 | +1.3% ± 0.9 | +0.7% ± 0.4 | +0.3% ± 0.6 |
| 0 | Re-paired | +0.2% ± 0.3 | +0.2% ± 0.3 | +1.3% ± 0.9 | +0.7% ± 0.4 | +0.7% ± 0.5 |
| 1 | Grouped | +0.6% ± 0.3 | +0.5% ± 0.3 | +0.2% ± 0.8 | +0.1% ± 0.4 | +1.4% ± 0.5 |
| 1 | Re-paired | +0.6% ± 0.3 | +0.5% ± 0.3 | +0.2% ± 0.8 | +0.1% ± 0.4 | +1.7% ± 0.5 |
| 2 | Grouped | +0.4% ± 0.3 | +0.3% ± 0.3 | +0.5% ± 0.7 | +0.2% ± 0.4 | +0.2% ± 0.6 |
| 2 | Re-paired | +0.4% ± 0.3 | +0.3% ± 0.3 | +0.5% ± 0.7 | +0.2% ± 0.4 | +0.4% ± 0.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.8% | 53.1% | +0.3 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 52.9% | 53.1% | +0.2 ± 0.1 | -0.1 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.8% | 53.1% | +0.3 ± 0.2 | -0.0 ± 0.1 |
| 1 | 198,779 | One-shot | 52.8% | 53.1% | +0.4 ± 0.2 | n/a |
| 1 | 198,779 | Grouped | 52.8% | 53.3% | +0.5 ± 0.2 | +0.2 ± 0.2 |
| 1 | 198,779 | Re-paired | 52.8% | 53.3% | +0.5 ± 0.2 | +0.2 ± 0.1 |
| 2 | 198,779 | One-shot | 53.0% | 53.2% | +0.1 ± 0.1 | n/a |
| 2 | 198,779 | Grouped | 52.9% | 53.0% | +0.1 ± 0.2 | -0.0 ± 0.2 |
| 2 | 198,779 | Re-paired | 53.0% | 53.0% | -0.1 ± 0.2 | -0.2 ± 0.1 |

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

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 414,065 parameters.
