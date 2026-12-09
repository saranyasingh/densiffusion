# physionet, CSDI-size model, steps_below30

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; the checkpoints of `physionet_csdi_size`, sampled with --group-mode steps, --group-below 30.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3974 | 0.3454 | 0.411 | 0.6411 | 0.3914 |
| 0 | Grouped | 0.3888 | 0.3409 | 0.3949 | 0.6284 | 0.3889 |
| 0 | Re-paired | 0.3888 | 0.3409 | 0.3949 | 0.6284 | 0.39 |
| 1 | One-shot | 0.3939 | 0.3419 | 0.4121 | 0.642 | 0.393 |
| 1 | Grouped | 0.39 | 0.3412 | 0.3949 | 0.6284 | 0.3912 |
| 1 | Re-paired | 0.39 | 0.3412 | 0.3949 | 0.6284 | 0.3914 |
| 2 | One-shot | 0.3867 | 0.3368 | 0.3927 | 0.6266 | 0.3873 |
| 2 | Grouped | 0.3894 | 0.3408 | 0.3908 | 0.6252 | 0.3924 |
| 2 | Re-paired | 0.3894 | 0.3408 | 0.3908 | 0.6252 | 0.3921 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -2.2% ± 0.4 | -1.3% ± 0.4 | -3.9% ± 0.9 | -2.0% ± 0.5 | -0.6% ± 0.6 |
| 0 | Re-paired | -2.2% ± 0.4 | -1.3% ± 0.4 | -3.9% ± 0.9 | -2.0% ± 0.5 | -0.4% ± 0.6 |
| 1 | Grouped | -1.0% ± 0.4 | -0.2% ± 0.4 | -4.2% ± 1.1 | -2.1% ± 0.5 | -0.5% ± 0.5 |
| 1 | Re-paired | -1.0% ± 0.4 | -0.2% ± 0.4 | -4.2% ± 1.1 | -2.1% ± 0.5 | -0.4% ± 0.5 |
| 2 | Grouped | +0.7% ± 0.4 | +1.2% ± 0.4 | -0.5% ± 0.8 | -0.2% ± 0.4 | +1.3% ± 0.6 |
| 2 | Re-paired | +0.7% ± 0.4 | +1.2% ± 0.4 | -0.5% ± 0.8 | -0.2% ± 0.4 | +1.2% ± 0.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.8% | 53.1% | +0.3 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 52.5% | 52.7% | +0.1 ± 0.1 | -0.1 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.8% | 52.7% | -0.1 ± 0.1 | -0.4 ± 0.2 |
| 1 | 198,779 | One-shot | 52.8% | 53.1% | +0.4 ± 0.2 | n/a |
| 1 | 198,779 | Grouped | 52.5% | 53.1% | +0.6 ± 0.2 | +0.3 ± 0.2 |
| 1 | 198,779 | Re-paired | 52.8% | 53.1% | +0.3 ± 0.2 | -0.0 ± 0.2 |
| 2 | 198,779 | One-shot | 53.0% | 53.2% | +0.1 ± 0.1 | n/a |
| 2 | 198,779 | Grouped | 52.6% | 52.8% | +0.2 ± 0.2 | +0.1 ± 0.2 |
| 2 | 198,779 | Re-paired | 53.0% | 52.8% | -0.2 ± 0.2 | -0.3 ± 0.2 |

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
