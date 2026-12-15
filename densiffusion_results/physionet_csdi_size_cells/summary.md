# physionet, CSDI-size model, cells

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; the checkpoints of `physionet_csdi_size`, sampled with --group-mode cells.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3974 | 0.3454 | 0.411 | 0.6411 | 0.3914 |
| 0 | Grouped | 0.4052 | 0.3519 | 0.402 | 0.634 | 0.4118 |
| 0 | Re-paired | 0.4052 | 0.3519 | 0.402 | 0.634 | 0.4086 |
| 1 | One-shot | 0.3939 | 0.3419 | 0.4121 | 0.642 | 0.393 |
| 1 | Grouped | 0.4054 | 0.3519 | 0.4032 | 0.635 | 0.4148 |
| 1 | Re-paired | 0.4054 | 0.3519 | 0.4032 | 0.635 | 0.412 |
| 2 | One-shot | 0.3867 | 0.3368 | 0.3927 | 0.6266 | 0.3873 |
| 2 | Grouped | 0.4056 | 0.3526 | 0.4006 | 0.6329 | 0.4138 |
| 2 | Re-paired | 0.4056 | 0.3526 | 0.4006 | 0.6329 | 0.4099 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +2.0% ± 0.5 | +1.9% ± 0.5 | -2.2% ± 1.0 | -1.1% ± 0.5 | +5.2% ± 0.7 |
| 0 | Re-paired | +2.0% ± 0.5 | +1.9% ± 0.5 | -2.2% ± 1.0 | -1.1% ± 0.5 | +4.4% ± 0.7 |
| 1 | Grouped | +2.9% ± 0.5 | +2.9% ± 0.5 | -2.2% ± 1.2 | -1.1% ± 0.6 | +5.5% ± 0.7 |
| 1 | Re-paired | +2.9% ± 0.5 | +2.9% ± 0.5 | -2.2% ± 1.2 | -1.1% ± 0.6 | +4.8% ± 0.7 |
| 2 | Grouped | +4.9% ± 0.5 | +4.7% ± 0.5 | +2.0% ± 0.8 | +1.0% ± 0.4 | +6.8% ± 0.8 |
| 2 | Re-paired | +4.9% ± 0.5 | +4.7% ± 0.5 | +2.0% ± 0.8 | +1.0% ± 0.4 | +5.8% ± 0.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.8% | 53.1% | +0.3 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 50.7% | 52.7% | +2.0 ± 0.1 | +1.7 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.8% | 52.7% | -0.1 ± 0.1 | -0.3 ± 0.2 |
| 1 | 198,779 | One-shot | 52.8% | 53.1% | +0.4 ± 0.2 | n/a |
| 1 | 198,779 | Grouped | 50.9% | 53.0% | +2.0 ± 0.2 | +1.7 ± 0.2 |
| 1 | 198,779 | Re-paired | 52.8% | 53.0% | +0.2 ± 0.2 | -0.2 ± 0.2 |
| 2 | 198,779 | One-shot | 53.0% | 53.2% | +0.1 ± 0.1 | n/a |
| 2 | 198,779 | Grouped | 50.7% | 52.8% | +2.2 ± 0.1 | +2.1 ± 0.2 |
| 2 | 198,779 | Re-paired | 53.0% | 52.8% | -0.2 ± 0.1 | -0.3 ± 0.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 132,760 | One-shot | 52.8% | 53.1% | +0.2 ± 0.2 | n/a |
| 0 | 132,760 | Grouped | 50.0% | 52.7% | +2.7 ± 0.2 | +2.5 ± 0.2 |
| 0 | 132,760 | Re-paired | 52.8% | 52.7% | -0.1 ± 0.2 | -0.4 ± 0.2 |
| 1 | 132,507 | One-shot | 52.8% | 53.0% | +0.2 ± 0.2 | n/a |
| 1 | 132,507 | Grouped | 50.2% | 52.8% | +2.7 ± 0.2 | +2.4 ± 0.2 |
| 1 | 132,507 | Re-paired | 52.8% | 52.8% | +0.0 ± 0.2 | -0.2 ± 0.2 |
| 2 | 132,163 | One-shot | 53.0% | 53.0% | +0.0 ± 0.2 | n/a |
| 2 | 132,163 | Grouped | 49.9% | 52.7% | +2.8 ± 0.2 | +2.8 ± 0.2 |
| 2 | 132,163 | Re-paired | 53.0% | 52.7% | -0.4 ± 0.2 | -0.4 ± 0.2 |

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 414,065 parameters.
