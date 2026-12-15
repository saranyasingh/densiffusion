# physionet, CSDI-size model

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; 64 wide, 4 layers, 8 heads; 34,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4409 | 0.3882 | 0.4914 | 0.701 | 0.4302 |
| 0 | Grouped | 0.4256 | 0.3709 | 0.4684 | 0.6844 | 0.4206 |
| 0 | Re-paired | 0.4256 | 0.3709 | 0.4684 | 0.6844 | 0.4191 |
| 1 | One-shot | 0.4221 | 0.3702 | 0.4599 | 0.6781 | 0.4151 |
| 1 | Grouped | 0.4164 | 0.3626 | 0.4392 | 0.6627 | 0.413 |
| 1 | Re-paired | 0.4164 | 0.3626 | 0.4392 | 0.6627 | 0.4121 |
| 2 | One-shot | 0.417 | 0.3655 | 0.441 | 0.6641 | 0.4132 |
| 2 | Grouped | 0.4151 | 0.3617 | 0.4362 | 0.6605 | 0.408 |
| 2 | Re-paired | 0.4151 | 0.3617 | 0.4362 | 0.6605 | 0.4074 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.5% ± 0.4 | -4.5% ± 0.4 | -4.7% ± 0.9 | -2.4% ± 0.4 | -2.2% ± 0.6 |
| 0 | Re-paired | -3.5% ± 0.4 | -4.5% ± 0.4 | -4.7% ± 0.9 | -2.4% ± 0.4 | -2.6% ± 0.6 |
| 1 | Grouped | -1.4% ± 0.4 | -2.1% ± 0.4 | -4.5% ± 0.8 | -2.3% ± 0.4 | -0.5% ± 0.6 |
| 1 | Re-paired | -1.4% ± 0.4 | -2.1% ± 0.4 | -4.5% ± 0.8 | -2.3% ± 0.4 | -0.7% ± 0.6 |
| 2 | Grouped | -0.4% ± 0.4 | -1.0% ± 0.4 | -1.1% ± 0.9 | -0.5% ± 0.5 | -1.3% ± 0.6 |
| 2 | Re-paired | -0.4% ± 0.4 | -1.0% ± 0.4 | -1.1% ± 0.9 | -0.5% ± 0.5 | -1.4% ± 0.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 53.2% | 53.2% | -0.0 ± 0.2 | n/a |
| 0 | 198,779 | Grouped | 51.7% | 52.5% | +0.9 ± 0.2 | +0.9 ± 0.2 |
| 0 | 198,779 | Re-paired | 53.2% | 52.5% | -0.7 ± 0.1 | -0.6 ± 0.2 |
| 1 | 198,779 | One-shot | 53.1% | 53.3% | +0.2 ± 0.2 | n/a |
| 1 | 198,779 | Grouped | 51.7% | 53.1% | +1.4 ± 0.2 | +1.2 ± 0.2 |
| 1 | 198,779 | Re-paired | 53.1% | 53.1% | +0.0 ± 0.2 | -0.2 ± 0.2 |
| 2 | 198,779 | One-shot | 53.4% | 53.4% | -0.0 ± 0.2 | n/a |
| 2 | 198,779 | Grouped | 51.6% | 52.6% | +1.0 ± 0.1 | +1.0 ± 0.2 |
| 2 | 198,779 | Re-paired | 53.4% | 52.6% | -0.8 ± 0.1 | -0.8 ± 0.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 52.8% | 52.8% | +0.0 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 50.1% | 51.8% | +1.7 ± 0.2 | +1.6 ± 0.3 |
| 0 | 93,887 | Re-paired | 52.8% | 51.8% | -1.1 ± 0.2 | -1.1 ± 0.2 |
| 1 | 94,662 | One-shot | 52.6% | 52.6% | +0.1 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 50.1% | 52.3% | +2.2 ± 0.2 | +2.1 ± 0.3 |
| 1 | 94,662 | Re-paired | 52.6% | 52.3% | -0.3 ± 0.2 | -0.3 ± 0.2 |
| 2 | 94,029 | One-shot | 53.1% | 53.0% | -0.0 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 50.0% | 51.8% | +1.8 ± 0.2 | +1.8 ± 0.3 |
| 2 | 94,029 | Re-paired | 53.1% | 51.8% | -1.3 ± 0.2 | -1.2 ± 0.2 |

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 414,065 parameters.
