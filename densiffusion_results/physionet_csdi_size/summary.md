# physionet, CSDI-size model

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; 64 wide, 4 layers, 8 heads; 34,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3974 | 0.3454 | 0.411 | 0.6411 | 0.3914 |
| 0 | Grouped | 0.4121 | 0.3594 | 0.4257 | 0.6525 | 0.4077 |
| 0 | Re-paired | 0.4121 | 0.3594 | 0.4257 | 0.6525 | 0.4054 |
| 1 | One-shot | 0.3939 | 0.3419 | 0.4121 | 0.642 | 0.393 |
| 1 | Grouped | 0.411 | 0.3585 | 0.422 | 0.6496 | 0.4108 |
| 1 | Re-paired | 0.411 | 0.3585 | 0.422 | 0.6496 | 0.4087 |
| 2 | One-shot | 0.3867 | 0.3368 | 0.3927 | 0.6266 | 0.3873 |
| 2 | Grouped | 0.4074 | 0.3554 | 0.4123 | 0.6421 | 0.4065 |
| 2 | Re-paired | 0.4074 | 0.3554 | 0.4123 | 0.6421 | 0.4043 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +3.7% ± 0.4 | +4.1% ± 0.4 | +3.6% ± 0.8 | +1.8% ± 0.4 | +4.2% ± 0.6 |
| 0 | Re-paired | +3.7% ± 0.4 | +4.1% ± 0.4 | +3.6% ± 0.8 | +1.8% ± 0.4 | +3.6% ± 0.6 |
| 1 | Grouped | +4.3% ± 0.4 | +4.8% ± 0.4 | +2.4% ± 0.9 | +1.2% ± 0.5 | +4.5% ± 0.6 |
| 1 | Re-paired | +4.3% ± 0.4 | +4.8% ± 0.4 | +2.4% ± 0.9 | +1.2% ± 0.5 | +4.0% ± 0.6 |
| 2 | Grouped | +5.3% ± 0.4 | +5.5% ± 0.4 | +5.0% ± 0.9 | +2.5% ± 0.4 | +4.9% ± 0.7 |
| 2 | Re-paired | +5.3% ± 0.4 | +5.5% ± 0.4 | +5.0% ± 0.9 | +2.5% ± 0.4 | +4.4% ± 0.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.8% | 53.1% | +0.3 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 51.4% | 52.4% | +1.0 ± 0.1 | +0.8 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.8% | 52.4% | -0.4 ± 0.1 | -0.6 ± 0.1 |
| 1 | 198,779 | One-shot | 52.8% | 53.1% | +0.4 ± 0.2 | n/a |
| 1 | 198,779 | Grouped | 51.4% | 52.9% | +1.5 ± 0.2 | +1.2 ± 0.2 |
| 1 | 198,779 | Re-paired | 52.8% | 52.9% | +0.1 ± 0.2 | -0.2 ± 0.2 |
| 2 | 198,779 | One-shot | 53.0% | 53.2% | +0.1 ± 0.1 | n/a |
| 2 | 198,779 | Grouped | 51.5% | 52.8% | +1.3 ± 0.1 | +1.2 ± 0.2 |
| 2 | 198,779 | Re-paired | 53.0% | 52.8% | -0.2 ± 0.1 | -0.4 ± 0.1 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 52.4% | 52.6% | +0.2 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 50.1% | 52.1% | +2.0 ± 0.2 | +1.8 ± 0.2 |
| 0 | 93,887 | Re-paired | 52.4% | 52.1% | -0.4 ± 0.2 | -0.6 ± 0.2 |
| 1 | 94,662 | One-shot | 52.4% | 52.7% | +0.3 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 49.9% | 52.2% | +2.3 ± 0.2 | +2.0 ± 0.3 |
| 1 | 94,662 | Re-paired | 52.4% | 52.2% | -0.1 ± 0.2 | -0.5 ± 0.2 |
| 2 | 94,029 | One-shot | 52.7% | 52.8% | +0.1 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 50.1% | 52.2% | +2.1 ± 0.2 | +2.1 ± 0.3 |
| 2 | 94,029 | Re-paired | 52.7% | 52.2% | -0.5 ± 0.2 | -0.5 ± 0.2 |

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 414,065 parameters.
