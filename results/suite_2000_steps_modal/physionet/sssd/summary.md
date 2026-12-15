# physionet, sssd

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random.

Settings id `e6d0de858d0e`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.7969 | 0.7267 | 1.48 | 1.217 | 0.7275 |
| 0 | Grouped | 0.7812 | 0.7031 | 1.421 | 1.192 | 0.7036 |
| 0 | Re-paired | 0.7812 | 0.7031 | 1.421 | 1.192 | 0.7049 |
| 1 | One-shot | 0.7539 | 0.6863 | 1.36 | 1.166 | 0.6755 |
| 1 | Grouped | 0.7442 | 0.6694 | 1.32 | 1.149 | 0.6562 |
| 1 | Re-paired | 0.7442 | 0.6694 | 1.32 | 1.149 | 0.6546 |
| 2 | One-shot | 0.7863 | 0.7181 | 1.439 | 1.199 | 0.7179 |
| 2 | Grouped | 0.7741 | 0.6952 | 1.4 | 1.183 | 0.6995 |
| 2 | Re-paired | 0.7741 | 0.6952 | 1.4 | 1.183 | 0.6954 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -2.0% ± 0.4 | -3.3% ± 0.4 | -4.0% ± 1.0 | -2.0% ± 0.5 | -3.3% ± 0.7 |
| 0 | Re-paired | -2.0% ± 0.4 | -3.3% ± 0.4 | -4.0% ± 1.0 | -2.0% ± 0.5 | -3.1% ± 0.7 |
| 1 | Grouped | -1.3% ± 0.4 | -2.5% ± 0.5 | -3.0% ± 1.1 | -1.5% ± 0.5 | -2.9% ± 0.8 |
| 1 | Re-paired | -1.3% ± 0.4 | -2.5% ± 0.5 | -3.0% ± 1.1 | -1.5% ± 0.5 | -3.1% ± 0.7 |
| 2 | Grouped | -1.5% ± 0.4 | -3.2% ± 0.5 | -2.7% ± 1.1 | -1.4% ± 0.5 | -2.6% ± 0.7 |
| 2 | Re-paired | -1.5% ± 0.4 | -3.2% ± 0.5 | -2.7% ± 1.1 | -1.4% ± 0.5 | -3.1% ± 0.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.9% | 53.1% | +0.1 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 51.4% | 52.9% | +1.5 ± 0.2 | +1.3 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.9% | 52.9% | -0.0 ± 0.1 | -0.2 ± 0.2 |
| 1 | 198,779 | One-shot | 53.1% | 53.0% | -0.0 ± 0.1 | n/a |
| 1 | 198,779 | Grouped | 51.4% | 52.9% | +1.5 ± 0.2 | +1.5 ± 0.2 |
| 1 | 198,779 | Re-paired | 53.1% | 52.9% | -0.1 ± 0.2 | -0.1 ± 0.2 |
| 2 | 198,779 | One-shot | 54.0% | 53.5% | -0.5 ± 0.2 | n/a |
| 2 | 198,779 | Grouped | 51.8% | 53.3% | +1.4 ± 0.2 | +2.0 ± 0.2 |
| 2 | 198,779 | Re-paired | 54.0% | 53.3% | -0.8 ± 0.2 | -0.3 ± 0.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 52.6% | 52.7% | +0.1 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 50.0% | 52.7% | +2.7 ± 0.2 | +2.6 ± 0.3 |
| 0 | 93,887 | Re-paired | 52.6% | 52.7% | +0.1 ± 0.2 | +0.0 ± 0.2 |
| 1 | 94,662 | One-shot | 52.7% | 52.8% | +0.0 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 50.1% | 52.7% | +2.6 ± 0.2 | +2.6 ± 0.3 |
| 1 | 94,662 | Re-paired | 52.7% | 52.7% | -0.1 ± 0.2 | -0.1 ± 0.2 |
| 2 | 94,029 | One-shot | 53.8% | 53.3% | -0.5 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 49.9% | 53.2% | +3.3 ± 0.2 | +3.8 ± 0.3 |
| 2 | 94,029 | Re-paired | 53.8% | 53.2% | -0.6 ± 0.2 | -0.1 ± 0.2 |

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 88,355 parameters.
