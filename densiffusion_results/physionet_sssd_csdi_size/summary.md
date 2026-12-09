# physionet, SSSD, CSDI-size model

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; 64 wide, 4 layers, 8 heads; 34,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.5898 | 0.5297 | 0.9474 | 0.9734 | 0.5375 |
| 0 | Grouped | 0.5957 | 0.5307 | 0.9242 | 0.9613 | 0.5446 |
| 0 | Re-paired | 0.5957 | 0.5307 | 0.9242 | 0.9613 | 0.5427 |
| 1 | One-shot | 0.5973 | 0.5379 | 0.9966 | 0.9983 | 0.5388 |
| 1 | Grouped | 0.6072 | 0.5433 | 0.9846 | 0.9923 | 0.546 |
| 1 | Re-paired | 0.6072 | 0.5433 | 0.9846 | 0.9923 | 0.5428 |
| 2 | One-shot | 0.5816 | 0.5238 | 0.9267 | 0.9626 | 0.5177 |
| 2 | Grouped | 0.5948 | 0.5304 | 0.9201 | 0.9592 | 0.5435 |
| 2 | Re-paired | 0.5948 | 0.5304 | 0.9201 | 0.9592 | 0.5414 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.0% ± 0.5 | +0.2% ± 0.5 | -2.5% ± 1.1 | -1.2% ± 0.6 | +1.3% ± 0.8 |
| 0 | Re-paired | +1.0% ± 0.5 | +0.2% ± 0.5 | -2.5% ± 1.1 | -1.2% ± 0.6 | +1.0% ± 0.7 |
| 1 | Grouped | +1.6% ± 0.4 | +1.0% ± 0.5 | -1.2% ± 1.1 | -0.6% ± 0.6 | +1.3% ± 0.8 |
| 1 | Re-paired | +1.6% ± 0.4 | +1.0% ± 0.5 | -1.2% ± 1.1 | -0.6% ± 0.6 | +0.7% ± 0.8 |
| 2 | Grouped | +2.3% ± 0.5 | +1.3% ± 0.5 | -0.7% ± 1.2 | -0.4% ± 0.6 | +5.0% ± 0.8 |
| 2 | Re-paired | +2.3% ± 0.5 | +1.3% ± 0.5 | -0.7% ± 1.2 | -0.4% ± 0.6 | +4.6% ± 0.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.6% | 52.9% | +0.3 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 51.4% | 52.7% | +1.3 ± 0.2 | +1.0 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.6% | 52.7% | +0.1 ± 0.2 | -0.2 ± 0.2 |
| 1 | 198,779 | One-shot | 52.5% | 53.0% | +0.5 ± 0.1 | n/a |
| 1 | 198,779 | Grouped | 51.3% | 52.6% | +1.4 ± 0.2 | +0.9 ± 0.2 |
| 1 | 198,779 | Re-paired | 52.5% | 52.6% | +0.1 ± 0.1 | -0.4 ± 0.2 |
| 2 | 198,779 | One-shot | 52.5% | 52.9% | +0.4 ± 0.2 | n/a |
| 2 | 198,779 | Grouped | 51.4% | 52.9% | +1.4 ± 0.2 | +1.0 ± 0.2 |
| 2 | 198,779 | Re-paired | 52.5% | 52.9% | +0.4 ± 0.2 | -0.0 ± 0.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 52.3% | 52.6% | +0.3 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 50.0% | 52.4% | +2.4 ± 0.2 | +2.1 ± 0.3 |
| 0 | 93,887 | Re-paired | 52.3% | 52.4% | +0.1 ± 0.2 | -0.2 ± 0.2 |
| 1 | 94,662 | One-shot | 52.4% | 52.7% | +0.3 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 50.0% | 52.3% | +2.3 ± 0.2 | +1.9 ± 0.3 |
| 1 | 94,662 | Re-paired | 52.4% | 52.3% | -0.1 ± 0.2 | -0.5 ± 0.2 |
| 2 | 94,029 | One-shot | 52.2% | 52.6% | +0.4 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 50.1% | 52.7% | +2.5 ± 0.2 | +2.1 ± 0.3 |
| 2 | 94,029 | Re-paired | 52.2% | 52.7% | +0.5 ± 0.2 | +0.1 ± 0.2 |

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 577,699 parameters.
