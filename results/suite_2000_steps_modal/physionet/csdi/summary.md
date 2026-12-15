# physionet, csdi

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random.

Settings id `e03679ef2bab`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.5318 | 0.4569 | 0.661 | 0.813 | 0.5212 |
| 0 | Grouped | 0.5357 | 0.4666 | 0.6554 | 0.8096 | 0.5232 |
| 0 | Re-paired | 0.5357 | 0.4666 | 0.6554 | 0.8096 | 0.5222 |
| 1 | One-shot | 0.5511 | 0.4708 | 0.6337 | 0.7961 | 0.5466 |
| 1 | Grouped | 0.5508 | 0.4784 | 0.7145 | 0.8453 | 0.5403 |
| 1 | Re-paired | 0.5508 | 0.4784 | 0.7145 | 0.8453 | 0.54 |
| 2 | One-shot | 0.542 | 0.4726 | 0.5878 | 0.7667 | 0.525 |
| 2 | Grouped | 0.5434 | 0.4736 | 0.6245 | 0.7903 | 0.5268 |
| 2 | Re-paired | 0.5434 | 0.4736 | 0.6245 | 0.7903 | 0.5262 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.7% ± 0.4 | +2.1% ± 0.5 | -0.8% ± 8.6 | -0.4% ± 4.3 | +0.4% ± 0.7 |
| 0 | Re-paired | +0.7% ± 0.4 | +2.1% ± 0.5 | -0.8% ± 8.6 | -0.4% ± 4.3 | +0.2% ± 0.7 |
| 1 | Grouped | -0.1% ± 0.3 | +1.6% ± 0.4 | +12.7% ± 17.6 | +6.2% ± 8.3 | -1.2% ± 0.6 |
| 1 | Re-paired | -0.1% ± 0.3 | +1.6% ± 0.4 | +12.7% ± 17.6 | +6.2% ± 8.3 | -1.2% ± 0.6 |
| 2 | Grouped | +0.3% ± 0.4 | +0.2% ± 0.4 | +6.2% ± 5.1 | +3.1% ± 2.5 | +0.3% ± 0.7 |
| 2 | Re-paired | +0.3% ± 0.4 | +0.2% ± 0.4 | +6.2% ± 5.1 | +3.1% ± 2.5 | +0.2% ± 0.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.1% | 53.5% | +1.4 ± 0.2 | n/a |
| 0 | 198,779 | Grouped | 51.1% | 52.9% | +1.8 ± 0.2 | +0.4 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.1% | 52.9% | +0.9 ± 0.1 | -0.6 ± 0.1 |
| 1 | 198,779 | One-shot | 51.4% | 53.5% | +2.1 ± 0.2 | n/a |
| 1 | 198,779 | Grouped | 50.9% | 53.0% | +2.2 ± 0.2 | +0.1 ± 0.2 |
| 1 | 198,779 | Re-paired | 51.4% | 53.0% | +1.6 ± 0.2 | -0.5 ± 0.2 |
| 2 | 198,779 | One-shot | 52.2% | 53.0% | +0.9 ± 0.2 | n/a |
| 2 | 198,779 | Grouped | 51.2% | 53.0% | +1.8 ± 0.2 | +1.0 ± 0.2 |
| 2 | 198,779 | Re-paired | 52.2% | 53.0% | +0.8 ± 0.2 | -0.1 ± 0.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 52.1% | 53.2% | +1.1 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 50.0% | 52.5% | +2.5 ± 0.2 | +1.4 ± 0.3 |
| 0 | 93,887 | Re-paired | 52.1% | 52.5% | +0.4 ± 0.2 | -0.7 ± 0.2 |
| 1 | 94,662 | One-shot | 51.2% | 53.1% | +1.9 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 49.9% | 52.7% | +2.8 ± 0.2 | +0.9 ± 0.3 |
| 1 | 94,662 | Re-paired | 51.2% | 52.7% | +1.5 ± 0.2 | -0.5 ± 0.2 |
| 2 | 94,029 | One-shot | 52.1% | 52.7% | +0.5 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 50.1% | 52.6% | +2.5 ± 0.2 | +1.9 ± 0.3 |
| 2 | 94,029 | Re-paired | 52.1% | 52.6% | +0.5 ± 0.2 | -0.1 ± 0.2 |

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 104,337 parameters.
