# physionet, csdi

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random.

Settings id `e03679ef2bab`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.5274 | 0.4526 | 0.5502 | 0.7417 | 0.5145 |
| 0 | Grouped | 0.5319 | 0.463 | 0.5707 | 0.7554 | 0.5174 |
| 0 | Re-paired | 0.5319 | 0.463 | 0.5707 | 0.7554 | 0.5166 |
| 1 | One-shot | 0.5514 | 0.4711 | 0.8902 | 0.9435 | 0.5479 |
| 1 | Grouped | 0.5499 | 0.4769 | 0.7439 | 0.8625 | 0.5397 |
| 1 | Re-paired | 0.5499 | 0.4769 | 0.7439 | 0.8625 | 0.5395 |
| 2 | One-shot | 0.5425 | 0.473 | 0.5798 | 0.7615 | 0.5256 |
| 2 | Grouped | 0.5434 | 0.4741 | 0.6043 | 0.7774 | 0.5263 |
| 2 | Re-paired | 0.5434 | 0.4741 | 0.6043 | 0.7774 | 0.5258 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.9% ± 0.3 | +2.3% ± 0.3 | +3.7% ± 1.1 | +1.8% ± 0.5 | +0.6% ± 0.5 |
| 0 | Re-paired | +0.9% ± 0.3 | +2.3% ± 0.3 | +3.7% ± 1.1 | +1.8% ± 0.5 | +0.4% ± 0.5 |
| 1 | Grouped | -0.3% ± 0.4 | +1.2% ± 0.5 | -16.4% ± 23.9 | -8.6% ± 13.1 | -1.5% ± 0.6 |
| 1 | Re-paired | -0.3% ± 0.4 | +1.2% ± 0.5 | -16.4% ± 23.9 | -8.6% ± 13.1 | -1.5% ± 0.6 |
| 2 | Grouped | +0.2% ± 0.4 | +0.2% ± 0.3 | +4.2% ± 3.2 | +2.1% ± 1.6 | +0.1% ± 0.6 |
| 2 | Re-paired | +0.2% ± 0.4 | +0.2% ± 0.3 | +4.2% ± 3.2 | +2.1% ± 1.6 | +0.0% ± 0.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.1% | 53.5% | +1.4 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 51.1% | 53.0% | +1.9 ± 0.1 | +0.5 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.1% | 53.0% | +0.9 ± 0.1 | -0.5 ± 0.1 |
| 1 | 198,779 | One-shot | 51.5% | 53.6% | +2.1 ± 0.2 | n/a |
| 1 | 198,779 | Grouped | 50.9% | 53.0% | +2.2 ± 0.2 | +0.1 ± 0.2 |
| 1 | 198,779 | Re-paired | 51.5% | 53.0% | +1.6 ± 0.2 | -0.5 ± 0.2 |
| 2 | 198,779 | One-shot | 52.2% | 53.1% | +0.9 ± 0.2 | n/a |
| 2 | 198,779 | Grouped | 51.2% | 53.0% | +1.9 ± 0.2 | +1.0 ± 0.2 |
| 2 | 198,779 | Re-paired | 52.2% | 53.0% | +0.8 ± 0.2 | -0.0 ± 0.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 52.0% | 53.2% | +1.2 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 50.0% | 52.5% | +2.5 ± 0.2 | +1.3 ± 0.2 |
| 0 | 93,887 | Re-paired | 52.0% | 52.5% | +0.5 ± 0.2 | -0.7 ± 0.2 |
| 1 | 94,662 | One-shot | 51.3% | 53.2% | +1.9 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 49.9% | 52.7% | +2.8 ± 0.2 | +0.9 ± 0.3 |
| 1 | 94,662 | Re-paired | 51.3% | 52.7% | +1.4 ± 0.2 | -0.5 ± 0.2 |
| 2 | 94,029 | One-shot | 52.1% | 52.6% | +0.5 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 50.1% | 52.6% | +2.5 ± 0.2 | +2.0 ± 0.3 |
| 2 | 94,029 | Re-paired | 52.1% | 52.6% | +0.5 ± 0.2 | -0.0 ± 0.2 |

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 104,337 parameters.
