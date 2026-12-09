# physionet, pristi

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random.

Settings id `1137c3950c64`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.5376 | 0.4714 | 0.5694 | 0.7546 | 0.5455 |
| 0 | Grouped | 0.54 | 0.4724 | 0.5759 | 0.7589 | 0.5518 |
| 0 | Re-paired | 0.54 | 0.4724 | 0.5759 | 0.7589 | 0.5531 |
| 1 | One-shot | 0.5395 | 0.4732 | 0.5786 | 0.7606 | 0.5462 |
| 1 | Grouped | 0.5439 | 0.4756 | 0.592 | 0.7694 | 0.5618 |
| 1 | Re-paired | 0.5439 | 0.4756 | 0.592 | 0.7694 | 0.5619 |
| 2 | One-shot | 0.5431 | 0.4757 | 0.5859 | 0.7654 | 0.5499 |
| 2 | Grouped | 0.5399 | 0.4723 | 0.5912 | 0.7689 | 0.5557 |
| 2 | Re-paired | 0.5399 | 0.4723 | 0.5912 | 0.7689 | 0.5548 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.4% ± 0.3 | +0.2% ± 0.3 | +1.1% ± 0.8 | +0.6% ± 0.4 | +1.2% ± 0.5 |
| 0 | Re-paired | +0.4% ± 0.3 | +0.2% ± 0.3 | +1.1% ± 0.8 | +0.6% ± 0.4 | +1.4% ± 0.5 |
| 1 | Grouped | +0.8% ± 0.3 | +0.5% ± 0.3 | +2.3% ± 0.9 | +1.2% ± 0.5 | +2.9% ± 0.5 |
| 1 | Re-paired | +0.8% ± 0.3 | +0.5% ± 0.3 | +2.3% ± 0.9 | +1.2% ± 0.5 | +2.9% ± 0.5 |
| 2 | Grouped | -0.6% ± 0.3 | -0.7% ± 0.3 | +0.9% ± 1.3 | +0.4% ± 0.6 | +1.0% ± 0.5 |
| 2 | Re-paired | -0.6% ± 0.3 | -0.7% ± 0.3 | +0.9% ± 1.3 | +0.4% ± 0.6 | +0.9% ± 0.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 50.0% | 53.1% | +3.1 ± 0.2 | n/a |
| 0 | 198,779 | Grouped | 50.0% | 53.3% | +3.3 ± 0.2 | +0.2 ± 0.2 |
| 0 | 198,779 | Re-paired | 50.0% | 53.3% | +3.3 ± 0.2 | +0.2 ± 0.1 |
| 1 | 198,779 | One-shot | 50.0% | 53.1% | +3.2 ± 0.2 | n/a |
| 1 | 198,779 | Grouped | 49.9% | 53.4% | +3.6 ± 0.2 | +0.4 ± 0.2 |
| 1 | 198,779 | Re-paired | 50.0% | 53.4% | +3.5 ± 0.2 | +0.3 ± 0.2 |
| 2 | 198,779 | One-shot | 50.0% | 53.0% | +3.0 ± 0.2 | n/a |
| 2 | 198,779 | Grouped | 50.0% | 53.2% | +3.2 ± 0.2 | +0.1 ± 0.2 |
| 2 | 198,779 | Re-paired | 50.0% | 53.2% | +3.1 ± 0.2 | +0.1 ± 0.1 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 50.0% | 52.7% | +2.8 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 50.0% | 53.0% | +2.9 ± 0.2 | +0.2 ± 0.3 |
| 0 | 93,887 | Re-paired | 50.0% | 53.0% | +3.0 ± 0.2 | +0.3 ± 0.2 |
| 1 | 94,662 | One-shot | 49.8% | 52.7% | +2.9 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 49.8% | 53.1% | +3.3 ± 0.2 | +0.4 ± 0.3 |
| 1 | 94,662 | Re-paired | 49.8% | 53.1% | +3.2 ± 0.2 | +0.4 ± 0.2 |
| 2 | 94,029 | One-shot | 50.0% | 52.6% | +2.7 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 50.1% | 52.8% | +2.6 ± 0.2 | -0.0 ± 0.2 |
| 2 | 94,029 | Re-paired | 50.0% | 52.8% | +2.8 ± 0.2 | +0.1 ± 0.2 |

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 104,689 parameters.
