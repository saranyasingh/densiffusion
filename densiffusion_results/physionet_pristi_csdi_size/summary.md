# physionet, PriSTI, CSDI-size model

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; 64 wide, 4 layers, 8 heads; 34,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.525 | 0.4594 | 0.5791 | 0.761 | 0.5441 |
| 0 | Grouped | 0.5217 | 0.4573 | 0.5755 | 0.7586 | 0.5385 |
| 0 | Re-paired | 0.5217 | 0.4573 | 0.5755 | 0.7586 | 0.54 |
| 1 | One-shot | 0.5162 | 0.4507 | 0.5568 | 0.7462 | 0.5314 |
| 1 | Grouped | 0.5171 | 0.452 | 0.5627 | 0.7501 | 0.5359 |
| 1 | Re-paired | 0.5171 | 0.452 | 0.5627 | 0.7501 | 0.5344 |
| 2 | One-shot | 0.5203 | 0.4541 | 0.5662 | 0.7524 | 0.5384 |
| 2 | Grouped | 0.5167 | 0.4516 | 0.5639 | 0.751 | 0.5365 |
| 2 | Re-paired | 0.5167 | 0.4516 | 0.5639 | 0.751 | 0.5365 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -0.6% ± 0.3 | -0.5% ± 0.3 | -0.6% ± 0.7 | -0.3% ± 0.3 | -1.0% ± 0.5 |
| 0 | Re-paired | -0.6% ± 0.3 | -0.5% ± 0.3 | -0.6% ± 0.7 | -0.3% ± 0.3 | -0.8% ± 0.5 |
| 1 | Grouped | +0.2% ± 0.3 | +0.3% ± 0.3 | +1.1% ± 0.7 | +0.5% ± 0.3 | +0.8% ± 0.5 |
| 1 | Re-paired | +0.2% ± 0.3 | +0.3% ± 0.3 | +1.1% ± 0.7 | +0.5% ± 0.3 | +0.6% ± 0.5 |
| 2 | Grouped | -0.7% ± 0.3 | -0.5% ± 0.3 | -0.4% ± 0.7 | -0.2% ± 0.3 | -0.4% ± 0.5 |
| 2 | Re-paired | -0.7% ± 0.3 | -0.5% ± 0.3 | -0.4% ± 0.7 | -0.2% ± 0.3 | -0.4% ± 0.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 50.0% | 53.4% | +3.4 ± 0.2 | n/a |
| 0 | 198,779 | Grouped | 50.0% | 53.1% | +3.1 ± 0.2 | -0.3 ± 0.2 |
| 0 | 198,779 | Re-paired | 50.0% | 53.1% | +3.1 ± 0.2 | -0.3 ± 0.1 |
| 1 | 198,779 | One-shot | 50.0% | 53.2% | +3.2 ± 0.2 | n/a |
| 1 | 198,779 | Grouped | 49.9% | 53.3% | +3.4 ± 0.2 | +0.2 ± 0.2 |
| 1 | 198,779 | Re-paired | 50.0% | 53.3% | +3.3 ± 0.2 | +0.1 ± 0.1 |
| 2 | 198,779 | One-shot | 49.9% | 53.2% | +3.3 ± 0.2 | n/a |
| 2 | 198,779 | Grouped | 50.0% | 53.3% | +3.3 ± 0.2 | +0.0 ± 0.2 |
| 2 | 198,779 | Re-paired | 49.9% | 53.3% | +3.4 ± 0.2 | +0.1 ± 0.1 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 49.8% | 52.9% | +3.1 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 50.1% | 52.9% | +2.9 ± 0.2 | -0.3 ± 0.3 |
| 0 | 93,887 | Re-paired | 49.8% | 52.9% | +3.1 ± 0.2 | -0.0 ± 0.2 |
| 1 | 94,662 | One-shot | 49.9% | 52.8% | +2.8 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 49.7% | 53.0% | +3.2 ± 0.2 | +0.4 ± 0.3 |
| 1 | 94,662 | Re-paired | 49.9% | 53.0% | +3.0 ± 0.2 | +0.2 ± 0.2 |
| 2 | 94,029 | One-shot | 49.9% | 52.9% | +3.0 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 50.1% | 52.9% | +2.8 ± 0.2 | -0.2 ± 0.2 |
| 2 | 94,029 | Re-paired | 49.9% | 52.9% | +2.9 ± 0.2 | -0.1 ± 0.2 |

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 364,145 parameters.
