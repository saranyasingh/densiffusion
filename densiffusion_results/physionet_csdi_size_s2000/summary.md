# physionet, CSDI-size model

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; 64 wide, 4 layers, 8 heads; 2,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4481 | 0.3853 | 0.4394 | 0.6629 | 0.4393 |
| 0 | Grouped | 0.4555 | 0.396 | 0.4611 | 0.679 | 0.4485 |
| 0 | Re-paired | 0.4555 | 0.396 | 0.4611 | 0.679 | 0.4471 |
| 1 | One-shot | 0.459 | 0.3964 | 0.5369 | 0.7328 | 0.4534 |
| 1 | Grouped | 0.4624 | 0.3998 | 0.5012 | 0.7079 | 0.4601 |
| 1 | Re-paired | 0.4624 | 0.3998 | 0.5012 | 0.7079 | 0.4597 |
| 2 | One-shot | 0.4502 | 0.3894 | 0.4652 | 0.6821 | 0.442 |
| 2 | Grouped | 0.462 | 0.4019 | 0.4947 | 0.7034 | 0.4545 |
| 2 | Re-paired | 0.462 | 0.4019 | 0.4947 | 0.7034 | 0.4531 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.7% ± 0.4 | +2.8% ± 0.3 | +4.9% ± 1.5 | +2.4% ± 0.7 | +2.1% ± 0.6 |
| 0 | Re-paired | +1.7% ± 0.4 | +2.8% ± 0.3 | +4.9% ± 1.5 | +2.4% ± 0.7 | +1.8% ± 0.6 |
| 1 | Grouped | +0.7% ± 0.4 | +0.9% ± 0.4 | -6.7% ± 9.1 | -3.4% ± 4.7 | +1.5% ± 0.6 |
| 1 | Re-paired | +0.7% ± 0.4 | +0.9% ± 0.4 | -6.7% ± 9.1 | -3.4% ± 4.7 | +1.4% ± 0.6 |
| 2 | Grouped | +2.6% ± 0.4 | +3.2% ± 0.4 | +6.3% ± 2.7 | +3.1% ± 1.3 | +2.8% ± 0.7 |
| 2 | Re-paired | +2.6% ± 0.4 | +3.2% ± 0.4 | +6.3% ± 2.7 | +3.1% ± 1.3 | +2.5% ± 0.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.1% | 53.2% | +1.1 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 51.2% | 52.9% | +1.6 ± 0.2 | +0.5 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.1% | 52.9% | +0.8 ± 0.2 | -0.4 ± 0.2 |
| 1 | 198,779 | One-shot | 51.9% | 53.4% | +1.5 ± 0.2 | n/a |
| 1 | 198,779 | Grouped | 51.4% | 53.1% | +1.7 ± 0.2 | +0.2 ± 0.2 |
| 1 | 198,779 | Re-paired | 51.9% | 53.1% | +1.2 ± 0.2 | -0.3 ± 0.2 |
| 2 | 198,779 | One-shot | 52.2% | 53.2% | +1.0 ± 0.1 | n/a |
| 2 | 198,779 | Grouped | 51.3% | 53.1% | +1.8 ± 0.1 | +0.8 ± 0.2 |
| 2 | 198,779 | Re-paired | 52.2% | 53.1% | +0.9 ± 0.1 | -0.1 ± 0.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 51.8% | 52.9% | +1.1 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 49.9% | 52.4% | +2.6 ± 0.2 | +1.4 ± 0.3 |
| 0 | 93,887 | Re-paired | 51.8% | 52.4% | +0.6 ± 0.2 | -0.5 ± 0.2 |
| 1 | 94,662 | One-shot | 51.5% | 53.0% | +1.5 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 49.9% | 52.3% | +2.4 ± 0.2 | +0.9 ± 0.3 |
| 1 | 94,662 | Re-paired | 51.5% | 52.3% | +0.8 ± 0.2 | -0.6 ± 0.2 |
| 2 | 94,029 | One-shot | 52.1% | 52.9% | +0.8 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 50.1% | 52.4% | +2.3 ± 0.2 | +1.5 ± 0.3 |
| 2 | 94,029 | Re-paired | 52.1% | 52.4% | +0.3 ± 0.2 | -0.5 ± 0.2 |

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 414,065 parameters.
