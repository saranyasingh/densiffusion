# physionet, CSDI-size model, draws12

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; the checkpoints of `physionet_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3557 | 0.3239 | 0.3809 | 0.6171 | 0.351 |
| 0 | Grouped | 0.3662 | 0.334 | 0.3893 | 0.624 | 0.3648 |
| 0 | Re-paired | 0.3662 | 0.334 | 0.3893 | 0.624 | 0.3622 |
| 1 | One-shot | 0.3553 | 0.3224 | 0.3815 | 0.6177 | 0.356 |
| 1 | Grouped | 0.3658 | 0.3332 | 0.389 | 0.6237 | 0.3679 |
| 1 | Re-paired | 0.3658 | 0.3332 | 0.389 | 0.6237 | 0.3654 |
| 2 | One-shot | 0.3455 | 0.3141 | 0.3636 | 0.603 | 0.345 |
| 2 | Grouped | 0.3621 | 0.3304 | 0.3783 | 0.615 | 0.3644 |
| 2 | Re-paired | 0.3621 | 0.3304 | 0.3783 | 0.615 | 0.3618 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +2.9% ± 0.3 | +3.1% ± 0.3 | +2.2% ± 0.6 | +1.1% ± 0.3 | +3.9% ± 0.4 |
| 0 | Re-paired | +2.9% ± 0.3 | +3.1% ± 0.3 | +2.2% ± 0.6 | +1.1% ± 0.3 | +3.2% ± 0.4 |
| 1 | Grouped | +3.0% ± 0.3 | +3.4% ± 0.3 | +2.0% ± 0.6 | +1.0% ± 0.3 | +3.3% ± 0.4 |
| 1 | Re-paired | +3.0% ± 0.3 | +3.4% ± 0.3 | +2.0% ± 0.6 | +1.0% ± 0.3 | +2.6% ± 0.4 |
| 2 | Grouped | +4.8% ± 0.3 | +5.2% ± 0.3 | +4.0% ± 0.7 | +2.0% ± 0.3 | +5.6% ± 0.5 |
| 2 | Re-paired | +4.8% ± 0.3 | +5.2% ± 0.3 | +4.0% ± 0.7 | +2.0% ± 0.3 | +4.9% ± 0.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.9% | 53.2% | +0.3 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 51.4% | 53.0% | +1.6 ± 0.1 | +1.3 ± 0.1 |
| 0 | 198,779 | Re-paired | 52.9% | 53.0% | +0.1 ± 0.1 | -0.2 ± 0.1 |
| 1 | 198,779 | One-shot | 52.8% | 53.3% | +0.5 ± 0.1 | n/a |
| 1 | 198,779 | Grouped | 51.4% | 53.0% | +1.6 ± 0.1 | +1.1 ± 0.1 |
| 1 | 198,779 | Re-paired | 52.8% | 53.0% | +0.2 ± 0.1 | -0.3 ± 0.1 |
| 2 | 198,779 | One-shot | 53.1% | 53.1% | -0.0 ± 0.1 | n/a |
| 2 | 198,779 | Grouped | 51.5% | 53.1% | +1.6 ± 0.1 | +1.6 ± 0.2 |
| 2 | 198,779 | Re-paired | 53.1% | 53.1% | -0.0 ± 0.1 | -0.0 ± 0.1 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 52.6% | 52.7% | +0.1 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 49.9% | 52.4% | +2.5 ± 0.2 | +2.4 ± 0.2 |
| 0 | 93,887 | Re-paired | 52.6% | 52.4% | -0.2 ± 0.2 | -0.3 ± 0.2 |
| 1 | 94,662 | One-shot | 52.5% | 53.0% | +0.5 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 50.0% | 52.5% | +2.5 ± 0.2 | +2.0 ± 0.2 |
| 1 | 94,662 | Re-paired | 52.5% | 52.5% | -0.0 ± 0.2 | -0.6 ± 0.2 |
| 2 | 94,029 | One-shot | 52.8% | 52.6% | -0.2 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 50.0% | 52.5% | +2.5 ± 0.2 | +2.7 ± 0.2 |
| 2 | 94,029 | Re-paired | 52.8% | 52.5% | -0.3 ± 0.2 | -0.1 ± 0.2 |

Scored: 599 windows, 98,051 cells, 12 draws per window. Model: 414,065 parameters.
