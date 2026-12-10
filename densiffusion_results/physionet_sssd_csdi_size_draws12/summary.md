# physionet, SSSD, CSDI-size model, draws12

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; the checkpoints of `physionet_sssd_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4996 | 0.4375 | 0.6327 | 0.7954 | 0.4539 |
| 0 | Grouped | 0.511 | 0.447 | 0.6323 | 0.7952 | 0.4701 |
| 0 | Re-paired | 0.511 | 0.447 | 0.6323 | 0.7952 | 0.466 |
| 1 | One-shot | 0.5053 | 0.4413 | 0.6483 | 0.8051 | 0.4537 |
| 1 | Grouped | 0.5185 | 0.4521 | 0.6539 | 0.8086 | 0.4758 |
| 1 | Re-paired | 0.5185 | 0.4521 | 0.6539 | 0.8086 | 0.4727 |
| 2 | One-shot | 0.4961 | 0.4347 | 0.6294 | 0.7934 | 0.454 |
| 2 | Grouped | 0.5086 | 0.4478 | 0.6337 | 0.7961 | 0.4686 |
| 2 | Re-paired | 0.5086 | 0.4478 | 0.6337 | 0.7961 | 0.4671 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +2.3% ± 0.4 | +2.2% ± 0.5 | -0.1% ± 1.0 | -0.0% ± 0.5 | +3.6% ± 0.6 |
| 0 | Re-paired | +2.3% ± 0.4 | +2.2% ± 0.5 | -0.1% ± 1.0 | -0.0% ± 0.5 | +2.7% ± 0.6 |
| 1 | Grouped | +2.6% ± 0.3 | +2.5% ± 0.4 | +0.9% ± 0.9 | +0.4% ± 0.5 | +4.9% ± 0.5 |
| 1 | Re-paired | +2.6% ± 0.3 | +2.5% ± 0.4 | +0.9% ± 0.9 | +0.4% ± 0.5 | +4.2% ± 0.5 |
| 2 | Grouped | +2.5% ± 0.3 | +3.0% ± 0.4 | +0.7% ± 0.8 | +0.3% ± 0.4 | +3.2% ± 0.5 |
| 2 | Re-paired | +2.5% ± 0.3 | +3.0% ± 0.4 | +0.7% ± 0.8 | +0.3% ± 0.4 | +2.9% ± 0.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.8% | 53.0% | +0.2 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 51.4% | 53.0% | +1.6 ± 0.1 | +1.4 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.8% | 53.0% | +0.2 ± 0.1 | +0.0 ± 0.2 |
| 1 | 198,779 | One-shot | 52.6% | 53.0% | +0.5 ± 0.1 | n/a |
| 1 | 198,779 | Grouped | 51.4% | 53.3% | +1.9 ± 0.2 | +1.5 ± 0.2 |
| 1 | 198,779 | Re-paired | 52.6% | 53.3% | +0.8 ± 0.1 | +0.3 ± 0.2 |
| 2 | 198,779 | One-shot | 52.7% | 53.2% | +0.5 ± 0.1 | n/a |
| 2 | 198,779 | Grouped | 51.4% | 53.0% | +1.6 ± 0.1 | +1.1 ± 0.2 |
| 2 | 198,779 | Re-paired | 52.7% | 53.0% | +0.3 ± 0.1 | -0.2 ± 0.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 52.5% | 52.7% | +0.2 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 50.0% | 52.9% | +2.9 ± 0.2 | +2.7 ± 0.2 |
| 0 | 93,887 | Re-paired | 52.5% | 52.9% | +0.3 ± 0.2 | +0.2 ± 0.2 |
| 1 | 94,662 | One-shot | 52.3% | 52.6% | +0.3 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 50.0% | 53.0% | +3.1 ± 0.2 | +2.8 ± 0.2 |
| 1 | 94,662 | Re-paired | 52.3% | 53.0% | +0.8 ± 0.2 | +0.5 ± 0.2 |
| 2 | 94,029 | One-shot | 52.3% | 52.6% | +0.3 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 50.0% | 52.9% | +2.9 ± 0.2 | +2.6 ± 0.2 |
| 2 | 94,029 | Re-paired | 52.3% | 52.9% | +0.5 ± 0.2 | +0.3 ± 0.2 |

Scored: 599 windows, 98,051 cells, 12 draws per window. Model: 577,699 parameters.
