# pems_bay_block, SSSD, CSDI-size model

PEMS-BAY, 325 traffic sensors, 5 minutes; block-missing mask of PriSTI; scored on the last 15%; 64 wide, 4 layers, 8 heads; 200 epochs of training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.08384 | 6.657 | 109.9 | 10.48 | 0.03172 |
| 0 | Grouped | 0.0743 | 5.86 | 93.15 | 9.651 | 0.03029 |
| 0 | Re-paired | 0.0743 | 5.86 | 93.15 | 9.651 | 0.03024 |
| 1 | One-shot | 0.0887 | 7.059 | 119.8 | 10.95 | 0.02922 |
| 1 | Grouped | 0.07797 | 6.177 | 100.3 | 10.01 | 0.02793 |
| 1 | Re-paired | 0.07797 | 6.177 | 100.3 | 10.01 | 0.02801 |
| 2 | One-shot | 0.08594 | 6.813 | 113 | 10.63 | 0.03044 |
| 2 | Grouped | 0.07677 | 6.049 | 96.69 | 9.833 | 0.02909 |
| 2 | Re-paired | 0.07677 | 6.049 | 96.69 | 9.833 | 0.02919 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -11.4% ± 0.5 | -12.0% ± 0.4 | -15.3% ± 0.8 | -7.9% ± 0.5 | -4.5% ± 0.9 |
| 0 | Re-paired | -11.4% ± 0.5 | -12.0% ± 0.4 | -15.3% ± 0.8 | -7.9% ± 0.5 | -4.7% ± 0.9 |
| 1 | Grouped | -12.1% ± 0.4 | -12.5% ± 0.4 | -16.3% ± 0.9 | -8.5% ± 0.5 | -4.4% ± 0.9 |
| 1 | Re-paired | -12.1% ± 0.4 | -12.5% ± 0.4 | -16.3% ± 0.9 | -8.5% ± 0.5 | -4.2% ± 0.9 |
| 2 | Grouped | -10.7% ± 0.4 | -11.2% ± 0.4 | -14.4% ± 1.0 | -7.5% ± 0.5 | -4.4% ± 1.0 |
| 2 | Re-paired | -10.7% ± 0.4 | -11.2% ± 0.4 | -14.4% ± 1.0 | -7.5% ± 0.5 | -4.1% ± 0.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 3,472,298 | One-shot | 50.1% | 51.3% | +1.2 ± 0.1 | n/a |
| 0 | 3,472,298 | Grouped | 50.1% | 51.5% | +1.4 ± 0.1 | +0.2 ± 0.1 |
| 0 | 3,472,298 | Re-paired | 50.1% | 51.5% | +1.4 ± 0.1 | +0.2 ± 0.1 |
| 1 | 3,472,298 | One-shot | 50.1% | 50.8% | +0.7 ± 0.1 | n/a |
| 1 | 3,472,298 | Grouped | 50.1% | 50.9% | +0.8 ± 0.1 | +0.1 ± 0.1 |
| 1 | 3,472,298 | Re-paired | 50.1% | 50.9% | +0.8 ± 0.1 | +0.1 ± 0.1 |
| 2 | 3,472,298 | One-shot | 49.9% | 51.2% | +1.2 ± 0.1 | n/a |
| 2 | 3,472,298 | Grouped | 50.0% | 51.3% | +1.4 ± 0.1 | +0.1 ± 0.1 |
| 2 | 3,472,298 | Re-paired | 49.9% | 51.3% | +1.4 ± 0.1 | +0.2 ± 0.1 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 1,412,476 | One-shot | 50.0% | 51.4% | +1.3 ± 0.1 | n/a |
| 0 | 1,412,476 | Grouped | 50.0% | 51.6% | +1.6 ± 0.1 | +0.3 ± 0.1 |
| 0 | 1,412,476 | Re-paired | 50.0% | 51.6% | +1.5 ± 0.1 | +0.2 ± 0.1 |
| 1 | 1,409,384 | One-shot | 50.1% | 50.7% | +0.7 ± 0.1 | n/a |
| 1 | 1,409,384 | Grouped | 50.0% | 50.9% | +0.8 ± 0.1 | +0.2 ± 0.1 |
| 1 | 1,409,384 | Re-paired | 50.1% | 50.9% | +0.8 ± 0.1 | +0.1 ± 0.1 |
| 2 | 1,403,484 | One-shot | 50.0% | 51.1% | +1.1 ± 0.1 | n/a |
| 2 | 1,403,484 | Grouped | 50.0% | 51.3% | +1.3 ± 0.1 | +0.2 ± 0.1 |
| 2 | 1,403,484 | Re-paired | 50.0% | 51.3% | +1.4 ± 0.1 | +0.2 ± 0.1 |

Scored: 325 windows, 233,023 cells, 4 draws per window. Model: 912,069 parameters.
