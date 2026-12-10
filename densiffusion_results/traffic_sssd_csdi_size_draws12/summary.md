# traffic, SSSD, CSDI-size model, draws12

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; the checkpoints of `traffic_sssd_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.2975 | 0.02842 | 0.003749 | 0.06123 | 0.1897 |
| 0 | Grouped | 0.2988 | 0.02827 | 0.003668 | 0.06056 | 0.1899 |
| 0 | Re-paired | 0.2988 | 0.02827 | 0.003668 | 0.06056 | 0.1896 |
| 1 | One-shot | 0.2653 | 0.02465 | 0.003028 | 0.05503 | 0.1669 |
| 1 | Grouped | 0.2636 | 0.0246 | 0.003039 | 0.05513 | 0.1705 |
| 1 | Re-paired | 0.2636 | 0.0246 | 0.003039 | 0.05513 | 0.1708 |
| 2 | One-shot | 0.2809 | 0.0264 | 0.003437 | 0.05862 | 0.1885 |
| 2 | Grouped | 0.2955 | 0.02733 | 0.003515 | 0.05928 | 0.2039 |
| 2 | Re-paired | 0.2955 | 0.02733 | 0.003515 | 0.05928 | 0.204 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.4% ± 1.8 | -0.5% ± 2.0 | -2.2% ± 2.8 | -1.1% ± 1.4 | +0.1% ± 3.3 |
| 0 | Re-paired | +0.4% ± 1.8 | -0.5% ± 2.0 | -2.2% ± 2.8 | -1.1% ± 1.4 | -0.1% ± 3.2 |
| 1 | Grouped | -0.6% ± 1.3 | -0.2% ± 1.3 | +0.4% ± 3.0 | +0.2% ± 1.5 | +2.1% ± 2.4 |
| 1 | Re-paired | -0.6% ± 1.3 | -0.2% ± 1.3 | +0.4% ± 3.0 | +0.2% ± 1.5 | +2.3% ± 2.4 |
| 2 | Grouped | +5.2% ± 2.0 | +3.5% ± 1.7 | +2.3% ± 3.2 | +1.1% ± 1.6 | +8.2% ± 3.0 |
| 2 | Re-paired | +5.2% ± 2.0 | +3.5% ± 1.7 | +2.3% ± 3.2 | +1.1% ± 1.6 | +8.2% ± 3.0 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 55.5% | 59.0% | +3.5 ± 1.0 | n/a |
| 0 | 33,496 | Grouped | 55.2% | 59.7% | +4.5 ± 1.1 | +1.0 ± 0.7 |
| 0 | 33,496 | Re-paired | 55.5% | 59.7% | +4.2 ± 1.1 | +0.7 ± 0.7 |
| 1 | 33,496 | One-shot | 59.0% | 61.7% | +2.7 ± 1.1 | n/a |
| 1 | 33,496 | Grouped | 59.0% | 61.6% | +2.6 ± 0.9 | -0.1 ± 0.7 |
| 1 | 33,496 | Re-paired | 59.0% | 61.6% | +2.5 ± 0.9 | -0.2 ± 0.6 |
| 2 | 33,496 | One-shot | 62.2% | 65.7% | +3.5 ± 1.3 | n/a |
| 2 | 33,496 | Grouped | 61.4% | 66.4% | +5.1 ± 1.3 | +1.6 ± 0.8 |
| 2 | 33,496 | Re-paired | 62.2% | 66.4% | +4.2 ± 1.4 | +0.7 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 52.7% | 58.7% | +6.0 ± 7.2 | n/a |
| 0 | 642 | Grouped | 51.0% | 61.5% | +10.5 ± 6.7 | +4.5 ± 2.0 |
| 0 | 642 | Re-paired | 52.7% | 61.5% | +8.8 ± 7.9 | +2.8 ± 2.8 |
| 1 | 357 | One-shot | 59.0% | 59.1% | +0.1 ± 3.7 | n/a |
| 1 | 357 | Grouped | 49.8% | 59.4% | +9.6 ± 4.1 | +9.4 ± 5.5 |
| 1 | 357 | Re-paired | 59.0% | 59.4% | +0.4 ± 4.0 | +0.3 ± 3.9 |
| 2 | 434 | One-shot | 64.1% | 70.5% | +6.4 ± 5.5 | n/a |
| 2 | 434 | Grouped | 49.2% | 62.9% | +13.7 ± 5.9 | +7.4 ± 5.8 |
| 2 | 434 | Re-paired | 64.1% | 62.9% | -1.2 ± 6.2 | -7.6 ± 4.6 |

Scored: 86 windows, 9,714 cells, 12 draws per window. Model: 546,568 parameters.
