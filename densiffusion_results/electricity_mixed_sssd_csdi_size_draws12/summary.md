# electricity_mixed, SSSD, CSDI-size model, draws12

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; the checkpoints of `electricity_mixed_sssd_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1108 | 2604 | 3.817e+07 | 6179 | 0.08613 |
| 0 | Grouped | 0.1018 | 2386 | 3.658e+07 | 6048 | 0.07927 |
| 0 | Re-paired | 0.1018 | 2386 | 3.658e+07 | 6048 | 0.07909 |
| 1 | One-shot | 0.1111 | 2697 | 3.618e+07 | 6015 | 0.07496 |
| 1 | Grouped | 0.09577 | 2327 | 2.772e+07 | 5265 | 0.06687 |
| 1 | Re-paired | 0.09577 | 2327 | 2.772e+07 | 5265 | 0.06676 |
| 2 | One-shot | 0.1257 | 2944 | 5.307e+07 | 7285 | 0.1002 |
| 2 | Grouped | 0.1062 | 2483 | 4.221e+07 | 6497 | 0.08504 |
| 2 | Re-paired | 0.1062 | 2483 | 4.221e+07 | 6497 | 0.08526 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -8.1% ± 3.1 | -8.4% ± 2.7 | -4.2% ± 7.1 | -2.1% ± 3.6 | -8.0% ± 4.3 |
| 0 | Re-paired | -8.1% ± 3.1 | -8.4% ± 2.7 | -4.2% ± 7.1 | -2.1% ± 3.6 | -8.2% ± 4.2 |
| 1 | Grouped | -13.8% ± 1.8 | -13.7% ± 1.8 | -23.4% ± 3.4 | -12.5% ± 1.9 | -10.8% ± 3.2 |
| 1 | Re-paired | -13.8% ± 1.8 | -13.7% ± 1.8 | -23.4% ± 3.4 | -12.5% ± 1.9 | -10.9% ± 3.3 |
| 2 | Grouped | -15.5% ± 2.6 | -15.7% ± 2.3 | -20.5% ± 4.4 | -10.8% ± 2.5 | -15.1% ± 3.9 |
| 2 | Re-paired | -15.5% ± 2.6 | -15.7% ± 2.3 | -20.5% ± 4.4 | -10.8% ± 2.5 | -14.9% ± 3.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 53.0% | 56.6% | +3.6 ± 1.0 | n/a |
| 0 | 20,084 | Grouped | 52.6% | 58.3% | +5.7 ± 1.5 | +2.1 ± 1.3 |
| 0 | 20,084 | Re-paired | 53.0% | 58.3% | +5.3 ± 1.5 | +1.7 ± 1.4 |
| 1 | 20,084 | One-shot | 53.5% | 59.4% | +6.0 ± 1.4 | n/a |
| 1 | 20,084 | Grouped | 52.7% | 57.7% | +5.0 ± 1.2 | -1.0 ± 1.0 |
| 1 | 20,084 | Re-paired | 53.5% | 57.7% | +4.2 ± 1.2 | -1.8 ± 0.9 |
| 2 | 20,084 | One-shot | 53.7% | 57.6% | +3.9 ± 1.3 | n/a |
| 2 | 20,084 | Grouped | 53.9% | 56.6% | +2.6 ± 1.2 | -1.3 ± 1.3 |
| 2 | 20,084 | Re-paired | 53.7% | 56.6% | +2.9 ± 1.2 | -1.1 ± 1.3 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 52.3% | 53.1% | +0.8 ± 5.0 | n/a |
| 0 | 623 | Grouped | 49.9% | 65.5% | +15.6 ± 5.3 | +14.7 ± 8.0 |
| 0 | 623 | Re-paired | 52.3% | 65.5% | +13.2 ± 5.7 | +12.4 ± 8.2 |
| 1 | 889 | One-shot | 53.9% | 56.8% | +2.9 ± 4.4 | n/a |
| 1 | 889 | Grouped | 50.2% | 49.5% | -0.7 ± 2.6 | -3.7 ± 3.7 |
| 1 | 889 | Re-paired | 53.9% | 49.5% | -4.4 ± 2.6 | -7.3 ± 3.1 |
| 2 | 350 | One-shot | 54.0% | 64.3% | +10.3 ± 4.9 | n/a |
| 2 | 350 | Grouped | 50.3% | 46.6% | -3.8 ± 4.3 | -14.0 ± 5.0 |
| 2 | 350 | Re-paired | 54.0% | 46.6% | -7.4 ± 3.2 | -17.7 ± 3.2 |

Scored: 54 windows, 5,781 cells, 12 draws per window. Model: 546,568 parameters.
