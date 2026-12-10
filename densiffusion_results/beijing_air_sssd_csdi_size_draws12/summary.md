# beijing_air, SSSD, CSDI-size model, draws12

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; the checkpoints of `beijing_air_sssd_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3697 | 40.52 | 7619 | 87.29 | 0.3417 |
| 0 | Grouped | 0.3795 | 41.63 | 7741 | 87.98 | 0.3427 |
| 0 | Re-paired | 0.3795 | 41.63 | 7741 | 87.98 | 0.3419 |
| 1 | One-shot | 0.4156 | 46.19 | 7694 | 87.72 | 0.388 |
| 1 | Grouped | 0.438 | 48.84 | 8129 | 90.16 | 0.4093 |
| 1 | Re-paired | 0.438 | 48.84 | 8129 | 90.16 | 0.4074 |
| 2 | One-shot | 0.3961 | 42.99 | 7959 | 89.21 | 0.3736 |
| 2 | Grouped | 0.4144 | 44.22 | 8299 | 91.1 | 0.3828 |
| 2 | Re-paired | 0.4144 | 44.22 | 8299 | 91.1 | 0.3819 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +2.6% ± 2.4 | +2.7% ± 2.6 | +1.6% ± 4.8 | +0.8% ± 2.4 | +0.3% ± 2.6 |
| 0 | Re-paired | +2.6% ± 2.4 | +2.7% ± 2.6 | +1.6% ± 4.8 | +0.8% ± 2.4 | +0.1% ± 2.6 |
| 1 | Grouped | +5.4% ± 2.8 | +5.7% ± 3.3 | +5.6% ± 4.9 | +2.8% ± 2.4 | +5.5% ± 3.4 |
| 1 | Re-paired | +5.4% ± 2.8 | +5.7% ± 3.3 | +5.6% ± 4.9 | +2.8% ± 2.4 | +5.0% ± 3.2 |
| 2 | Grouped | +4.6% ± 2.4 | +2.9% ± 2.2 | +4.3% ± 3.3 | +2.1% ± 1.6 | +2.5% ± 2.6 |
| 2 | Re-paired | +4.6% ± 2.4 | +2.9% ± 2.2 | +4.3% ± 3.3 | +2.1% ± 1.6 | +2.2% ± 2.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 72.0% | 76.6% | +4.6 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 70.1% | 73.2% | +3.1 ± 1.4 | -1.5 ± 1.4 |
| 0 | 63,161 | Re-paired | 72.0% | 73.2% | +1.2 ± 1.5 | -3.5 ± 1.2 |
| 1 | 63,161 | One-shot | 72.3% | 73.9% | +1.6 ± 1.5 | n/a |
| 1 | 63,161 | Grouped | 68.9% | 75.4% | +6.4 ± 1.5 | +4.8 ± 1.1 |
| 1 | 63,161 | Re-paired | 72.3% | 75.4% | +3.1 ± 1.4 | +1.5 ± 1.0 |
| 2 | 63,161 | One-shot | 73.4% | 79.7% | +6.3 ± 1.7 | n/a |
| 2 | 63,161 | Grouped | 71.4% | 75.3% | +3.9 ± 1.9 | -2.4 ± 1.5 |
| 2 | 63,161 | Re-paired | 73.4% | 75.3% | +1.9 ± 2.0 | -4.4 ± 1.3 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 70.1% | 74.3% | +4.2 ± 2.8 | n/a |
| 0 | 5,051 | Grouped | 49.3% | 56.2% | +6.8 ± 4.5 | +2.6 ± 6.2 |
| 0 | 5,051 | Re-paired | 70.1% | 56.2% | -13.9 ± 3.8 | -18.2 ± 5.3 |
| 1 | 4,896 | One-shot | 72.0% | 76.9% | +5.0 ± 2.6 | n/a |
| 1 | 4,896 | Grouped | 50.1% | 64.3% | +14.3 ± 4.0 | +9.3 ± 4.3 |
| 1 | 4,896 | Re-paired | 72.0% | 64.3% | -7.6 ± 3.9 | -12.6 ± 4.1 |
| 2 | 5,777 | One-shot | 75.0% | 81.0% | +6.0 ± 2.3 | n/a |
| 2 | 5,777 | Grouped | 49.5% | 60.6% | +11.1 ± 4.0 | +5.1 ± 4.7 |
| 2 | 5,777 | Re-paired | 75.0% | 60.6% | -14.4 ± 3.8 | -20.4 ± 3.9 |

Scored: 72 windows, 12,171 cells, 12 draws per window. Model: 551,180 parameters.
