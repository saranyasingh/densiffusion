# beijing_air, SSSD, CSDI-size model

UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask on top; scored on hidden readings in the last 15%; 64 wide, 4 layers, 8 heads; 12,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.4108 | 43.68 | 7997 | 89.43 | 0.3817 |
| 0 | Grouped | 0.3902 | 41.44 | 7116 | 84.35 | 0.3447 |
| 0 | Re-paired | 0.3902 | 41.44 | 7116 | 84.35 | 0.3503 |
| 1 | One-shot | 0.4749 | 51.15 | 8506 | 92.23 | 0.4435 |
| 1 | Grouped | 0.4534 | 49.03 | 7872 | 88.72 | 0.415 |
| 1 | Re-paired | 0.4534 | 49.03 | 7872 | 88.72 | 0.418 |
| 2 | One-shot | 0.4299 | 45.1 | 8234 | 90.74 | 0.4041 |
| 2 | Grouped | 0.4528 | 47.06 | 8609 | 92.79 | 0.4205 |
| 2 | Re-paired | 0.4528 | 47.06 | 8609 | 92.79 | 0.4238 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.0% ± 2.7 | -5.1% ± 2.9 | -11.0% ± 8.4 | -5.7% ± 4.4 | -9.7% ± 3.1 |
| 0 | Re-paired | -5.0% ± 2.7 | -5.1% ± 2.9 | -11.0% ± 8.4 | -5.7% ± 4.4 | -8.2% ± 3.1 |
| 1 | Grouped | -4.5% ± 3.7 | -4.1% ± 3.6 | -7.5% ± 5.4 | -3.8% ± 2.8 | -6.4% ± 4.4 |
| 1 | Re-paired | -4.5% ± 3.7 | -4.1% ± 3.6 | -7.5% ± 5.4 | -3.8% ± 2.8 | -5.7% ± 4.3 |
| 2 | Grouped | +5.3% ± 3.6 | +4.4% ± 3.5 | +4.6% ± 5.2 | +2.3% ± 2.6 | +4.0% ± 4.1 |
| 2 | Re-paired | +5.3% ± 3.6 | +4.4% ± 3.5 | +4.6% ± 5.2 | +2.3% ± 2.6 | +4.9% ± 4.2 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 63,161 | One-shot | 70.9% | 77.5% | +6.6 ± 1.7 | n/a |
| 0 | 63,161 | Grouped | 69.6% | 72.5% | +2.9 ± 1.3 | -3.7 ± 1.4 |
| 0 | 63,161 | Re-paired | 70.9% | 72.5% | +1.6 ± 1.6 | -5.0 ± 1.2 |
| 1 | 63,161 | One-shot | 71.3% | 75.4% | +4.2 ± 1.6 | n/a |
| 1 | 63,161 | Grouped | 68.9% | 73.7% | +4.8 ± 1.5 | +0.7 ± 1.4 |
| 1 | 63,161 | Re-paired | 71.3% | 73.7% | +2.5 ± 1.7 | -1.7 ± 1.2 |
| 2 | 63,161 | One-shot | 71.8% | 80.4% | +8.6 ± 2.0 | n/a |
| 2 | 63,161 | Grouped | 69.8% | 76.8% | +7.0 ± 1.7 | -1.6 ± 1.9 |
| 2 | 63,161 | Re-paired | 71.8% | 76.8% | +5.0 ± 1.9 | -3.6 ± 1.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 5,051 | One-shot | 69.7% | 73.4% | +3.7 ± 3.0 | n/a |
| 0 | 5,051 | Grouped | 50.4% | 55.1% | +4.7 ± 4.1 | +1.0 ± 5.8 |
| 0 | 5,051 | Re-paired | 69.7% | 55.1% | -14.6 ± 3.9 | -18.3 ± 5.1 |
| 1 | 4,896 | One-shot | 70.5% | 75.4% | +4.9 ± 2.0 | n/a |
| 1 | 4,896 | Grouped | 49.1% | 63.7% | +14.7 ± 4.4 | +9.7 ± 4.3 |
| 1 | 4,896 | Re-paired | 70.5% | 63.7% | -6.7 ± 3.8 | -11.7 ± 3.5 |
| 2 | 5,777 | One-shot | 73.1% | 80.7% | +7.6 ± 2.9 | n/a |
| 2 | 5,777 | Grouped | 49.2% | 61.6% | +12.4 ± 4.3 | +4.9 ± 5.1 |
| 2 | 5,777 | Re-paired | 73.1% | 61.6% | -11.5 ± 4.3 | -19.1 ± 4.1 |

Scored: 72 windows, 12,171 cells, 4 draws per window. Model: 551,180 parameters.
