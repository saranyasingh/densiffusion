# metr_la_block, CSDI-size model

METR-LA, 207 traffic sensors, 5 minutes; block-missing mask of PriSTI on top of the real gaps; scored on the last 15%; 64 wide, 4 layers, 8 heads; 200 epochs.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.02973 | 2.112 | 15.16 | 3.894 | 0.009395 |
| 0 | Grouped | 0.02986 | 2.125 | 15.29 | 3.911 | 0.00926 |
| 0 | Re-paired | 0.02986 | 2.125 | 15.29 | 3.911 | 0.009303 |
| 1 | One-shot | 0.02972 | 2.111 | 15.27 | 3.908 | 0.009323 |
| 1 | Grouped | 0.0295 | 2.098 | 14.82 | 3.849 | 0.009283 |
| 1 | Re-paired | 0.0295 | 2.098 | 14.82 | 3.849 | 0.009253 |
| 2 | One-shot | 0.0299 | 2.125 | 15.64 | 3.954 | 0.009409 |
| 2 | Grouped | 0.0298 | 2.12 | 15.59 | 3.948 | 0.00946 |
| 2 | Re-paired | 0.0298 | 2.12 | 15.59 | 3.948 | 0.009501 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.5% ± 0.5 | +0.6% ± 0.5 | +0.9% ± 1.8 | +0.4% ± 0.9 | -1.4% ± 1.4 |
| 0 | Re-paired | +0.5% ± 0.5 | +0.6% ± 0.5 | +0.9% ± 1.8 | +0.4% ± 0.9 | -1.0% ± 1.4 |
| 1 | Grouped | -0.7% ± 0.4 | -0.6% ± 0.5 | -3.0% ± 2.0 | -1.5% ± 1.0 | -0.4% ± 1.2 |
| 1 | Re-paired | -0.7% ± 0.4 | -0.6% ± 0.5 | -3.0% ± 2.0 | -1.5% ± 1.0 | -0.8% ± 1.2 |
| 2 | Grouped | -0.3% ± 0.6 | -0.2% ± 0.6 | -0.3% ± 3.0 | -0.2% ± 1.5 | +0.5% ± 1.3 |
| 2 | Re-paired | -0.3% ± 0.6 | -0.2% ± 0.6 | -0.3% ± 3.0 | -0.2% ± 1.5 | +1.0% ± 1.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 782,593 | One-shot | 50.1% | 50.1% | +0.0 ± 0.1 | n/a |
| 0 | 782,593 | Grouped | 50.1% | 50.1% | +0.0 ± 0.1 | +0.0 ± 0.1 |
| 0 | 782,593 | Re-paired | 50.1% | 50.1% | +0.0 ± 0.1 | -0.0 ± 0.1 |
| 1 | 782,593 | One-shot | 50.1% | 50.1% | -0.0 ± 0.1 | n/a |
| 1 | 782,593 | Grouped | 50.0% | 50.0% | -0.0 ± 0.1 | +0.0 ± 0.1 |
| 1 | 782,593 | Re-paired | 50.1% | 50.0% | -0.1 ± 0.1 | -0.0 ± 0.1 |
| 2 | 782,593 | One-shot | 50.1% | 50.1% | +0.0 ± 0.1 | n/a |
| 2 | 782,593 | Grouped | 50.0% | 50.0% | +0.0 ± 0.1 | +0.0 ± 0.1 |
| 2 | 782,593 | Re-paired | 50.1% | 50.0% | -0.0 ± 0.1 | -0.1 ± 0.1 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 319,741 | One-shot | 50.1% | 50.1% | +0.1 ± 0.1 | n/a |
| 0 | 319,741 | Grouped | 49.9% | 50.1% | +0.1 ± 0.1 | +0.1 ± 0.1 |
| 0 | 319,741 | Re-paired | 50.1% | 50.1% | -0.0 ± 0.1 | -0.1 ± 0.1 |
| 1 | 319,749 | One-shot | 50.1% | 50.2% | +0.1 ± 0.1 | n/a |
| 1 | 319,749 | Grouped | 50.0% | 49.9% | -0.0 ± 0.1 | -0.1 ± 0.1 |
| 1 | 319,749 | Re-paired | 50.1% | 49.9% | -0.2 ± 0.1 | -0.2 ± 0.1 |
| 2 | 316,401 | One-shot | 50.1% | 50.0% | -0.0 ± 0.1 | n/a |
| 2 | 316,401 | Grouped | 50.0% | 49.9% | -0.0 ± 0.1 | -0.0 ± 0.1 |
| 2 | 316,401 | Re-paired | 50.1% | 49.9% | -0.1 ± 0.1 | -0.1 ± 0.1 |

Scored: 199 windows, 85,433 cells, 4 draws per window. Model: 416,817 parameters.
