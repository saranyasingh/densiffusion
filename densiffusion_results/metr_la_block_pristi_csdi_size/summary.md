# metr_la_block, PriSTI, CSDI-size model

METR-LA, 207 traffic sensors, 5 minutes; block-missing mask of PriSTI on top of the real gaps; scored on the last 15%; 64 wide, 4 layers, 8 heads; 200 epochs.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.0507 | 3.585 | 53.28 | 7.299 | 0.02238 |
| 0 | Grouped | 0.05199 | 3.643 | 55.82 | 7.472 | 0.02325 |
| 0 | Re-paired | 0.05199 | 3.643 | 55.82 | 7.472 | 0.02341 |
| 1 | One-shot | 0.05113 | 3.604 | 53.86 | 7.339 | 0.02264 |
| 1 | Grouped | 0.05169 | 3.658 | 54.97 | 7.414 | 0.02324 |
| 1 | Re-paired | 0.05169 | 3.658 | 54.97 | 7.414 | 0.02329 |
| 2 | One-shot | 0.05114 | 3.606 | 53.47 | 7.312 | 0.02206 |
| 2 | Grouped | 0.0509 | 3.581 | 53.09 | 7.286 | 0.02278 |
| 2 | Re-paired | 0.0509 | 3.581 | 53.09 | 7.286 | 0.02278 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +2.5% ± 1.0 | +1.6% ± 1.1 | +4.8% ± 3.0 | +2.4% ± 1.5 | +3.9% ± 2.3 |
| 0 | Re-paired | +2.5% ± 1.0 | +1.6% ± 1.1 | +4.8% ± 3.0 | +2.4% ± 1.5 | +4.6% ± 2.3 |
| 1 | Grouped | +1.1% ± 1.0 | +1.5% ± 1.0 | +2.1% ± 2.8 | +1.0% ± 1.4 | +2.7% ± 2.2 |
| 1 | Re-paired | +1.1% ± 1.0 | +1.5% ± 1.0 | +2.1% ± 2.8 | +1.0% ± 1.4 | +2.9% ± 2.2 |
| 2 | Grouped | -0.5% ± 1.1 | -0.7% ± 1.1 | -0.7% ± 3.0 | -0.4% ± 1.5 | +3.3% ± 2.3 |
| 2 | Re-paired | -0.5% ± 1.1 | -0.7% ± 1.1 | -0.7% ± 3.0 | -0.4% ± 1.5 | +3.2% ± 2.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 782,593 | One-shot | 50.0% | 51.1% | +1.0 ± 0.1 | n/a |
| 0 | 782,593 | Grouped | 50.0% | 51.0% | +1.0 ± 0.1 | -0.0 ± 0.1 |
| 0 | 782,593 | Re-paired | 50.0% | 51.0% | +1.0 ± 0.1 | -0.0 ± 0.1 |
| 1 | 782,593 | One-shot | 50.1% | 51.1% | +1.0 ± 0.1 | n/a |
| 1 | 782,593 | Grouped | 50.0% | 51.0% | +1.0 ± 0.1 | -0.0 ± 0.1 |
| 1 | 782,593 | Re-paired | 50.1% | 51.0% | +0.9 ± 0.1 | -0.1 ± 0.1 |
| 2 | 782,593 | One-shot | 50.0% | 51.0% | +1.0 ± 0.1 | n/a |
| 2 | 782,593 | Grouped | 50.0% | 51.0% | +1.0 ± 0.1 | -0.1 ± 0.1 |
| 2 | 782,593 | Re-paired | 50.0% | 51.0% | +1.0 ± 0.1 | +0.0 ± 0.1 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 319,741 | One-shot | 50.1% | 50.7% | +0.7 ± 0.1 | n/a |
| 0 | 319,741 | Grouped | 50.1% | 50.7% | +0.6 ± 0.2 | -0.1 ± 0.2 |
| 0 | 319,741 | Re-paired | 50.1% | 50.7% | +0.6 ± 0.1 | -0.0 ± 0.1 |
| 1 | 319,749 | One-shot | 50.1% | 50.9% | +0.8 ± 0.1 | n/a |
| 1 | 319,749 | Grouped | 50.0% | 50.6% | +0.7 ± 0.1 | -0.1 ± 0.2 |
| 1 | 319,749 | Re-paired | 50.1% | 50.6% | +0.5 ± 0.1 | -0.3 ± 0.1 |
| 2 | 316,401 | One-shot | 49.9% | 50.7% | +0.8 ± 0.1 | n/a |
| 2 | 316,401 | Grouped | 50.0% | 50.8% | +0.8 ± 0.1 | -0.0 ± 0.1 |
| 2 | 316,401 | Re-paired | 49.9% | 50.8% | +0.8 ± 0.1 | +0.1 ± 0.1 |

Scored: 199 windows, 85,433 cells, 4 draws per window. Model: 366,897 parameters.
