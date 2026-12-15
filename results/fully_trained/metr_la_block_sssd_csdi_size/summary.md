# metr_la_block, SSSD, CSDI-size model

METR-LA, 207 traffic sensors, 5 minutes; block-missing mask of PriSTI on top of the real gaps; scored on the last 15%; 64 wide, 4 layers, 8 heads; 200 epochs.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.08144 | 6.072 | 87.97 | 9.379 | 0.02697 |
| 0 | Grouped | 0.07424 | 5.479 | 73.11 | 8.55 | 0.02545 |
| 0 | Re-paired | 0.07424 | 5.479 | 73.11 | 8.55 | 0.02537 |
| 1 | One-shot | 0.08123 | 6.05 | 88.52 | 9.408 | 0.02813 |
| 1 | Grouped | 0.07505 | 5.547 | 76.12 | 8.725 | 0.02711 |
| 1 | Re-paired | 0.07505 | 5.547 | 76.12 | 8.725 | 0.02714 |
| 2 | One-shot | 0.08351 | 6.243 | 91.22 | 9.551 | 0.02808 |
| 2 | Grouped | 0.07585 | 5.613 | 75.58 | 8.693 | 0.02651 |
| 2 | Re-paired | 0.07585 | 5.613 | 75.58 | 8.693 | 0.02654 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -8.8% ± 0.5 | -9.8% ± 0.5 | -16.9% ± 1.2 | -8.8% ± 0.7 | -5.7% ± 1.3 |
| 0 | Re-paired | -8.8% ± 0.5 | -9.8% ± 0.5 | -16.9% ± 1.2 | -8.8% ± 0.7 | -5.9% ± 1.2 |
| 1 | Grouped | -7.6% ± 0.5 | -8.3% ± 0.6 | -14.0% ± 1.3 | -7.3% ± 0.7 | -3.6% ± 1.4 |
| 1 | Re-paired | -7.6% ± 0.5 | -8.3% ± 0.6 | -14.0% ± 1.3 | -7.3% ± 0.7 | -3.5% ± 1.4 |
| 2 | Grouped | -9.2% ± 0.5 | -10.1% ± 0.5 | -17.1% ± 1.3 | -9.0% ± 0.7 | -5.6% ± 1.3 |
| 2 | Re-paired | -9.2% ± 0.5 | -10.1% ± 0.5 | -17.1% ± 1.3 | -9.0% ± 0.7 | -5.5% ± 1.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 782,593 | One-shot | 49.9% | 50.8% | +0.8 ± 0.1 | n/a |
| 0 | 782,593 | Grouped | 50.0% | 50.9% | +0.9 ± 0.1 | +0.1 ± 0.1 |
| 0 | 782,593 | Re-paired | 49.9% | 50.9% | +1.0 ± 0.1 | +0.1 ± 0.1 |
| 1 | 782,593 | One-shot | 50.0% | 50.6% | +0.7 ± 0.1 | n/a |
| 1 | 782,593 | Grouped | 50.0% | 51.0% | +1.0 ± 0.1 | +0.3 ± 0.1 |
| 1 | 782,593 | Re-paired | 50.0% | 51.0% | +1.0 ± 0.1 | +0.3 ± 0.1 |
| 2 | 782,593 | One-shot | 50.0% | 50.9% | +0.9 ± 0.1 | n/a |
| 2 | 782,593 | Grouped | 50.0% | 51.1% | +1.1 ± 0.1 | +0.2 ± 0.1 |
| 2 | 782,593 | Re-paired | 50.0% | 51.1% | +1.1 ± 0.1 | +0.2 ± 0.1 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 319,741 | One-shot | 49.9% | 50.8% | +0.9 ± 0.1 | n/a |
| 0 | 319,741 | Grouped | 50.0% | 51.0% | +0.9 ± 0.1 | +0.1 ± 0.1 |
| 0 | 319,741 | Re-paired | 49.9% | 51.0% | +1.0 ± 0.1 | +0.2 ± 0.1 |
| 1 | 319,749 | One-shot | 50.0% | 50.7% | +0.7 ± 0.1 | n/a |
| 1 | 319,749 | Grouped | 50.1% | 51.0% | +0.9 ± 0.1 | +0.2 ± 0.2 |
| 1 | 319,749 | Re-paired | 50.0% | 51.0% | +1.0 ± 0.1 | +0.3 ± 0.1 |
| 2 | 316,401 | One-shot | 50.0% | 50.9% | +0.8 ± 0.1 | n/a |
| 2 | 316,401 | Grouped | 50.1% | 51.1% | +1.1 ± 0.1 | +0.2 ± 0.2 |
| 2 | 316,401 | Re-paired | 50.0% | 51.1% | +1.1 ± 0.2 | +0.2 ± 0.1 |

Scored: 199 windows, 85,433 cells, 4 draws per window. Model: 776,015 parameters.
