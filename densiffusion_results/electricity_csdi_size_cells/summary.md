# electricity, CSDI-size model, cells

CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series; the checkpoints of `electricity_csdi_size`, sampled with --group-mode cells.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.09438 | 1227 | 2.056e+07 | 4534 | 0.07602 |
| 0 | Grouped | 0.1612 | 1954 | 4.135e+07 | 6430 | 0.1445 |
| 0 | Re-paired | 0.1612 | 1954 | 4.135e+07 | 6430 | 0.1442 |
| 1 | One-shot | 0.102 | 1333 | 2.426e+07 | 4926 | 0.08002 |
| 1 | Grouped | 0.1718 | 2087 | 4.541e+07 | 6739 | 0.1564 |
| 1 | Re-paired | 0.1718 | 2087 | 4.541e+07 | 6739 | 0.1558 |
| 2 | One-shot | 0.09243 | 1195 | 1.858e+07 | 4310 | 0.07485 |
| 2 | Grouped | 0.1721 | 2067 | 4.916e+07 | 7012 | 0.1544 |
| 2 | Re-paired | 0.1721 | 2067 | 4.916e+07 | 7012 | 0.1541 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +70.8% ± 9.7 | +59.2% ± 8.3 | +101.1% ± 28.3 | +41.8% ± 10.0 | +90.1% ± 14.0 |
| 0 | Re-paired | +70.8% ± 9.7 | +59.2% ± 8.3 | +101.1% ± 28.3 | +41.8% ± 10.0 | +89.7% ± 14.0 |
| 1 | Grouped | +68.3% ± 8.1 | +56.6% ± 7.2 | +87.2% ± 24.0 | +36.8% ± 8.8 | +95.5% ± 12.5 |
| 1 | Re-paired | +68.3% ± 8.1 | +56.6% ± 7.2 | +87.2% ± 24.0 | +36.8% ± 8.8 | +94.7% ± 12.5 |
| 2 | Grouped | +86.2% ± 10.4 | +73.0% ± 8.7 | +164.7% ± 33.6 | +62.7% ± 10.3 | +106.2% ± 14.9 |
| 2 | Re-paired | +86.2% ± 10.4 | +73.0% ± 8.7 | +164.7% ± 33.6 | +62.7% ± 10.3 | +105.8% ± 14.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 47,600 | One-shot | 57.5% | 59.2% | +1.7 ± 0.7 | n/a |
| 0 | 47,600 | Grouped | 51.8% | 68.5% | +16.7 ± 0.8 | +15.1 ± 1.1 |
| 0 | 47,600 | Re-paired | 57.5% | 68.5% | +11.0 ± 0.8 | +9.3 ± 1.0 |
| 1 | 47,600 | One-shot | 58.6% | 58.9% | +0.3 ± 0.7 | n/a |
| 1 | 47,600 | Grouped | 52.4% | 70.5% | +18.1 ± 0.7 | +17.8 ± 1.1 |
| 1 | 47,600 | Re-paired | 58.6% | 70.5% | +11.9 ± 0.8 | +11.7 ± 0.9 |
| 2 | 47,600 | One-shot | 57.4% | 58.8% | +1.4 ± 0.7 | n/a |
| 2 | 47,600 | Grouped | 52.3% | 67.3% | +15.0 ± 0.8 | +13.6 ± 1.1 |
| 2 | 47,600 | Re-paired | 57.4% | 67.3% | +10.0 ± 0.8 | +8.6 ± 1.0 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 31,806 | One-shot | 57.4% | 59.6% | +2.2 ± 0.7 | n/a |
| 0 | 31,806 | Grouped | 49.8% | 69.0% | +19.1 ± 0.8 | +17.0 ± 1.1 |
| 0 | 31,806 | Re-paired | 57.4% | 69.0% | +11.6 ± 0.8 | +9.4 ± 1.0 |
| 1 | 31,771 | One-shot | 58.5% | 59.0% | +0.5 ± 0.8 | n/a |
| 1 | 31,771 | Grouped | 50.0% | 71.0% | +21.0 ± 0.8 | +20.6 ± 1.1 |
| 1 | 31,771 | Re-paired | 58.5% | 71.0% | +12.5 ± 0.8 | +12.1 ± 1.0 |
| 2 | 31,704 | One-shot | 57.3% | 58.6% | +1.3 ± 0.7 | n/a |
| 2 | 31,704 | Grouped | 49.9% | 67.6% | +17.7 ± 0.8 | +16.4 ± 1.1 |
| 2 | 31,704 | Re-paired | 57.3% | 67.6% | +10.4 ± 0.9 | +9.0 ± 1.0 |

Scored: 124 windows, 13,743 cells, 4 draws per window. Model: 413,633 parameters.
