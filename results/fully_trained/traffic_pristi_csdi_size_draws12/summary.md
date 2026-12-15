# traffic, PriSTI, CSDI-size model, draws12

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; the checkpoints of `traffic_pristi_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.2249 | 0.02354 | 0.003126 | 0.05591 | 0.1373 |
| 0 | Grouped | 0.2197 | 0.02288 | 0.003087 | 0.05556 | 0.1366 |
| 0 | Re-paired | 0.2197 | 0.02288 | 0.003087 | 0.05556 | 0.1364 |
| 1 | One-shot | 0.2299 | 0.02414 | 0.003692 | 0.06076 | 0.1364 |
| 1 | Grouped | 0.2227 | 0.0234 | 0.003556 | 0.05963 | 0.1328 |
| 1 | Re-paired | 0.2227 | 0.0234 | 0.003556 | 0.05963 | 0.1326 |
| 2 | One-shot | 0.2303 | 0.02421 | 0.00323 | 0.05684 | 0.1376 |
| 2 | Grouped | 0.2289 | 0.02388 | 0.003197 | 0.05654 | 0.1395 |
| 2 | Re-paired | 0.2289 | 0.02388 | 0.003197 | 0.05654 | 0.1399 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -2.3% ± 1.5 | -2.8% ± 1.9 | -1.3% ± 5.5 | -0.6% ± 2.8 | -0.5% ± 2.3 |
| 0 | Re-paired | -2.3% ± 1.5 | -2.8% ± 1.9 | -1.3% ± 5.5 | -0.6% ± 2.8 | -0.7% ± 2.2 |
| 1 | Grouped | -3.1% ± 1.1 | -3.0% ± 1.2 | -3.7% ± 3.4 | -1.9% ± 1.7 | -2.7% ± 2.0 |
| 1 | Re-paired | -3.1% ± 1.1 | -3.0% ± 1.2 | -3.7% ± 3.4 | -1.9% ± 1.7 | -2.8% ± 2.0 |
| 2 | Grouped | -0.6% ± 1.4 | -1.3% ± 1.3 | -1.0% ± 3.4 | -0.5% ± 1.7 | +1.4% ± 2.2 |
| 2 | Re-paired | -0.6% ± 1.4 | -1.3% ± 1.3 | -1.0% ± 3.4 | -0.5% ± 1.7 | +1.7% ± 2.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 50.0% | 56.3% | +6.3 ± 0.7 | n/a |
| 0 | 33,496 | Grouped | 49.8% | 56.0% | +6.2 ± 0.7 | -0.1 ± 0.6 |
| 0 | 33,496 | Re-paired | 50.0% | 56.0% | +6.0 ± 0.7 | -0.3 ± 0.6 |
| 1 | 33,496 | One-shot | 49.9% | 56.5% | +6.6 ± 0.7 | n/a |
| 1 | 33,496 | Grouped | 50.0% | 56.1% | +6.1 ± 0.7 | -0.5 ± 0.5 |
| 1 | 33,496 | Re-paired | 49.9% | 56.1% | +6.1 ± 0.7 | -0.4 ± 0.5 |
| 2 | 33,496 | One-shot | 50.0% | 54.6% | +4.5 ± 0.7 | n/a |
| 2 | 33,496 | Grouped | 50.0% | 55.0% | +4.9 ± 0.7 | +0.4 ± 0.5 |
| 2 | 33,496 | Re-paired | 50.0% | 55.0% | +5.0 ± 0.6 | +0.4 ± 0.4 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 49.7% | 49.2% | -0.5 ± 5.2 | n/a |
| 0 | 642 | Grouped | 49.2% | 49.1% | -0.2 ± 4.5 | +0.3 ± 4.0 |
| 0 | 642 | Re-paired | 49.7% | 49.1% | -0.7 ± 4.3 | -0.2 ± 4.0 |
| 1 | 357 | One-shot | 49.2% | 44.3% | -4.9 ± 2.5 | n/a |
| 1 | 357 | Grouped | 50.8% | 45.7% | -5.1 ± 3.1 | -0.2 ± 2.9 |
| 1 | 357 | Re-paired | 49.2% | 45.7% | -3.5 ± 2.7 | +1.4 ± 2.5 |
| 2 | 434 | One-shot | 50.1% | 47.5% | -2.6 ± 4.1 | n/a |
| 2 | 434 | Grouped | 51.6% | 52.8% | +1.2 ± 2.8 | +3.8 ± 4.7 |
| 2 | 434 | Re-paired | 50.1% | 52.8% | +2.6 ± 2.9 | +5.3 ± 5.1 |

Scored: 86 windows, 9,714 cells, 12 draws per window. Model: 363,713 parameters.
