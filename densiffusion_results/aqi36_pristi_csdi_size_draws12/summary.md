# aqi36, PriSTI, CSDI-size model, draws12

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; the checkpoints of `aqi36_pristi_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1645 | 14.69 | 743.6 | 27.27 | 0.1196 |
| 0 | Grouped | 0.1661 | 15.01 | 768.5 | 27.72 | 0.1188 |
| 0 | Re-paired | 0.1661 | 15.01 | 768.5 | 27.72 | 0.119 |
| 1 | One-shot | 0.1657 | 14.87 | 752.3 | 27.43 | 0.1236 |
| 1 | Grouped | 0.1682 | 15.05 | 774.7 | 27.83 | 0.1229 |
| 1 | Re-paired | 0.1682 | 15.05 | 774.7 | 27.83 | 0.1233 |
| 2 | One-shot | 0.1658 | 14.87 | 760.3 | 27.57 | 0.1214 |
| 2 | Grouped | 0.1659 | 14.84 | 744.7 | 27.29 | 0.122 |
| 2 | Re-paired | 0.1659 | 14.84 | 744.7 | 27.29 | 0.1218 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.0% ± 0.9 | +2.2% ± 1.2 | +3.4% ± 2.9 | +1.7% ± 1.4 | -0.7% ± 1.9 |
| 0 | Re-paired | +1.0% ± 0.9 | +2.2% ± 1.2 | +3.4% ± 2.9 | +1.7% ± 1.4 | -0.5% ± 1.5 |
| 1 | Grouped | +1.5% ± 1.4 | +1.2% ± 1.4 | +3.0% ± 3.2 | +1.5% ± 1.6 | -0.6% ± 2.6 |
| 1 | Re-paired | +1.5% ± 1.4 | +1.2% ± 1.4 | +3.0% ± 3.2 | +1.5% ± 1.6 | -0.3% ± 2.4 |
| 2 | Grouped | +0.1% ± 1.0 | -0.2% ± 1.1 | -2.1% ± 3.0 | -1.0% ± 1.5 | +0.5% ± 1.9 |
| 2 | Re-paired | +0.1% ± 1.0 | -0.2% ± 1.1 | -2.1% ± 3.0 | -1.0% ± 1.5 | +0.3% ± 1.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 50.1% | 56.7% | +6.7 ± 1.2 | n/a |
| 0 | 237,166 | Grouped | 50.0% | 57.2% | +7.2 ± 1.2 | +0.5 ± 0.2 |
| 0 | 237,166 | Re-paired | 50.1% | 57.2% | +7.1 ± 1.2 | +0.4 ± 0.2 |
| 1 | 237,166 | One-shot | 50.0% | 57.0% | +7.0 ± 1.2 | n/a |
| 1 | 237,166 | Grouped | 50.0% | 57.0% | +7.0 ± 1.2 | +0.0 ± 0.2 |
| 1 | 237,166 | Re-paired | 50.0% | 57.0% | +7.1 ± 1.2 | +0.1 ± 0.2 |
| 2 | 237,166 | One-shot | 50.1% | 56.6% | +6.5 ± 1.2 | n/a |
| 2 | 237,166 | Grouped | 50.0% | 56.8% | +6.8 ± 1.2 | +0.3 ± 0.3 |
| 2 | 237,166 | Re-paired | 50.1% | 56.8% | +6.8 ± 1.2 | +0.3 ± 0.3 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 50.0% | 55.3% | +5.3 ± 1.4 | n/a |
| 0 | 22,416 | Grouped | 50.1% | 54.3% | +4.2 ± 1.5 | -1.1 ± 0.6 |
| 0 | 22,416 | Re-paired | 50.0% | 54.3% | +4.3 ± 1.5 | -1.0 ± 0.6 |
| 1 | 18,842 | One-shot | 50.0% | 55.4% | +5.4 ± 1.4 | n/a |
| 1 | 18,842 | Grouped | 49.9% | 53.7% | +3.8 ± 1.6 | -1.7 ± 0.9 |
| 1 | 18,842 | Re-paired | 50.0% | 53.7% | +3.7 ± 1.5 | -1.7 ± 0.8 |
| 2 | 21,221 | One-shot | 50.0% | 54.8% | +4.8 ± 1.3 | n/a |
| 2 | 21,221 | Grouped | 50.0% | 53.6% | +3.6 ± 1.4 | -1.2 ± 0.8 |
| 2 | 21,221 | Re-paired | 50.0% | 53.6% | +3.5 ± 1.4 | -1.3 ± 0.8 |

Scored: 82 windows, 20,434 cells, 12 draws per window. Model: 364,161 parameters.
