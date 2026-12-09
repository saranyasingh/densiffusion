# aqi36, CSDI-size model, below30

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; the checkpoints of `aqi36_csdi_size`, sampled with --group-below 30.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1175 | 9.876 | 340.1 | 18.44 | 0.06123 |
| 0 | Grouped | 0.118 | 9.972 | 343.2 | 18.52 | 0.06124 |
| 0 | Re-paired | 0.118 | 9.972 | 343.2 | 18.52 | 0.06312 |
| 1 | One-shot | 0.121 | 10.21 | 395.8 | 19.89 | 0.06677 |
| 1 | Grouped | 0.1263 | 10.47 | 412.1 | 20.3 | 0.07182 |
| 1 | Re-paired | 0.1263 | 10.47 | 412.1 | 20.3 | 0.0735 |
| 2 | One-shot | 0.1241 | 10.31 | 400.1 | 20 | 0.06868 |
| 2 | Grouped | 0.1249 | 10.44 | 412.6 | 20.31 | 0.07148 |
| 2 | Re-paired | 0.1249 | 10.44 | 412.6 | 20.31 | 0.07139 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.5% ± 3.6 | +1.0% ± 2.8 | +0.9% ± 8.3 | +0.4% ± 4.1 | +0.0% ± 9.3 |
| 0 | Re-paired | +0.5% ± 3.6 | +1.0% ± 2.8 | +0.9% ± 8.3 | +0.4% ± 4.1 | +3.1% ± 8.2 |
| 1 | Grouped | +4.4% ± 4.0 | +2.5% ± 3.3 | +4.1% ± 11.9 | +2.0% ± 5.8 | +7.6% ± 10.3 |
| 1 | Re-paired | +4.4% ± 4.0 | +2.5% ± 3.3 | +4.1% ± 11.9 | +2.0% ± 5.8 | +10.1% ± 10.9 |
| 2 | Grouped | +0.6% ± 1.7 | +1.2% ± 1.4 | +3.1% ± 3.7 | +1.5% ± 1.8 | +4.1% ± 4.4 |
| 2 | Re-paired | +0.6% ± 1.7 | +1.2% ± 1.4 | +3.1% ± 3.7 | +1.5% ± 1.8 | +4.0% ± 4.4 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 53.5% | 54.9% | +1.5 ± 0.8 | n/a |
| 0 | 237,166 | Grouped | 54.0% | 55.4% | +1.4 ± 0.7 | -0.1 ± 0.8 |
| 0 | 237,166 | Re-paired | 53.5% | 55.4% | +1.9 ± 0.8 | +0.4 ± 0.6 |
| 1 | 237,166 | One-shot | 55.9% | 55.7% | -0.2 ± 0.6 | n/a |
| 1 | 237,166 | Grouped | 54.6% | 55.8% | +1.2 ± 0.7 | +1.4 ± 0.7 |
| 1 | 237,166 | Re-paired | 55.9% | 55.8% | -0.1 ± 0.8 | +0.1 ± 0.4 |
| 2 | 237,166 | One-shot | 55.0% | 55.4% | +0.4 ± 0.7 | n/a |
| 2 | 237,166 | Grouped | 54.2% | 55.7% | +1.5 ± 0.8 | +1.1 ± 0.6 |
| 2 | 237,166 | Re-paired | 55.0% | 55.7% | +0.7 ± 0.7 | +0.3 ± 0.4 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 52.8% | 53.9% | +1.1 ± 1.0 | n/a |
| 0 | 22,416 | Grouped | 50.0% | 53.2% | +3.2 ± 1.1 | +2.1 ± 0.8 |
| 0 | 22,416 | Re-paired | 52.8% | 53.2% | +0.4 ± 1.1 | -0.6 ± 0.6 |
| 1 | 18,842 | One-shot | 54.0% | 55.0% | +1.1 ± 0.7 | n/a |
| 1 | 18,842 | Grouped | 49.1% | 53.9% | +4.8 ± 1.3 | +3.8 ± 1.2 |
| 1 | 18,842 | Re-paired | 54.0% | 53.9% | -0.0 ± 0.7 | -1.1 ± 0.7 |
| 2 | 21,221 | One-shot | 53.2% | 53.2% | -0.0 ± 1.1 | n/a |
| 2 | 21,221 | Grouped | 49.9% | 51.9% | +2.1 ± 1.8 | +2.1 ± 1.1 |
| 2 | 21,221 | Re-paired | 53.2% | 51.9% | -1.3 ± 1.2 | -1.3 ± 0.6 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 414,081 parameters.
