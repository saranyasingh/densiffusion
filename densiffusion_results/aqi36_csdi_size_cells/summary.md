# aqi36, CSDI-size model, cells

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; the checkpoints of `aqi36_csdi_size`, sampled with --group-mode cells.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1175 | 9.876 | 340.1 | 18.44 | 0.06123 |
| 0 | Grouped | 0.2059 | 16.63 | 1112 | 33.35 | 0.1564 |
| 0 | Re-paired | 0.2059 | 16.63 | 1112 | 33.35 | 0.1531 |
| 1 | One-shot | 0.121 | 10.21 | 395.8 | 19.89 | 0.06677 |
| 1 | Grouped | 0.2237 | 17.91 | 1271 | 35.65 | 0.1746 |
| 1 | Re-paired | 0.2237 | 17.91 | 1271 | 35.65 | 0.1702 |
| 2 | One-shot | 0.1241 | 10.31 | 400.1 | 20 | 0.06868 |
| 2 | Grouped | 0.2088 | 16.77 | 1142 | 33.79 | 0.1586 |
| 2 | Re-paired | 0.2088 | 16.77 | 1142 | 33.79 | 0.1549 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +75.3% ± 28.9 | +68.4% ± 24.9 | +226.9% ± 140.6 | +80.8% ± 38.9 | +155.5% ± 62.3 |
| 0 | Re-paired | +75.3% ± 28.9 | +68.4% ± 24.9 | +226.9% ± 140.6 | +80.8% ± 38.9 | +150.1% ± 61.2 |
| 1 | Grouped | +84.9% ± 33.6 | +75.4% ± 27.9 | +221.1% ± 144.8 | +79.2% ± 40.4 | +161.5% ± 69.9 |
| 1 | Re-paired | +84.9% ± 33.6 | +75.4% ± 27.9 | +221.1% ± 144.8 | +79.2% ± 40.4 | +155.0% ± 68.9 |
| 2 | Grouped | +68.2% ± 26.5 | +62.6% ± 23.3 | +185.4% ± 113.0 | +68.9% ± 33.5 | +130.9% ± 51.4 |
| 2 | Re-paired | +68.2% ± 26.5 | +62.6% ± 23.3 | +185.4% ± 113.0 | +68.9% ± 33.5 | +125.6% ± 51.0 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 53.5% | 54.9% | +1.5 ± 0.8 | n/a |
| 0 | 237,166 | Grouped | 50.6% | 61.2% | +10.6 ± 2.2 | +9.1 ± 2.0 |
| 0 | 237,166 | Re-paired | 53.5% | 61.2% | +7.7 ± 1.7 | +6.3 ± 1.6 |
| 1 | 237,166 | One-shot | 55.9% | 55.7% | -0.2 ± 0.6 | n/a |
| 1 | 237,166 | Grouped | 50.7% | 62.7% | +12.0 ± 2.1 | +12.3 ± 2.3 |
| 1 | 237,166 | Re-paired | 55.9% | 62.7% | +6.8 ± 1.9 | +7.0 ± 1.7 |
| 2 | 237,166 | One-shot | 55.0% | 55.4% | +0.4 ± 0.7 | n/a |
| 2 | 237,166 | Grouped | 50.6% | 60.9% | +10.3 ± 2.1 | +9.9 ± 2.1 |
| 2 | 237,166 | Re-paired | 55.0% | 60.9% | +5.9 ± 1.7 | +5.5 ± 1.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 157,926 | One-shot | 53.5% | 55.0% | +1.4 ± 0.8 | n/a |
| 0 | 157,926 | Grouped | 49.9% | 61.1% | +11.3 ± 2.2 | +9.8 ± 2.1 |
| 0 | 157,926 | Re-paired | 53.5% | 61.1% | +7.6 ± 1.7 | +6.2 ± 1.6 |
| 1 | 158,597 | One-shot | 55.9% | 55.9% | -0.1 ± 0.6 | n/a |
| 1 | 158,597 | Grouped | 50.1% | 62.7% | +12.6 ± 2.2 | +12.7 ± 2.4 |
| 1 | 158,597 | Re-paired | 55.9% | 62.7% | +6.7 ± 1.9 | +6.8 ± 1.7 |
| 2 | 158,079 | One-shot | 55.0% | 55.5% | +0.5 ± 0.7 | n/a |
| 2 | 158,079 | Grouped | 50.1% | 60.9% | +10.8 ± 2.1 | +10.3 ± 2.1 |
| 2 | 158,079 | Re-paired | 55.0% | 60.9% | +5.9 ± 1.7 | +5.4 ± 1.5 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 414,081 parameters.
