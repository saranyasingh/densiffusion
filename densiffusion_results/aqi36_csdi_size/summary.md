# aqi36, CSDI-size model

AQI-36 with CSDI's test cells and months; 64 wide, 4 layers, 8 heads; 70,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1175 | 9.876 | 340.1 | 18.44 | 0.06123 |
| 0 | Grouped | 0.1184 | 9.922 | 360.1 | 18.98 | 0.06094 |
| 0 | Re-paired | 0.1184 | 9.922 | 360.1 | 18.98 | 0.06325 |
| 1 | One-shot | 0.121 | 10.21 | 395.8 | 19.89 | 0.06677 |
| 1 | Grouped | 0.1211 | 10.27 | 383.5 | 19.58 | 0.06418 |
| 1 | Re-paired | 0.1211 | 10.27 | 383.5 | 19.58 | 0.06569 |
| 2 | One-shot | 0.1241 | 10.31 | 400.1 | 20 | 0.06868 |
| 2 | Grouped | 0.1287 | 10.69 | 449.8 | 21.21 | 0.07686 |
| 2 | Re-paired | 0.1287 | 10.69 | 449.8 | 21.21 | 0.07666 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.8% ± 3.8 | +0.5% ± 2.8 | +5.9% ± 12.1 | +2.9% ± 5.9 | -0.5% ± 9.0 |
| 0 | Re-paired | +0.8% ± 3.8 | +0.5% ± 2.8 | +5.9% ± 12.1 | +2.9% ± 5.9 | +3.3% ± 8.0 |
| 1 | Grouped | +0.1% ± 5.8 | +0.5% ± 4.5 | -3.1% ± 13.8 | -1.6% ± 7.0 | -3.9% ± 13.7 |
| 1 | Re-paired | +0.1% ± 5.8 | +0.5% ± 4.5 | -3.1% ± 13.8 | -1.6% ± 7.0 | -1.6% ± 14.5 |
| 2 | Grouped | +3.7% ± 2.5 | +3.7% ± 2.3 | +12.4% ± 6.6 | +6.0% ± 3.1 | +11.9% ± 5.5 |
| 2 | Re-paired | +3.7% ± 2.5 | +3.7% ± 2.3 | +12.4% ± 6.6 | +6.0% ± 3.1 | +11.6% ± 5.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 53.5% | 54.9% | +1.5 ± 0.8 | n/a |
| 0 | 237,166 | Grouped | 53.7% | 55.1% | +1.4 ± 0.6 | -0.1 ± 0.8 |
| 0 | 237,166 | Re-paired | 53.5% | 55.1% | +1.6 ± 0.7 | +0.2 ± 0.5 |
| 1 | 237,166 | One-shot | 55.9% | 55.7% | -0.2 ± 0.6 | n/a |
| 1 | 237,166 | Grouped | 54.5% | 55.3% | +0.8 ± 0.8 | +1.0 ± 0.6 |
| 1 | 237,166 | Re-paired | 55.9% | 55.3% | -0.6 ± 1.2 | -0.4 ± 0.8 |
| 2 | 237,166 | One-shot | 55.0% | 55.4% | +0.4 ± 0.7 | n/a |
| 2 | 237,166 | Grouped | 53.9% | 55.8% | +1.9 ± 0.9 | +1.5 ± 0.6 |
| 2 | 237,166 | Re-paired | 55.0% | 55.8% | +0.8 ± 0.6 | +0.4 ± 0.4 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 52.8% | 53.9% | +1.1 ± 1.0 | n/a |
| 0 | 22,416 | Grouped | 49.8% | 52.7% | +2.9 ± 1.0 | +1.8 ± 0.8 |
| 0 | 22,416 | Re-paired | 52.8% | 52.7% | -0.1 ± 1.1 | -1.1 ± 0.6 |
| 1 | 18,842 | One-shot | 54.0% | 55.0% | +1.1 ± 0.7 | n/a |
| 1 | 18,842 | Grouped | 49.8% | 54.3% | +4.5 ± 1.4 | +3.4 ± 1.2 |
| 1 | 18,842 | Re-paired | 54.0% | 54.3% | +0.3 ± 0.8 | -0.8 ± 0.7 |
| 2 | 21,221 | One-shot | 53.2% | 53.2% | -0.0 ± 1.1 | n/a |
| 2 | 21,221 | Grouped | 50.5% | 52.7% | +2.3 ± 1.7 | +2.3 ± 1.4 |
| 2 | 21,221 | Re-paired | 53.2% | 52.7% | -0.5 ± 1.0 | -0.5 ± 0.8 |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 414,081 parameters.
