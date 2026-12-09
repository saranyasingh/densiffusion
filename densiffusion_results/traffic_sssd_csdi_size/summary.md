# traffic, SSSD, CSDI-size model

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; 64 wide, 4 layers, 8 heads; 35,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3112 | 0.02909 | 0.003972 | 0.06302 | 0.2101 |
| 0 | Grouped | 0.315 | 0.02893 | 0.003882 | 0.06231 | 0.2148 |
| 0 | Re-paired | 0.315 | 0.02893 | 0.003882 | 0.06231 | 0.2156 |
| 1 | One-shot | 0.2706 | 0.02461 | 0.002981 | 0.0546 | 0.1711 |
| 1 | Grouped | 0.2745 | 0.02504 | 0.003159 | 0.0562 | 0.1833 |
| 1 | Re-paired | 0.2745 | 0.02504 | 0.003159 | 0.0562 | 0.1848 |
| 2 | One-shot | 0.2769 | 0.02531 | 0.003131 | 0.05595 | 0.1967 |
| 2 | Grouped | 0.3027 | 0.02753 | 0.003474 | 0.05894 | 0.2163 |
| 2 | Re-paired | 0.3027 | 0.02753 | 0.003474 | 0.05894 | 0.2163 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.2% ± 2.5 | -0.5% ± 2.7 | -2.3% ± 4.5 | -1.1% ± 2.3 | +2.2% ± 4.0 |
| 0 | Re-paired | +1.2% ± 2.5 | -0.5% ± 2.7 | -2.3% ± 4.5 | -1.1% ± 2.3 | +2.6% ± 4.0 |
| 1 | Grouped | +1.5% ± 2.0 | +1.7% ± 1.8 | +6.0% ± 3.5 | +2.9% ± 1.7 | +7.2% ± 3.7 |
| 1 | Re-paired | +1.5% ± 2.0 | +1.7% ± 1.8 | +6.0% ± 3.5 | +2.9% ± 1.7 | +8.0% ± 3.7 |
| 2 | Grouped | +9.3% ± 2.1 | +8.8% ± 2.1 | +11.0% ± 3.7 | +5.3% ± 1.8 | +9.9% ± 3.4 |
| 2 | Re-paired | +9.3% ± 2.1 | +8.8% ± 2.1 | +11.0% ± 3.7 | +5.3% ± 1.8 | +10.0% ± 3.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 55.8% | 60.6% | +4.9 ± 0.9 | n/a |
| 0 | 33,496 | Grouped | 54.6% | 61.6% | +7.0 ± 1.0 | +2.1 ± 0.7 |
| 0 | 33,496 | Re-paired | 55.8% | 61.6% | +5.8 ± 1.0 | +0.9 ± 0.6 |
| 1 | 33,496 | One-shot | 58.4% | 62.0% | +3.7 ± 1.1 | n/a |
| 1 | 33,496 | Grouped | 58.9% | 62.5% | +3.6 ± 0.9 | -0.0 ± 0.8 |
| 1 | 33,496 | Re-paired | 58.4% | 62.5% | +4.1 ± 1.1 | +0.5 ± 0.7 |
| 2 | 33,496 | One-shot | 63.2% | 65.4% | +2.2 ± 1.2 | n/a |
| 2 | 33,496 | Grouped | 60.9% | 66.3% | +5.4 ± 1.1 | +3.1 ± 1.0 |
| 2 | 33,496 | Re-paired | 63.2% | 66.3% | +3.1 ± 1.2 | +0.9 ± 0.7 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 642 | One-shot | 54.0% | 59.2% | +5.2 ± 7.2 | n/a |
| 0 | 642 | Grouped | 49.8% | 64.6% | +14.8 ± 6.0 | +9.6 ± 6.1 |
| 0 | 642 | Re-paired | 54.0% | 64.6% | +10.7 ± 4.8 | +5.5 ± 6.3 |
| 1 | 357 | One-shot | 60.1% | 58.0% | -2.1 ± 4.0 | n/a |
| 1 | 357 | Grouped | 49.3% | 58.3% | +9.0 ± 7.0 | +11.1 ± 6.7 |
| 1 | 357 | Re-paired | 60.1% | 58.3% | -1.8 ± 5.5 | +0.3 ± 5.7 |
| 2 | 434 | One-shot | 68.3% | 65.9% | -2.4 ± 5.2 | n/a |
| 2 | 434 | Grouped | 50.2% | 65.4% | +15.2 ± 4.5 | +17.6 ± 4.6 |
| 2 | 434 | Re-paired | 68.3% | 65.4% | -2.9 ± 6.5 | -0.5 ± 5.8 |

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 546,568 parameters.
