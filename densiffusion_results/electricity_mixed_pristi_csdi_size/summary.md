# electricity_mixed, PriSTI, CSDI-size model

LSTNet electricity, 8 clients; gap mask; scored on the last 15%; 64 wide, 4 layers, 8 heads; 9,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.0831 | 1917 | 1.957e+07 | 4424 | 0.06336 |
| 0 | Grouped | 0.07146 | 1653 | 1.475e+07 | 3841 | 0.04813 |
| 0 | Re-paired | 0.07146 | 1653 | 1.475e+07 | 3841 | 0.04784 |
| 1 | One-shot | 0.07774 | 1810 | 1.818e+07 | 4264 | 0.05564 |
| 1 | Grouped | 0.06975 | 1622 | 1.447e+07 | 3803 | 0.04708 |
| 1 | Re-paired | 0.06975 | 1622 | 1.447e+07 | 3803 | 0.04682 |
| 2 | One-shot | 0.08093 | 1889 | 1.872e+07 | 4327 | 0.05943 |
| 2 | Grouped | 0.07014 | 1641 | 1.461e+07 | 3822 | 0.04673 |
| 2 | Re-paired | 0.07014 | 1641 | 1.461e+07 | 3822 | 0.04639 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -14.0% ± 4.5 | -13.8% ± 4.4 | -24.6% ± 15.1 | -13.2% ± 8.7 | -24.0% ± 6.4 |
| 0 | Re-paired | -14.0% ± 4.5 | -13.8% ± 4.4 | -24.6% ± 15.1 | -13.2% ± 8.7 | -24.5% ± 6.4 |
| 1 | Grouped | -10.3% ± 3.6 | -10.4% ± 3.5 | -20.4% ± 10.4 | -10.8% ± 5.8 | -15.4% ± 5.7 |
| 1 | Re-paired | -10.3% ± 3.6 | -10.4% ± 3.5 | -20.4% ± 10.4 | -10.8% ± 5.8 | -15.8% ± 5.8 |
| 2 | Grouped | -13.3% ± 3.8 | -13.1% ± 4.0 | -22.0% ± 13.7 | -11.7% ± 7.8 | -21.4% ± 5.4 |
| 2 | Re-paired | -13.3% ± 3.8 | -13.1% ± 4.0 | -22.0% ± 13.7 | -11.7% ± 7.8 | -21.9% ± 5.3 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 20,084 | One-shot | 50.3% | 60.0% | +9.7 ± 1.3 | n/a |
| 0 | 20,084 | Grouped | 50.2% | 54.3% | +4.1 ± 1.0 | -5.6 ± 1.4 |
| 0 | 20,084 | Re-paired | 50.3% | 54.3% | +4.0 ± 1.0 | -5.7 ± 1.2 |
| 1 | 20,084 | One-shot | 49.9% | 57.5% | +7.6 ± 1.1 | n/a |
| 1 | 20,084 | Grouped | 49.5% | 55.1% | +5.5 ± 1.0 | -2.1 ± 1.0 |
| 1 | 20,084 | Re-paired | 49.9% | 55.1% | +5.2 ± 0.9 | -2.4 ± 1.0 |
| 2 | 20,084 | One-shot | 50.4% | 58.7% | +8.3 ± 1.2 | n/a |
| 2 | 20,084 | Grouped | 50.2% | 54.0% | +3.8 ± 1.0 | -4.5 ± 1.1 |
| 2 | 20,084 | Re-paired | 50.4% | 54.0% | +3.6 ± 1.0 | -4.7 ± 0.9 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 623 | One-shot | 51.2% | 60.2% | +9.0 ± 4.4 | n/a |
| 0 | 623 | Grouped | 51.2% | 53.0% | +1.8 ± 3.1 | -7.2 ± 2.1 |
| 0 | 623 | Re-paired | 51.2% | 53.0% | +1.8 ± 3.1 | -7.2 ± 3.1 |
| 1 | 889 | One-shot | 50.0% | 62.2% | +12.2 ± 5.3 | n/a |
| 1 | 889 | Grouped | 48.6% | 61.2% | +12.6 ± 4.6 | +0.4 ± 2.2 |
| 1 | 889 | Re-paired | 50.0% | 61.2% | +11.2 ± 3.9 | -1.0 ± 2.5 |
| 2 | 350 | One-shot | 49.6% | 60.9% | +11.3 ± 2.6 | n/a |
| 2 | 350 | Grouped | 51.1% | 54.0% | +2.9 ± 3.3 | -8.4 ± 1.8 |
| 2 | 350 | Re-paired | 49.6% | 54.0% | +4.4 ± 3.4 | -6.9 ± 1.6 |

Scored: 54 windows, 5,781 cells, 4 draws per window. Model: 363,713 parameters.
