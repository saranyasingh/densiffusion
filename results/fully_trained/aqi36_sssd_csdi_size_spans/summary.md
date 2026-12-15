# aqi36, SSSD, CSDI-size model, spans

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; the checkpoints of `aqi36_sssd_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1943 | 15.61 | 1084 | 32.92 | 0.124 |
| 0 | Grouped | 0.1869 | 15.07 | 1015 | 31.86 | 0.1179 |
| 0 | Re-paired | 0.1869 | 15.07 | 1015 | 31.86 | 0.118 |
| 1 | One-shot | 0.1796 | 14.56 | 943.6 | 30.72 | 0.1101 |
| 1 | Grouped | 0.1863 | 15.02 | 1022 | 31.97 | 0.1173 |
| 1 | Re-paired | 0.1863 | 15.02 | 1022 | 31.97 | 0.1168 |
| 2 | One-shot | 0.1903 | 15.27 | 1153 | 33.95 | 0.1216 |
| 2 | Grouped | 0.1869 | 14.93 | 1052 | 32.43 | 0.1181 |
| 2 | Re-paired | 0.1869 | 14.93 | 1052 | 32.43 | 0.1177 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -3.8% ± 3.8 | -3.5% ± 3.3 | -6.3% ± 8.4 | -3.2% ± 4.3 | -4.9% ± 6.1 |
| 0 | Re-paired | -3.8% ± 3.8 | -3.5% ± 3.3 | -6.3% ± 8.4 | -3.2% ± 4.3 | -4.8% ± 6.3 |
| 1 | Grouped | +3.7% ± 2.9 | +3.2% ± 3.1 | +8.3% ± 3.3 | +4.1% ± 1.6 | +6.5% ± 5.3 |
| 1 | Re-paired | +3.7% ± 2.9 | +3.2% ± 3.1 | +8.3% ± 3.3 | +4.1% ± 1.6 | +6.1% ± 5.3 |
| 2 | Grouped | -1.8% ± 3.9 | -2.3% ± 3.9 | -8.8% ± 5.7 | -4.5% ± 3.0 | -2.9% ± 6.0 |
| 2 | Re-paired | -1.8% ± 3.9 | -2.3% ± 3.9 | -8.8% ± 5.7 | -4.5% ± 3.0 | -3.2% ± 6.0 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 56.8% | 57.7% | +0.9 ± 1.5 | n/a |
| 0 | 237,166 | Grouped | 56.7% | 58.0% | +1.3 ± 1.6 | +0.4 ± 1.3 |
| 0 | 237,166 | Re-paired | 56.8% | 58.0% | +1.2 ± 1.4 | +0.3 ± 0.6 |
| 1 | 237,166 | One-shot | 57.2% | 57.9% | +0.7 ± 1.8 | n/a |
| 1 | 237,166 | Grouped | 55.8% | 57.5% | +1.8 ± 1.9 | +1.1 ± 0.5 |
| 1 | 237,166 | Re-paired | 57.2% | 57.5% | +0.4 ± 1.9 | -0.3 ± 0.4 |
| 2 | 237,166 | One-shot | 55.8% | 57.6% | +1.7 ± 1.6 | n/a |
| 2 | 237,166 | Grouped | 56.2% | 57.7% | +1.6 ± 1.4 | -0.2 ± 0.8 |
| 2 | 237,166 | Re-paired | 55.8% | 57.7% | +1.9 ± 1.3 | +0.2 ± 0.5 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 0 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 0 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 1 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 1 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 1 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 2 | 0 | One-shot | 0.0% | 0.0% | +nan ± nan | n/a |
| 2 | 0 | Grouped | 0.0% | 0.0% | +nan ± nan | +nan ± nan |
| 2 | 0 | Re-paired | 0.0% | 0.0% | +nan ± nan | +nan ± nan |

Scored: 82 windows, 20,434 cells, 4 draws per window. Model: 578,852 parameters.
