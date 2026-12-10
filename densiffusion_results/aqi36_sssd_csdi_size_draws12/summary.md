# aqi36, SSSD, CSDI-size model, draws12

CSDI's air-quality test: AQI-36, 36 stations; the test cells and test months (3, 6, 9, 12) of CSDI; 36-hour windows; the checkpoints of `aqi36_sssd_csdi_size`, sampled with --n-samples 12.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.1761 | 14.81 | 1048 | 32.37 | 0.113 |
| 0 | Grouped | 0.1949 | 16.09 | 1102 | 33.19 | 0.1291 |
| 0 | Re-paired | 0.1949 | 16.09 | 1102 | 33.19 | 0.1281 |
| 1 | One-shot | 0.1714 | 14.4 | 972.1 | 31.18 | 0.1055 |
| 1 | Grouped | 0.1924 | 15.9 | 1083 | 32.9 | 0.1256 |
| 1 | Re-paired | 0.1924 | 15.9 | 1083 | 32.9 | 0.1259 |
| 2 | One-shot | 0.1759 | 14.61 | 1067 | 32.66 | 0.1126 |
| 2 | Grouped | 0.1955 | 16.06 | 1228 | 35.04 | 0.1302 |
| 2 | Re-paired | 0.1955 | 16.06 | 1228 | 35.04 | 0.13 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +10.7% ± 3.3 | +8.6% ± 3.3 | +5.2% ± 2.9 | +2.5% ± 1.4 | +14.3% ± 6.2 |
| 0 | Re-paired | +10.7% ± 3.3 | +8.6% ± 3.3 | +5.2% ± 2.9 | +2.5% ± 1.4 | +13.4% ± 6.1 |
| 1 | Grouped | +12.2% ± 2.7 | +10.4% ± 2.6 | +11.4% ± 4.2 | +5.5% ± 2.0 | +19.1% ± 6.4 |
| 1 | Re-paired | +12.2% ± 2.7 | +10.4% ± 2.6 | +11.4% ± 4.2 | +5.5% ± 2.0 | +19.4% ± 6.3 |
| 2 | Grouped | +11.1% ± 2.8 | +9.9% ± 2.5 | +15.1% ± 2.6 | +7.3% ± 1.2 | +15.6% ± 4.5 |
| 2 | Re-paired | +11.1% ± 2.8 | +9.9% ± 2.5 | +15.1% ± 2.6 | +7.3% ± 1.2 | +15.4% ± 4.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 237,166 | One-shot | 57.2% | 57.7% | +0.5 ± 1.2 | n/a |
| 0 | 237,166 | Grouped | 55.8% | 59.6% | +3.8 ± 1.5 | +3.3 ± 0.7 |
| 0 | 237,166 | Re-paired | 57.2% | 59.6% | +2.4 ± 1.3 | +1.8 ± 0.6 |
| 1 | 237,166 | One-shot | 56.2% | 57.6% | +1.4 ± 1.5 | n/a |
| 1 | 237,166 | Grouped | 55.8% | 59.3% | +3.6 ± 1.4 | +2.2 ± 0.7 |
| 1 | 237,166 | Re-paired | 56.2% | 59.3% | +3.1 ± 1.5 | +1.7 ± 0.5 |
| 2 | 237,166 | One-shot | 56.4% | 57.6% | +1.2 ± 1.5 | n/a |
| 2 | 237,166 | Grouped | 55.9% | 59.2% | +3.2 ± 1.7 | +2.0 ± 0.8 |
| 2 | 237,166 | Re-paired | 56.4% | 59.2% | +2.8 ± 1.6 | +1.6 ± 0.6 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 22,416 | One-shot | 55.8% | 55.8% | -0.0 ± 1.0 | n/a |
| 0 | 22,416 | Grouped | 49.9% | 59.9% | +10.0 ± 2.1 | +10.0 ± 1.9 |
| 0 | 22,416 | Re-paired | 55.8% | 59.9% | +4.0 ± 1.5 | +4.1 ± 1.2 |
| 1 | 18,842 | One-shot | 55.0% | 54.8% | -0.2 ± 1.2 | n/a |
| 1 | 18,842 | Grouped | 49.8% | 59.4% | +9.6 ± 2.1 | +9.8 ± 1.5 |
| 1 | 18,842 | Re-paired | 55.0% | 59.4% | +4.4 ± 1.2 | +4.6 ± 1.0 |
| 2 | 21,221 | One-shot | 54.9% | 55.9% | +1.0 ± 1.5 | n/a |
| 2 | 21,221 | Grouped | 50.0% | 60.3% | +10.3 ± 2.6 | +9.2 ± 2.3 |
| 2 | 21,221 | Re-paired | 54.9% | 60.3% | +5.4 ± 1.8 | +4.4 ± 1.8 |

Scored: 82 windows, 20,434 cells, 12 draws per window. Model: 578,852 parameters.
