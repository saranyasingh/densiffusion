# traffic, SSSD, CSDI-size model, spans_third

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; the checkpoints of `traffic_sssd_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 67.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.318 | 0.02939 | 0.003805 | 0.06168 | 0.2037 |
| 0 | Grouped | 0.3122 | 0.02893 | 0.003629 | 0.06024 | 0.1982 |
| 0 | Re-paired | 0.3122 | 0.02893 | 0.003629 | 0.06024 | 0.1982 |
| 1 | One-shot | 0.2737 | 0.02477 | 0.003042 | 0.05515 | 0.1731 |
| 1 | Grouped | 0.2745 | 0.02493 | 0.003225 | 0.05679 | 0.1776 |
| 1 | Re-paired | 0.2745 | 0.02493 | 0.003225 | 0.05679 | 0.1786 |
| 2 | One-shot | 0.2907 | 0.02644 | 0.003404 | 0.05834 | 0.1975 |
| 2 | Grouped | 0.3025 | 0.02742 | 0.00356 | 0.05967 | 0.2062 |
| 2 | Re-paired | 0.3025 | 0.02742 | 0.00356 | 0.05967 | 0.2073 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.8% ± 2.6 | -1.6% ± 2.5 | -4.6% ± 4.0 | -2.3% ± 2.1 | -2.7% ± 3.8 |
| 0 | Re-paired | -1.8% ± 2.6 | -1.6% ± 2.5 | -4.6% ± 4.0 | -2.3% ± 2.1 | -2.7% ± 4.0 |
| 1 | Grouped | +0.3% ± 1.9 | +0.6% ± 1.7 | +6.0% ± 4.3 | +3.0% ± 2.1 | +2.6% ± 3.5 |
| 1 | Re-paired | +0.3% ± 1.9 | +0.6% ± 1.7 | +6.0% ± 4.3 | +3.0% ± 2.1 | +3.2% ± 3.4 |
| 2 | Grouped | +4.1% ± 2.1 | +3.7% ± 2.4 | +4.6% ± 3.8 | +2.3% ± 1.8 | +4.4% ± 2.5 |
| 2 | Re-paired | +4.1% ± 2.1 | +3.7% ± 2.4 | +4.6% ± 3.8 | +2.3% ± 1.8 | +5.0% ± 2.5 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 56.2% | 59.3% | +3.1 ± 1.0 | n/a |
| 0 | 33,496 | Grouped | 54.7% | 59.4% | +4.7 ± 1.1 | +1.6 ± 0.8 |
| 0 | 33,496 | Re-paired | 56.2% | 59.4% | +3.2 ± 1.1 | +0.1 ± 0.6 |
| 1 | 33,496 | One-shot | 58.2% | 61.2% | +3.0 ± 1.1 | n/a |
| 1 | 33,496 | Grouped | 58.9% | 61.2% | +2.3 ± 1.0 | -0.7 ± 0.9 |
| 1 | 33,496 | Re-paired | 58.2% | 61.2% | +3.0 ± 1.0 | -0.0 ± 0.8 |
| 2 | 33,496 | One-shot | 62.1% | 65.9% | +3.8 ± 1.3 | n/a |
| 2 | 33,496 | Grouped | 61.4% | 66.1% | +4.6 ± 1.3 | +0.8 ± 0.9 |
| 2 | 33,496 | Re-paired | 62.1% | 66.1% | +3.9 ± 1.4 | +0.2 ± 0.6 |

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

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 546,568 parameters.
