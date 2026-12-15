# traffic, SSSD, CSDI-size model, spans

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; the checkpoints of `traffic_sssd_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.318 | 0.02939 | 0.003805 | 0.06168 | 0.2037 |
| 0 | Grouped | 0.3126 | 0.02884 | 0.003669 | 0.06057 | 0.1986 |
| 0 | Re-paired | 0.3126 | 0.02884 | 0.003669 | 0.06057 | 0.1982 |
| 1 | One-shot | 0.2737 | 0.02477 | 0.003042 | 0.05515 | 0.1731 |
| 1 | Grouped | 0.2752 | 0.02514 | 0.003206 | 0.05663 | 0.1791 |
| 1 | Re-paired | 0.2752 | 0.02514 | 0.003206 | 0.05663 | 0.18 |
| 2 | One-shot | 0.2907 | 0.02644 | 0.003404 | 0.05834 | 0.1975 |
| 2 | Grouped | 0.3033 | 0.02755 | 0.003602 | 0.06002 | 0.2082 |
| 2 | Re-paired | 0.3033 | 0.02755 | 0.003602 | 0.06002 | 0.2092 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -1.7% ± 2.7 | -1.9% ± 2.6 | -3.6% ± 4.4 | -1.8% ± 2.2 | -2.5% ± 4.1 |
| 0 | Re-paired | -1.7% ± 2.7 | -1.9% ± 2.6 | -3.6% ± 4.4 | -1.8% ± 2.2 | -2.7% ± 4.2 |
| 1 | Grouped | +0.5% ± 1.8 | +1.5% ± 1.6 | +5.4% ± 3.6 | +2.7% ± 1.7 | +3.5% ± 3.3 |
| 1 | Re-paired | +0.5% ± 1.8 | +1.5% ± 1.6 | +5.4% ± 3.6 | +2.7% ± 1.7 | +4.0% ± 3.2 |
| 2 | Grouped | +4.4% ± 2.1 | +4.2% ± 2.3 | +5.8% ± 3.6 | +2.9% ± 1.8 | +5.4% ± 2.6 |
| 2 | Re-paired | +4.4% ± 2.1 | +4.2% ± 2.3 | +5.8% ± 3.6 | +2.9% ± 1.8 | +5.9% ± 2.6 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 56.2% | 59.3% | +3.1 ± 1.0 | n/a |
| 0 | 33,496 | Grouped | 54.9% | 59.5% | +4.6 ± 1.0 | +1.5 ± 0.8 |
| 0 | 33,496 | Re-paired | 56.2% | 59.5% | +3.3 ± 1.1 | +0.2 ± 0.6 |
| 1 | 33,496 | One-shot | 58.2% | 61.2% | +3.0 ± 1.1 | n/a |
| 1 | 33,496 | Grouped | 58.8% | 61.5% | +2.7 ± 0.9 | -0.3 ± 0.9 |
| 1 | 33,496 | Re-paired | 58.2% | 61.5% | +3.3 ± 1.0 | +0.3 ± 0.7 |
| 2 | 33,496 | One-shot | 62.1% | 65.9% | +3.8 ± 1.3 | n/a |
| 2 | 33,496 | Grouped | 61.1% | 66.4% | +5.3 ± 1.3 | +1.5 ± 0.9 |
| 2 | 33,496 | Re-paired | 62.1% | 66.4% | +4.3 ± 1.4 | +0.5 ± 0.6 |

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
