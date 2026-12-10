# traffic, CSDI-size model, spans_third

CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series; the checkpoints of `traffic_csdi_size`, sampled with --group-mode spans, --grouped-sample-steps 17.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.3925 | 0.03849 | 0.005303 | 0.07282 | 0.3503 |
| 0 | Grouped | 0.3722 | 0.03671 | 0.005243 | 0.07241 | 0.3298 |
| 0 | Re-paired | 0.3722 | 0.03671 | 0.005243 | 0.07241 | 0.3321 |
| 1 | One-shot | 0.3414 | 0.03384 | 0.004747 | 0.0689 | 0.2869 |
| 1 | Grouped | 0.331 | 0.03266 | 0.004674 | 0.06837 | 0.2787 |
| 1 | Re-paired | 0.331 | 0.03266 | 0.004674 | 0.06837 | 0.2795 |
| 2 | One-shot | 0.3291 | 0.03331 | 0.004767 | 0.06904 | 0.2775 |
| 2 | Grouped | 0.335 | 0.03315 | 0.004769 | 0.06906 | 0.2911 |
| 2 | Re-paired | 0.335 | 0.03315 | 0.004769 | 0.06906 | 0.2928 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | -5.2% ± 2.9 | -4.6% ± 2.7 | -1.1% ± 5.2 | -0.6% ± 2.6 | -5.9% ± 3.5 |
| 0 | Re-paired | -5.2% ± 2.9 | -4.6% ± 2.7 | -1.1% ± 5.2 | -0.6% ± 2.6 | -5.2% ± 3.5 |
| 1 | Grouped | -3.0% ± 2.3 | -3.5% ± 2.2 | -1.5% ± 3.6 | -0.8% ± 1.8 | -2.9% ± 2.9 |
| 1 | Re-paired | -3.0% ± 2.3 | -3.5% ± 2.2 | -1.5% ± 3.6 | -0.8% ± 1.8 | -2.6% ± 3.0 |
| 2 | Grouped | +1.8% ± 2.7 | -0.5% ± 2.6 | +0.1% ± 4.6 | +0.0% ± 2.3 | +4.9% ± 3.9 |
| 2 | Re-paired | +1.8% ± 2.7 | -0.5% ± 2.6 | +0.1% ± 4.6 | +0.0% ± 2.3 | +5.5% ± 3.9 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 33,496 | One-shot | 75.2% | 78.5% | +3.3 ± 1.2 | n/a |
| 0 | 33,496 | Grouped | 79.9% | 77.7% | -2.2 ± 1.1 | -5.5 ± 1.2 |
| 0 | 33,496 | Re-paired | 75.2% | 77.7% | +2.5 ± 1.2 | -0.8 ± 1.1 |
| 1 | 33,496 | One-shot | 76.0% | 74.6% | -1.5 ± 1.1 | n/a |
| 1 | 33,496 | Grouped | 77.7% | 74.0% | -3.7 ± 1.2 | -2.2 ± 1.1 |
| 1 | 33,496 | Re-paired | 76.0% | 74.0% | -2.1 ± 1.2 | -0.6 ± 0.9 |
| 2 | 33,496 | One-shot | 75.7% | 75.1% | -0.6 ± 1.0 | n/a |
| 2 | 33,496 | Grouped | 78.2% | 76.3% | -1.9 ± 1.1 | -1.2 ± 1.3 |
| 2 | 33,496 | Re-paired | 75.7% | 76.3% | +0.6 ± 1.0 | +1.2 ± 1.0 |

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

Scored: 86 windows, 9,714 cells, 4 draws per window. Model: 413,633 parameters.
