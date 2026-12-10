# physionet, SSSD, CSDI-size model, spans

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; the checkpoints of `physionet_sssd_csdi_size`, sampled with --group-mode spans.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.5847 | 0.5247 | 0.94 | 0.9696 | 0.5326 |
| 0 | Grouped | 0.5863 | 0.5252 | 0.9499 | 0.9746 | 0.532 |
| 0 | Re-paired | 0.5863 | 0.5252 | 0.9499 | 0.9746 | 0.5332 |
| 1 | One-shot | 0.5961 | 0.537 | 0.9847 | 0.9923 | 0.5379 |
| 1 | Grouped | 0.5979 | 0.5388 | 0.9947 | 0.9974 | 0.5329 |
| 1 | Re-paired | 0.5979 | 0.5388 | 0.9947 | 0.9974 | 0.5329 |
| 2 | One-shot | 0.5806 | 0.5225 | 0.9295 | 0.9641 | 0.5204 |
| 2 | Grouped | 0.5859 | 0.5263 | 0.9508 | 0.9751 | 0.5308 |
| 2 | Re-paired | 0.5859 | 0.5263 | 0.9508 | 0.9751 | 0.5318 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +0.3% ± 0.4 | +0.1% ± 0.5 | +1.1% ± 1.2 | +0.5% ± 0.6 | -0.1% ± 0.7 |
| 0 | Re-paired | +0.3% ± 0.4 | +0.1% ± 0.5 | +1.1% ± 1.2 | +0.5% ± 0.6 | +0.1% ± 0.7 |
| 1 | Grouped | +0.3% ± 0.4 | +0.3% ± 0.4 | +1.0% ± 1.2 | +0.5% ± 0.6 | -0.9% ± 0.7 |
| 1 | Re-paired | +0.3% ± 0.4 | +0.3% ± 0.4 | +1.0% ± 1.2 | +0.5% ± 0.6 | -0.9% ± 0.7 |
| 2 | Grouped | +0.9% ± 0.4 | +0.7% ± 0.5 | +2.3% ± 1.2 | +1.1% ± 0.6 | +2.0% ± 0.7 |
| 2 | Re-paired | +0.9% ± 0.4 | +0.7% ± 0.5 | +2.3% ± 1.2 | +1.1% ± 0.6 | +2.2% ± 0.7 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.6% | 53.0% | +0.4 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 52.7% | 53.1% | +0.4 ± 0.2 | -0.0 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.6% | 53.1% | +0.5 ± 0.1 | +0.1 ± 0.2 |
| 1 | 198,779 | One-shot | 52.5% | 52.9% | +0.4 ± 0.1 | n/a |
| 1 | 198,779 | Grouped | 52.4% | 52.9% | +0.5 ± 0.2 | +0.1 ± 0.2 |
| 1 | 198,779 | Re-paired | 52.5% | 52.9% | +0.4 ± 0.1 | -0.0 ± 0.2 |
| 2 | 198,779 | One-shot | 52.8% | 52.9% | +0.1 ± 0.1 | n/a |
| 2 | 198,779 | Grouped | 52.6% | 53.0% | +0.3 ± 0.2 | +0.3 ± 0.2 |
| 2 | 198,779 | Re-paired | 52.8% | 53.0% | +0.2 ± 0.2 | +0.1 ± 0.2 |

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

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 577,699 parameters.
