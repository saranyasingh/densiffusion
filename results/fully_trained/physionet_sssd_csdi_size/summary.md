# physionet, SSSD, CSDI-size model

CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours per patient; 50% of the readings of the test patients hidden at random; 64 wide, 4 layers, 8 heads; 34,000 training steps.

Not a suite run: its settings are in `run.json`. Seeds finished: 0, 1, 2 of 0, 1, 2. All three samplers use one model per seed (even mix over 5 arms) and are scored on the same cells. Lower is better. ± is the standard error over windows.

## Scores

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | One-shot | 0.5847 | 0.5247 | 0.94 | 0.9696 | 0.5326 |
| 0 | Grouped | 0.5944 | 0.5293 | 0.9202 | 0.9593 | 0.5443 |
| 0 | Re-paired | 0.5944 | 0.5293 | 0.9202 | 0.9593 | 0.5417 |
| 1 | One-shot | 0.5961 | 0.537 | 0.9847 | 0.9923 | 0.5379 |
| 1 | Grouped | 0.6059 | 0.5423 | 0.9786 | 0.9893 | 0.5464 |
| 1 | Re-paired | 0.6059 | 0.5423 | 0.9786 | 0.9893 | 0.5435 |
| 2 | One-shot | 0.5806 | 0.5225 | 0.9295 | 0.9641 | 0.5204 |
| 2 | Grouped | 0.5939 | 0.5293 | 0.9273 | 0.963 | 0.5454 |
| 2 | Re-paired | 0.5939 | 0.5293 | 0.9273 | 0.963 | 0.5425 |

## Change against one-shot (the even-mix baseline)

| Seed | Sampler | CRPS | MAE | MSE | RMSE | CRPS-sum |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Grouped | +1.7% ± 0.5 | +0.9% ± 0.5 | -2.1% ± 1.1 | -1.1% ± 0.6 | +2.2% ± 0.8 |
| 0 | Re-paired | +1.7% ± 0.5 | +0.9% ± 0.5 | -2.1% ± 1.1 | -1.1% ± 0.6 | +1.7% ± 0.8 |
| 1 | Grouped | +1.6% ± 0.4 | +1.0% ± 0.5 | -0.6% ± 1.1 | -0.3% ± 0.6 | +1.6% ± 0.8 |
| 1 | Re-paired | +1.6% ± 0.4 | +1.0% ± 0.5 | -0.6% ± 1.1 | -0.3% ± 0.6 | +1.0% ± 0.8 |
| 2 | Grouped | +2.3% ± 0.5 | +1.3% ± 0.5 | -0.2% ± 1.2 | -0.1% ± 0.6 | +4.8% ± 0.8 |
| 2 | Re-paired | +2.3% ± 0.5 | +1.3% ± 0.5 | -0.2% ± 1.2 | -0.1% ± 0.6 | +4.2% ± 0.8 |

## Coherence: every pair of hidden cells at one time step

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 198,779 | One-shot | 52.6% | 53.0% | +0.4 ± 0.1 | n/a |
| 0 | 198,779 | Grouped | 51.4% | 52.7% | +1.2 ± 0.2 | +0.8 ± 0.2 |
| 0 | 198,779 | Re-paired | 52.6% | 52.7% | +0.1 ± 0.2 | -0.3 ± 0.2 |
| 1 | 198,779 | One-shot | 52.5% | 52.9% | +0.4 ± 0.1 | n/a |
| 1 | 198,779 | Grouped | 51.3% | 52.7% | +1.4 ± 0.2 | +1.0 ± 0.2 |
| 1 | 198,779 | Re-paired | 52.5% | 52.7% | +0.2 ± 0.1 | -0.2 ± 0.2 |
| 2 | 198,779 | One-shot | 52.8% | 52.9% | +0.1 ± 0.1 | n/a |
| 2 | 198,779 | Grouped | 51.4% | 52.8% | +1.4 ± 0.2 | +1.3 ± 0.2 |
| 2 | 198,779 | Re-paired | 52.8% | 52.8% | +0.0 ± 0.2 | -0.1 ± 0.2 |

## Coherence: the pairs that grouped sampling draws in two groups

Share of pairs on the same side of their medians, for the draws and for the truth. Gap = truth minus draws, in points; larger means the draws move together less than the truth does.

| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 93,887 | One-shot | 52.3% | 52.7% | +0.3 ± 0.2 | n/a |
| 0 | 93,887 | Grouped | 50.0% | 52.5% | +2.5 ± 0.2 | +2.2 ± 0.3 |
| 0 | 93,887 | Re-paired | 52.3% | 52.5% | +0.1 ± 0.2 | -0.2 ± 0.2 |
| 1 | 94,662 | One-shot | 52.4% | 52.6% | +0.2 ± 0.2 | n/a |
| 1 | 94,662 | Grouped | 50.0% | 52.3% | +2.3 ± 0.2 | +2.1 ± 0.3 |
| 1 | 94,662 | Re-paired | 52.4% | 52.3% | -0.0 ± 0.2 | -0.2 ± 0.2 |
| 2 | 94,029 | One-shot | 52.4% | 52.5% | +0.1 ± 0.2 | n/a |
| 2 | 94,029 | Grouped | 50.1% | 52.5% | +2.4 ± 0.2 | +2.3 ± 0.3 |
| 2 | 94,029 | Re-paired | 52.4% | 52.5% | +0.1 ± 0.2 | -0.0 ± 0.2 |

Scored: 599 windows, 98,051 cells, 4 draws per window. Model: 577,699 parameters.
