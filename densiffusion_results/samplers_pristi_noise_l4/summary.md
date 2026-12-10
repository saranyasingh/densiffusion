# Forecast with pristi, noise fill: grouped against one-shot sampling

Grouped sampling (3 groups) against one-shot sampling of the same checkpoint. Change in percent; negative means grouped is better.

| Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fill CRPS, test weeks | -11.2% | -16.5% | -15.2% | -16.8% | -14.9% |
| Fill CRPS, all weeks | -15.1% | -18.9% | -17.4% | -18.4% | -17.4% |
| Forecast MAE | -5.2% | -12.5% | -7.7% | -9.8% | -8.8% |
| Forecast MASE | -5.2% | -12.5% | -7.7% | -9.8% | -8.8% |
| Forecast WQL | -5.9% | -13.0% | -8.6% | -10.3% | -9.4% |

| Seed | Forecast MAE, one-shot | Forecast MAE, grouped | Dense series | Sparse series | Linear fill |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2617 | 2482 | 1544 | 4061 | 9175 |
| 1 | 3383 | 2961 | 1544 | 4400 | 9372 |
| 2 | 3028 | 2796 | 1544 | 4192 | 9157 |
| 3 | 2909 | 2623 | 1544 | 4241 | 9186 |
