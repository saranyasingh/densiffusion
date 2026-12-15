# Forecast with pristi, zeros fill: grouped against one-shot sampling

Grouped sampling (3 groups) against one-shot sampling of the same checkpoint. Change in percent; negative means grouped is better.

| Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fill CRPS, test weeks | -11.2% | -14.6% | -8.2% | -10.8% | -11.2% |
| Fill CRPS, all weeks | -16.0% | -17.5% | -11.4% | -13.8% | -14.7% |
| Forecast MAE | -8.6% | -12.2% | -1.7% | -12.1% | -8.6% |
| Forecast MASE | -8.6% | -12.2% | -1.7% | -12.1% | -8.6% |
| Forecast WQL | -8.2% | -12.2% | -1.9% | -12.4% | -8.7% |

| Seed | Forecast MAE, one-shot | Forecast MAE, grouped | Dense series | Sparse series | Linear fill |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2865 | 2620 | 1544 | 4061 | 9175 |
| 1 | 3554 | 3119 | 1544 | 4400 | 9372 |
| 2 | 2632 | 2588 | 1544 | 4192 | 9157 |
| 3 | 3333 | 2929 | 1544 | 4241 | 9186 |
