# Grouped sampling against one-shot: all results of the suite

Written by `scripts/report_grouped_suite.py` from the suite's own output files. Setup and definitions: `docs/grouped_suite.md`.

## 1. Summary

- **Coverage:** 18 of 18 jobs (data set × model), 54 trained models. Every settings id matches `docs/grouped_suite.md`.
- **What is compared:** one model per seed, trained with even mix over 5 arms. One-shot sampling is the baseline. Grouped sampling draws the hidden cells in 3 groups from that same model. 4 draws per window.
- **CRPS, mean over seeds:** grouped is better in 13 of 18 jobs. The mean change ranges from -13.8% to +6.4%.
- **Per seed:** grouped is better in 39 of 54 trained models, and in every seed of 11 of 18 jobs.
- **Team rule (at least 2% better in every seed):** 7 of 18 jobs pass.

![CRPS change of every job](figures/headline_crps.png)

![The data set with the largest gain](figures/best_dataset.png)

![Re-pairing restores coherence](figures/repair_restores_coherence.png)

![Every trained model](figures/tally_by_seed.png)

![Gain by model](figures/gain_by_model.png)

![Gain by kind of gap](figures/gain_by_gap_kind.png)

![Coherence against scores](figures/coherence_vs_scores.png)

![Coherence by model](figures/coherence_by_model.png)

![Where coherence is lost](figures/coherence_scope.png)

![Re-pairing and CRPS-sum](figures/repair_crps_sum.png)

![Where re-pairing is needed](figures/repair_needed.png)

![Split pairs under the three samplers](figures/split_pairs_three_samplers.png)

![Split-pair gap per sampler](figures/split_pair_gap_bars.png)

![Mean change of each metric](figures/change_heatmaps.png)

## 2. CRPS change, every seed

Grouped against one-shot. Negative is better. ± is the standard error over windows within a seed.

| Data set | Test mask | Model | Seed 0 | Seed 1 | Seed 2 | Mean | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `electricity_mixed` | gap mask | CSDI | -5.2% ± 3.9 | -14.8% ± 4.1 | -3.4% ± 2.9 | **-7.8%** | Passes |
| `electricity_mixed` | gap mask | PriSTI | -12.7% ± 4.4 | -15.9% ± 3.8 | -11.1% ± 4.5 | **-13.2%** | Passes |
| `electricity_mixed` | gap mask | SSSD | -6.2% ± 3.7 | -10.1% ± 2.3 | -25.0% ± 2.6 | **-13.8%** | Passes |
| `electricity` | gap mask | CSDI | -3.8% ± 2.0 | -4.7% ± 1.7 | -5.9% ± 1.9 | **-4.8%** | Passes |
| `electricity` | gap mask | PriSTI | +4.9% ± 3.4 | +6.9% ± 4.2 | +5.0% ± 4.0 | **+5.6%** | Worse on average |
| `electricity` | gap mask | SSSD | -5.9% ± 2.0 | -2.2% ± 1.7 | -2.1% ± 2.5 | **-3.4%** | Passes |
| `traffic` | gap mask | CSDI | -3.0% ± 1.4 | -2.5% ± 1.3 | -7.4% ± 2.3 | **-4.3%** | Passes |
| `traffic` | gap mask | PriSTI | -4.0% ± 1.7 | -3.4% ± 1.3 | +0.1% ± 2.0 | **-2.4%** | Better on average, not in every seed |
| `traffic` | gap mask | SSSD | -2.6% ± 2.2 | -6.5% ± 2.6 | -0.2% ± 2.1 | **-3.1%** | Better in every seed, under 2% in some |
| `beijing_air` | gap mask on real gaps | CSDI | -1.0% ± 2.7 | -20.3% ± 8.6 | -3.0% ± 2.4 | **-8.1%** | Better in every seed, under 2% in some |
| `beijing_air` | gap mask on real gaps | PriSTI | +0.2% ± 1.2 | -0.9% ± 1.2 | +0.6% ± 1.1 | **0.0%** | Better on average, not in every seed |
| `beijing_air` | gap mask on real gaps | SSSD | -5.3% ± 2.0 | -4.9% ± 2.5 | -0.1% ± 2.7 | **-3.4%** | Better in every seed, under 2% in some |
| `aqi36` | CSDI's test cells | CSDI | +6.6% ± 3.3 | +3.9% ± 2.8 | +8.8% ± 2.0 | **+6.4%** | Worse on average |
| `aqi36` | CSDI's test cells | PriSTI | +0.4% ± 1.1 | -0.5% ± 1.2 | +1.3% ± 1.4 | **+0.4%** | Worse on average |
| `aqi36` | CSDI's test cells | SSSD | -5.0% ± 1.0 | -3.2% ± 1.0 | -4.1% ± 1.2 | **-4.1%** | Passes |
| `physionet` | CSDI's 50% random | CSDI | +0.9% ± 0.3 | -0.3% ± 0.4 | +0.2% ± 0.4 | **+0.3%** | Worse on average |
| `physionet` | CSDI's 50% random | PriSTI | +0.4% ± 0.3 | +0.8% ± 0.3 | -0.6% ± 0.3 | **+0.2%** | Worse on average |
| `physionet` | CSDI's 50% random | SSSD | -2.0% ± 0.4 | -1.3% ± 0.4 | -1.5% ± 0.4 | **-1.6%** | Better in every seed, under 2% in some |

![CRPS change by seed](figures/crps_change_by_seed.png)

## 3. Mean change of every metric

Grouped against one-shot, mean over the seeds. Negative is better.

| Data set | Model | CRPS | MAE | MSE | RMSE | CRPS-sum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `electricity_mixed` | CSDI | -7.8% | -7.7% | -7.5% | -4.0% | -14.4% |
| `electricity_mixed` | PriSTI | -13.2% | -13.2% | -15.9% | -8.4% | -20.7% |
| `electricity_mixed` | SSSD | -13.8% | -13.6% | -15.5% | -8.7% | -9.0% |
| `electricity` | CSDI | -4.8% | -4.8% | -2.4% | -1.2% | -2.7% |
| `electricity` | PriSTI | +5.6% | +2.2% | +0.6% | +0.3% | +12.4% |
| `electricity` | SSSD | -3.4% | -4.7% | +5.3% | +2.6% | -1.6% |
| `traffic` | CSDI | -4.3% | -3.7% | -7.3% | -3.8% | -3.3% |
| `traffic` | PriSTI | -2.4% | -3.4% | -4.8% | -2.4% | -3.3% |
| `traffic` | SSSD | -3.1% | -2.4% | -2.4% | -1.2% | -3.3% |
| `beijing_air` | CSDI | -8.1% | -8.7% | -19.0% | -10.7% | -11.8% |
| `beijing_air` | PriSTI | 0.0% | -0.6% | -0.2% | -0.1% | +2.3% |
| `beijing_air` | SSSD | -3.4% | -3.5% | -5.9% | -3.0% | -5.4% |
| `aqi36` | CSDI | +6.4% | +5.3% | +5.9% | +2.9% | +11.4% |
| `aqi36` | PriSTI | +0.4% | +0.2% | +0.6% | +0.3% | +1.1% |
| `aqi36` | SSSD | -4.1% | -4.0% | -5.9% | -3.0% | -0.6% |
| `physionet` | CSDI | +0.3% | +1.2% | -2.8% | -1.5% | -0.3% |
| `physionet` | PriSTI | +0.2% | 0.0% | +1.5% | +0.7% | +1.7% |
| `physionet` | SSSD | -1.6% | -3.0% | -3.3% | -1.6% | -2.9% |

## 4. Scores

Mean over the seeds. In the units of the data, except `physionet` (normalised values). Re-paired has the CRPS, MAE and MSE of grouped by construction, so only its CRPS-sum is listed.

| Data set | Model | CRPS one-shot | CRPS grouped | MAE one-shot | MAE grouped | MSE one-shot | MSE grouped | CRPS-sum one-shot | CRPS-sum grouped | CRPS-sum re-paired |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `electricity_mixed` | CSDI | 0.08405 | 0.07702 | 1971 | 1809 | 1.795e+07 | 1.62e+07 | 0.06394 | 0.05421 | 0.05432 |
| `electricity_mixed` | PriSTI | 0.09581 | 0.08305 | 2268 | 1966 | 2.373e+07 | 1.966e+07 | 0.0715 | 0.0566 | 0.05642 |
| `electricity_mixed` | SSSD | 0.1387 | 0.1166 | 3192 | 2698 | 3.978e+07 | 3.155e+07 | 0.09662 | 0.08455 | 0.08519 |
| `electricity` | CSDI | 0.4124 | 0.3926 | 5667 | 5398 | 2.505e+08 | 2.443e+08 | 0.3816 | 0.3713 | 0.3721 |
| `electricity` | PriSTI | 0.152 | 0.1605 | 2045 | 2089 | 4.776e+07 | 4.803e+07 | 0.1232 | 0.1382 | 0.1383 |
| `electricity` | SSSD | 0.1625 | 0.1568 | 2059 | 1961 | 4.761e+07 | 4.98e+07 | 0.1332 | 0.1307 | 0.1308 |
| `traffic` | CSDI | 0.5799 | 0.554 | 0.05753 | 0.05531 | 0.01036 | 0.009439 | 0.5095 | 0.4909 | 0.4942 |
| `traffic` | PriSTI | 0.4095 | 0.3996 | 0.04111 | 0.03973 | 0.005556 | 0.005296 | 0.3209 | 0.3104 | 0.3095 |
| `traffic` | SSSD | 0.3623 | 0.3507 | 0.03539 | 0.03448 | 0.004925 | 0.004794 | 0.2802 | 0.2707 | 0.2723 |
| `beijing_air` | CSDI | 0.5046 | 0.4585 | 54.93 | 49.67 | 1.056e+04 | 7822 | 0.4762 | 0.4129 | 0.4137 |
| `beijing_air` | PriSTI | 0.33 | 0.3298 | 34.07 | 33.86 | 5438 | 5428 | 0.2522 | 0.2578 | 0.2579 |
| `beijing_air` | SSSD | 0.4951 | 0.4784 | 52.75 | 50.92 | 9222 | 8700 | 0.4665 | 0.4412 | 0.4421 |
| `aqi36` | CSDI | 0.2775 | 0.2955 | 23.63 | 24.9 | 1661 | 1761 | 0.2025 | 0.2258 | 0.2274 |
| `aqi36` | PriSTI | 0.2005 | 0.2013 | 16.76 | 16.79 | 880.7 | 886.1 | 0.131 | 0.1324 | 0.1326 |
| `aqi36` | SSSD | 1.115 | 1.069 | 100.4 | 96.33 | 1.795e+04 | 1.687e+04 | 0.5802 | 0.5765 | 0.5829 |
| `physionet` | CSDI | 0.5404 | 0.5417 | 0.4656 | 0.4713 | 0.6734 | 0.6396 | 0.5293 | 0.5278 | 0.5273 |
| `physionet` | PriSTI | 0.5401 | 0.5413 | 0.4734 | 0.4734 | 0.578 | 0.5864 | 0.5472 | 0.5564 | 0.5566 |
| `physionet` | SSSD | 0.779 | 0.7665 | 0.7104 | 0.6892 | 1.426 | 1.38 | 0.7069 | 0.6864 | 0.685 |

## 5. Coherence

For two hidden cells at one time step: the share of draws in which both are on the same side of their median (Draws), and the same share for the true values (Truth). Gap = Truth minus Draws. The last columns give the sampler's gap minus one-shot's gap in points (positive means less coherent than one-shot), and in how many seeds it is above zero by more than two standard errors.

### Pairs that grouped sampling draws in two groups

| Data set | Model | Pairs | Truth | Draws, one-shot | Draws, grouped | Draws, re-paired | Grouped: gap minus one-shot's | Seeds worse | Re-paired: gap minus one-shot's | Seeds worse |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `electricity_mixed` | CSDI | 623 | 59.1% | 52.6% | 49.6% | 52.6% | -3.3 | 0 of 3 | -6.2 | 0 of 3 |
| `electricity_mixed` | PriSTI | 623 | 59.1% | 48.6% | 50.5% | 48.6% | -5.7 | 0 of 3 | -3.9 | 0 of 3 |
| `electricity_mixed` | SSSD | 623 | 60.2% | 54.4% | 50.4% | 54.4% | -0.4 | 0 of 3 | -4.4 | 0 of 3 |
| `electricity` | CSDI | 875 | 79.0% | 74.2% | 49.9% | 74.2% | +19.0 | 3 of 3 | -5.3 | 0 of 3 |
| `electricity` | PriSTI | 875 | 59.9% | 49.8% | 50.6% | 49.8% | +0.3 | 0 of 3 | +1.2 | 0 of 3 |
| `electricity` | SSSD | 875 | 61.4% | 55.4% | 50.4% | 55.4% | -0.9 | 0 of 3 | -5.9 | 0 of 3 |
| `traffic` | CSDI | 642 | 74.3% | 80.8% | 50.1% | 80.8% | +28.0 | 3 of 3 | -2.8 | 0 of 3 |
| `traffic` | PriSTI | 642 | 58.0% | 48.6% | 49.3% | 48.6% | +1.1 | 1 of 3 | +1.8 | 0 of 3 |
| `traffic` | SSSD | 642 | 63.5% | 66.0% | 50.1% | 66.0% | +7.8 | 0 of 3 | -8.2 | 0 of 3 |
| `beijing_air` | CSDI | 5,051 | 84.1% | 82.5% | 49.8% | 82.5% | +18.3 | 3 of 3 | -14.3 | 0 of 3 |
| `beijing_air` | PriSTI | 5,051 | 58.3% | 50.2% | 49.8% | 50.2% | +2.3 | 0 of 3 | +1.9 | 0 of 3 |
| `beijing_air` | SSSD | 5,051 | 80.7% | 74.5% | 50.0% | 74.5% | +7.4 | 2 of 3 | -17.1 | 0 of 3 |
| `aqi36` | CSDI | 22,416 | 64.4% | 61.4% | 50.0% | 61.4% | +13.5 | 3 of 3 | +2.1 | 0 of 3 |
| `aqi36` | PriSTI | 22,416 | 53.4% | 49.8% | 50.0% | 49.8% | +0.6 | 0 of 3 | +0.8 | 0 of 3 |
| `aqi36` | SSSD | 22,416 | 55.7% | 50.9% | 49.8% | 50.9% | +5.5 | 3 of 3 | +4.4 | 3 of 3 |
| `physionet` | CSDI | 93,887 | 53.0% | 51.8% | 50.0% | 51.8% | +1.4 | 3 of 3 | -0.4 | 0 of 3 |
| `physionet` | PriSTI | 93,887 | 52.7% | 49.9% | 50.0% | 49.9% | +0.2 | 0 of 3 | +0.3 | 0 of 3 |
| `physionet` | SSSD | 93,887 | 52.9% | 53.0% | 50.0% | 53.0% | +3.0 | 3 of 3 | -0.1 | 0 of 3 |

![Coherence of split pairs](figures/coherence_split_pairs.png)

### Every pair of hidden cells at one time step

| Data set | Model | Pairs | Truth | Draws, one-shot | Draws, grouped | Draws, re-paired | Grouped: gap minus one-shot's | Seeds worse | Re-paired: gap minus one-shot's | Seeds worse |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `electricity_mixed` | CSDI | 20,084 | 61.3% | 53.5% | 53.6% | 53.5% | -4.0 | 0 of 3 | -4.0 | 0 of 3 |
| `electricity_mixed` | PriSTI | 20,084 | 60.2% | 50.2% | 50.1% | 50.2% | -4.9 | 0 of 3 | -5.0 | 0 of 3 |
| `electricity_mixed` | SSSD | 20,084 | 61.5% | 54.0% | 54.5% | 54.0% | -1.1 | 0 of 3 | -0.6 | 0 of 3 |
| `electricity` | CSDI | 47,600 | 78.3% | 73.6% | 73.7% | 73.6% | +0.6 | 0 of 3 | +0.7 | 0 of 3 |
| `electricity` | PriSTI | 47,600 | 57.0% | 50.1% | 49.9% | 50.1% | +4.0 | 3 of 3 | +3.8 | 3 of 3 |
| `electricity` | SSSD | 47,600 | 60.7% | 55.5% | 55.2% | 55.5% | +0.0 | 1 of 3 | -0.3 | 0 of 3 |
| `traffic` | CSDI | 33,496 | 81.1% | 77.6% | 80.0% | 77.6% | -1.1 | 0 of 3 | +1.4 | 2 of 3 |
| `traffic` | PriSTI | 33,496 | 64.1% | 50.1% | 50.1% | 50.1% | +1.6 | 1 of 3 | +1.7 | 1 of 3 |
| `traffic` | SSSD | 33,496 | 67.8% | 66.0% | 67.2% | 66.0% | -0.4 | 0 of 3 | +0.8 | 0 of 3 |
| `beijing_air` | CSDI | 63,161 | 82.7% | 81.2% | 79.4% | 81.2% | -0.5 | 0 of 3 | -2.3 | 0 of 3 |
| `beijing_air` | PriSTI | 63,161 | 61.8% | 50.0% | 49.9% | 50.0% | +0.2 | 0 of 3 | +0.1 | 0 of 3 |
| `beijing_air` | SSSD | 63,161 | 82.7% | 74.5% | 72.3% | 74.5% | -0.6 | 0 of 3 | -2.8 | 0 of 3 |
| `aqi36` | CSDI | 237,166 | 64.7% | 61.8% | 60.1% | 61.8% | +3.4 | 3 of 3 | +1.7 | 1 of 3 |
| `aqi36` | PriSTI | 237,166 | 55.6% | 50.0% | 50.0% | 50.0% | -0.1 | 0 of 3 | -0.1 | 0 of 3 |
| `aqi36` | SSSD | 237,166 | 56.8% | 51.3% | 51.3% | 51.3% | +1.1 | 2 of 3 | +1.0 | 2 of 3 |
| `physionet` | CSDI | 198,779 | 53.4% | 51.9% | 51.1% | 51.9% | +0.5 | 2 of 3 | -0.4 | 0 of 3 |
| `physionet` | PriSTI | 198,779 | 53.1% | 50.0% | 50.0% | 50.0% | +0.2 | 1 of 3 | +0.2 | 0 of 3 |
| `physionet` | SSSD | 198,779 | 53.2% | 53.3% | 51.6% | 53.3% | +1.6 | 3 of 3 | -0.2 | 0 of 3 |

Re-paired draws have the ranks of the one-shot draws at every cell, so their Draws share is one-shot's by construction. Truth is read against the one-shot medians in these tables. With 4 draws the median is coarse, so the Truth share differs slightly between samplers; the per-seed values are in each job's `summary.md`.

## 6. Which sampler to report, and what re-pairing costs

The rule of `docs/grouped_suite.md`: report re-paired where grouped's gap is above one-shot's by more than two standard errors. Re-pairing keeps CRPS, MAE and MSE and changes CRPS-sum.

| Data set | Model | Seeds where grouped is less coherent | Report | CRPS-sum change, grouped | CRPS-sum change, re-paired |
| --- | --- | ---: | --- | ---: | ---: |
| `electricity_mixed` | CSDI | 0 of 3 | Grouped | -14.4% | -14.2% |
| `electricity_mixed` | PriSTI | 0 of 3 | Grouped | -20.7% | -20.9% |
| `electricity_mixed` | SSSD | 0 of 3 | Grouped | -9.0% | -8.4% |
| `electricity` | CSDI | 3 of 3 | Re-paired | -2.7% | -2.5% |
| `electricity` | PriSTI | 3 of 3 | Re-paired | +12.4% | +12.4% |
| `electricity` | SSSD | 1 of 3 | Re-paired (rule met in some seeds only) | -1.6% | -1.5% |
| `traffic` | CSDI | 3 of 3 | Re-paired | -3.3% | -2.6% |
| `traffic` | PriSTI | 2 of 3 | Re-paired (rule met in some seeds only) | -3.3% | -3.6% |
| `traffic` | SSSD | 0 of 3 | Grouped | -3.3% | -2.7% |
| `beijing_air` | CSDI | 3 of 3 | Re-paired | -11.8% | -11.5% |
| `beijing_air` | PriSTI | 0 of 3 | Grouped | +2.3% | +2.3% |
| `beijing_air` | SSSD | 2 of 3 | Re-paired (rule met in some seeds only) | -5.4% | -5.2% |
| `aqi36` | CSDI | 3 of 3 | Re-paired | +11.4% | +12.2% |
| `aqi36` | PriSTI | 0 of 3 | Grouped | +1.1% | +1.2% |
| `aqi36` | SSSD | 3 of 3 | Re-paired | -0.6% | +0.5% |
| `physionet` | CSDI | 3 of 3 | Re-paired | -0.3% | -0.4% |
| `physionet` | PriSTI | 1 of 3 | Re-paired (rule met in some seeds only) | +1.7% | +1.7% |
| `physionet` | SSSD | 3 of 3 | Re-paired | -2.9% | -3.1% |

## 7. How good the baseline model is

Normalised MAE of the one-shot model's median, next to a straight line drawn between the readings on both sides of each gap. Mean over the seeds. Where the model is no better than the line, the comparison is between two samplers of a weak model.

| Data set | Model | Model MAE | Straight-line MAE | Model against line |
| --- | --- | ---: | ---: | ---: |
| `electricity_mixed` | CSDI | 0.330 | 0.738 | -55.2% |
| `electricity_mixed` | PriSTI | 0.363 | 0.738 | -50.7% |
| `electricity_mixed` | SSSD | 0.575 | 0.738 | -22.1% |
| `electricity` | CSDI | 1.155 | 0.814 | +41.9% |
| `electricity` | PriSTI | 0.436 | 0.814 | -46.4% |
| `electricity` | SSSD | 0.417 | 0.814 | -48.8% |
| `traffic` | CSDI | 0.645 | 0.525 | +22.8% |
| `traffic` | PriSTI | 0.460 | 0.525 | -12.4% |
| `traffic` | SSSD | 0.395 | 0.525 | -24.7% |
| `beijing_air` | CSDI | 0.710 | 0.387 | +83.6% |
| `beijing_air` | PriSTI | 0.439 | 0.387 | +13.4% |
| `beijing_air` | SSSD | 0.681 | 0.387 | +75.9% |
| `aqi36` | CSDI | 0.288 | 0.185 | +55.7% |
| `aqi36` | PriSTI | 0.202 | 0.185 | +8.9% |
| `aqi36` | SSSD | 1.219 | 0.185 | +558.3% |
| `physionet` | CSDI | 0.466 | 0.416 | +12.0% |
| `physionet` | PriSTI | 0.473 | 0.416 | +13.9% |
| `physionet` | SSSD | 0.710 | 0.416 | +70.9% |

![Baseline strength and gain](figures/gain_vs_baseline.png)

## 8. What was scored

| Data set | Windows | Scored cells | Channels | Settings ids (CSDI, PriSTI, SSSD) |
| --- | ---: | ---: | ---: | --- |
| `electricity_mixed` | 54 | 5,781 | 8 | `d17cd39e045f`, `97eaa8a9f360`, `c553d9d9bc21` |
| `electricity` | 124 | 13,743 | 8 | `3d0d8298d735`, `bfdab415f482`, `38150ae12d54` |
| `traffic` | 86 | 9,714 | 8 | `aacad9ef4915`, `290e797ac271`, `267b22b1d746` |
| `beijing_air` | 72 | 12,171 | 12 | `e2aed2aaa16c`, `14544e7e660a`, `902fc819302c` |
| `aqi36` | 82 | 20,434 | 36 | `3f55e672ba38`, `9f0e3053a2f1`, `b8d74bd01b25` |
| `physionet` | 599 | 98,051 | 35 | `e03679ef2bab`, `1137c3950c64`, `e6d0de858d0e` |

## 9. Limits

- **4 draws per window.** One seed's change has a standard error of 1 to 5 points on most data sets, so read the three seeds together.
- **± is within a seed.** It is the spread over windows and says nothing about the spread between seeds, which section 2 shows directly.
- **Small models, short training.** 32 wide, 2 layers; 2,000 steps (SSSD 10,000). Section 7 shows where that leaves the model weak.
- **Not comparable with the CSDI paper's tables.** The model, the training masks and, for electricity and traffic, the test are different.
