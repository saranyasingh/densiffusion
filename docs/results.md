# Results: grouped against one-shot sampling

Every number here comes from the result files in `results/fully_trained/`.
[grouped_suite.md](grouped_suite.md) says how the runs are made.

## Setup of every table

- **Models:** CSDI, PriSTI and SSSD at CSDI's size (64 wide, 4 layers, 8
  heads), trained for 200 epochs. Each keeps its own noise schedule: 50
  diffusion steps for CSDI and PriSTI, 200 for SSSD.
- **Data sets:** six, described in section 3 of the guide.
- **Samplers:** one trained model per seed. One-shot and grouped draws come
  from the same model and are scored on the same hidden cells.
- **Grouping:** `spans` unless a table says otherwise. All cells missing over
  the same stretch of time go in one group, across channels. Up to 3 groups.
- **Draws and seeds:** 4 draws per window, seeds 0, 1 and 2.
- **Score:** CRPS by CSDI's formula (quantile losses at 19 levels, divided by
  the summed absolute targets).
- **Reading the tables:** percent change of grouped against one-shot, mean of
  the three seeds. Negative means grouped is better. Bold marks a gain of at
  least 2%.

One-shot CRPS, for reference:

| Data set | CSDI | PriSTI | SSSD |
| --- | ---: | ---: | ---: |
| `electricity_mixed` | 0.061 | 0.081 | 0.124 |
| `electricity` | 0.096 | 0.152 | 0.147 |
| `traffic` | 0.354 | 0.255 | 0.294 |
| `beijing_air` | 0.311 | 0.326 | 0.439 |
| `aqi36` | 0.121 | 0.189 | 0.188 |
| `physionet` | 0.393 | 0.521 | 0.587 |

## 1. Equal draws

Both samplers make 4 draws with all diffusion steps. A grouped draw runs the
model once per group, so grouped sampling costs up to three times as much.

| Data set | CSDI | PriSTI | SSSD |
| --- | ---: | ---: | ---: |
| `electricity_mixed` | -1.5% | **-12.3%** | **-11.2%** |
| `electricity` | **-5.1%** | **-17.0%** | +0.7% |
| `traffic` | -0.8% | **-2.8%** | +1.1% |
| `beijing_air` | -1.2% | -1.3% | **-3.8%** |
| `aqi36` | **-3.9%** | -0.8% | -0.6% |
| `physionet` | +0.4% | +0.3% | +0.5% |
| Mean | -2.0% | -5.7% | -2.2% |

- Grouped sampling is better on 13 of the 18 pairs, by at least 2% on 7, and
  never worse by more than 1.1%.
- The three large gains are PriSTI on both electricity sets and SSSD on
  `electricity_mixed`.
- On `physionet` half the values are hidden at random, so every time step has
  a gap, the whole window is one span, and grouped sampling is the same as
  one-shot sampling.

![All pairs, sorted by gain](../results/figures/sorted_all_jobs.png)

## 2. Equal compute

Three ways of matching the cost give three different answers.

| Comparison | Pairs at least 2% better |
| --- | ---: |
| Equal draws (section 1), grouped costs 3 times as much | 7 of 18 |
| Grouped takes a third of the diffusion steps | 12 of 18 |
| One-shot takes 3 times the draws (4 grouped against 12 one-shot) | 3 of 17 |

![The three comparisons](../results/figures/equal_compute_three_ways.png)

### 2.1 Grouped sampling with a third of the steps

Each grouped pass uses 17 of the 50 diffusion steps (67 of 200 for SSSD).
One-shot keeps all of them. Both make 4 draws with the same number of model
calls.

| Data set | CSDI | PriSTI | SSSD |
| --- | ---: | ---: | ---: |
| `electricity_mixed` | **-2.9%** | **-13.3%** | **-11.0%** |
| `electricity` | **-3.6%** | **-19.0%** | +0.9% |
| `traffic` | **-2.1%** | **-3.7%** | +0.8% |
| `beijing_air` | **-3.5%** | **-3.6%** | **-3.5%** |
| `aqi36` | -0.8% | -1.6% | -0.3% |
| `physionet` | **-2.9%** | **-2.7%** | -0.4% |
| Mean | -2.6% | -7.3% | -2.2% |

- Grouped sampling keeps its gains at a third of the steps and is never worse
  by more than 0.9%.
- Part of this is the step count, not the grouping. On `physionet` grouped
  sampling is one-shot sampling, yet it is about 3% better for CSDI and PriSTI
  with 17 steps than with 50. One-shot sampling at 17 steps has not been run
  on all pairs, so gains of 2% to 4% for those two models should not be
  credited to grouping.

### 2.2 One-shot sampling with three times the draws

4 grouped draws against 12 one-shot draws, both sampled, all diffusion steps.

| Data set | CSDI | PriSTI | SSSD |
| --- | ---: | ---: | ---: |
| `electricity_mixed` | +5.8% | **-4.4%** | **-5.3%** |
| `electricity` | +1.9% | **-10.8%** | +3.4% |
| `traffic` | +10.1% | +8.6% | +5.6% |
| `beijing_air` | +5.8% | +8.8% | +7.0% |
| `aqi36` | +8.3% | +13.7% | +7.0% |
| `physionet` | +11.9% | not run | +17.9% |
| Mean | +7.3% | +3.2% | +5.9% |

- Only the three largest gains survive, at a third to two thirds of their
  size.
- The score rewards a larger ensemble whatever the sampler: one-shot sampling
  scores 8.5% better with 12 draws than with 4.

### 2.3 Larger budgets

The expected score of n draws is A - (n - 1) / (2 n) * S, where A is the mean
distance from a draw to the truth and S the mean distance between two draws.
Both are stored for the 4-draw runs, so the score at any number of draws
follows without sampling. Only the first row below was sampled; the others
are predicted. The prediction for 4 against 12 draws is within 2.5 points of
the sampled change on all 17 pairs.

| Grouped v. one-shot draws | CSDI | PriSTI | SSSD | All | Pairs better |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 v. 4 | -2.0% | -4.3% | -2.1% | -2.8% | 13 of 18 |
| 4 v. 12 | +8.2% | +7.0% | +7.1% | +7.4% | 3 of 18 |
| 16 v. 48 | +0.4% | -1.5% | +0.3% | -0.3% | 7 of 18 |
| 33 v. 100 | -1.0% | -3.1% | -0.9% | -1.7% | 10 of 18 |
| 100 v. 300 | -1.9% | -4.1% | -1.8% | -2.6% | 13 of 18 |
| Many draws | -2.4% | -4.5% | -2.2% | -3.0% | 13 of 18 |

- This table uses the energy form of CRPS on standardised values, so its
  first row differs from section 1.
- One-shot sampling wins at small budgets, the two are level near 16 against
  48 draws, and grouped sampling is ahead from there on.
- The average is driven by the two electricity data sets: with many draws the
  change is -6.6% on them and -1.2% on the other four.

## 3. Which grouping

CSDI, equal draws, the four groupings:

| Data set | `runs` | `spans` | `steps` | `cells` |
| --- | ---: | ---: | ---: | ---: |
| `electricity_mixed` | -0.7% | -1.5% | **-2.6%** | +43.9% |
| `electricity` | **-4.4%** | **-5.1%** | -1.5% | +75.1% |
| `traffic` | -0.3% | -0.8% | +3.7% | +21.3% |
| `beijing_air` | -0.3% | -1.2% | -1.7% | +80.3% |
| `aqi36` | +1.5% | **-3.9%** | +12.1% | +76.1% |
| `physionet` | +4.5% | +0.4% | -0.9% | +3.3% |

- `runs`: each run of consecutive missing steps in one channel is a unit.
- `spans`: everything missing over the same stretch of time is a unit.
- `steps`: each time step is a unit.
- `cells`: each cell is a unit. Neighbouring values of one gap are then drawn
  apart, and the result is far worse than one-shot sampling.
- `spans` is the only grouping that is never clearly worse, so it is the one
  reported. It was chosen after seeing these test scores.

Run grouping for all three models, for comparison with section 1:

| Data set | CSDI | PriSTI | SSSD |
| --- | ---: | ---: | ---: |
| `electricity_mixed` | -0.7% | **-12.5%** | **-12.2%** |
| `electricity` | **-4.4%** | **-17.0%** | +1.3% |
| `traffic` | -0.3% | **-2.9%** | +1.7% |
| `beijing_air` | -0.3% | -1.6% | -1.4% |
| `aqi36` | +1.5% | +0.3% | +10.6% |
| `physionet` | +4.5% | -0.4% | +1.9% |

## 4. Coherence and re-pairing

CRPS scores each cell alone. Groups are drawn independently, so cells in
different groups may stop moving together. Three measures look at that:

- **Window-sum CRPS:** the CRPS of the sum of all imputed cells of a window.
- **Energy score:** the multivariate form of CRPS over a window's cells.
- **Pair agreement:** for two cells in different groups, the share of draws in
  which both lie on the same side of their own median. Independent draws give
  50%.

Rank re-pairing gives each cell its grouped values in the order of the
one-shot draws. It leaves every per-cell score unchanged and needs the
one-shot draws, so it costs one more pass.

### 4.1 Span grouping

Change of grouped against one-shot. Pair agreement is in points, on pairs in
different groups; negative means less coherent.

| Data set | Model | CRPS | Window-sum | Pair agreement |
| --- | --- | ---: | ---: | ---: |
| `electricity_mixed` | CSDI | -1.5% | -4.3% | -0.2 |
| `electricity` | CSDI | -5.1% | -8.9% | -0.5 |
| `aqi36` | CSDI | -3.9% | -16.0% | +0.4 |
| `electricity_mixed` | PriSTI | -12.3% | -20.2% | +0.2 |
| `electricity` | PriSTI | -17.0% | -21.6% | -0.4 |
| `electricity_mixed` | SSSD | -11.2% | -11.7% | -0.8 |
| `beijing_air` | SSSD | -3.8% | -4.9% | -5.1 |
| `traffic` | SSSD | +1.1% | +2.1% | +0.8 |

- **Span grouping never splits two cells at the same time step.** That count
  is zero in every run. The pairs it splits lie in different outages at
  different times.
- **The window-sum follows CRPS,** and improves by more than CRPS on the seven
  rows where CRPS improves. Over all 18 pairs it changes by -4.8%.
- **Pair agreement stays within one point of one-shot's on seven of the eight
  rows.** There is little to lose: one-shot's own agreement on these pairs is
  50% to 53%. The exception is SSSD on `beijing_air` (-5.1 points; seeds -1.3,
  -10.4, -3.6).
- **On `physionet` there are no split pairs,** because the whole window is one
  span.

### 4.2 Run grouping

Run grouping can put two sensors that are missing at the same time in
different groups. Pair agreement on those pairs:

| Data set | Model | Truth | One-shot | Grouped | Re-paired |
| --- | --- | ---: | ---: | ---: | ---: |
| `traffic` | CSDI | 66.8% | 74.1% | 51.1% | 74.1% |
| `beijing_air` | CSDI | 72.5% | 69.4% | 49.9% | 69.4% |
| `aqi36` | CSDI | 54.0% | 53.3% | 50.0% | 53.3% |
| `physionet` | CSDI | 52.7% | 52.5% | 50.0% | 52.5% |
| `traffic` | SSSD | 61.6% | 62.2% | 48.9% | 62.2% |
| `aqi36` | SSSD | 55.4% | 55.5% | 50.5% | 55.5% |

- **Grouped draws fall to chance.** For CSDI, the mean over the six data sets
  is 50.3% grouped against 60.0% one-shot and 60.7% in the data.
- **Re-paired draws have one-shot's agreement exactly.** This holds by
  construction, because the measure depends only on each draw's rank at a
  cell. Over all result files the largest difference is 0.005 points.
- **The "Truth" column uses one-shot's medians.** The truth's share is measured
  against a sampler's own medians, so it differs between samplers.

### 4.3 What re-pairing does to the joint scores

Change against one-shot, mean of all 18 model and data set pairs, grouped /
re-paired:

| Score | Run grouping | Span grouping |
| --- | ---: | ---: |
| CRPS | -1.8% / -1.8% | -3.3% / -3.3% |
| CRPS-sum (over sensors) | -2.4% / -2.2% | -4.3% / -4.0% |
| Time-sum | -2.2% / -1.3% | -4.0% / -2.9% |
| Window-sum | -1.9% / -1.2% | -4.8% / -3.9% |
| Energy score | -0.5% / -0.5% | -1.9% / -1.8% |

- **Re-pairing restores pair agreement but does not improve the sums.** It
  makes the window-sum worse than plain grouped draws on 15 of 18 pairs with
  run grouping and 16 of 18 with span grouping, by up to about two points.
- **The energy score barely moves.**
- **CRPS-sum does not register the loss that re-pairing repairs.** For CSDI on
  `beijing_air` with run grouping, pair agreement drops 19.5 points while
  CRPS-sum is 6.6% better than one-shot. Re-pairing never moves CRPS-sum by
  more than two points.
- **Span grouping is the reported grouping,** with plain grouped draws.

## 5. Block-missing data sets

METR-LA (207 sensors) and PEMS-BAY (325 sensors) with the block-missing mask
of GRIN and PriSTI: each sensor loses stretches of 1 to 4 hours, plus 5% of
single readings. Run grouping, equal draws.

| Data set | Model | One-shot CRPS | Change | Per seed |
| --- | --- | ---: | ---: | --- |
| `metr_la_block` | CSDI | 0.030 | -0.2% | +0.5, -0.7, -0.3 |
| `metr_la_block` | PriSTI | 0.051 | +1.0% | +2.5, +1.1, -0.5 |
| `metr_la_block` | SSSD | 0.082 | **-8.5%** | -8.8, -7.6, -9.2 |
| `pems_bay_block` | CSDI | 0.014 | -0.1% | -0.5, -0.4, +0.6 |
| `pems_bay_block` | PriSTI | 0.028 | -0.6% | -0.4, 0.0, -1.4 |
| `pems_bay_block` | SSSD | 0.086 | **-11.4%** | -11.4, -12.1, -10.7 |

Grouped sampling helps SSSD, whose one-shot score is the weakest of the
three, and leaves CSDI and PriSTI unchanged. These two data sets have not
been run at equal compute.

## 6. What to keep in mind

- **Small tests.** Three seeds, 4 draws and as few as 54 test windows. Many
  changes of 2% to 4% are within two standard errors.
- **Choices made on the test set.** Span grouping and the third-of-the-steps
  setting were picked after seeing test scores.
- **Our own baseline.** One-shot sampling here is our model: CSDI's size for
  all three imputers, trained with an even mix of five masking strategies, on
  our splits. Absolute scores are not comparable with the papers' tables; only
  the two samplers are comparable with each other.
- **Biased CRPS.** Scores use the usual ensemble estimate, which is too high
  for small ensembles. This mostly cancels at equal draws and is the subject
  of section 2.3.

## 7. More results

[`results/fully_trained/csdi_size_README.md`](../results/fully_trained/csdi_size_README.md)
has the runs not covered here: zero fill in place of noise fill, the same
models after 2,000 training steps, grouping only at the low-noise steps, and
the forecast check through Chronos-2.

The earlier suite with small models trained for 2,000 steps is summarised in
[`results/suite_2000_steps/SUMMARY.md`](../results/suite_2000_steps/SUMMARY.md).

## Where each table comes from

| Section | Folders in `results/fully_trained/` |
| --- | --- |
| 1, 4 (span grouping) | `<run>_spans` |
| 2.1 | `<run>_spans_third` |
| 2.2 | `<run>_spans` for grouped, `<run>_draws12` for one-shot |
| 2.3 | `<run>_spans` |
| 3 | `<run>`, `<run>_spans`, `<run>_steps`, `<run>_cells` |
| 4 (run grouping), 5 | `<run>` |

`<run>` is `<dataset>_csdi_size` for CSDI, `<dataset>_pristi_csdi_size` for
PriSTI and `<dataset>_sssd_csdi_size` for SSSD.
