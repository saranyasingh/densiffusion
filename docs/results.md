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
different groups may stop moving together. Two checks look at that.

**Scores of the whole window, span grouping.** Window-sum is the CRPS of the
sum of all imputed cells of a window; the energy score is the multivariate
form of CRPS. Each cell shows grouped / re-paired.

| Data set | Model | CRPS | Window-sum | Energy |
| --- | --- | ---: | ---: | ---: |
| `electricity_mixed` | CSDI | -1.5% | -4.3% / -2.1% | -1.1% / -1.1% |
| `electricity` | CSDI | -5.1% | -8.9% / -8.7% | -4.3% / -4.2% |
| `aqi36` | CSDI | -3.9% | -16.0% / -16.0% | -2.1% / -2.3% |
| `electricity_mixed` | PriSTI | -12.3% | -20.2% / -19.7% | -6.3% / -6.3% |
| `electricity` | PriSTI | -17.0% | -21.6% / -21.0% | -9.1% / -9.1% |
| `electricity_mixed` | SSSD | -11.2% | -11.7% / -10.7% | -9.0% / -9.0% |
| `beijing_air` | SSSD | -3.8% | -4.9% / -3.6% | -4.4% / -3.3% |
| `traffic` | SSSD | +1.1% | +2.1% / +3.6% | +1.7% / +1.3% |

- With span grouping the joint scores move with CRPS. On all seven pairs
  where CRPS improves by at least 2%, the window-sum and energy score improve
  too.
- Re-pairing changes little here, so the grouped draws are reported as they
  are.

**Pair agreement, run grouping.** For two cells missing at the same time but
drawn in different groups: the share of draws in which both lie on the same
side of their own median. Independent draws give 50%.

| Data set | Model | Truth | One-shot | Grouped | Re-paired |
| --- | --- | ---: | ---: | ---: | ---: |
| `traffic` | CSDI | 66.8% | 74.1% | 51.1% | 74.1% |
| `beijing_air` | CSDI | 72.5% | 69.4% | 49.9% | 69.4% |
| `electricity` | CSDI | 61.2% | 59.0% | 49.8% | 59.0% |
| `traffic` | SSSD | 61.6% | 62.2% | 48.9% | 62.2% |
| `beijing_air` | SSSD | 76.5% | 71.1% | 49.6% | 71.1% |

- Run grouping can put two sensors that are missing at the same time in
  different groups, and their draws then become independent.
- Rank re-pairing gives each cell its grouped values in the order of the
  one-shot draws. It restores one-shot's agreement exactly and leaves every
  per-cell score unchanged. It needs the one-shot draws, so it costs one more
  pass.
- Span grouping never splits two cells at the same time step, which is the
  other reason it is the reported grouping.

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
