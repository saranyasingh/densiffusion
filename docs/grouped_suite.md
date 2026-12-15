# The grouped-sampling suite: one command, fixed settings

This is the single way to produce the results table. You choose a **data set**
and a **model**. Every other setting is fixed in
`scripts/run_grouped_suite.py`, so runs by different people are the same
experiment.

## 1. What to run

Pick one row of section 3 and one model of section 4. Then use one of these.
All three start the same command and give the same output files.

Laptop or any machine with 4 CPU cores:

```bash
uv run python scripts/run_grouped_suite.py --dataset traffic --model csdi
```

Slurm (three array tasks, one per seed):

```bash
DATASET=traffic MODEL=csdi sbatch scripts/cluster/grouped_suite.sbatch
```

Modal (three containers, one per seed):

```bash
uv run --with modal modal run --env Densiffusion scripts/modal_grouped_suite.py --dataset traffic --model csdi
```

- **Data sets:** `electricity_mixed`, `electricity`, `traffic`, `physionet`,
  `aqi36`, `beijing_air`.
- **Models:** `csdi`, `pristi`, `sssd`.
- **Seeds:** always 0, 1 and 2. You do not choose them.
- **Hardware:** CPU only, four threads. No GPU is used anywhere.

### Do not pass anything else

- No option of the suite changes a result. `--seeds`, `--data-dir`,
  `--output`, `--prepare-only`, `--summary-only` only say which seeds this
  call runs and where files go.
- `--smoke` is a few-minute test that the setup works. Its numbers mean
  nothing and go to a separate `smoke/` folder.
- Do not call `scripts/run_imputation.py` yourself for table results. A
  setting changed there makes the run a different experiment.
- If a setting has to change, change it in `scripts/run_grouped_suite.py`,
  commit it, and tell everyone. The settings id (section 7) changes with it.

## 2. One-time setup

```bash
uv sync --extra research
```

Prepare the data files where there is internet (on Slurm: the login node).
Modal does this by itself.

```bash
for d in electricity_mixed electricity traffic physionet aqi36 beijing_air; do
    uv run python scripts/run_grouped_suite.py --dataset $d --model csdi --prepare-only
done
```

On Slurm also run `mkdir -p logs`. The job script uses this repository's usual
partition and account; its header says how to pass a CPU partition instead.

### How long one seed takes

Measured for `csdi` on 4 CPU cores, training plus scoring. A job runs three
seeds: in parallel on Slurm and Modal, one after another on a laptop.

| Data set | One seed |
| --- | ---: |
| `electricity_mixed` | 7 minutes |
| `beijing_air` | 11 minutes |
| `aqi36` | 14 minutes |
| `physionet` | 67 minutes (53 of them scoring 599 patients) |

`electricity` and `traffic` were not timed with the suite; from the earlier
runs expect 20 to 30 minutes. `pristi` and `sssd` were not timed at full
length. `sssd` trains five times as many steps and samples with four times
as many diffusion steps, so expect several times these numbers.

## 3. The data sets

| Name | Data | Channels | What is hidden | What is scored |
| --- | --- | ---: | --- | --- |
| `electricity_mixed` | LSTNet electricity (`prepare_electricity.py`) | 8 | Gap mask | Hidden cells in the last 15% of time |
| `electricity` | The CSDI paper's electricity file (GluonTS) | 8 | Gap mask | Hidden cells over the whole series |
| `traffic` | The CSDI paper's traffic file (GluonTS) | 8 | Gap mask | Hidden cells over the whole series |
| `physionet` | CSDI's healthcare data: PhysioNet 2012, 4,000 patients, 48 hours | 35 | 50% of the recorded values of the test patients, at random | Those hidden values, for the last 15% of patients |
| `aqi36` | CSDI's air-quality data: 36 Beijing stations | 36 | CSDI's own test cells | Those cells in CSDI's test months (3, 6, 9, 12) |
| `beijing_air` | UCI Beijing multi-site PM2.5 | 12 | Gap mask, on top of the real gaps | Hidden recorded values in the last 15% of time |

- **Gap mask:** 13 steps hidden in every channel after every 12 observed,
  plus irregular gaps and gaps in single channels. About 57% of the cells are
  hidden. This is the mask of the earlier results.
- **The model never sees a scored cell**, in training or as input.
- **Cells with no reading in the raw data are never scored**, as in CSDI.
- **Mask seed 0 everywhere.** Every model and seed gets the same hidden cells.

### How this compares with CSDI's own tests

| Name | Same as CSDI | Different from CSDI |
| --- | --- | --- |
| `physionet` | Data, 35 variables, hourly bins, 50% random test cells, training on all readings of the training patients, scores on normalised values | One 70/15/15 split of patients, not five folds |
| `aqi36` | Data, test cells, test months, 36-hour test windows that do not overlap, training on every reading of the other months | Validation windows come from the training months; no month is held out |
| `electricity`, `traffic` | Data source | CSDI forecasts these (it hides the last 24 steps). Under that mask the grouped sampler equals one-shot, so the suite uses the gap mask. 8 series, not all |
| `electricity_mixed`, `beijing_air` | — | CSDI does not use these |

For every data set the model is smaller and trains for fewer steps than
CSDI's (section 4), and training hides cells with even mix (section 5), not
with CSDI's strategy. So the numbers are not comparable with the paper's
tables. They are comparable with each other.

## 4. The models

All three are built by `--arch` of the same script and share data, masks,
training loop, both samplers and scoring.

| Model | Size | Noise schedule | Training steps |
| --- | --- | --- | ---: |
| `csdi` | 32 wide, 2 layers, 4 heads | 50 steps, 0.0001 to 0.5, quadratic | 2,000 |
| `pristi` | 32 wide, 2 layers, 4 heads | 50 steps, 0.0001 to 0.2, quadratic | 2,000 |
| `sssd` | 32 wide, 2 layers | 200 steps, 0.0001 to 0.02, linear | 10,000 |

These are the settings of the earlier results. Each model keeps the noise
schedule it was designed for, and SSSD needs the longer training.

## 5. Fixed for every run

| Setting | Value |
| --- | --- |
| Training masks | Even mix over 5 arms: `bernoulli`, `uniform`, `gap`, `historical`, `mix`, 20% each |
| Cells with no value, as model input | Scaled noise (`--fill noise`), as in CSDI's code |
| Optimiser | Adam, learning rate 0.001, divided by 10 at 75% and 90% of training, batch 16 |
| Draws per window | 4 |
| Grouped sampler | 3 groups, grouping `runs` |
| Seeds | 0, 1, 2 (model and sampling noise) |
| Mask seed | 0 |
| Threads | 4 |

## 6. What one run compares

For each seed there is **one trained model**. Three sets of draws come from
it and are scored on the same cells:

1. **One-shot.** All hidden cells are drawn in one pass. This is the
   baseline: even mix on 5 arms with the normal sampler.
2. **Grouped.** The hidden cells are drawn in 3 groups, one after another.
3. **Re-paired.** The grouped values, put in the order of the one-shot draws.

### Metrics

| Metric | Meaning |
| --- | --- |
| CRPS | CSDI's formula: 19 quantile levels, divided by the sum of the absolute true values |
| MAE | Error of the median draw |
| MSE, RMSE | Squared error of the median draw |
| CRPS-sum | CRPS of the sum over channels at each time step |

Scores are in the units of the data, except `physionet`, which is on
normalised values as in CSDI. The summary gives each score and its change
against one-shot, with the standard error over windows.

### Coherence

Coherence asks whether two hidden cells at the same time step move together
in the draws as they do in reality.

- For each such pair, look at each draw: are both cells above their own
  median draw, or both below? The share of draws where they are is **Draws**.
- Do the same for the true values. That share is **Truth**.
- **Gap = Truth minus Draws**, in points. Zero means the draws move together
  as the truth does. A positive gap means the draws are too independent.
- Draws that are independent across a pair give Draws = 50%.

The summary reports this twice: for every pair of hidden cells at one time
step, and for the pairs that the grouped sampler draws in two different
groups. The second table is where grouped sampling can lose coherence. The
last column is the sampler's gap minus one-shot's gap on the same pairs.

### Rank re-pairing

At each hidden cell the grouped values are sorted. The draw that is lowest in
the one-shot draws gets the lowest grouped value, the second lowest gets the
second, and so on. One one-shot draw supplies the ranks for the whole window.

- Each cell keeps exactly its grouped values. CRPS, MAE and MSE are the same
  as for grouped.
- How cells move together comes from the one-shot draws. CRPS-sum and
  coherence change.
- It is computed in every run from the two sets of draws already made. There
  is nothing to rerun.

**Rule:** report grouped. If grouped's gap is above one-shot's by more than
two standard errors in the coherence tables, report re-paired for that data
set and model, and say so.

## 7. Output and how to check that two runs are the same experiment

`outputs/grouped_suite/<dataset>/<model>/`:

| File | Content |
| --- | --- |
| `summary.md`, `summary.json` | The tables: scores, changes, coherence, per seed |
| `seed<k>.json` | Every score of seed k |
| `seed<k>.run.json` | The settings id, the git commit and the full argument list |
| `seed<k>.log` | The training and sampling log |
| `seed<k>.pt`, `seed<k>_draws.npz` | The model and the draws of both samplers |

A finished seed is skipped when the command is run again. The summary is
rebuilt from the seeds that are there.

The **settings id** is a hash of every fixed argument. It is printed at the
top of `summary.md`. Two runs are the same experiment if their ids match:

| Data set | `csdi` | `pristi` | `sssd` |
| --- | --- | --- | --- |
| `electricity_mixed` | `d17cd39e045f` | `97eaa8a9f360` | `c553d9d9bc21` |
| `electricity` | `3d0d8298d735` | `bfdab415f482` | `38150ae12d54` |
| `traffic` | `aacad9ef4915` | `290e797ac271` | `267b22b1d746` |
| `physionet` | `e03679ef2bab` | `1137c3950c64` | `e6d0de858d0e` |
| `aqi36` | `3f55e672ba38` | `9f0e3053a2f1` | `b8d74bd01b25` |
| `beijing_air` | `e2aed2aaa16c` | `14544e7e660a` | `902fc819302c` |

Everyone should also run from the same git commit (`seed<k>.run.json` records
it). Numbers can differ in the last digits between machines, because CPU
arithmetic is not bit-identical across processors.

## 8. The run list

18 jobs, each with seeds 0, 1 and 2. Write your name next to a job before you
start it.

| Data set | `csdi` | `pristi` | `sssd` |
| --- | --- | --- | --- |
| `electricity_mixed` | Jeffrey (done) | Jeffrey (done) | Jeffrey (done) |
| `electricity` | Jeffrey (done) | Jeffrey (done) | Jeffrey (done) |
| `traffic` | Jeffrey (done) | Jeffrey (done) | Jeffrey (done) |
| `physionet` | Jeffrey (done) | Jeffrey (done) | Jeffrey (done) |
| `aqi36` | Jeffrey (done) | Jeffrey (done) | Jeffrey (done) |
| `beijing_air` | Jeffrey (done) | Jeffrey (done) | Jeffrey (done) |

## 9. Outside the suite: AQI-36 with a CSDI-size model

The suite's small model is weak on AQI-36 (worse than straight-line
interpolation after 2,000 steps). `scripts/modal_aqi36_csdi_size.py` runs the
same `aqi36` test with the model and training length of the CSDI paper (64
wide, 4 layers, 8 heads, 70,000 steps) on a Modal GPU:

```bash
uv run --with modal modal run --env Densiffusion scripts/modal_aqi36_csdi_size.py
```

It writes the suite's tables to `outputs/aqi36_csdi_size/summary.md`. It is
not a suite result and has no settings id; its settings are in `run.json`
there. Run it with `--smoke` first.

### The other data sets and models at that size

`scripts/modal_csdi_size.py` (Jeffrey's script) is the same run for the other
five data sets, and takes `--model csdi` (default), `pristi` or `sssd`:

```bash
uv run --with modal modal run --env Densiffusion scripts/modal_csdi_size.py --dataset traffic --model pristi
```

- Size: 64 wide, 4 layers, 8 heads for every model. The noise schedule is the
  suite's for that model.
- Training: 200 epochs at batch 16, so 9,000 steps for `electricity_mixed`,
  51,000 for `electricity`, 35,000 for `traffic`, 34,000 for `physionet`,
  12,000 for `beijing_air` and 70,000 for `aqi36`. SSSD never gets fewer than
  the suite's 10,000.
- `aqi36` is accepted for `pristi` and `sssd`; for `csdi` it keeps its own
  script above.
- Output: `outputs/<dataset>_csdi_size/` for CSDI and
  `outputs/<dataset>_<model>_csdi_size/` for the other two.
- With `--model csdi` the arguments are exactly those of the CSDI-size results
  on `jeffrey/grouped-suite-results`.
- PriSTI and SSSD at this size have run only at toy size on a CPU. Run with
  `--smoke` first.

### The same run on the cluster, and four block-missing data sets

`scripts/run_csdi_size.py` is that procedure without Modal, and
`scripts/cluster/csdi_size.sbatch` submits it: three array tasks, one seed
each, one GPU each. Give the data set and the model:

```bash
DATASET=metr_la_block MODEL=pristi sbatch scripts/cluster/csdi_size.sbatch
```

`MODEL` is `csdi`, `pristi` or `sssd`. `DATASET` is one of the suite's six, or
one of four new ones with the block-missing mask of GRIN and PriSTI: each
sensor loses stretches of 1 to 4 hours, plus 5% of single readings.

| `DATASET` | Data | Sensors | Step | Hidden stretches |
| --- | --- | ---: | --- | --- |
| `metr_la_block` | METR-LA traffic speed, real gaps kept | 207 | 5 min | 12 to 48 steps |
| `pems_bay_block` | PEMS-BAY traffic speed | 325 | 5 min | 12 to 48 steps |
| `intel_lab_block` | Intel Berkeley Lab temperature, real outages kept | 20 | 5 min | 12 to 48 steps |
| `aqi36_block` | AQI-36, real gaps kept, CSDI's test months | 36 | 1 hour | 1 to 4 steps |

- Mask: `sample_mask` of the GRIN code with PriSTI's values for METR-LA and
  PEMS-BAY (`p=0.0015`, `p_noise=0.05`, 12 to 48 steps). It hides about 9% of
  the cells. It covers the whole series; the hidden readings of the last 15%
  of time are scored (for `aqi36_block`: of months 3, 6, 9, 12).
- Windows: 24 steps for the three five-minute sets, as PriSTI uses; 36 for
  `aqi36_block`. Training windows start every 6 steps (every step for
  `aqi36_block`).
- Training: 200 epochs, by the lab's `--epochs 200`, which gives the step
  numbers listed above for the six suite data sets.
- Everything else is as on Modal: same size, even mix, noise fill, 3 groups,
  4 draws, seeds 0, 1, 2, same tables. For the six suite data sets the
  arguments equal the Modal script's (`tests/test_csdi_size.py`).

One-time setup on a login node:

```bash
for d in metr_la_block pems_bay_block aqi36_block intel_lab_block; do uv run --with h5py python scripts/run_csdi_size.py --dataset $d --model csdi --prepare-only; done
```

PEMS-BAY is not downloaded for you: put `pems-bay.h5` of the DCRNN release in
`data/pems_bay_cache/` first.

A few-minute test of one seed (numbers mean nothing):

```bash
DATASET=metr_la_block MODEL=csdi sbatch --array=0 scripts/cluster/csdi_size.sbatch --smoke
```

Not yet run on a GPU or on the real METR-LA, PEMS-BAY or Intel Lab files; they
were checked on stand-in files of the same shape. Differences from PriSTI's
own protocol: the suite's 70/15/15 split in time and its scoring, 4 draws, and
on `aqi36_block` the block mask in place of PriSTI's simulated-failure mask.
On hourly data the stretches are 1 to 4 steps, so `aqi36_block` is close to
scattered gaps.

### Sampling again from the trained models with another grouping

`scripts/cluster/csdi_size_sample.sbatch` is the cluster form of
`scripts/modal_csdi_size_sample.py`: it loads the trained model of every seed
(no training) and repeats the comparison with one sampler setting changed.
`VARIANT` defaults to `spans`.

**Equal compute at equal draws.** `VARIANT=spans_third` (span grouping) and
`VARIANT=third` (run grouping) give grouped sampling a third of the diffusion
steps (17 of 50; 67 of 200 for SSSD) and leave one-shot at all of them. Both
samplers then make 4 draws with the same number of model calls (3 passes of
17 steps against 1 pass of 50), so `summary.md` is the equal-compute
comparison directly. One-shot repeats the original run's scores.

```bash
for m in csdi pristi sssd; do for d in electricity_mixed electricity traffic beijing_air aqi36 physionet; do DATASET=$d MODEL=$m VARIANT=spans_third sbatch scripts/cluster/csdi_size_sample.sbatch; done; done
```

```bash
DATASET=electricity MODEL=pristi sbatch scripts/cluster/csdi_size_sample.sbatch
```

The trained models are in `densiffusion_results/` on the branch
`jeffrey/grouped-suite-results`; the setup lines at the top of the script copy
them into the working tree. Results go to
`outputs/<run folder>_<VARIANT>/summary.md`. Its lab arguments equal those
recorded for all 30 re-sampling runs in `densiffusion_results/`, and on CPU it
reproduces `electricity_mixed_csdi_size_spans` seed 0 to six digits. It has
not been run on a GPU or with the PriSTI and SSSD checkpoints.

## 11. Tables and figures

Both report scripts read the results kept in the repository, so anyone can
regenerate every table and figure. Neither trains or samples anything.

```bash
PYTHONPATH=src python scripts/report_csdi_size.py
```

reads `densiffusion_results/` (the fully trained runs: equal draws, 12 draws,
a third of the steps, the groupings and the block-missing data sets) and
writes the figures to `outputs/csdi_size/figures/`.

```bash
PYTHONPATH=src python scripts/report_grouped_suite.py
```

reads `outputs/grouped_suite/` (the 2,000-step suite) and writes
`SUMMARY.md`, `all_results.csv` and the figures next to the results.

To report on results kept elsewhere, pass `--results` (first script) or
`--root` (second script).
