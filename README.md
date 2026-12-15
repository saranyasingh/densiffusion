# Divide and Impute

Grouped sampling for diffusion imputation on multivariate time series.

A diffusion imputer such as CSDI is trained by hiding some recorded values and
learning to restore them. At test time it fills every real gap in one pass,
which is a harder task than any it trained on. **Grouped sampling** splits the
missing cells into a few groups and fills one group per pass, while the other
missing cells stay as noise. Each pass then looks like a training input. It
changes only the sampler: no retraining, and it works with any trained model.

This repository holds the sampler, three imputers to run it on (CSDI, PriSTI,
SSSD), the experiments that compare it with standard one-shot sampling, and
their results.

## Results in brief

Change in CRPS of grouped against one-shot sampling, fully trained models,
4 draws each, mean of three seeds. Negative means grouped is better.

| Data set | CSDI | PriSTI | SSSD |
| --- | ---: | ---: | ---: |
| `electricity_mixed` | -1.5% | **-12.3%** | **-11.2%** |
| `electricity` | **-5.1%** | **-17.0%** | +0.7% |
| `traffic` | -0.8% | **-2.8%** | +1.1% |
| `beijing_air` | -1.2% | -1.3% | **-3.8%** |
| `aqi36` | **-3.9%** | -0.8% | -0.6% |
| `physionet` | +0.4% | +0.3% | +0.5% |

- Grouped sampling is at least 2% better on 7 of the 18 pairs and never more
  than 1.1% worse.
- The large gains are on the two electricity data sets.
- A grouped draw costs three one-shot draws. What happens at equal compute,
  how coherent the draws are, and the other data sets are in
  [docs/results.md](docs/results.md).

## Layout

| Path | Contents |
| --- | --- |
| `src/divide_and_impute/` | The package: the three models, the one-shot and grouped samplers, scores, data sets, masks and training |
| `scripts/` | Runners, report scripts, data preparation, and Slurm and Modal launchers |
| `results/fully_trained/` | Results and trained models of the full-size runs |
| `results/suite_2000_steps/` | Results of the earlier small-model suite |
| `results/figures/` | Figures made from the results |
| `docs/` | The run guide, the results page and notes on the models |
| `docs/slides/` | Presentation slides. |
| `archive/` | Earlier work on training masks, forecasting and other models. Not maintained. |

## Setup

Python 3.12 or later and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked --extra research
```

```sh
uv run --extra research pytest
```

## Run an experiment

Choose a data set and a model. Everything else is fixed, so that runs by
different people are the same experiment.

The small-model suite, on 4 CPU cores:

```sh
uv run python scripts/run_grouped_suite.py --dataset traffic --model csdi
```

The full-size model, on a Slurm GPU:

```sh
DATASET=traffic MODEL=csdi sbatch scripts/cluster/csdi_size.sbatch
```

- Data sets: `electricity_mixed`, `electricity`, `traffic`, `physionet`,
  `aqi36`, `beijing_air`.
- Models: `csdi`, `pristi`, `sssd`.

[docs/grouped_suite.md](docs/grouped_suite.md) is the full guide: setup, the
data sets, the fixed settings, Modal, and the block-missing data sets.

## Sample again from a trained model

The trained models are in `results/fully_trained/`. This repeats the
comparison with span grouping, without training:

```sh
DATASET=electricity MODEL=pristi VARIANT=spans sbatch scripts/cluster/csdi_size_sample.sbatch
```

Other variants are listed in the guide, including `spans_third`, which gives
grouped sampling a third of the diffusion steps so that both samplers cost
the same.

## Regenerate the figures

Both scripts read the results kept in the repository and sample nothing.

```sh
PYTHONPATH=src python scripts/report_csdi_size.py
```

```sh
PYTHONPATH=src python scripts/report_grouped_suite.py
```

## Use the sampler in code

`GroupedDDPMSampler` in `src/divide_and_impute/grouped_sampling.py` takes the
same model and noise schedule as the one-shot `DDPMSampler` in
`src/divide_and_impute/samplers.py`. The groups are computed from the mask
alone, never from data values. `scripts/run_imputation.py` shows both samplers
used on one trained model.
