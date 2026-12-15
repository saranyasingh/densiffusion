# Densiffusion

Diffusion-based time-series imputation research.

Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Use `uv sync --locked --extra research` to include SciPy and PyTorch.
Dependencies live in `pyproject.toml`; commit `uv.lock` after dependency changes.

Generators expose `generate(*, n_series, n_steps, dt, rng, **params)` and return
finite arrays shaped `(series, time, channels)`, including a channel axis for
univariate data. Times start at zero with spacing `dt`; use the supplied NumPy
`rng` for randomness. Put implementations in `src/densiffusion/generators/` or
any importable module.

Once a generator is available, copy `configs/generate.example.toml`, set its
`generator = "module:function"` and parameters, then run:

```sh
uv run densiffusion generate configs/local.toml --output data/train.npz
```

The `.npz` contains `values`, `times`, and a JSON `config` (including the seed),
readable with `numpy.load(path, allow_pickle=False)`. Existing files are not
overwritten; `data/` and `outputs/` are ignored by Git.

`contracts.py` defines generator and imputation sampler interfaces.
`pipeline.impute` samples intermediate points and checks observation preservation.
Generator implementations are supplied separately; the example config is a template.

Use `data.split_data` before `data.make_windows` to keep partitions separate.
`ImputationModel` supports a denoiser with an optional encoder. `run_experiment`
trains with a supplied objective, samples held-out imputations, and reports CRPS.
Supply the networks and use `DDPMSampler` or a custom sampler; see
[docs/training.md](docs/training.md) for the interfaces. Run
`uv run --extra research pytest` for the full test suite.

CSDI is available as `densiffusion.architectures.csdi.CSDIDenoiser`. Run the small
univariate GP training-and-sampling example locally with:

```sh
uv run python archive/scripts/train_csdi_gp.py --output outputs/csdi-gp
```

See [docs/csdi.md](docs/csdi.md) for the held-out refinement comparison with
interpolation and the exact GP posterior, configuration, and differences from
the paper. Use a fresh output directory; this example evaluates the training
resolution only.

A [stronger training comparison](docs/csdi.md#stronger-training-comparison) uses
more independent GP paths, quadratic noise scheduling, learning-rate decay,
and validation-only selection before scoring fresh test trajectories.

Future forecasting interfaces are reserved in `Forecaster`, `make_forecast_windows`,
`train_forecaster`, `forecast`, and `run_forecast_experiment`; the functions are stubs.

### Sparse electricity → CSDI → Chronos-2

Impute block-sparsified hourly electricity with CSDI, then zero-shot
[Chronos-2](https://arxiv.org/abs/2610.41956) on sparse / CSDI / linear / dense
oracle contexts (plus seasonal naive). See
[docs/fx_csdi_chronos2.md](docs/fx_csdi_chronos2.md).

```sh
uv sync --extra research --extra chronos
uv run python scripts/prepare_electricity.py --output data/electricity.npz
uv run --extra research --extra chronos python archive/scripts/run_csdi_chronos2.py \
    --data data/electricity.npz --output outputs/electricity_csdi_chronos2 \
    --device cuda
```
