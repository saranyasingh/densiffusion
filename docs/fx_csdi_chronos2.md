# Sparse multivariate TS → CSDI → Chronos-2

End-to-end comparison of [Chronos-2](https://arxiv.org/abs/2610.41956)
forecasting on a sparsely observed multivariate series versus the same series
after CSDI imputation.

## Recommended default: electricity + block missing

Hourly LSTNet electricity (periodic daily/weekly load). Default missingness
hides **12h blocks** (then observes 12h), so linear fill must bridge diurnal
peaks. Chronos evaluation is **zero-shot only** (`ENABLE_CHRONOS_FINETUNE =
False` in `scripts/run_csdi_chronos2.py`; flip to restore LoRA fine-tuning).

Anchors and metrics:

- **seasonal naive** and **last value**
- **dense_oracle**: Chronos-2 on true dense history (upper bound)
- **zeroshot_sparse / zeroshot_csdi / zeroshot_linear**
- Errors: MAE, RMSE, sMAPE, **MASE**, WQL, **SQL**

### Commands

```sh
uv sync --extra research --extra chronos
uv run python scripts/prepare_electricity.py --output data/electricity.npz

uv run --extra research --extra chronos python scripts/run_csdi_chronos2.py \
    --data data/electricity.npz --output outputs/electricity_csdi_chronos2 \
    --device cuda

# harder random sparsity
uv run --extra research --extra chronos python scripts/run_csdi_chronos2.py \
    --data data/electricity.npz --output outputs/electricity_random \
    --missing-mode random --keep-probability 0.25 --device cuda
```

Cluster:

```sh
sbatch scripts/cluster/electricity_csdi_chronos2.sbatch
```

## FX preset

```sh
uv run python scripts/prepare_fx.py --output data/fx.npz
uv run --extra research --extra chronos python scripts/run_csdi_chronos2.py \
    --preset fx --data data/fx.npz --output outputs/fx_csdi_chronos2 --device cuda
```

## Reading `results.json`

- `imputation.csdi_crps` vs `imputation.linear_crps`
- `forecast.zeroshot_*`, `forecast.dense_oracle`, `forecast.seasonal_naive`
- `deltas_csdi_minus_sparse` / `deltas_csdi_minus_linear`

### Fully missing windows (skip + linear fallback)

CSDI window imputation **requires at least one observed cell** in the window
to condition on. A window that is 100% hidden is skipped (not run through
CSDI). Hidden cells never covered by any partial window are filled with
channel-wise linear interpolation instead.

This is recorded under `imputation` in `results.json` (and logged):

| Field | Meaning |
|-------|---------|
| `policy` | `skip_fully_missing_windows_linear_fallback` |
| `n_windows` | Sliding windows considered |
| `n_windows_skipped_fully_missing` | Windows skipped (fully hidden) |
| `windows_skipped_fraction` | Skipped / total windows |
| `n_hidden_cells_csdi` | Hidden cells filled by CSDI averages |
| `n_hidden_cells_linear_fallback` | Hidden cells filled by linear only |
| `hidden_cells_linear_fallback_fraction` | Fallback / all hidden cells |
| `skipped_window_starts_sample` | First ≤32 skipped window starts |

Synthetic electricity/FX masks almost never skip; natural Intel Lab gaps may.

## Plots

The runner writes figures into the output directory when matplotlib is available.
Re-plot any finished run with:

```sh
uv run --with matplotlib python scripts/plot_csdi_chronos2_results.py \
    --run outputs/electricity_csdi_chronos2_<jobid>
```

Artifacts: `table.png`, `bars.png`, `imputation.png`, `examples.png`
(examples need `imputed.npz`).

## Self-supervised sparse training

The supervised runner above trains CSDI with dense ground truth at every
base-missing time. [`scripts/run_csdi_chronos2_selfsup.py`](../scripts/run_csdi_chronos2_selfsup.py)
keeps the same electricity → Chronos-2 evaluation, but training is nested:

1. Simulate a sparse observation set (`--missing-mode block` or `random`).
2. Among *available* times only, hide a fraction `--ssl-mask-rate` as SSL
   targets. Naturally missing times never enter the loss or conditioning.
3. Densify all base-missing times; zero-shot Chronos on sparse / CSDI / linear /
   dense-oracle contexts.

```sh
uv run --extra research --extra chronos python \
    scripts/run_csdi_chronos2_selfsup.py \
    --data data/electricity.npz \
    --output outputs/elec_selfsup_block \
    --missing-mode block --ssl-mask-rate 0.25 \
    --supervised-baseline --device cuda
```

`results.json` adds `protocol`, `ssl_mask_rate`, `observed_fraction`, and
`imputation.ssl_crps` (held-out SSL targets). With `--supervised-baseline`,
a sibling `supervised/` run uses the old dense-target protocol under the same
base mask.

`--ssl-dense-region` runs a quick density sweep over sliding windows and
**trains SSL only on the contiguous block** with the highest mean observed
fraction (default keep `--ssl-dense-keep-fraction 0.25` of windows per split).
Natural gaps still never become SSL targets; this only chooses *where* along
the timeline to train. Stats land in `results.json` under `ssl_dense_region`.

### Threshold sweeps (1D)

Two separate sweeps per missing mode (not a 2D grid):

| Sweep | Fixed | Varies |
|-------|-------|--------|
| **A** base sparsity | `ssl_mask_rate=0.25` | random `keep_probability`, or block observe fraction in a 24h period |
| **B** SSL hardness | block 12/12 or random keep 0.5 | `ssl_mask_rate` |

```sh
# list the 20 cells (A/B × block/random)
uv run python scripts/sweep_csdi_chronos2_selfsup.py --list

# one cell locally
uv run --extra research --extra chronos python \
    scripts/sweep_csdi_chronos2_selfsup.py \
    --sweep A --missing-mode block --index 3 \
    --data data/electricity.npz --output-root outputs \
    --device cuda --supervised-baseline

# cluster array (tasks 0–19)
sbatch scripts/cluster/electricity_csdi_chronos2_selfsup.sbatch

# threshold curves once runs finish
uv run --with matplotlib python scripts/plot_selfsup_thresholds.py \
    --root outputs
```

Plots: `thresholds_{block|random}_{A|B}.png` plus `thresholds_summary.json`
(includes a steepest-drop `threshold_hint_x` on the self-sup forecast curve).

## Intel Lab (natural missingness)

[Intel Berkeley lab sensors](https://db.csail.mit.edu/labdata/labdata.html):
temperature only, densest 20 motes, **1-minute** grid (targets ~50% observed
from real packet loss — no synthetic base mask). SSL mask rate **0.25** (best
random Sweep B setting). Chronos scores only on horizon cells that were
actually observed; dense-oracle / supervised baseline are off.

Training skips empty SSL windows; post-training `impute_series` skips
fully-missing CSDI windows and linearly fills any leftover gap cells (see
above). Check `imputation.n_windows_skipped_fully_missing` in that run’s
`results.json`.

```sh
uv run python scripts/prepare_intel_lab.py --output data/intel_lab.npz

uv run --extra research --extra chronos python \
    scripts/run_csdi_chronos2_selfsup.py \
    --preset intel_lab \
    --data data/intel_lab.npz \
    --output outputs/intel_lab_selfsup \
    --device cuda

sbatch scripts/cluster/intel_lab_csdi_chronos2_selfsup.sbatch
```

## Beijing air quality (natural missingness)

[UCI Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
(Chen 2017): hourly **PM2.5** at 12 monitoring sites (Mar 2013 – Feb 2017).
Gaps are the dataset’s native `NA`s (no synthetic base mask). Observed fraction
is high (~98% for PM2.5; sites rarely all-missing), so this is a **light**
natural-gap regime vs Intel Lab — good for testing densification without empty
windows, not a ~50%-sparse stress test. Hourly Chronos settings match
electricity (context 168 / horizon 24 / season 24); SSL mask rate **0.25**.

```sh
uv run python scripts/prepare_beijing_air.py --output data/beijing_air.npz

uv run --extra research --extra chronos python \
    scripts/run_csdi_chronos2_selfsup.py \
    --preset beijing_air \
    --data data/beijing_air.npz \
    --output outputs/beijing_air_selfsup \
    --device cuda

sbatch scripts/cluster/beijing_air_csdi_chronos2_selfsup.sbatch
```

## BDG2 building electricity (natural missingness)

[Building Data Genome 2](https://openenergyhub.ornl.gov/explore/assets/the-building-data-genome-2-bdg2-data-set/)
([Miller et al.](https://arxiv.org/abs/2006.02273)): hourly whole-building
**electricity** meters (2016–2017). Uses the cleaned release where zeros /
screened outliers are already `NaN` (no synthetic base mask). The prepare
script auto-picks the sparsest site that can fill ~20 mid-sparsity meters
(default observed fraction band 0.50–0.95) so gaps matter but windows stay
conditionable.
Hourly Chronos settings match electricity; SSL mask rate **0.25**.

```sh
uv run python scripts/prepare_bdg2.py --output data/bdg2.npz
# optional: --site Fox --n-channels 20 --min-observed 0.5 --max-observed 0.9

uv run --extra research --extra chronos python \
    scripts/run_csdi_chronos2_selfsup.py \
    --preset bdg2 \
    --data data/bdg2.npz \
    --output outputs/bdg2_selfsup \
    --device cuda

sbatch scripts/cluster/bdg2_csdi_chronos2_selfsup.sbatch
# optional: train SSL on densest contiguous window block
# sbatch scripts/cluster/bdg2_csdi_chronos2_selfsup.sbatch --ssl-dense-region
```

## AQI-36 (CSDI's air-quality benchmark)

Hourly **PM2.5** at 36 Beijing stations (May 2014 – Apr 2015) from the
[STMVL release](https://www.microsoft.com/en-us/research/uploads/prod/2016/06/STMVL-Release.zip)
(Yi et al. 2016, built on Zheng et al. 2015 Urban Air) — the AQI-36 set used by
BRITS, GRIN and CSDI. About 13% of cells are naturally missing; `pm25_missing.txt`
hides a further ~11% (simulated failures) that still have ground truth. The
prepare script trains on the `pm25_missing.txt` mask (~75% observed) and saves
those held-out cells as `eval_mask`, so `results.json` reports `csdi_crps` /
`linear_crps` (normalized) and `csdi_mae` / `linear_mae` (µg/m³) against real
values. Pass `--no-holdout` to train on the natural gaps only. Hourly Chronos
settings match electricity; SSL mask rate **0.25**. Our split is chronological
70/15/15 and windows are 97 h, so MAE is not directly comparable to CSDI's
test-month (Mar/Jun/Sep/Dec, 36 h window) numbers.

```sh
uv run python scripts/prepare_aqi36.py --output data/aqi36.npz

uv run --extra research --extra chronos python \
    scripts/run_csdi_chronos2_selfsup.py \
    --preset aqi36 \
    --data data/aqi36.npz \
    --output outputs/aqi36_selfsup \
    --device cuda

sbatch scripts/cluster/aqi36_csdi_chronos2_selfsup.sbatch
```

## Data-shape sweep: when does CSDI beat non-diffusion imputers?

[`scripts/run_shape_sweep.py`](../scripts/run_shape_sweep.py) holds the
forecaster fixed (zero-shot Chronos-2, 168h context → 24h) and varies one knob
at a time on complete data that it masks itself. Unlike the runners above,
imputation is **per origin and causal**: each test origin gets a fresh mask
inside its context window and every imputer fills only that window, so
nothing after the origin leaks in. Gaps are **per channel** by default, so
cross-channel signal is available (the `shared_block` cell removes it).

Imputers (all learn only from base-observed training cells):

| Arm | What it is |
|-----|-----------|
| `csdi_median` / `csdi_mean` | self-sup CSDI (SSL `mix` masks), 32 draws, coordinate-wise median / mean |
| `csdi_persample` | Chronos on 16 individual draws, pooled mixture quantiles |
| `det_csdi_mae` | same CSDI backbone and SSL masks, trained with MAE as a one-shot regressor (the key control: isolates diffusion vs objective) |
| `saits` | [PyPOTS](https://github.com/WenjieDu/PyPOTS) SAITS, MAE (ORT+MIT, 20% point MIT) |
| `gaussian_joint` | stationary block-Toeplitz Gaussian conditional (Kalman-equivalent for linear-Gaussian SSMs) |
| `gp_temporal` | same, per channel (no cross-channel information) |
| `mice` | sklearn IterativeImputer over channels, ±1 lags, clock |
| `linear` | channel-wise linear interpolation |
| `chronos_nan` / `oracle` | Chronos on the NaN context / dense truth |

Cells (`--list` prints all 24): electricity variants that change one property
(`elec_gaussmarg` / `elec_raw` / `elec_sq` keep the copula and change marginal
skew; `elec_surrogate` is a phase-randomized linear-Gaussian twin;
`elec_decoupled` removes cross-channel co-movement; `train0.2` cuts data), a
synthetic ladder (linear-Gaussian → nonlinear maps → skewed innovations →
on/off switching), missing rate, point vs block vs shared block, gap length
3–96h, and distance of a single 12h gap from the forecast origin.

`results.json` reports imputation MAE/RMSE/CRPS per arm, CSDI posterior
diagnostics (spread, |skew|, Sarle bimodality, 50/90% coverage, Monte Carlo
SE of the median), forecast MAE/MSE/CRPS per arm, Diebold-Mariano tests of
each CSDI summary vs every other arm, and `headline` (CSDI's % advantage over
the best non-diffusion arm). Units are train-normalized z-scores.

```sh
uv sync --extra research --extra chronos --extra baselines
uv run python scripts/run_shape_sweep.py --list
uv run --extra research --extra chronos --extra baselines python \
    scripts/run_shape_sweep.py --cell 0 --quick --output-root /tmp/shape_smoke

sbatch scripts/cluster/shape_sweep.sbatch   # array 0–23

uv run --extra research --extra baselines --with matplotlib python \
    scripts/plot_shape_sweep.py --root outputs/shape_sweep
```

The plot script writes `shape_summary.md`, `shape_feature_ranking.json`
(Spearman across cells between CSDI's forecast advantage and each data
feature / posterior diagnostic), and `shape_{axes,decoupling,features,summaries}.png`.
