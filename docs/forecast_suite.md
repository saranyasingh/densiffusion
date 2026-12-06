# Bandit vs even-mix forecast suite

A 12-job experiment, run on [Modal](https://modal.com), that asks one question:

> On `electricity_mixed`, does a mask-curriculum **bandit rewarded only by
> forecast quality** train a CSDI imputer that is better for imputation and for
> downstream forecasting than **no bandit with an even mix** of the same mask
> families?

| Arm | `run_id` prefix | What it is |
|---|---|---|
| Treatment | `bandit_forecast` | Discounted-Thompson bandit over mask families, reward = forecast-only loss (`--mask-strategy bandit --reward-mode forecast_loss`) |
| Control | `csdi_even_mix` | No bandit. Each training window draws one mask family uniformly at random from the same menu (`--mask-strategy even_mix`) |

Each arm runs on seeds 0 to 5, so 2 × 6 = **12 jobs**, one GPU container each,
all in parallel. Both arms are scored on **base CRPS** and **forecast MAE**
(lower is better for both).

## Files

| File | Role |
|---|---|
| `scripts/forecast_suite.py` | Pure-Python definition: arms, seeds, `Job.argv()`, metric extraction, result loading. No Modal import. |
| `scripts/modal_forecast_suite.py` | Modal app: image, GPU function, launcher (`main`) and downloader (`collect`). |
| `scripts/analyze_forecast_suite.py` | Paired statistics, figures and `report.md`. |
| `scripts/run_csdi_chronos2_bandit.py` | The runner each job executes (existing; gained `add_base_crps`, see [Metrics](#metrics)). |
| `tests/test_forecast_suite.py` | Tests for the job matrix, metric extraction, statistics and analysis. |

## What one job does

Every job runs `scripts/run_csdi_chronos2_bandit.py` with
`--preset electricity_mixed --data data/electricity.npz --device cuda --seed S`
plus the arm's flags. It is the full pipeline, not `--impute-only`:

1. **Data.** Hourly electricity, T = 26,304 steps, 20 channels, split 70/15/15
   in time. `electricity_mixed` hides cells with a mix of shared blocks and
   channel-specific gaps (`mixed_gap_rate=0.1`, `mixed_channel_specific=0.35`),
   leaving about 43% of cells observed. The dense series is kept as ground truth
   for scoring.
2. **Train CSDI** on windows of length 97 (stride 48), 200 epochs, batch 16,
   50 diffusion steps (quadratic schedule), final-epoch weights kept. Training
   targets are self-supervised: extra observed cells are hidden
   (`ssl_mask_rate=0.25`) and the model learns to fill them. **The arms differ
   only in how those SSL masks are chosen.**
3. **Impute** the whole series with 16 CSDI draws (median aggregate).
4. **Forecast** with zero-shot Chronos-2 on test-split origins (context 168,
   horizon 24, stride 24) from several context sources: sparse, CSDI-imputed,
   linear-filled and dense oracle, plus seasonal-naive and last-value baselines.
5. Write `results.json` (plus `imputed.npz`, `csdi.pt`, `training.log`, and for
   the bandit `bandit.png`).

### The two arms

Both use the **same mask-family menu** (`--arm-set family`): Bernoulli
(rate 0.5), CSDI-uniform (per-window rate ~ U(0, 1)), gap, historical
(circular shifts of the real missingness) and mix of Bernoulli and historical.

**`bandit_forecast`** picks the family online:

- Discounted Thompson sampling (`discount=0.95`, exploration `floor=0.1`),
  with a prior that mildly favors the CSDI-uniform arm
  (`uniform_prior_strength=2`, `uniform_prior_advantage=0.02`; other arms get strength 1 and mean 0).
- 10% of training is warm-up with random arms; each chosen arm is then trained
  for a burst of 200 optimizer steps before it is rewarded.
- **Reward = forecast gain** (`--reward-mode forecast_loss`). Chronos-2 is
  LoRA-fine-tuned once on the sparse train split (1000 steps, lr 1e-4). At each
  reward step it forecasts held-out validation origins (3 origins, 4 channels)
  from the sparse context versus the sparse context plus the **current CSDI
  imputations**. Reward is `MAE(sparse) - MAE(sparse + imputed)`. There is no
  imputation-loss or SSL term in this reward, so the bandit optimizes forecasting
  and nothing else.

**`csdi_even_mix`** has no reward, no Thompson updates and no Chronos probe.
For every training window it draws one family uniformly (each of the 5 gets 1/5
of the time in expectation).

The bandit job therefore does extra work (probe fine-tune and repeated probe
forecasts) and uses validation data to steer training. Keep that in mind when
reading a bandit win; it is part of what the method is.

## Pairing

For a given seed, both arms share the same missingness mask, train/val/test
split and normalizer (`seed` drives `artificial_observation_mask`). That makes
the comparison **paired by seed**, and gives a built-in check: the
zero-shot-on-sparse-context Chronos MAE does not depend on the imputer, so it
must be identical across the two arms of a seed. The analysis reports this as
the "data check" and flags a mismatch.

## Metrics

Both are computed per job and compared per seed. Lower is better.

**Forecast MAE** is `forecast.zeroshot_csdi.mae`: Chronos-2 point-forecast MAE
(median quantile), in original units, when the context is the CSDI-completed
series, averaged over test origins.

**Base CRPS** is `imputation.base_all_csdi_crps`: CRPS of the 16 CSDI draws on
the **base-missing cells** (the cells hidden by the preset) against the **dense
ground truth**, in normalized units. `base_test_*` is the same restricted to the
test split and is reported as a secondary column (`base_crps_test`).

> **Pitfall that was fixed.** In the full forecast path the runner's existing
> `imputation.csdi_crps` / `linear_crps` score base-missing cells against the
> *zero-filled* series (`full_n`), not the dense truth. The tell: linear-fill
> "CRPS" there is about 0.83 to 0.85, which is E|z| for normalized data, whereas
> the impute-only path (true dense truth) gives about 1.03. Those legacy keys do
> not measure imputation accuracy. `run_csdi_chronos2_bandit.py` now calls
> `add_base_crps(...)` after the forecast run to add
> `base_{all,test}_{csdi,linear}_crps` against dense truth, and
> `forecast_suite.extract_metrics` reads those and **refuses** results that only
> have the legacy value. Existing cluster results under `densiffusion_results/`
> predate this and are not comparable on CRPS.

Also extracted for context (not tests): linear-fill CRPS, SSL CRPS, MASE, the
reference forecasters' MAE (sparse, linear, dense oracle, seasonal naive),
observed fraction, number of origins and runtime.

## Running it on Modal

The local machine only needs the `modal` client.

```bash
uv run --with modal modal setup        # once

# 1. Cheap smoke test first: tiny model + Chronos-2-small, one seed
uv run --with modal modal run scripts/modal_forecast_suite.py \
    --run-name smoke --seeds 0 --quick

# 2. The real 12-job run (blocks, downloads, then analyzes)
uv run --with modal modal run scripts/modal_forecast_suite.py

# 2b. Or detach, then fetch + analyze later
uv run --with modal modal run --detach scripts/modal_forecast_suite.py \
    --run-name forecast_suite_v1
uv run --with modal modal run scripts/modal_forecast_suite.py::collect \
    --run-name forecast_suite_v1
```

| Option | Meaning |
|---|---|
| `--run-name` | Namespace on the Volume and locally (default `forecast_suite`) |
| `--seeds` | `0-5` (default), `0,2,4`, or `0-2,5` |
| `--arms` | `bandit_forecast,csdi_even_mix` (default both) |
| `--quick` | Tiny smoke configuration |
| `--force` | Recompute jobs that already exist on the Volume |
| `--out-dir` | Local results root (default `outputs/modal_suite`) |
| `--no-analyze` | Skip the analysis step |
| `DENSIFFUSION_MODAL_GPU` (env) | GPU type, default `A100` |

### How the Modal side works

- **Image** (`debian_slim`, Python 3.12): torch, numpy, scipy, pandas,
  transformers, accelerate, peft, chronos-forecasting and matplotlib pinned to
  the versions in `uv.lock`. Chronos-2 weights (`amazon/chronos-2` and the
  `-small` smoke model) are downloaded at image build time so 12 parallel jobs
  never hit the Hub. `src/`, `scripts/` and `data/electricity.npz` are mounted
  from your **working tree**, so uncommitted edits are what runs.
- **Submission.** `main()` builds the job list (`build_jobs`) and calls
  `run_job.spawn(spec)` once per job, then loops over `call.get()`. Spawned jobs
  keep running if you `--detach`.
- **`run_job`** (one GPU container, 6 h timeout, 1 retry) builds the runner
  command with `Job.argv(...)`, runs it with `subprocess`, and commits the
  results Volume (also on failure, so a retry can reuse `csdi.pt`).
- **Persistence.** Each job writes to the Volume
  `densiffusion-forecast-suite` under `/<run_name>/<arm>_seed<k>/`. A job whose
  `results.json` already exists is skipped unless `--force`.
- **Local copy.** `main` saves `results.json` and a log tail per job and writes
  `manifest.json` (run name, GPU, git commit and dirty flag, job list) to
  `outputs/modal_suite/<run_name>/`. `::collect` downloads `results.json`, the
  full `training.log` and `bandit.png` for finished runs; large artifacts stay on
  the Volume.
- **Failures** are recorded in `failures.json`; the other jobs' results are
  still saved and analyzed, and the command exits non-zero.

## Analysis

Runs automatically at the end of `main` / `collect`, or by hand:

```bash
uv run --extra research python scripts/analyze_forecast_suite.py \
    outputs/modal_suite/forecast_suite
```

Add `--no-validate` to skip checking each run's recorded `args` against its arm's
expected config (otherwise a bandit run with the wrong reward is rejected).

### Statistics

For each metric, over seeds that have both arms, `diff = bandit - even_mix`
(negative favors the bandit). Reported: mean difference, mean per-seed % change,
95% t-interval and bootstrap interval, bandit win count, paired effect size
`d_z`, and an exact **sign-flip permutation p-value** (two-sided, on the mean
difference).

With 6 seeds the smallest attainable p-value is `2 / 2^6 ≈ 0.031`, and the
t-interval assumes roughly normal seed-to-seed differences, so treat results as
a coarse guide, not proof. Unpaired seeds are excluded from the paired tests.

### Outputs (in `<root>/analysis/`)

| File | Contents |
|---|---|
| `report.md` | Paired comparison table, plain-language readout, per-arm and per-seed tables, bandit arm-usage table, data check |
| `per_run.csv` | One row per run, every extracted metric |
| `paired_stats.json` | Numbers behind the report |
| `fig_paired.png` | Per-seed lines from even-mix to bandit for each metric (green = bandit better), bars at the means |
| `fig_delta.png` | Per-seed % change with the mean and its 95% interval |
| `fig_context.png` | Does imputation help at all? Forecast MAE by context source (oracle, seasonal naive, sparse, linear, both CSDI arms) and base CRPS vs linear fill |
| `fig_tradeoff.png` | Base CRPS against forecast MAE, arrows joining each seed's pair |
| `fig_bandit.png` | What the bandit did: arm usage heatmap per seed, its forecast probe signal over training, and arm share over training progress |

How to read them: the headline is `fig_paired` / `fig_delta`. If the bandit helps
forecasting but hurts CRPS (or the reverse), `fig_tradeoff` shows it directly.
`fig_context` tells you whether CSDI imputations beat the sparse and linear
contexts at all, which bounds how much any mask curriculum can matter.
`fig_bandit` shows whether the bandit actually moved away from a uniform mix; if
its arm usage is close to even, a null result is expected.

## Tests

```bash
uv run --extra research --extra chronos pytest tests/test_forecast_suite.py
```

They check that the default suite is 12 unique jobs (6 seeds per arm); that each
arm's argv is what you intend and **round-trips through the real runner's
`parse_args`**; metric extraction (including rejection of legacy and
impute-only results); `add_base_crps` against dense truth (perfect draws give
0); the paired statistics on known inputs; and the full analysis end to end,
including partial results.

## Verification status

- Unit tests above pass, as do `tests/test_fx_pipeline.py` and
  `tests/test_bandit_masking.py`.
- The analysis script was run against existing electricity_mixed results
  relabeled into the suite layout, to check the plumbing and figures only. Those
  results used a uniform-mask control and the legacy CRPS, so their numbers say
  nothing about this experiment.
- **Not yet verified:** the Modal image build and a live run (needs your Modal
  account), and a complete local end-to-end run of the runner. A local CPU
  smoke run of both arms was started and reached Chronos fine-tuning /
  imputation without errors, but was interrupted before finishing. Run the
  `--quick` Modal smoke test before the full suite.

## Gotchas

- The working tree is mounted, so the run reflects uncommitted changes. Check
  `manifest.json` for the commit and dirty flag when reproducing.
- Results from earlier cluster runs used a `uniform` (CSDI) control, not
  `even_mix`, and the legacy CRPS, so they are not directly comparable.
- Re-running a `--run-name` reuses finished jobs. Use a new name, or `--force`,
  after changing code.
- GPU cost is 12 concurrent containers; the bandit arm takes longer than the
  control because of the Chronos probe.
