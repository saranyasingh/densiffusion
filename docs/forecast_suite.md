# Bandit vs even-mix forecast suite

A 12-job experiment, run on [Modal](https://modal.com), that asks one question:

> On `electricity_mixed`, does a mask-curriculum **bandit rewarded only by
> forecast quality** train a CSDI imputer that is better for imputation and for
> downstream forecasting than **no bandit with an even mix** of the same mask
> families?

| Arm | `run_id` prefix | What it is |
|---|---|---|
| Treatment | `bandit_forecast` | Discounted-Thompson bandit over mask families, reward = change in forecast gain over each burst (`--mask-strategy bandit --reward-mode forecast_loss --reward-transform delta`, plus the [bandit settings](#bandit-settings)) |
| Control | `csdi_even_mix` | No bandit. Each training window draws one mask family uniformly at random from the same menu (`--mask-strategy even_mix`) |

Each arm runs on seeds 0 to 5, so 2 × 6 = **12 jobs**, one GPU container each,
at most 4 at a time. Both arms are scored on **base CRPS**, **forecast MASE**
and **forecast MAE** (lower is better for all). A side wins only if it is at
least 2% better in every seed (the team rule). The only control is even mix:
the question is whether the bandit's choices beat picking at random from the
same menu.

Predictions were written down before any v2 run:
[forecast_suite_predictions.md](forecast_suite_predictions.md).

## What changed in v2

v1 had a look-ahead leak and a few design problems. v2 fixes them; v1 results
are refused by the analysis. v2 combines two sets of fixes made from the same
starting point: the bandit fixes (prior, noise, delta reward, probe settings,
run safety) and the evaluation fixes (no look-ahead, no oracle in the reward,
fair baselines, the team rule).

| Problem in v1 | Why it matters | Fix in v2 |
|---|---|---|
| **Forecast contexts were filled from the whole series.** CSDI imputed all 26,304 hours at once and the forecast at each start point sliced its week out of that fill. Windows straddling the start point saw the next hours, and the straight-line fill (`np.interp` over the whole series) joined the last recorded value to the first one *after* the start point. | The filled contexts could carry information from the forecast horizon. Measured in the full run, the effect was tiny for CSDI (at most 1.1% in any seed); the straight-line fill even looked 1 to 4% worse with it. | Each start point's context is filled **from that week alone** (`week_only_contexts`), with the same CSDI model. The old fills are still scored as `zeroshot_csdi_peek` / `zeroshot_linear_peek` so the size of the leak is measured, not guessed. |
| **Overlapping windows were averaged.** Where two imputation windows covered an hour, their draws were averaged. | Averaging two draws shrinks the spread of the samples, which flatters CRPS and the median. | Each hidden hour takes its draws from the one covering window whose centre is nearest (`--window-combine central`, the new default; `average` keeps v1 behaviour). |
| **The coach was not the judge.** The bandit's Chronos-2 was fine-tuned (all weights, not LoRA as v1's doc said) on the sparse train split, but the final test uses zero-shot Chronos-2. | The bandit learned to please a different forecaster from the one that scores it. | `--probe-finetune auto` (default): the coach is fine-tuned only if the final test is, so today both are the same zero-shot Chronos-2. |
| **The reward was a level, not a change.** v1 rewarded `MAE(sparse) - MAE(imputed)` after each burst. | That number mostly tracks how trained the model is overall, so whichever family happens to be picked late gets credit for earlier training. | `--reward-transform delta`: reward = the change in that gain over the burst the family was trained on, i.e. how much the coach's MAE dropped. The history keeps the raw level (`score`) and the reward (`reward`, or `warmup_reward` during warm-up). |
| **The prior picked the winner.** The informed prior favored the uniform arm, and a prior mean of 0 made rarely pulled arms look good when rewards were negative; a fixed Thompson noise of 0.05 was about 10x the gaps between arms. | The "best" arm reflected the prior, not the rewards. | `--prior-mode flat --auto-noise` (see [Bandit settings](#bandit-settings)). |
| **The reward peeked at hidden values.** The coach graded its forecasts against the complete series, including future hours that were hidden. Those values are known only because we sparsified the data ourselves. | The reward steers training, and training must only see recorded data. The complete series (the oracle) is for the final test. | The coach grades only the future hours that were recorded; a start point with none is skipped. |
| **The reward was very noisy, and the coach filled weeks differently from the judge.** 3 validation start points, 4 channels, 1 CSDI draw; overlapping fill windows were averaged. | The bandit chases noise, and learns from contexts unlike the ones it is tested on. | 10 start points × all 20 channels, each context the median of 4 draws (`--forecast-probe-draws 4`) from that week alone, each hour from its nearest-centred window: the same fill as the final test. 100-step bursts give about 48 rewards instead of 24. |
| **Week-only fills were off the clock (found in the first pilot).** The week-only windows started at the week's first hour. CSDI was trained on windows starting every 48 hours from the start of the data, so it reads the time of day from an hour's position in its window. | Shifted windows got the time of day wrong. In the pilot, CSDI's week-only fill made forecasts worse than the gappy context at all 158 start points. On 12 test weeks its fill error was 1.31, against 0.77 for the whole-series fill; the same hours filled from windows started at different hours ranged from 0.58 to 2.05. | Week-only windows (final test and coach) sit on the training grid: they start at multiples of the training stride, and their hours outside the week are blank and hidden from CSDI (`grid_window_starts`; `forecast_protocol.window_grid`). Fill error is now 0.77, as good as the whole-series fill and better than the straight line in 12 of 12 weeks. Results without `window_grid` are refused. |
| **Unfair baselines.** Seasonal-naive and last-value read the complete history, which nobody has in a gappy setting. | They looked better than any method using the gappy data could be. | `seasonal_naive` / `last_value` now use the gappy past (straight-line filled inside the window, last recorded value held). The complete-history versions are kept as `oracle_seasonal_naive` / `oracle_last_value`. |
| **Win rule.** v1 read the mean and a p-value. | A mean can hide seeds that went the other way. | The team rule is the headline: at least 2% better in every paired seed. The paired statistics are kept as a second view. |
| **Stale runs could be mixed in.** A rerun silently reused a checkpoint or volume results made with other settings or code. | This is what broke the old seed-1 comparison. | Checkpoints are fingerprinted (settings and training code) and refused on mismatch; cached volume results must come from the same commit; launching from uncommitted changes is refused. |
| **Course rules.** A100 by default, 6 h timeout, no container cap. | Course rules ask for `max_containers` and a timeout on every Function, and an Ed post before anything bigger than an L4. | L4 by default, `max_containers=4`, 90 min timeout per job. |

New diagnostics, one per prediction:

- **How big was the peek?** Week-only vs whole-series fills, same model.
- **Do fills help without the peek?** Week-only CSDI and straight-line fills vs
  the gappy context, with the team rule.
- **Where does the error come from?** `forecast_per_origin` records, per start
  point, the share of the context and of the last day that was recorded, and
  every context's MAE. The report groups start points by last-day coverage.
- **Can the reward tell families apart?** Each round's raw reward minus a smooth
  trend over training, then a Kruskal-Wallis test across families.

**Rule: training never sees the oracle.** Everything that steers training
(CSDI's loss, the bandit's reward) uses only recorded cells. The complete
series is used only to grade: base CRPS and the final test forecasts.

Not changed (the suite does not use these, but anyone reusing them should know):

- `scripts/run_csdi_chronos2.py`'s own supervised forecast loop still slices a
  whole-series fill, so it peeks.
- The older `forecast_probe` reward mode (seasonal-naive coach in
  `bandit_masking.py`) grades against the complete future, and fills a window
  that includes the future hours.
- The bandit's fill probe (`--bandit-probe auto`, which is `densify` here)
  grades fills of hidden validation cells against the complete series. With
  the forecast reward it is only logged (`probe_loss` in the history); it never
  enters the reward or picks a checkpoint.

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
3. **Impute** the whole series with 16 CSDI draws (median aggregate). This
   fill is used for base CRPS and for the `*_peek` forecasts only.
4. **Forecast** with zero-shot Chronos-2 on test-split start points (context
   168, horizon 24, stride 24, 158 start points). Context sources: the gappy
   week (`zeroshot_sparse`), the week filled by CSDI from that week alone
   (`zeroshot_csdi`, 16 draws, median), the week filled with straight lines
   (`zeroshot_linear`), the two old whole-series fills (`*_peek`) and the
   complete week (`dense_oracle`). Plus seasonal-naive and last-value baselines
   from the gappy past, and their complete-history versions (`oracle_*`).
5. Write `results.json` (plus `imputed.npz`, `csdi.pt`, `training.log`, and for
   the bandit `bandit.png`).

### The two arms

Both use the **same mask-family menu** (`--arm-set family`): Bernoulli
(rate 0.5), CSDI-uniform (per-window rate ~ U(0, 1)), gap, historical
(circular shifts of the real missingness) and mix of Bernoulli and historical.

**`bandit_forecast`** picks the family online:

- Discounted Thompson sampling (`discount=0.95`, exploration `floor=0.1`).
  See [Bandit settings](#bandit-settings) for the prior, noise and reward
  transform the suite uses, and why.
- 10% of training is warm-up with random arms; each chosen arm is then trained
  for a burst of 100 optimizer steps (`--burst-batches 100`, about 48 bursts)
  before it is rewarded.
- **Reward = change in forecast gain** (`--reward-mode forecast_loss
  --reward-transform delta`). At each reward step the coach forecasts 10 fixed
  validation start points on all 20 channels, from the sparse context and from
  the context filled from that week alone with the median of 4 draws from the
  **current CSDI**. The gain is `MAE(sparse) - MAE(filled)`, graded only on the
  future hours that were recorded, never on hidden values. The bandit is
  credited with the change in that gain over the burst, i.e. how much the
  filled-context MAE dropped. There is no imputation-loss or SSL term, so the
  bandit optimizes forecasting and nothing else.
- **The coach matches the judge.** With `--probe-finetune auto` (default) the
  coach's Chronos-2 is fine-tuned only when the final evaluation is
  (`ENABLE_CHRONOS_FINETUNE`, currently off), so the suite rewards and scores
  with the same zero-shot Chronos-2.

### Bandit settings

The bandit flags live in `BANDIT_FLAGS` in `scripts/forecast_suite.py`:

| Flag | Value | Why |
|---|---|---|
| `--prior-mode` | `flat` | No arm is favored. Every arm's prior mean is the discounted mean of *all* rewards seen so far (warm-up included), with strength 1 (`--flat-prior-strength`). The legacy `informed` prior gave uniform a head start, and a prior mean of 0 when rewards are negative made less-pulled arms look better just for being unpulled: in past runs the final "best" arm was the prior's favorite in 20 of 24. |
| `--auto-noise` | on | The Thompson variance is the pooled reward variance instead of a fixed 0.05, which was about 10x the differences between arms, so picks were close to random. **Known problem (found in the full run):** the pool includes warm-up rewards, and the first one (the drop from an untrained model, 0.3 to 4.7) inflates the noise to 0.09 to 0.33 sd against a real reward spread of 0.01 to 0.02, and lifts the flat prior mean. The bandit's picks stayed near 20% per family. See [forecast_suite_results.md](forecast_suite_results.md). |
| `--reward-transform` | `delta` | Credits each burst with the change in forecast gain over that burst. A raw score rises (or falls) with training progress whichever arm runs, so it credits whichever arm happens to run late. |
| `--burst-batches` | `100` | About 48 reward steps instead of 24, so each of the 5 arms gets more than 2 to 4 effective pulls. Each burst moves the error less, so each reward is noisier; the report's reward-separability check shows whether that matters. |
| `--forecast-probe-origins` / `-channels` / `-draws` | `10` / `20` / `4` | A less noisy reward (was 3 origins, 4 channels, 1 draw). Costs more probe compute per burst. |

Even with these, gaps between mask families have been small (about 0.005 to
0.03 in reward units). A fixed-arm sweep (each family trained alone) is what
tells you whether there is anything for the bandit to find. A paired reward
(fork the model each burst and compare the candidate arm with a fixed
reference arm) is the stronger fix for credit assignment and is not
implemented yet.

**`csdi_even_mix`** has no reward, no Thompson updates and no Chronos probe.
For every training window it draws one family uniformly (each of the 5 gets 1/5
of the time in expectation).

The bandit job therefore does extra work (repeated probe forecasts) and uses
validation data to steer training. Keep that in mind when
reading a bandit win; it is part of what the method is.

## Pairing

For a given seed, both arms share the same missingness mask, train/val/test
split and normalizer (`seed` drives `artificial_observation_mask`). That makes
the comparison **paired by seed**, and gives a built-in check: the
zero-shot-on-sparse-context Chronos MAE does not depend on the imputer, so it
must be identical across the two arms of a seed. The analysis reports this as
the "data check" and flags a mismatch.

## Metrics

All three are computed per job and compared per seed. Lower is better.

**Forecast MASE** is `forecast.zeroshot_csdi.mase`: the same forecasts scaled
by the seasonal-naive error, so it is scale-free and the high-load electricity
channels do not dominate it. The team rule is applied to it as well as to MAE.
(The predictions written before the run name MAE as the rule metric.)

**Forecast MAE** is `forecast.zeroshot_csdi.mae`: Chronos-2 point-forecast MAE
(median quantile), in original units, when each context is filled by CSDI from
that week alone, averaged over test start points. `extract_metrics` refuses
results without `forecast_protocol.fill == "week_only"`.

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
reference forecasters' MAE (sparse, linear, both peek fills, dense oracle,
seasonal naive and last value with their oracle versions), the CSDI gain over
the gappy context (`gain_vs_sparse_pct`), observed fraction, number of start
points and runtime.

## Running it on Modal

The local machine only needs the `modal` client. All commands use the team's
Modal environment (`--env Densiffusion`). Commit first: the launcher refuses
uncommitted changes unless `--allow-dirty`.

```bash
uv run --with modal modal setup        # once

# 1. Cheap smoke test first: tiny model + Chronos-2-small, one seed
uv run --with modal modal run --env Densiffusion \
    scripts/modal_forecast_suite.py::main --run-name smoke --seeds 0 --quick

# 2. Pilot: one seed, both arms, real settings. Gives the real time and cost.
uv run --with modal modal run --env Densiffusion \
    scripts/modal_forecast_suite.py::main --seeds 0

# 3. The other five seeds (seed 0 is reused from the pilot)
uv run --with modal modal run --env Densiffusion \
    scripts/modal_forecast_suite.py::main --seeds 1-5

# 3b. Or detach, then fetch + analyze later
uv run --with modal modal run --detach --env Densiffusion \
    scripts/modal_forecast_suite.py::main --seeds 1-5
uv run --with modal modal run --env Densiffusion \
    scripts/modal_forecast_suite.py::collect
```

**Cost.** On an L4, a bandit job takes about 54 min and an even-mix job
about 43 min. That is about 9 min (even mix) or 18 to 20 min (bandit) of
training, 19 min filling the whole series with 16 draws, and 14 min
forecasting the 158 test weeks. The GPU is about 90% busy throughout. At about
$1.06 per container-hour (GPU, 4 CPUs and 32 GiB), the 12 jobs cost about $10
and take about 2.7 hours with 4 containers. Rerun the pilot under a new
`--run-name` after any change to the fills, and check it before the rest.

The local entrypoint must be named (`::main`, `::collect`): newer Modal
clients refuse `modal run` on a file with several entrypoints.

| Option | Meaning |
|---|---|
| `--run-name` | Namespace on the Volume and locally (default `forecast_suite_v2`; do not reuse a v1 name, or its old results and checkpoints are picked up) |
| `--seeds` | `0-5` (default), `0,2,4`, or `0-2,5` |
| `--arms` | `bandit_forecast,csdi_even_mix` (default both); also `family_<name>` for the fixed-family check below |
| `--extra` | Extra jobs by run id, run first, e.g. `csdi_even_mix_seed0` |
| `--quick` | Tiny smoke configuration |
| `--force` | Recompute jobs that already exist on the Volume |
| `--out-dir` | Local results root (default `outputs/modal_suite`) |
| `--no-analyze` | Skip the analysis step |
| `--allow-dirty` | Launch even with uncommitted changes (recorded in `manifest.json`) |
| `DENSIFFUSION_MODAL_GPU` (env) | GPU type, default `L4` (post on Ed before the team's first run on anything bigger) |
| `DENSIFFUSION_MODAL_TIMEOUT_MIN` (env) | Per-job time limit in minutes, default 90 |

### Fixed-family check

Before any more bandit work: does any single mask family beat even mix? The
arms `family_bernoulli`, `family_uniform`, `family_gap`, `family_historical`
and `family_mix` train CSDI on one family of the same menu, with the same arm
settings (`--mask-strategy even_mix --menu-families <name>`). They also log the
bandit's probe every 100 steps (`--probe-log-every 100`, recording only), and
`csdi_even_mix_probed` gives the even-mix curve to compare; see
[bandit_diagnostics.md](bandit_diagnostics.md). The command below predates
that; use the one there. If no family is
at least 2% better than even mix in every seed, a bandit choosing among them
has nothing to find.

```bash
uv run --with modal modal run --detach --env Densiffusion \
    scripts/modal_forecast_suite.py::main --run-name family_check_l4 \
    --arms family_bernoulli,family_uniform,family_gap,family_historical,family_mix \
    --seeds 0-2 --extra csdi_even_mix_seed0 --no-analyze
```

That is 15 family jobs plus one even-mix job (seed 0) on the new commit. If
that job matches `forecast_suite_v2_l4/csdi_even_mix_seed0` exactly, the
even-mix results for seeds 1 and 2 from that run are valid controls too. About
43 min per job, 4 rounds, about 3 hours and $11 on L4. The analysis script
covers the bandit suite only, so this run is analyzed by hand.

### I-Score bandit pilot

`bandit_iscore` is the suite's bandit with one change: the reward is the drop
in DR I-Score loss (`--reward-mode iscore_loss`, Näf et al.,
arXiv:2106.03742) over each burst, instead of the forecast gain. The score
fills the recorded validation series with CSDI and asks whether the filled
cells look like recorded ones; it never reads dense truth or hides recorded
cells. The probe fills on the training clock (`offset` = first validation
hour, `grid` = `--stride`); before this fix its windows started at hour
18,412, 28 hours off the 48-hour grid.

```bash
DENSIFFUSION_MODAL_TIMEOUT_MIN=150 uv run --with modal modal run --detach \
    --env Densiffusion scripts/modal_forecast_suite.py::main \
    --run-name iscore_pilot_l4 --arms bandit_iscore --seeds 0 --no-analyze
```

Each burst fills the whole validation period (4 draws, all channels) and fits
the score's forests, so a job is slower than the forecast bandit; the longer
timeout is for the pilot, which measures it. It keeps `--auto-noise`, so it has
the same noise problem as the forecast bandit (see "Known problem" above).

### Fixed bandit

`bandit_level` is the suite's forecast bandit with two fixes to its reward and
noise, found in the 20-seed logs (see [forecast_suite_results.md](forecast_suite_results.md)):

- `--pool-after-warmup`: warmup rewards no longer feed the pooled prior mean or
  the `--auto-noise` variance. The first warmup reward (the drop from an
  untrained model, median about 2.8) kept the Thompson noise around 0.1 to the
  end of training, about 25 times the spread between family means.
- `--reward-transform level --trend-window 8`: each burst is credited with how
  far its score lands above a straight line through the previous 8 burst
  scores (all arms, warmup included, never the current burst), extrapolated to
  this burst. The `delta` reward subtracted the previous burst's own
  measurement, so back-to-back rewards correlated at about -0.5 and each
  burst's jitter was credited to the next arm.

The discount stays at 0.95 (`FIXED_BANDIT_DISCOUNT` in `forecast_suite.py`) so
the two fixes are tested alone. Replaying the 18 logged seeds through the new
code: the Thompson SD falls from about 0.09 to 0.007, now the size of the gap
between family means, and the final pick probabilities move off 1/5 (top
family about 0.30 per seed), but the top family differs between seeds.
Expect a bandit that commits, not necessarily to the same family each seed.

Run the fixed-family check first, with probe logging, and decide from it
whether and how to run `bandit_level`: see
[bandit_diagnostics.md](bandit_diagnostics.md) for the command, what each run
records and the decision table. To run `bandit_level` itself:

```bash
uv run --with modal modal run --detach --env Densiffusion \
    scripts/modal_forecast_suite.py::main --run-name bandit_level_l4 \
    --arms bandit_level --seeds 0-2 --extra csdi_even_mix_seed0 --no-analyze
```

The analysis script covers `bandit_forecast` vs even mix only, so these runs
are analyzed by hand.

### Curriculum test

The fixed-family check (`family_check_v2_l4`, seeds 0-2, commit `6d7edaf`)
found two things.

**Arms did not start from the same weights.** Building the Chronos probe
(bandit runs, and any run with `--probe-log-every`) draws from torch's global
generator after `torch.manual_seed` and before CSDI is built. Training is
otherwise exactly reproducible: plain even mix, seed 0, gave base CRPS
1.0142697708385897 at both `fdbadb9` and `6d7edaf`. The probe-logged even-mix
job with the same seed differs from epoch 1 on and ends at 1.154. So the
20-seed bandit-vs-even-mix pairs were never paired at initialization, which
adds per-seed noise of this size. `--reseed-before-model` reseeds torch just
before building CSDI; it is off by default so earlier runs reproduce.

**The family that helps changes during training.** Probe loss vs probe-logged
even mix, mean of 3 seeds: bernoulli -15.8% at step 500, historical +84% at
step 2000, and at the end historical -3.8% and mix -2.8%. A bandit rewarded
per burst learns early that historical is bad.

Arms (all reseeded, in `CURRICULUM_ARMS`):

- `csdi_even_mix_reseed`: the control (even mix, probe logged).
- `csdi_even_mix_reseed_unprobed`: the same without the probe; for any seed it
  must match `csdi_even_mix_reseed` exactly, which checks the fix.
- `family_historical_reseed`, `family_mix_reseed`: the two best single families.
- `csdi_curriculum`: even mix over bernoulli and uniform for the first half of
  the optimizer steps, then over historical and mix
  (`--curriculum-late-families`, `--curriculum-switch 0.5`).
- `bandit_adaptive`: `bandit_level` with discount 0.8 and exploration floor 0.2,
  so early verdicts fade and late-paying families are still tried.

Use seeds not seen when choosing the curriculum (3-7):

```bash
modal run --detach --env Densiffusion \
    scripts/modal_forecast_suite.py::main --run-name curriculum_test_l4 \
    --arms csdi_even_mix_reseed,family_historical_reseed,family_mix_reseed,csdi_curriculum,bandit_adaptive \
    --seeds 3-7 --extra csdi_even_mix_reseed_unprobed_seed3 --no-analyze
```

26 jobs, about 6 h and $25 on L4. Read the unprobed check first: if
`csdi_even_mix_reseed_unprobed_seed3` and `csdi_even_mix_reseed_seed3` differ,
the arms are still not paired and the rest cannot be read.

### How the Modal side works

- **Image** (`debian_slim`, Python 3.12): torch, numpy, scipy, pandas,
  transformers, accelerate, peft, chronos-forecasting, matplotlib and
  scikit-learn (for the I-Score reward) pinned to the versions in `uv.lock`. Chronos-2 weights (`amazon/chronos-2` and the
  `-small` smoke model) are downloaded at image build time so 12 parallel jobs
  never hit the Hub. `src/`, `scripts/` and `data/electricity.npz` are mounted
  from your **working tree**, so uncommitted edits are what runs.
- **Submission.** `main()` builds the job list (`build_jobs`) and calls
  `run_job.spawn(spec)` once per job, then loops over `call.get()`. Spawned jobs
  keep running if you `--detach`.
- **`run_job`** (one GPU container, 90 min timeout, at most 4 containers at
  once, 1 retry) builds the runner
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
uv run --with matplotlib --extra research python \
    scripts/analyze_forecast_suite.py outputs/modal_suite/forecast_suite_v2
```

Add `--no-validate` to skip checking each run's recorded `args` against its arm's
expected config (otherwise a bandit run with the wrong reward is rejected).

### Statistics

**Headline: the team rule.** Per seed, `(bandit - even_mix) / even_mix`. Win if
it is at most -2% in every seed, loss if at least +2% in every seed, otherwise
tie. The same rule judges the checks below.

Also, for each metric, over seeds that have both arms, `diff = bandit - even_mix`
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
| `report.md` | Team-rule verdicts, paired comparison table, plain-language readout, the four prediction checks (fills vs gappy context, size of the peek, error by last-day coverage, reward separability), per-arm and per-seed tables, bandit arm-usage table, data check |
| `per_run.csv` | One row per run, every extracted metric |
| `paired_stats.json` | Numbers behind the report |
| `fig_paired.png` | Per-seed lines from even-mix to bandit for each metric (green = bandit better), bars at the means |
| `fig_delta.png` | Per-seed % change with the mean and its 95% interval |
| `fig_context.png` | Does imputation help at all? Forecast MAE by context source (complete history, gappy-past baselines, sparse, linear, the two peek fills hatched in gray, both CSDI arms) and base CRPS vs linear fill |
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
uv run --with matplotlib --extra research --extra chronos \
    python -m pytest tests/test_forecast_suite.py tests/test_forecast_no_peek.py \
    tests/test_context_fill.py tests/test_chronos_probe.py \
    tests/test_bandit_runner.py tests/test_bandit_masking.py
```

matplotlib is not a project dependency, and without it `test_forecast_suite.py`
is skipped as a whole (that was the "1 skipped" in plain `pytest` runs). Use
`python -m pytest` so the `--with matplotlib` package is visible.

They check that the default suite is 12 unique jobs (6 seeds per arm); that each
arm's argv is what you intend and **round-trips through the real runner's
`parse_args`**; metric extraction (including rejection of legacy, impute-only
and peeking results); `add_base_crps` against dense truth (perfect draws give
0); the team rule, reward separability and the coverage table on known inputs;
the paired statistics; and the full analysis end to end, including partial
results.

The no-peek tests (`test_forecast_no_peek.py`, `test_context_fill.py`) check
that week-only contexts do not change when everything from the start point on
is altered, that CSDI never sees values outside the week, that each hidden hour
comes from exactly one window, and that the gappy-past baselines use only the
last recorded value.

## Verification status

- Unit tests above pass, as do the rest of `tests/`.
- The analysis was run on synthetic results to check the report and figures.
- The Modal image build, the `--quick` smoke test and a 1-seed L4 pilot ran
  (2026-12-06). The pilot exposed the off-clock week-only fill (see
  [What changed in v2](#what-changed-in-v2)); the fix was checked locally with
  the pilot's trained CSDI on 12 test weeks.
- A second pilot with the clock fix, then the full 12 jobs, ran on L4 the
  same day (commit `fdbadb9`). Results:
  [forecast_suite_results.md](forecast_suite_results.md); raw files in
  `densiffusion_results/forecast_suite_v2_l4/`.

## Gotchas

- The working tree is mounted, so uncommitted changes would be what runs. The
  launcher refuses a dirty tree unless `--allow-dirty`; `manifest.json` records
  the commit and dirty flag.
- **Checkpoints are fingerprinted.** The runner writes `csdi.pt.meta.json`
  (hash of the training-relevant args and of the training code) next to each
  checkpoint and refuses to load one that does not match, naming what changed.
  A Modal retry of the same job still reuses its checkpoint. Override with
  `--allow-stale-checkpoint`.
- **Cached volume results must come from the same commit.** A finished job is
  skipped only if its `results.json` records the commit being launched;
  otherwise the launch fails and asks for a new `--run-name` or `--force`.
- Results from earlier cluster runs used a `uniform` (CSDI) control, not
  `even_mix`, and the legacy CRPS, so they are not directly comparable.
- Re-running a `--run-name` reuses finished jobs from the same commit and
  restarts unfinished ones from a matching checkpoint. Use a new name, or
  `--force`, after changing code.
- At most 4 containers run at once, so the 12 jobs run in about three waves.
  The bandit arm takes longer than the control because of the Chronos probe.
- **CSDI reads the clock from window position.** Any window CSDI fills should
  start on the training grid (multiples of the training stride). The
  whole-series fill and, since the clock fix, the week-only fills do. Two
  logged-only numbers still use off-grid windows: the validation loss (its
  windows start at the train/validation boundary, hour 18,412) and the
  densify fill probe. Neither selects a checkpoint or steers the bandit.
