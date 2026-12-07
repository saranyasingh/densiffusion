# Bandit diagnostics: what each run records, and what it answers

The 20-seed suite ended in a tie: the forecast bandit picked each mask family
about 1/5 of the time, so it trained much like even mix. Two causes are in its
reward and noise (fixed by `bandit_level`, see
[forecast_suite.md](forecast_suite.md#fixed-bandit)). This page lists the other
possible causes, the data that tells them apart, and where each run saves it.

## Possible causes, and the data that decides each

| # | Possible cause | What would show it | Data |
|---|---|---|---|
| 1 | **Nothing to find.** On `electricity_mixed` the base gaps are an even mix of the families, so even mix already matches them and no family has an edge. | No `family_*` arm beats `csdi_even_mix` on final base CRPS or forecast MAE. | Final metrics of the fixed-family check. |
| 2 | **The reward measures the wrong thing.** A family's gain on the probe over 100 steps need not predict its final quality (harder masks such as historical may train slowly but end better). | Families' probe curves rank them one way, their final metrics another. | `training_curves.probe_log` of the `family_*` and `csdi_even_mix_probed` arms, against their final metrics. |
| 3 | **The probe is not the judge.** The probe scores 10 validation start points on 20 channels; the judge scores about 158 test start points. | Probe score at the end of training does not track final test MAE across runs. | Last `probe_log` row vs `forecast.forecast_mae` (and `forecast_per_origin`). |
| 4 | **Bursts, not choices.** Training 100 steps on one family at a time could help or hurt by itself, whatever family is picked. | A replay of the bandit's schedule, or a random bursty schedule, matches the bandit. | `--mask-strategy replay` runs (schedule from a bandit `results.json`). |
| 5 | **Seed noise and the team rule.** Per-seed changes swing by 10 to 20%, so "2% better in every seed" can fail for a real 3 to 5% average effect. | Paired mean differences with confidence intervals tell a different story from the every-seed rule. | Per-seed final metrics (already in every `results.json`). Which rule counts is a team decision. |
| 6 | **Timing.** Families may matter early in training and wash out by the end. | Family gaps in `probe_log` and `epochs` shrink late in training. | `training_curves.epochs` and `probe_log`. |

The reward fixes only address the bandit's own failure. Causes 1, 2 and 5 can
each produce a tie with a working bandit, so the fixed-family check, with probe
logging, comes before any further bandit run.

## What each run saves

Every run writes `results.json`; runs that train also write
`training_curves.json` right after training. Both are on the Modal Volume and
are downloaded by `::collect`.

| Where | Field | Contents | Answers |
|---|---|---|---|
| `results.json` | `imputation`, `forecast` | Final base CRPS, forecast MASE and MAE (the judge) | 1, 3, 5 |
| `results.json` | `forecast_per_origin` | Forecast MAE per test start point, per method | 3, 5 (paired per start point) |
| `results.json` | `args` | Every flag the run used, the seed and the preset | all (checks each run is what its arm says) |
| `results.json` | `checkpoint` | Git commit, code hash and settings fingerprint | all (pairs runs from the same code) |
| `results.json` | `ssl_masks.history` | Bandit runs only: one row per 100-step burst with family, probe score, reward, prior mean and noise | 2, 4 |
| `results.json` | `training_curves.epochs` | Per epoch: train loss, learning rate, validation loss on validation epochs | 6 |
| `results.json` | `training_curves.probe_log` | With `--probe-log-every N`: the bandit's Chronos probe every N steps, as `forecast_loss` and `forecast_gain` (gain over the sparse context, the bandit's score) | 2, 3, 6 |
| `training_curves.json` | `epochs`, `probe_log`, `bandit_history` | The same curves and bandit history, saved as soon as training ends | Keeps them if the job later crashes and Modal retries (as seeds 9 and 19 did, which lost their bandit history) |

`training_curves.restored_from_file` is `true` when a retry reloaded the curves
rather than training. `probe_log` rows with an `error` key mark a probe that
failed; training continued.

### Probe logging changes no training

`--probe-log-every` scores the bandit's own probe (same start points, channels,
draws and seed as its forecast reward) but only records it. The global torch,
CUDA and NumPy random states are saved before each probe and restored after,
and the sampler restores the model's train/eval mode, so a logged run trains
exactly like an unlogged one (tested in
`test_monitor_records_on_schedule_without_changing_training`). It adds about
11 minutes per job (the bandit's probe cost), about $0.20 on L4.

## Which arms log what

| Arm | Probe log | Use |
|---|---|---|
| `family_bernoulli` … `family_mix` | every 100 steps | Fixed-family check (causes 1, 2, 3, 6) |
| `csdi_even_mix_probed` | every 100 steps | Even-mix baseline curve for the family arms |
| `csdi_even_mix` | none | Exact replication of earlier even-mix runs (code check) |
| `bandit_forecast` | its burst history | The original bandit |
| `bandit_level` | its burst history | The bandit with both reward fixes |

## Runs, in order

1. **Fixed-family check with probe logging** (19 jobs: 18 with the probe at
   about 53 min, one plain even-mix at about 42 min; 4 at a time, about
   4.5 hours and $18 on L4):

   ```bash
   uv run --with modal modal run --detach --env Densiffusion \
       scripts/modal_forecast_suite.py::main --run-name family_check_v2_l4 \
       --arms family_bernoulli,family_uniform,family_gap,family_historical,family_mix,csdi_even_mix_probed \
       --seeds 0-2 --extra csdi_even_mix_seed0 --no-analyze
   ```

   `csdi_even_mix_seed0` should match `forecast_suite_v2_l4/csdi_even_mix_seed0`
   exactly; if it does, the earlier even-mix seeds 1 and 2 are valid controls
   too. `csdi_even_mix_probed` should match the plain even-mix runs of the same
   seeds as well, since logging changes no training (up to any GPU
   nondeterminism; the CPU test is exact).

2. **Then, depending on step 1:**

   | Step 1 result | Next |
   |---|---|
   | One family beats even mix in every seed | Train on that family; no bandit needed. A bandit, if still wanted, chooses between that family and even mix only, with a discount near 1. |
   | Historical or mix wins on final metrics while their probe curves rank them low (cause 2) | The probe reward is misaligned: change the reward (longer bursts, or compare families side by side as in `pbt-masking`) before any bandit run. |
   | Two or three families beat the rest, close to each other | Run `bandit_level` on just those families. |
   | No family beats even mix (cause 1) | Nothing for a bandit to find on this data; move to data with real gaps (the Beijing air setup). |

Fetch results with
`uv run --with modal modal run --env Densiffusion scripts/modal_forecast_suite.py::collect`.
The suite's analysis script covers `bandit_forecast` vs even mix only; these
runs are analyzed by hand.
