# Evidence for `docs/optimal_masking.md`

The output of every run quoted in the write-up, the commands that produced
them, and a script that checks the write-up against them. Nothing in this
folder is needed to use the code. `docs/optimal_masking_handoff.md` says how
the work was done and how to check it.

## The check

    python densiffusion_results/optimal_masking/check_numbers.py

It recomputes the numbers of the write-up's tables from the JSON files here
and prints each next to the value the write-up quotes. The last line counts
the mismatches (expected: none). It uses the standard library only and runs
in a second. It shows that the tables match the saved outputs. It cannot show
that the outputs are right: for that a run has to be repeated.

## Layout

| Path | Content |
| --- | --- |
| `lab/<batch>/<run>.json` | Output of one run of `scripts/run_mask_design_lab.py`; `<run>.log` is its console output. Batches are numbered in the order they were run. Run names are unique across batches. |
| `suite/<run>/results.json` | Output of one run of `scripts/run_csdi_chronos2_bandit.py --impute-only`, with `training.log`, the checkpoint's `csdi.pt.meta.json` and the console output `run.log`. |
| `suite/sampler_comparisons.json` | `scripts/compare_samplers.py --dense --json` for the nine pairs of runs (key `compare_samplers`), and for each run the two terms that give its CRPS at any number of draws (key `draw_terms`). Computed from the saved draws, which are not kept. |
| `commands/` | The batch files and shell scripts as they were run. A line of a batch file is a run name followed by the lab's arguments; `run_lines1.sh` adds `--data` and `--out`. A few lines appear in two batch files (a batch was stopped and its rest moved to another); each of those runs was done once. `suite_run.sh` holds the runner's arguments. |
| `tables/*.py.txt` | The scripts that wrote the generated sections of the write-up, verbatim. They read from the session's scratch folder and are kept for reference; `check_numbers.py` is the runnable check. `summary_now.md` is the source of the write-up's Summary. |
| `other/` | Outputs of the scripts without a network: `design_*.json` (mask audit and mask-space report, `--design-only`), `eff_*.json` and `verify/eff_*.txt` (`gaussian_mask_efficiency.py`), `kappa*.json` and `verify/kappa*.txt` (`kappa_proxy_check.py`), `pilot*.json` (first trial runs, not quoted), `denoiser_inputs/` (the four diagnostics of write-up 2.9, described below), and the generated text of two sections (`cost_out.txt`, `suite_out.txt`). |

Paths that begin with `/tmp/claude-0/s/...` belong to the scratch folder of
the session that did the work:

- `data/electricity.npz` is the output of `scripts/prepare_electricity.py`
  (20 clients). `data8/electricity8.npz` holds its first eight channels.
- `data_traffic/traffic.npz` is the output of `scripts/prepare_traffic.py`.
- `models/*.pt` and the runner's `csdi.pt` and `imputed.npz` are checkpoints
  and draws. They are not kept.

## What a lab output holds

- `args`: every argument of the run. `load_model` set means the run sampled
  an existing checkpoint and trained nothing.
- `test`, `test_grouped`: scores on the missing cells of the test split
  against the dense series, for one-shot and for grouped sampling: `crps`,
  `mae` (absolute error of the per-cell median), `abs_error` and
  `pair_distance` (the two terms of the CRPS), `window_crps` (one total per
  window). `test_change` is the paired change with its standard error.
- `all`, `all_grouped`, `all_change`: the same over every window of the
  series (`--whole-series`).
- `ssl_sampled_val`, `ssl_sampled_all` and their `_grouped` and `_change`
  forms: the same scores on hidden observed cells. No dense value is read.
- `proxy_val`, `proxy_test`: denoising losses (write-up 5.5).
- `audit`, `design`: the mask audit and the mask-space report.

## The diagnostics of write-up 2.9

`other/denoiser_inputs/` holds four sets of outputs. All four read the dense
series to build inputs or to score, and none of them steers training or
sampling. Their scripts are in `tables/` and need the checkpoints, which are
not kept.

| Folder | Script | Content |
| --- | --- | --- |
| `follow/` | `pull.py.txt` | The missing cells filled group by group with the same random numbers while the other groups' cells show the training fill (`fill`), their true values noised (`true`), or the next window's values noised (`wrong`). `abs_error` is the mean absolute error of a draw; `followed` is the regression slope the write-up calls "share followed". |
| `single_step/` | `sensitivity.py.txt` | Noise-prediction error at five noise levels (`levels`) with the other missing cells holding noised true values (`one_shot`) or the fill (`grouped`); `switched` is the mean squared difference between the two predictions, `misled` the error with the next window's values there. |
| `true_others/` | `oracle_others.py.txt` | CRPS at eight draws when the other missing cells hold their true values, noised (`oracle_others`). |
| `draft_others/` | `plausible_others.py.txt` | CRPS at eight draws when they hold a finished grouped draw, noised (`draft_others`); `grouped` is the grouped sampler run first, which reproduces the lab's number. |

## Which runs are behind which table

| Write-up | Runs |
| --- | --- |
| 1.2, small model on the 12-on / 12-off benchmark | `orig_*` (b3), `orig_grouped_*` (b5) |
| 2.4, five seeds | `even_mix_zeros_s0`-`s4` and `even_mix_noise_s0`-`s4` (b1, b2, b4: the training runs), `ab_noise_s0`-`s4` and `ab_zeros_s3` (b5: the same checkpoints sampled both ways), `groups2_*`, `groups5_*`, `resample_*`, `even_mix_linear_s0` |
| 2.5, cost | `ab_*`, `draws24_noise_s3`, `lg30_*`, `lg20_*`, `lg10_noise_s1`, `lg20_zeros_s3` (b5); `draw_terms` of the suite. `lg20_noise_s1` was run with an earlier implementation of the low-noise grouping and `lg20b_noise_s1` replaces it (0.2499 and 0.2497). |
| 2.6, larger model | `big_*`, `long_noise_s1` (b6) |
| 2.7, traffic | `traffic_*` (b7; `_all` groups at every step, with other sampling numbers), `ws_traffic_*` (b11) |
| 2.8, choosing without dense data | `suite/sampler_comparisons.json`; `sel_*` (b8, hidden with the even mix), `selh_*` (b9, hidden with the gap pattern), `wsp_*` and `ws_traffic_*` (b11, whole series) |
| 2.9, other architectures | b13 (trained and scored on the test split), `ws_*` of b14 (whole series), `other/denoiser_inputs/`; b12 holds the first trials, which used CSDI's noise schedule for every model and are not quoted |
| 3.1, mask-space report | `other/design_family.json`, `other/design_plus.json` |
| 3.2, kappa | `other/kappa*.json`, `other/verify/kappa*.txt` |
| 4, Gaussian model | `other/eff_*.json`, `other/verify/eff_*.txt` |
| 5.2 to 5.4, mask policies | b1 and b2 (policies, weights), `chain_*` (b4), `chaing_*` and `evenmixg_*` (b5) |
| 5.5, dense-free scores | `proxy_val` and `ssl_sampled_val` of the b4 runs |
| 5.6, suite runner | `suite/` |
