# Archive: experiments before grouped sampling

These scripts, Slurm files and tests belong to earlier lines of work in this
repository: the mask bandit, self-supervised mask sweeps, the CSDI to Chronos-2
forecast pipeline, the forecast suite, image imputation and the GP examples.
They are kept for reference and are not maintained.

- They were moved here unchanged from `scripts/`, `scripts/cluster/` and
  `tests/`. Paths inside them still say `scripts/...`, so most will not run
  from this folder.
- To run one, check out commit `64ec56c` (tagged `pre-cleanup` locally), where
  every file is in its original place and the tests pass.
- The library code they use is in `archive/src/densiffusion/`
  (`bandit_masking.py`, `fx.py`, `mask_design.py`, `chronos_probe.py`,
  `iscores.py`, `ssl_masks.py`, `gp/` and others).
- Their write-ups are in `archive/docs/` (`optimal_masking.md`,
  `forecast_suite*.md`, `fx_csdi_chronos2.md`, `gp_sampling.md`, `csdi.md`,
  `training.md`).
- Their results are in `archive/results/`.
- Linting and the test run skip this folder.

The current work, grouped sampling, is described in the top-level `README.md`.

`archive/src/`, `archive/docs/`, `archive/results/` and `archive/configs/`
hold the modules, write-ups, results and example configs of that earlier
work. The archived code imports the package under its old name,
`densiffusion`.
