# Grouped-sampling suite: results of the 18 jobs

One-shot against grouped sampling, as fixed in `docs/grouped_suite.md`: six
data sets, three models, seeds 0, 1 and 2. Run on Modal (CPU, 4 cores per
seed) on 8-9 December 2026 with `scripts/modal_grouped_suite.py`, from commit
`ae5348a` with a clean working tree. The settings of `ae5348a` and `5974646`
are the same; every settings id below matches section 7 of the instructions.

Each folder `<dataset>/<model>/` holds `summary.md` (the tables),
`summary.json`, and per seed the scores (`seed<k>.json`), the log and the
settings stamp (`seed<k>.run.json`). Models and draws are not committed.

## Grouped against one-shot: change in CRPS

Mean over the three seeds, then each seed in brackets, then the number of
seeds where grouped is better. Negative means grouped is better.

| Data set | `csdi` | `pristi` | `sssd` |
| --- | --- | --- | --- |
| `electricity_mixed` | -7.7% (-5.1, -14.9, -3.3); 3/3 | -13.2% (-13.0, -15.9, -10.6); 3/3 | -13.8% (-6.2, -10.1, -25.0); 3/3 |
| `electricity` | -4.7% (-3.7, -4.7, -5.8); 3/3 | +5.3% (+4.7, +7.2, +3.8); 0/3 | -3.4% (-5.9, -2.2, -2.1); 3/3 |
| `traffic` | -3.9% (-2.9, -2.5, -6.4); 3/3 | -2.4% (-3.7, -3.4, -0.1); 3/3 | -3.0% (-2.3, -6.5, -0.2); 3/3 |
| `physionet` | +0.3% (+0.7, -0.1, +0.3); 1/3 | +0.2% (+0.4, +0.7, -0.6); 1/3 | -1.6% (-2.0, -1.3, -1.5); 3/3 |
| `aqi36` | +6.4% (+6.7, +4.0, +8.7); 0/3 | +0.4% (+0.4, -0.5, +1.2); 1/3 | -4.1% (-5.0, -3.2, -4.1); 3/3 |
| `beijing_air` | -8.8% (-1.0, -22.4, -3.0); 3/3 | -0.1% (+0.3, -1.1, +0.5); 1/3 | -3.4% (-5.3, -4.9, +0.0); 2/3 |

These are ratios of the per-seed CRPS in `summary.json`. The standard errors
over windows are in each `summary.md`; with 4 draws per window one seed's
change can be off by several points.

## Settings ids

| Data set | `csdi` | `pristi` | `sssd` |
| --- | --- | --- | --- |
| `electricity_mixed` | `d17cd39e045f` | `97eaa8a9f360` | `c553d9d9bc21` |
| `electricity` | `3d0d8298d735` | `bfdab415f482` | `38150ae12d54` |
| `traffic` | `aacad9ef4915` | `290e797ac271` | `267b22b1d746` |
| `physionet` | `e03679ef2bab` | `1137c3950c64` | `e6d0de858d0e` |
| `aqi36` | `3f55e672ba38` | `9f0e3053a2f1` | `b8d74bd01b25` |
| `beijing_air` | `e2aed2aaa16c` | `14544e7e660a` | `902fc819302c` |

## AQI-36 with a CSDI-size model

`../aqi36_csdi_size/`: `scripts/modal_aqi36_csdi_size.py` from commit
`5974646`, three seeds on Modal L4 GPUs (64 wide, 4 layers, 8 heads, 70,000
steps). Not a suite result.

| | One-shot MAE | One-shot CRPS | Grouped against one-shot (CRPS) |
| --- | ---: | ---: | --- |
| Suite model (`aqi36`, `csdi`) | 23.6 | 0.277 | +6.4% (+6.7, +4.0, +8.7); 0/3 |
| CSDI-size model | 10.1 | 0.121 | +1.5% (+0.8, +0.1, +3.7); 0/3 |
