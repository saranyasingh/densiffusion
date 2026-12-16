# Results

Every number in the paper and in `docs/results.md` comes from the JSON files
here. Each run folder holds `seed0.json`, `seed1.json`, `seed2.json` and a
`summary.md`.

| Folder | What it holds |
| --- | --- |
| `fully_trained/` | Models at CSDI's size trained for 200 epochs, with their trained models (`.pt`) where they were saved. All paper tables. |
| `suite_2000_steps/` | The earlier suite: small models trained for 2,000 steps. |
| `suite_2000_steps_modal/` | A second run of that suite on Modal. |
| `section4_statistic/` | The small-correlation statistic of Section 4, per model, data set and seed. |
| `figures/` | Figures written by `scripts/report_csdi_size.py`. |

## Folder names in `fully_trained/`

`<run>` is `<dataset>_csdi_size` for CSDI, `<dataset>_pristi_csdi_size` for
PriSTI and `<dataset>_sssd_csdi_size` for SSSD.

| Folder | Sampling |
| --- | --- |
| `<run>` | Run grouping, 4 draws. The training run; holds the trained models. |
| `<run>_spans` | Span grouping, 4 draws. |
| `<run>_spans_third` | Span grouping with a third of the diffusion steps per group. |
| `<run>_draws12` | 12 draws from each sampler. |
| `<run>_steps`, `<run>_cells` | Grouping by time step and by cell (CSDI). |
| `<run>_below30`, `<run>_steps_below30` | Groups only below diffusion step 30 (CSDI). |
| `<run>_zeros` | Trained and sampled with zero fill (CSDI); holds its trained models. |
| `<run>_s2000` | CSDI's size trained for only 2,000 steps; holds its trained models. |
| `metr_la_block_*`, `pems_bay_block_*` | Block-missing data sets, run grouping. No trained models saved. |

## Which folders back which paper table

| Paper table | Folders |
| --- | --- |
| Main table, equal draws | `<run>_spans` |
| Main table, a third of the steps | `<run>_spans_third` |
| Budget table | `<run>_spans`; checked against `<run>_draws12` |
| Coherence, span grouping | `<run>_spans` |
| Coherence, run grouping | `<run>` |
| Appendix, the Section 4 statistic | `section4_statistic/`, from the trained models in `<run>` |

`fully_trained/csdi_size_README.md` is the original write-up of these runs.
The older results are in `archive/results/`.
