# The six suite data sets with a CSDI-size model

CSDI with the model and training of the CSDI paper (64 wide, 4 layers, 8
heads, batch 16, 200 epochs of each data set's training windows), one-shot
against grouped sampling, seeds 0, 1 and 2, on Modal L4 GPUs. Everything else
is the suite's setup for the data set. These are not suite results.

- `aqi36_csdi_size/`: `scripts/modal_aqi36_csdi_size.py` at commit `5974646`.
- The other five folders: `scripts/modal_csdi_size.py` at commit `50753ec`,
  which applies the same model and the same 200-epoch rule to each data set.

Each folder holds `summary.md` (the suite's tables), `summary.json`,
`seed<k>.json` and `run.json` (commit and arguments). Models and draws are on
the Modal volume `densiffusion-grouped-suite`.

## Grouped against one-shot: change in CRPS

The suite's model (32 wide, 2 layers, 2,000 steps; `grouped_suite/<dataset>/csdi/`)
against the CSDI-size model. Mean over the three seeds; for the CSDI-size model
also each seed and the number of seeds where grouped is better. Negative means
grouped is better. The last column is the rule of at least 2% better in every
seed.

| Data set | Steps | One-shot CRPS, suite model | One-shot CRPS, CSDI-size | Change, suite model | Change, CSDI-size | 2% in every seed? |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `electricity_mixed` | 9,000 | 0.084 | 0.061 | -7.7% | -0.7% (-2.6, -0.1, +0.7); 2/3 | no |
| `electricity` | 51,000 | 0.411 | 0.096 | -4.7% | -4.4% (-0.4, -5.3, -7.7); 3/3 | no |
| `traffic` | 35,000 | 0.575 | 0.354 | -3.9% | -0.3% (-3.2, +0.4, +2.0); 1/3 | no |
| `physionet` | 34,000 | 0.542 | 0.393 | +0.3% | +4.5% (+3.7, +4.3, +5.3); 0/3 | no |
| `aqi36` | 70,000 | 0.277 | 0.121 | +6.4% | +1.5% (+0.8, +0.1, +3.7); 0/3 | no |
| `beijing_air` | 12,000 | 0.518 | 0.311 | -8.8% | -0.3% (-3.0, +1.8, +0.2); 1/3 | no |
| Mean of six | | | | -3.1% | +0.0% | |

Each seed has 4 draws per window, and its standard error over windows is in
the data set's `summary.md`: 2 to 6 points, except physionet (0.4).
