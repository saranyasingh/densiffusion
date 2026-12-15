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

## Model size against training length

`<dataset>_csdi_size_s2000/` is the CSDI-size model trained for the suite's
2,000 steps (`scripts/modal_csdi_size.py --steps 2000`, commit `6b00a57`), so
that size and training length can be told apart. Change in CRPS, grouped
against one-shot: mean of the three seeds, then each seed. Negative means
grouped is better.

| Data set | Steps of 200 epochs | Suite model, 2,000 steps | CSDI-size, 2,000 steps | CSDI-size, 200 epochs |
| --- | ---: | --- | --- | --- |
| `electricity_mixed` | 9,000 | -7.7% (-5.1, -14.9, -3.3) | -3.4% (-5.4, -4.8, +0.0) | -0.7% (-2.6, -0.1, +0.7) |
| `electricity` | 51,000 | -4.7% (-3.7, -4.7, -5.8) | -7.3% (-5.8, -9.3, -6.8) | -4.4% (-0.4, -5.3, -7.7) |
| `traffic` | 35,000 | -3.9% (-2.9, -2.5, -6.4) | -0.1% (-1.5, -0.5, +1.6) | -0.3% (-3.2, +0.4, +2.0) |
| `physionet` | 34,000 | +0.3% (+0.7, -0.1, +0.3) | +1.7% (+1.7, +0.7, +2.6) | +4.5% (+3.7, +4.3, +5.3) |
| `aqi36` | 70,000 | +6.4% (+6.7, +4.0, +8.7) | +5.4% (+4.0, +4.7, +7.6) | +1.5% (+0.8, +0.1, +3.7) |
| `beijing_air` | 12,000 | -8.8% (-1.0, -22.4, -3.0) | -16.0% (-8.7, -17.9, -21.5) | -0.3% (-3.0, +1.8, +0.2) |
| Mean of six | | -3.1% | -3.3% | +0.0% |

One-shot CRPS of the same runs (mean of three seeds):

| Data set | Suite model, 2,000 steps | CSDI-size, 2,000 steps | CSDI-size, 200 epochs |
| --- | ---: | ---: | ---: |
| `electricity_mixed` | 0.084 | 0.069 | 0.061 |
| `electricity` | 0.411 | 0.447 | 0.096 |
| `traffic` | 0.575 | 0.533 | 0.354 |
| `physionet` | 0.542 | 0.452 | 0.393 |
| `aqi36` | 0.277 | 0.159 | 0.121 |
| `beijing_air` | 0.518 | 0.480 | 0.311 |

## PriSTI at the same size

`<dataset>_pristi_csdi_size/`: `scripts/modal_csdi_size.py --model pristi` at
commit `79291e9` (64 wide, 4 layers, 8 heads, about 364,000 parameters, the
suite's PriSTI noise schedule, 200 epochs), three seeds on Modal L4 GPUs, with
the checkpoint of every seed. Change in CRPS, grouped against one-shot: mean
of three seeds, then each seed and the number of seeds where grouped is
better. The CSDI column is the one-shot CRPS of the CSDI-size CSDI model on
the same cells, for comparison.

| Data set | Steps | One-shot CRPS, suite PriSTI | One-shot CRPS, this size | One-shot CRPS, CSDI at this size | Change, suite PriSTI | Change, this size | 2% in every seed? |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `electricity_mixed` | 9,000 | 0.096 | 0.081 | 0.061 | -13.2% | -12.5% (-14.0, -10.3, -13.3); 3/3 | yes |
| `electricity` | 51,000 | 0.152 | 0.152 | 0.096 | +5.3% | -17.0% (-13.2, -15.8, -22.2); 3/3 | yes |
| `traffic` | 35,000 | 0.410 | 0.255 | 0.354 | -2.4% | -2.9% (-2.9, -2.8, -3.2); 3/3 | yes |
| `physionet` | 34,000 | 0.540 | 0.521 | 0.393 | +0.2% | -0.4% (-0.6, +0.2, -0.7); 2/3 | no |
| `aqi36` | 70,000 | 0.201 | 0.189 | 0.121 | +0.4% | +0.3% (+1.6, -2.0, +1.3); 1/3 | no |
| `beijing_air` | 12,000 | 0.330 | 0.326 | 0.311 | -0.1% | -1.6% (-0.7, -3.4, -0.8); 3/3 | no |
| Mean of six | | | | | -1.6% | -5.7% | |

## SSSD at the same size

`<dataset>_sssd_csdi_size/`: `scripts/modal_csdi_size.py --model sssd` at
commit `79291e9` (64 wide, 4 layers, 8 heads, about 550,000 parameters, the
suite's SSSD noise schedule with 200 diffusion steps, 200 epochs and never
fewer than 10,000 steps), three seeds on Modal L4 GPUs, with the checkpoint of
every seed. Columns as in the PriSTI table.

| Data set | Steps | One-shot CRPS, suite SSSD | One-shot CRPS, this size | One-shot CRPS, CSDI at this size | Change, suite SSSD | Change, this size | 2% in every seed? |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `electricity_mixed` | 10,000 | 0.139 | 0.124 | 0.061 | -13.8% | -12.2% (-7.0, -14.0, -15.5); 3/3 | yes |
| `electricity` | 51,000 | 0.162 | 0.147 | 0.096 | -3.4% | +1.3% (+3.1, -0.1, +1.0); 1/3 | no |
| `traffic` | 35,000 | 0.361 | 0.294 | 0.354 | -3.0% | +1.7% (-1.5, +0.9, +5.6); 1/3 | no |
| `physionet` | 34,000 | 0.779 | 0.587 | 0.393 | -1.6% | +1.9% (+1.7, +1.6, +2.3); 0/3 | no |
| `aqi36` | 70,000 | 1.115 | 0.188 | 0.121 | -4.1% | +10.6% (+7.9, +13.7, +10.1); 0/3 | no |
| `beijing_air` | 12,000 | 0.494 | 0.439 | 0.311 | -3.4% | -1.4% (-5.0, -4.5, +5.3); 2/3 | no |
| Mean of six | | | | | -4.9% | +0.3% | |

## Zero fill instead of noise fill

`<dataset>_csdi_size_zeros/`: the CSDI-size CSDI runs with `--fill zeros`
(`scripts/modal_csdi_size.py --fill zeros`; `electricity_mixed` at commit
`0d2f4b8`, the other five at `f161171`), three seeds each, 200 epochs, with
checkpoints. Only the fill differs from `<dataset>_csdi_size/`. CRPS is the
mean of the three seeds; the change is grouped against one-shot of the same
models, with each seed and the number of seeds where grouped is better.

| Data set | One-shot, noise | One-shot, zeros | Grouped, noise | Grouped, zeros | Change, noise | Change, zeros | 2% in every seed? |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `electricity_mixed` | 0.0611 | 0.0594 | 0.0606 | 0.0583 | -0.7% | -1.8% (-1.7, -2.9, -0.9); 3/3 | no |
| `electricity` | 0.0963 | 0.1091 | 0.0920 | 0.1126 | -4.4% | +3.6% (+1.4, +7.8, +1.5); 0/3 | no |
| `traffic` | 0.3543 | 0.4394 | 0.3528 | 0.3913 | -0.3% | -10.7% (-16.3, -9.0, -6.9); 3/3 | yes |
| `physionet` | 0.3927 | 0.4267 | 0.4102 | 0.4191 | +4.5% | -1.8% (-3.5, -1.4, -0.4); 3/3 | no |
| `aqi36` | 0.1209 | 0.1235 | 0.1228 | 0.1227 | +1.5% | -0.6% (+1.3, +0.7, -4.0); 1/3 | no |
| `beijing_air` | 0.3106 | 0.2875 | 0.3096 | 0.2964 | -0.3% | +3.1% (+1.1, +3.4, +4.8); 0/3 | no |
| Mean of six | | | | | +0.0% | -1.4% | |

The two fills are different trained models, so their one-shot columns differ
by seed-to-seed variation as well as by the fill.

## Other sampler settings, from the same checkpoints

`scripts/modal_csdi_size_sample.py` (commit `b506b18`) loads the checkpoints of
a run and repeats the comparison with one sampler setting changed; nothing is
trained. Change in CRPS against one-shot sampling: mean of the three seeds,
then each seed. Negative means grouped is better.

### CSDI: groups only below diffusion step 30

`<dataset>_csdi_size_below30/`: `--group-below 30` on the checkpoints of
`<dataset>_csdi_size/` (2.2 sampling passes for a draw instead of 3). One-shot
sampling repeats the original run exactly.

| Data set | Groups at every step | Groups below step 30 | 2% in every seed? |
| --- | --- | --- | --- |
| `electricity_mixed` | -0.7% (-2.6, -0.1, +0.7) | -2.7% (-4.1, -2.4, -1.5) | no |
| `electricity` | -4.4% (-0.4, -5.3, -7.7) | -7.1% (-4.1, -7.4, -9.9) | yes |
| `traffic` | -0.3% (-3.2, +0.4, +2.0) | +1.4% (-2.5, -0.2, +6.9) | no |
| `physionet` | +4.5% (+3.7, +4.3, +5.3) | +4.4% (+3.6, +4.0, +5.7) | no |
| `aqi36` | +1.5% (+0.8, +0.1, +3.7) | +1.8% (+0.5, +4.4, +0.6) | no |
| `beijing_air` | -0.3% (-3.0, +1.8, +0.2) | +0.5% (+1.2, -0.6, +1.0) | no |
| Mean of six | +0.0% | -0.3% | |

### CSDI on physionet: groups of whole time steps

`--group-mode steps`, the grouping for values missing at scattered single
cells, on the checkpoints of `physionet_csdi_size/`.

| Grouping | Folder | Grouped CRPS | Change against one-shot |
| --- | --- | ---: | --- |
| Runs, every step (the suite's) | `physionet_csdi_size/` | 0.4102 | +4.5% (+3.7, +4.3, +5.3) |
| Runs, below step 30 | `physionet_csdi_size_below30/` | 0.4101 | +4.4% (+3.6, +4.0, +5.7) |
| Time steps, every step | `physionet_csdi_size_steps/` | 0.3890 | -0.9% (-2.4, -1.2, +0.7) |
| Time steps, below step 30 | `physionet_csdi_size_steps_below30/` | 0.3894 | -0.8% (-2.2, -1.0, +0.7) |

One-shot CRPS is 0.3927 in all four. With groups of whole time steps no two
cells of one time step are in different groups, so the table of split pairs
in those `summary.md` has no numbers.

### CSDI: the four groupings, all six data sets

`<dataset>_csdi_size_steps/`, `_spans/` and `_cells/`: `--group-mode steps`,
`spans` and `cells` on the checkpoints of `<dataset>_csdi_size/`, whose own
grouping is `runs`. `runs` keeps every gap of a channel in one group; `steps`
makes every time step a group unit; `spans` makes every stretch of time steps
in which some channel is hidden a unit; `cells` draws a group for every cell.
One-shot sampling repeats the original run exactly in all of them.

| Data set | `runs` (the suite's) | `steps` | `spans` | `cells` |
| --- | --- | --- | --- | --- |
| `electricity_mixed` | -0.7% (-2.6, -0.1, +0.7) | -2.6% (-5.9, -3.5, +1.5) | -1.5% (-3.9, -1.8, +1.2) | +43.9% (+36.8, +42.7, +52.3) |
| `electricity` | -4.4% (-0.4, -5.3, -7.7) | -1.5% (+2.4, -4.5, -2.4) | -5.1% (-2.6, -5.4, -7.2) | +75.1% (+70.8, +68.3, +86.2) |
| `traffic` | -0.3% (-3.2, +0.4, +2.0) | +3.7% (+1.4, -0.0, +9.8) | -0.8% (-3.3, +0.0, +1.0) | +21.3% (+14.8, +22.1, +27.0) |
| `physionet` | +4.5% (+3.7, +4.3, +5.3) | -0.9% (-2.4, -1.2, +0.7) | +0.4% (+0.2, +0.6, +0.4) | +3.3% (+2.0, +2.9, +4.9) |
| `aqi36` | +1.5% (+0.8, +0.1, +3.7) | +12.1% (+13.0, +14.6, +8.6) | -3.9% (-1.3, -1.4, -9.0) | +76.1% (+75.3, +84.9, +68.2) |
| `beijing_air` | -0.3% (-3.0, +1.8, +0.2) | -1.7% (-1.2, -1.5, -2.4) | -1.2% (-2.7, -0.2, -0.6) | +80.3% (+82.1, +79.4, +79.2) |
| Mean of six | +0.0% | +1.5% | -2.0% | +50.0% |

At least 2% better in every seed: `electricity` with `spans`.
The standard error of one seed's change is 2 to 6 points on the five data
sets with block gaps (10 to 34 for `cells`) and 0.3 to 0.5 on `physionet`;
each `summary.md` has them.

### PriSTI and SSSD: the `spans` grouping

`<dataset>_pristi_csdi_size_spans/` and `<dataset>_sssd_csdi_size_spans/`:
`--group-mode spans` on the checkpoints of `<dataset>_pristi_csdi_size/` and
`<dataset>_sssd_csdi_size/` (`scripts/run_csdi_size_sample.py`, commit
`a81f970`, fixed up in `213bb06`). `runs` is the suite's own grouping, from
the PriSTI and SSSD tables above. One-shot sampling repeats the original run
exactly in both.

| Data set | PriSTI `runs` | PriSTI `spans` | SSSD `runs` | SSSD `spans` |
| --- | --- | --- | --- | --- |
| `electricity_mixed` | -12.5% (-14.0, -10.3, -13.3); 3/3 | -12.3% (-14.4, -9.7, -12.9); 3/3 | -12.2% (-7.0, -14.0, -15.5); 3/3 | -11.2% (-6.7, -12.0, -14.9); 3/3 |
| `electricity` | -17.0% (-13.2, -15.8, -22.2); 3/3 | -17.0% (-14.2, -16.0, -20.8); 3/3 | +1.3% (+3.1, -0.1, +1.0); 1/3 | +0.7% (+2.2, -0.1, -0.1); 2/3 |
| `traffic` | -2.9% (-2.9, -2.8, -3.2); 3/3 | -2.8% (-2.4, -2.9, -3.0); 3/3 | +1.7% (-1.5, +0.9, +5.6); 1/3 | +1.1% (-1.7, +0.5, +4.4); 1/3 |
| `physionet` | -0.4% (-0.6, +0.2, -0.7); 2/3 | +0.3% (+0.1, +0.7, +0.0); 0/3 | +1.9% (+1.7, +1.6, +2.3); 0/3 | +0.5% (+0.3, +0.3, +0.9); 0/3 |
| `aqi36` | +0.3% (+1.6, -2.0, +1.3); 1/3 | -0.8% (+1.3, -4.2, +0.6); 1/3 | +10.6% (+7.9, +13.7, +10.1); 0/3 | -0.6% (-3.8, +3.7, -1.8); 2/3 |
| `beijing_air` | -1.6% (-0.7, -3.4, -0.8); 3/3 | -1.3% (-1.3, -3.0, +0.3); 2/3 | -1.4% (-5.0, -4.5, +5.3); 2/3 | -3.8% (-7.1, -6.9, +2.8); 2/3 |
| Mean of six | -5.7% | -5.7% | +0.3% | -2.2% |

At least 2% better in every seed: `electricity`, `electricity_mixed` and
`traffic` with PriSTI (both groupings); `electricity_mixed` with SSSD (both
groupings). `spans` doesn't change which jobs clear that bar, but it flips
SSSD's `aqi36` from the suite's worst case (+10.6%, 0/3) to roughly flat and
2/3 better — one-shot CRPS there is 0.1881, close to the `runs` checkpoint's
own one-shot score since it's the same trained model, only the sampler
changed.

### PriSTI at equal cost: one-shot with 12 draws

`<dataset>_pristi_csdi_size_draws12/`: 12 draws for every sampler, on the
checkpoints of `<dataset>_pristi_csdi_size/`. Grouped sampling with 4 draws
and 3 groups costs what one-shot sampling with 12 draws costs, so the middle
column is the comparison at equal cost.

| Data set | Grouped, 4 draws, against one-shot, 4 draws | Grouped, 4 draws, against one-shot, 12 draws | Grouped, 12 draws, against one-shot, 12 draws |
| --- | --- | --- | --- |
| `electricity_mixed` | -12.5% (-14.0, -10.3, -13.3) | -4.6% (-4.6, -0.1, -9.2) | -13.6% (-14.3, -9.6, -17.0) |
| `electricity` | -17.0% (-13.2, -15.8, -22.2) | -10.9% (-8.0, -9.0, -15.7) | -18.2% (-15.2, -16.5, -22.8) |
| `traffic` | -2.9% (-2.9, -2.8, -3.2) | +8.4% (+8.3, +7.0, +10.0) | -2.0% (-2.3, -3.1, -0.6) |
| `physionet` | not run: 12 draws of its 599 windows do not fit the memory of an L4 | | |
| `aqi36` | +0.3% (+1.6, -2.0, +1.3) | +14.9% (+13.7, +14.3, +16.7) | +0.8% (+1.0, +1.5, +0.1) |
| `beijing_air` | -1.6% (-0.7, -3.4, -0.8) | +8.4% (+8.5, +8.1, +8.6) | -0.7% (-1.0, -0.6, -0.3) |

### CSDI and SSSD at 12 draws (not equal cost)

`<dataset>_csdi_size_draws12/` and `<dataset>_sssd_csdi_size_draws12/`: 12
draws for every sampler, on the checkpoints of `<dataset>_csdi_size/` and
`<dataset>_sssd_csdi_size/`. Unlike the PriSTI table above, this is grouped
sampling with 12 draws against one-shot sampling with 12 draws — both
samplers get more draws, but grouped still costs about 3x one-shot's model
passes (3 groups per draw), same ratio as the suite's own 4-draw comparison.
This is a check that the suite's result holds up with more draws, not an
equal-cost comparison.

| Data set | CSDI | SSSD |
| --- | --- | --- |
| `electricity_mixed` | -3.3% (-3.8, -2.0, -4.0); 3/3 | -12.5% (-8.1, -13.8, -15.5); 3/3 |
| `electricity` | -5.3% (-1.9, -7.4, -6.7); 2/3 | +1.5% (+3.8, -0.0, +0.7); 0/3 |
| `traffic` | -1.0% (-1.7, -4.7, +3.3); 1/3 | +1.7% (+0.4, -0.6, +5.2); 0/3 |
| `beijing_air` | -0.9% (-4.7, +1.6, +0.5); 1/3 | +4.2% (+2.6, +5.4, +4.6); 0/3 |
| `aqi36` | +6.0% (+4.7, +6.4, +7.0); 0/3 | +11.3% (+10.7, +12.2, +11.1); 0/3 |
| `physionet` | +3.6% (+2.9, +3.0, +4.8); 0/3 | +2.5% (+2.3, +2.6, +2.5); 0/3 |
| Mean of six | -0.2% | +1.5% |

Same shape as the suite's 4-draw result: `electricity_mixed` is the clear
win for both models (bigger for SSSD), `aqi36` is the clear loss for both
(again bigger for SSSD), and `physionet` is a small but seed-consistent loss
for both models here — all three seeds agree in sign, so it reads as signal
rather than noise. `electricity`, `traffic` and `beijing_air` stay
model-dependent and seed-inconsistent.

### All three models at a third of the diffusion steps (equal cost)

`<dataset>_{csdi,pristi,sssd}_csdi_size_spans_third/`: grouped sampling uses
the span grouping and a third of the run's diffusion steps (17 of 50; 67 of
200 for SSSD), one-shot keeps all of them, both at 4 draws — so grouped's 3
passes cost what one-shot's single pass costs. Unlike the `draws12` tables
above, this is an actual equal-cost comparison
(`scripts/run_csdi_size_sample.py`'s `third`/`spans_third` variants).

| Data set | CSDI | PriSTI | SSSD |
| --- | --- | --- | --- |
| `electricity_mixed` | -2.9% (-5.3, -3.5, -0.0); 2/3 | -13.3% (-17.0, -9.0, -13.9); 3/3 | -10.9% (-5.7, -11.9, -15.2); 3/3 |
| `electricity` | -3.6% (-1.4, +0.4, -9.7); 1/3 | -19.0% (-15.7, -17.5, -23.9); 3/3 | +0.9% (+2.6, -0.2, +0.4); 0/3 |
| `traffic` | -2.1% (-5.2, -3.0, +1.8); 2/3 | -3.7% (-4.3, -3.8, -3.0); 3/3 | +0.9% (-1.8, +0.3, +4.1); 0/3 |
| `beijing_air` | -3.5% (-4.2, -4.8, -1.4); 2/3 | -3.6% (-3.4, -6.4, -1.1); 2/3 | -3.5% (-6.2, -7.5, +3.2); 2/3 |
| `aqi36` | -0.8% (-1.3, +0.9, -2.0); 1/3 | -1.6% (+1.3, -3.9, -2.3); 2/3 | -0.3% (-3.8, +4.5, -1.6); 1/3 |
| `physionet` | -2.9% (-3.3, -2.7, -2.6); 3/3 | -2.7% (-3.1, -2.3, -2.8); 3/3 | -0.4% (-0.6, -0.7, +0.0); 0/3 |
| Mean of six | -2.6% | -7.3% | -2.2% |

PriSTI is the clear winner here: a loss only on `aqi36`, with the rest
ranging from a small, consistent win (`traffic`, `beijing_air`, `physionet`)
to a very large one (`electricity`, `electricity_mixed`, both over -13%
mean). CSDI and SSSD are both noisier and roughly flat on everything except
`electricity_mixed` (a clear win for all three models) and `physionet`
(CSDI and PriSTI both land a small, seed-consistent win here; SSSD doesn't
— unlike `draws12`, where `physionet` was a consistent *loss* for every
model, this equal-cost version flips it to flat-to-slightly-positive).

## METR-LA with the block-missing mask

`metr_la_block_csdi_size/`, `metr_la_block_pristi_csdi_size/` and
`metr_la_block_sssd_csdi_size/`: not one of the suite's six data sets.
`metr_la_block` is METR-LA traffic speed (207 sensors, 5-minute steps) with
GRIN/PriSTI's block-missing mask instead of the suite's own (each sensor
loses stretches of 12 to 48 steps, plus 5% single-reading noise; ~9% of
cells hidden). Run on the cluster rather than Modal
(`scripts/run_csdi_size.py` via `scripts/cluster/csdi_size.sbatch`, commit
`99b4b50`), same model size, even mix, noise fill, 3 groups, 4 draws, seeds
0, 1, 2, 200 epochs, as `docs/grouped_suite.md` describes. This is one of
four new block-missing data sets added alongside the suite's six
(`pems_bay_block` is in the next section; `intel_lab_block` hasn't been run;
`aqi36_block` has but isn't included in this section).

| Model | One-shot CRPS | Grouped CRPS | Change | Seeds | 2% in every seed? |
| --- | ---: | ---: | --- | --- | --- |
| CSDI | 0.0298 | 0.0297 | -0.2% | (+0.5, -0.7, -0.3); 2/3 better | no |
| PriSTI | 0.0510 | 0.0515 | +1.0% | (+2.5, +1.1, -0.5); 1/3 better | no |
| SSSD | 0.0821 | 0.0750 | -8.5% | (-8.8, -7.6, -9.2); 3/3 better | yes |

SSSD is the standout here — a consistent, large win on this data set, unlike
most of the suite's six where SSSD's grouped-sampling gains are small or
mixed. CSDI and PriSTI are both close to flat, same as several of the six
suite data sets.

## PEMS-BAY with the block-missing mask

`pems_bay_block_csdi_size/`, `pems_bay_block_pristi_csdi_size/` and
`pems_bay_block_sssd_csdi_size/`: PEMS-BAY traffic speed (325 sensors,
5-minute steps) with the same block-missing mask as `metr_la_block`. Run on
Modal L4 GPUs with `scripts/modal_csdi_size.py --dataset pems_bay_block
[--model pristi|sssd]` at commit `6b10d0a`. The lab arguments are the ones
`scripts/run_csdi_size.py` gives for this data set, so the setup matches the
METR-LA runs above: same model size, even mix, noise fill, 3 groups, 4 draws,
seeds 0, 1, 2, 200 epochs (75,000 steps). 325 windows and 233,023 cells are
scored.

| Model | One-shot CRPS | Grouped CRPS | Change | Seeds | 2% in every seed? |
| --- | ---: | ---: | --- | --- | --- |
| CSDI | 0.0139 | 0.0139 | -0.1% | (-0.5, -0.4, +0.6); 2/3 better | no |
| PriSTI | 0.0285 | 0.0283 | -0.6% | (-0.4, 0.0, -1.4); 2/3 better | no |
| SSSD | 0.0862 | 0.0763 | -11.4% | (-11.4, -12.1, -10.7); 3/3 better | yes |

The pattern is the one METR-LA shows: SSSD gains about a tenth in every seed,
CSDI and PriSTI are flat. SSSD is also the least accurate model here by a wide
margin; its grouped CRPS is still more than five times CSDI's one-shot CRPS.

Notes on these runs:

- The DCRNN file of PEMS-BAY has 52,116 rows on a 52,128-step grid: one hour
  is left out at the clock change of March 2017. `scripts/prepare_pems_bay.py`
  puts those 12 rows back as missing readings.
- The `commit` of `pems_bay_block_csdi_size/run.json` ends in `-dirty`. The
  code was commit `6b10d0a`; the results were collected after other result
  folders had been copied into the checkout, and those untracked folders are
  what the flag records.
- Training on an L4 took about 10.5 hours a seed for CSDI, 5 hours for PriSTI
  and 1 hour for SSSD.
- `intel_lab_block` was not run. Its scored period (the last 15% of the
  series) has readings in 0.8% of its cells, and 35 of the 62 test windows
  have none, so the lab stops with "mask must select entries".

## Forecast: grouped against one-shot fills, through Chronos-2

`samplers_pristi_noise_l4/` and `samplers_pristi_zeros_l4/`: does the change
in the fill reach the forecast? `scripts/modal_forecast_samplers.py` trains
one PriSTI model per seed with the forecast runner
(`scripts/run_csdi_chronos2_bandit.py`), fills the series once with one-shot
sampling and once with 3 groups from the same checkpoint, and gives each fill
to Chronos-2. Setup: `electricity_mixed` with the drifting gap (13 hidden
hours after every 12 observed), even mix, model 64 wide with 4 layers and 8
heads, 200 epochs, 16 draws with the median as the fill, context 168 hours,
horizon 24 hours, 158 forecast origins, seeds 0 to 3, L4 GPUs, commit
`8a695ac`. Each folder holds `summary.md`, `run.json` and one `results.json`
for each sampler and seed.

Change of grouped against one-shot, in percent; negative means grouped is
better.

| Fill of the natural gaps | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Noise | Fill CRPS, test weeks | -11.2% | -16.5% | -15.2% | -16.8% | -14.9% |
| Noise | Forecast MAE | -5.2% | -12.5% | -7.7% | -9.8% | -8.8% |
| Zeros | Fill CRPS, test weeks | -11.2% | -14.6% | -8.2% | -10.8% | -11.2% |
| Zeros | Forecast MAE | -8.6% | -12.2% | -1.7% | -12.1% | -8.6% |

Forecast MAE, one-shot to grouped:

| Seed | Noise fill | Zero fill | Dense series | Sparse series | Linear fill |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | 2617 to 2482 | 2865 to 2620 | 1544 | 4061 | 9175 |
| 1 | 3383 to 2961 | 3554 to 3119 | 1544 | 4400 | 9372 |
| 2 | 3028 to 2796 | 2632 to 2588 | 1544 | 4192 | 9157 |
| 3 | 2909 to 2623 | 3333 to 2929 | 1544 | 4241 | 9186 |

With the noise fill, grouped sampling lowers the forecast error by at least 2%
in all four seeds. With the zero fill it does in three of four (seed 2 is
-1.7%). MASE moves with MAE to the digit and WQL is within a point of it
(`summary.md`).

Two limits. Four seeds is a small sample: a t-interval on the mean change of
the forecast MAE is -13.7% to -3.8% for the noise fill and -16.5% to -0.8%
for the zero fill. And PriSTI is not the best imputer on this task: the
CSDI runs of the same setup on the volume `densiffusion-forecast-suite`
(`drift13_noise_l4` and `drift13_noise_grouped3_l4`, not in this folder) have
a one-shot forecast MAE of 2,114 to 2,270, below every grouped PriSTI number
above, and grouping changes them by -0.8% on average (+1.3, -1.1, -3.2,
-0.3).

## Checkpoints

`seed<k>.pt` in each folder is the trained model of that seed
(`torch.save(model.state_dict())`, written by `--save-model`). They are here
for the 18 CSDI-size models at 200 epochs, the 18 at 2,000 steps, the 18
PriSTI and the 18 SSSD models at this size, the 18 zero-fill models, the 3
CSDI/PriSTI/SSSD models of `metr_la_block`, the 9 of `pems_bay_block`, and
the 18 SSSD models of the
suite (`grouped_suite/<dataset>/sssd/`). The suite's CSDI
and PriSTI checkpoints are in `results/suite_2000_steps/` on
`claude/optimal-masking`. The draws (`seed<k>_draws.npz`) are not here; they
are on the Modal volume `densiffusion-grouped-suite` and can be drawn again
from the checkpoints.

To sample from a checkpoint without training, give the lab the run's own
arguments and `--load-model`. The arguments are the `arguments` list of the
folder's `run.json` (for a suite folder, the `command` of `seed<k>.run.json`);
drop `--device cuda` to run on a CPU. For example:

```bash
uv run python scripts/run_mask_design_lab.py --data data/gluonts_traffic.npz \
    <arguments of results/fully_trained/traffic_csdi_size/run.json> \
    --seed 0 --load-model results/fully_trained/traffic_csdi_size/seed0.pt \
    --out outputs/traffic_loaded.json
```

The network is rebuilt from `--arch`, `--hidden`, `--layers`, `--heads`,
`--n-channels` and `--window`, so those must be the run's. The data file comes
from the data set's prepare script (`run_grouped_suite.py --prepare-only`).
A checkpoint has the channels of its data set (8, 12, 35 or 36).
`aqi36_csdi_size/run.json` keeps the draws beside the list: add
`--n-samples 4`.
