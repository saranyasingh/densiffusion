# CSDI datasets: how CSDI tests them, how we test them, and a fair setup for our runs

This is task #3 of the results-table plan: "how CSDI masks datasets at test time, and are we masking the same way". It has four parts:

- **Section 2:** every CSDI dataset and its exact test setup.
- **Section 3:** what our code does now.
- **Section 4:** a setup I suggest, so every model and dataset in the table is tested the same way.
- **Sections 5 and 6:** what code is ready, and what the team still has to decide.

## 1. Short version

- **No dataset in our table is tested the way CSDI tests it.**
  - CSDI uses solar, electricity, traffic, taxi and wiki for **forecasting**: it hides only the future.
  - We use them for **gap filling**: we hide 56% of the cells all through the series.
  - So our numbers cannot be compared with the paper's numbers.
- **Under CSDI's forecasting setup, grouped sampling cannot help.** All the gaps start at the same moment, so they all land in one group. Grouped sampling then runs exactly like normal one-shot sampling.
- **Our scoring formulas already match the paper's.** Only what we hide and where we score is different.
- **I suggest two kinds of runs, kept apart:**
  - **Paper check (small):** copy CSDI's setup exactly, with CSDI only, to confirm our code gets close to the paper's numbers.
  - **Main table:** keep our gap-filling test, since that is where grouped sampling matters. Fix it so every model, seed and dataset sees the same hidden cells and the same settings.
- **Some pieces need code first.** They are listed in section 5.

## How to read the citations

- **The paper:** Tashiro, Song, Song and Ermon, "CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation", NeurIPS 2021.
  - [arXiv:2107.03502](https://arxiv.org/abs/2107.03502). PDF: <https://arxiv.org/pdf/2107.03502v2>.
  - "p. N" is a page of that arXiv v2 PDF (30 pages, appendices included). The page numbers printed on the paper match the PDF page numbers. The NeurIPS proceedings version has different page numbers.
- **CSDI's official code:** [`ermongroup/CSDI`](https://github.com/ermongroup/CSDI), commit `7f24a43`. "code: file" marks a fact that is in their code but not stated in the paper.
- **Our code:** branch `claude/optimal-masking`, commit `f8f61c1`.

## 2. Every CSDI dataset and how CSDI tests it

### 2.1 Settings shared by all CSDI experiments

- **Model:** 4 residual layers, 64 channels, 8 attention heads, about 415,000 parameters (p. 17, §E.2.1).
- **Diffusion:** 50 steps, noise level from 0.0001 to 0.5, on a quadratic schedule (p. 17, Eq. 15).
- **Training:**
  - Adam, learning rate 0.001, divided by 10 at 75% and again at 90% of training (p. 17).
  - Imputation: batch size 16, 200 epochs (p. 17).
  - Forecasting: batch size 8 (p. 18); epochs per dataset are in Table 6 (p. 17).
- **Normalisation:** each feature is scaled to mean 0 and standard deviation 1 (p. 17).
- **Draws:** 100 per window (p. 18, §E.3; p. 20, §F.4).
- **Metrics:**
  - CRPS, computed from 19 quantile levels, 0.05 to 0.95 (p. 18, Eq. 17), and divided by the sum of |true value| over the scored cells (p. 19, Eq. 18).
  - CRPS-sum for forecasting: the CRPS of the sum over all series at each time step (p. 19, Eq. 19).
  - MAE and RMSE use the median of the 100 draws (p. 8).
  - Healthcare is scored on normalised values (p. 17). The other datasets are scored in the data's own units (code: `utils.py`).
- **Only cells that were really recorded are scored.**
  - CSDI hides some recorded values and scores those (p. 7; p. 19, Eq. 18). It never scores a cell that was missing in the raw data, because it has no truth for it.
  - In the code, the scored cells are `observed_mask - cond_mask` (code: `main_model.py`).

### 2.2 How CSDI picks training targets (p. 5–6, §4.3; p. 14, §B.2)

| Strategy | What it hides in a training window | Used for |
|---|---|---|
| Random | A random 0% to 100% of the recorded values (p. 5; p. 14, Algorithm 3) | Healthcare (p. 7) |
| Historical | Copies the missing pattern of another training window (p. 5; p. 14, Algorithm 4) | Only inside Mix |
| Mix | Random or Historical, 50/50 for each window (p. 14) | AQI-36 (p. 7) |
| Test pattern | The fixed pattern of the test set (p. 6; p. 14) | Forecasting: hide the future (p. 9) |

There is one detail that matters for us. In training, CSDI's code puts scaled noise into cells that have no value. Our pipeline puts zeros there unless `--unavailable-fill noise` is set (code: `main_model.py`).

### 2.3 Healthcare: PhysioNet 2012 (imputation, §6.1)

- **Data:** 4,000 patients, 35 variables, 48 hourly steps, about 80% missing (p. 7).
- **Test:** hide a random 10%, 50% or 90% of each patient's recorded values and score them (p. 7). The hidden values are drawn once from a fixed seed (code: `dataset_physio.py`).
- **Splits:** patients are split into 5 parts; each run tests on one part. The rest is split 7:1 into training and validation (p. 16, §E.2.1).
- **Training targets:** Random (p. 7).
- **Runs:** 5 (p. 7).
- **CSDI result:** CRPS 0.238 / 0.330 / 0.522 at 10% / 50% / 90% hidden (p. 7, Table 2).

The same data is also used for interpolation (§6.2, p. 9), which hides random time points instead. It isn't in our table.

### 2.4 Air quality: AQI-36, Beijing PM2.5 (imputation, §6.1)

- **Data:** 36 stations, hourly, 2014/05/01 to 2015/04/30, about 13% missing. The gaps are not random (p. 7; p. 16).
- **Test cells:** an "artificial ground truth" whose gaps copy the real gaps of the next month (p. 7; p. 16). In the files, these are the cells recorded in `pm25_ground.txt` but blank in `pm25_missing.txt` (code: `dataset_pm25.py`).
- **Test months:** only months 3, 6, 9 and 12 (p. 16).
- **Test windows:** 36 hours, not overlapping. The last window of a month may overlap the one before it, but no cell is scored twice (p. 7; p. 16).
- **Training:**
  - Training uses the other 8 months, with one month held out for validation in each run (p. 16).
  - Training months use every recorded cell (code: `dataset_pm25.py`).
  - Training targets are Mix. The Historical pool leaves out months 4, 7, 10 and 1, because the test gaps were copied from them (p. 16).
- **Runs:** 5 (p. 7).
- **CSDI result:** CRPS 0.108 (p. 7, Table 2).

### 2.5 Forecasting: solar, electricity, traffic, taxi, wiki (§6.3)

**Data:** all five come from Salinas et al., distributed with GluonTS (p. 18).

From p. 17, Table 6 (frequency from p. 18):

| Dataset | Frequency | Series | Total steps | History L1 | Future L2 | "Test sample" | Epochs |
|---|---|---|---|---|---|---|---|
| solar | hourly | 137 | 10,392 | 168 | 24 | 7 | 50 |
| electricity | hourly | 370 | 5,833 | 168 | 24 | 7 | 100 |
| traffic | hourly | 963 | 7,009 | 168 | 24 | 7 | 200 |
| taxi | every 30 min | 1,214 | 1,488 | 48 | 24 | 56 | 300 |
| wiki | daily | 2,000 | 792 | 90 | 30 | 5 | 300 |

**Test:**
- Hide the **last L2 steps of every series**. Score those cells (p. 18).
- The paper does not define "test sample". The code makes 7 windows of 24 steps at the end of the series (code: `dataset_forecasting.py`).
- Taxi trains on January 2015 and tests on January 2016 (p. 18).

**Training:**
- Each training window is L1 + L2 steps, with the last L2 hidden. That is the Test pattern strategy (p. 9; p. 18).
- Each window uses a random 64 of the series (p. 18).
- Validation is the last 5 windows of the training data (p. 18).

**Runs:** 3 seeds (p. 18).

**CSDI results:**

| Dataset | CRPS-sum (p. 9, Table 5) | CRPS (p. 21, Table 11) |
|---|---|---|
| solar | 0.298 | 0.338 |
| electricity | 0.017 | 0.041 |
| traffic | 0.020 | 0.073 |
| taxi | 0.123 | 0.271 |
| wiki | 0.047 | 0.207 |

The official repo only has a data loader for electricity (code: `exe_forecasting.py`).

## 3. What our code does now

| Column in the table | Our data | What we hide at test time | What we score | Training targets |
|---|---|---|---|---|
| `electricity_mixed` | LSTNet electricity, the 20 clients with the highest variance | The "mixed" pattern: 12 steps hidden, then 12 recorded, repeating, in every series, plus random gaps (lengths 4, 8, 12 or 24 steps). 56% hidden | Every hidden cell, against the complete data. Test = the last 15% of time | Even mix of 5 arms |
| Solar, electricity, traffic, taxi, wiki | GluonTS files. The 64 series with the highest variance (8 in the small runs); wiki is ranked by interquartile range | The same mixed pattern (`--preset electricity_mixed`) | Every hidden cell. Whole series in the small runs, last 15% in the main runner | Even mix |
| Beijing, if it means `aqi36` | The same 36 stations and the same two files as CSDI | The same cells as CSDI, but in all 12 months | Those cells over the whole year, or over the last 15% (about 7 March to 30 April 2015) | Even mix. The model never sees the test cells in any month |
| Beijing, if it means `beijing_air` | UCI, 12 stations | Real gaps only, which have no truth | Only a self-check: recorded cells are hidden and refilled | Even mix |
| Currency | `fx`: LSTNet, 8 currencies, daily | Our own `grid` pattern | Hidden cells against the complete data | Not checked |

### Problems this causes

1. **Forecasting vs gap filling.** On the five GluonTS sets we answer a different question from the paper:
   - we keep 8 or 64 series, not all of them;
   - we train on even mix, not on the test pattern.

   None of the paper's numbers can check ours.
2. **Grouped sampling does nothing under CSDI's forecasting mask.** The default grouping (`runs`) puts gaps that start at the same step into one group. I checked `group_labels` on a 168 + 24 window with 8 series and 50 windows:

   | Grouping | Groups used per window |
   |---|---|
   | `runs` | 1 |
   | `spans` | 1 |
   | `steps` | 3 |
   | `cells` | 3 |

3. **In the main runner, the hidden test cells change with the seed.** The runner passes `seed=args.seed` to the mask. Seeds 0 and 1 hide the same cells only 89% of the time.
   - Within one seed every arm sees the same mask, so paired comparisons are still fair.
   - Across seeds, though, "a different model" and "different test cells" get mixed together.
   - The small-run script (`run_mask_design_lab.py`) keeps the mask fixed with `--mask-seed`. CSDI keeps its test cells fixed too (p. 14).
4. **"12 hours" only means 12 hours on hourly data.**
   - The block repeats every block + observe = 24 steps, and gap lengths are fixed at 4 to 24 steps.
   - On taxi (30-minute data) the block is 6 hours. On wiki (daily data) it is 12 days.
5. **The same 12 hours are hidden every day.** Most scored cells then fall in hours the model never sees, so no method can learn them (`optimal_masking.md` §1). A block one step longer than the recorded part (13 hidden / 12 recorded) drifts through the day and fixes this. The small runs use 13/12; the main runner uses 12/12.
6. **Only one script can run all three models.** That is `run_mask_design_lab.py --arch csdi|pristi|sssd`, where all three share data, mask, training and scoring. But it runs on CPU only, and it ignores real gaps in the data, so it can't run Beijing. The main runner can only run CSDI.
7. **AQI-36 differs in four ways.**
   - We test on different months.
   - Our model trains on fewer cells.
   - Our windows are 97 hours long, not 36.
   - Our training masks differ.

   Also, `prepare_aqi36.py` downloads Microsoft Research's STMVL archive, and its licence is unclear. The course rule for Modal is open data only.

## 4. The fair setup I suggest

### 4.1 Two kinds of runs, kept apart

| | Paper check | Main table |
|---|---|---|
| Question | Is our CSDI built right? | Does grouped sampling help a model trained on gappy data? |
| Models | CSDI only | CSDI, PriSTI, SSSD |
| Test setup | CSDI's own, exactly (sections 2.4 and 2.5) | Ours: a gappy copy of complete data, scored against the complete data |
| Sampling | One-shot only (grouped can't differ here, see problem 2) | One-shot vs grouped, from the same trained model |
| Compare with | The paper's tables (sections 2.4 and 2.5) | Each other, seed by seed |

### 4.2 Rules for every main-table run

1. **Same data file** per dataset, made once with the same script and the same series.
2. **Same hidden test cells** for every model and every seed:
   - a fixed mask seed (`--mask-seed 0`);
   - only the training seed changes (0, 1, 2).
3. **Same split:** the first 70% of time for training, 15% validation, 15% test. Normalise with the training part's mean and standard deviation (CSDI does the same normalisation, p. 17).
4. **Same training masks:** even mix for all three models. The "if we have time" item is CSDI's own Mix (random plus historical) as a second arm (p. 7; p. 14).
5. **Same model size and budget:**
   - CSDI's size for every model: 64 wide, 4 layers, 8 heads, 50 diffusion steps, noise 0.0001 to 0.5 on a quadratic schedule (p. 17);
   - the same number of training steps for all three models on a dataset;
   - check that the slowest model's validation loss has flattened.
6. **Same filling of cells with no value:** `--fill noise` (CSDI's own behaviour) for every model. The sampler must use the same fill as training.
7. **Same draws:**
   - 16 per window for both one-shot and grouped;
   - plus one equal-compute check: one-shot with 48 draws, since grouped sampling costs about 3 passes.
8. **Same grouping:** `--groups 3 --group-mode runs`. This must be passed explicitly, because the small-run script defaults to `cells`.
   - If Kaan's coherence check shows `runs` breaks cells that should move together, switch every run to `spans` at once.
9. **Same scored cells:** the hidden cells in the test 15%, against the complete data.
   - Taxi and wiki are too short for that, so score them over the whole series (`--whole-series`). Every scored cell is still one no model ever saw.
10. **Same metrics:** CSDI's metrics from `paper_scores` (CRPS, CRPS-sum, MAE of the median, in data units; section 2.1), plus coherence (Kaan's task), reported per seed.
11. **Team win rule:** at least 2% better in every paired seed.

### 4.3 Settings per dataset (main table)

"Day" is the length of one cycle in steps. For the block, I suggest "half a day + 1 hidden, half a day recorded" so the block drifts through the day (problem 5). `electricity_mixed` keeps 12/12 so it matches all earlier results.

| Dataset | Data file | Series | Day (steps) | Block hidden / recorded | Scored region | Notes |
|---|---|---|---|---|---|---|
| `electricity_mixed` | `prepare_electricity.py` | 20 | 24 | 12 / 12 (unchanged) | Test 15% | Same as the suite |
| solar | `prepare_gluonts.py --dataset solar --n-channels 20` | 20 | 24 | 13 / 12 | Test 15% | Zero at night, and those hidden cells are easy. Also report daytime cells on their own |
| electricity | `--dataset electricity --n-channels 20` | 20 | 24 | 13 / 12 | Test 15% | A different file from `electricity_mixed` (GluonTS, 370 customers) |
| traffic | `--dataset traffic --n-channels 20` | 20 | 24 | 13 / 12 | Test 15% | |
| taxi | `--dataset taxi --n-channels 20` | 20 | 48 | 25 / 24 | Whole series | January 2015 only, 1,488 steps |
| wiki | `--dataset wiki --selection iqr --n-channels 20` | 20 | none | 4 / 4 (drifts against the week) | Whole series | 792 steps |
| currency | `fx` (LSTNet) or FRED (PR #11) | 8 | none | 4 / 4 | Test 15% | Team picks the file (section 6) |
| Beijing | UCI `beijing_air` or `aqi36` | 12 or 36 | 24 | 13 / 12, hidden on top of the real gaps | Only cells we hid that were really recorded (CSDI's way, p. 7) | Needs code (section 5) |

All rows: same mixed pattern otherwise (shared block plus random and per-series gaps), 56% hidden, mask seed 0.

### 4.4 Example commands for one main-table run

These follow the branch's own commands (`optimal_masking.md` §7) with the fair settings added. Hourly example on solar, seed 0. Run it once per `--arch` and `--seed`:

```bash
uv run python scripts/run_mask_design_lab.py --data data/gluonts_solar.npz \
    --arch csdi --n-channels 20 --block-length 13 --observe-length 12 --period 24 \
    --mask-seed 0 --seed 0 --policy even_mix --fill noise \
    --hidden 64 --layers 4 --heads 8 --stride 1 --eval-stride 48 \
    --proxy-only --save-model outputs/lab/solar_csdi_s0.pt
uv run python scripts/run_mask_design_lab.py --data data/gluonts_solar.npz \
    --arch csdi --n-channels 20 --block-length 13 --observe-length 12 --period 24 \
    --mask-seed 0 --seed 0 --policy even_mix --fill noise \
    --hidden 64 --layers 4 --heads 8 --stride 1 --eval-stride 48 \
    --load-model outputs/lab/solar_csdi_s0.pt --n-samples 16 \
    --groups 3 --group-mode runs --joint \
    --save-draws outputs/lab/solar_csdi_s0.npz --out outputs/lab/solar_csdi_s0.json
```

- **Taxi:** `--block-length 25 --observe-length 24 --period 48 --window 97 --eval-stride 48 --whole-series`. `--period` sets how many middle steps of each window are scored, so the eval stride must equal it, or cells get scored twice.
- **Wiki:** `--block-length 4 --observe-length 4 --whole-series --eval-stride 24`.
- **Training steps:** `--steps` must be the same for every model on a dataset.

### 4.5 Paper check

CSDI only, one-shot only, 100 draws, 3 seeds, CSDI's settings from sections 2.1 and 2.5.

1. **Electricity forecasting**, all 370 series:
   - history 168, future 24, the last 7 windows of 24 steps as test;
   - training windows with the last 24 hidden, 64 series per window, 100 epochs.
   - **Target:** CRPS-sum near 0.017 (p. 9) and CRPS near 0.041 (p. 21).
   - The official repo runs this dataset too. If our number is far off, running their code on the same file shows whether the problem is in our code.
2. **The other four sets** if time allows, with the settings and targets in section 2.5.
3. **AQI-36**, only if its licence is fine:
   - test months 3, 6, 9 and 12;
   - training on every recorded cell of the other months;
   - 36-hour windows and Mix training.
   - **Target:** CRPS near 0.108 (p. 7).

## 5. What is ready and what needs code

| Needed for | Status |
|---|---|
| All three models through one script with the same mask, training and scoring | Ready on CPU: `run_mask_design_lab.py --arch`. **Needs** a `--device` option for GPU, and a Modal wrapper that follows the course rules |
| Fixed test cells across seeds | Ready in the small-run script (`--mask-seed`). **Needs** a `--mask-seed` option in the main runner if the runner is used |
| Block length per dataset | Ready (`--block-length`, `--observe-length`). Gap lengths (4 to 24 steps) are fixed in code, so they are shorter in hours on taxi and longer on wiki. Fine to leave, but say so |
| GluonTS data files | Ready (`prepare_gluonts.py`) |
| CSDI's metrics | Ready (`--joint`; `compare_samplers.py --paper`) |
| Coherence | Partly ready (`joint_scores.py`: sums, pairs, "same side"). Waits on Kaan's definition |
| CSDI's random 10/50/90% test (healthcare style) | Ready in the small-run script (`--missing-rate`). Not in the runner |
| Beijing (real gaps) | **Needs code:** read the real gaps, hide extra recorded cells on top, score only those |
| AQI-36 with CSDI's months | **Needs code:** month split and recorded-cell training |
| Paper check (forecasting) | **Needs code:** a forecast mode with history and future windows, test-pattern training and 64-series sampling |

I can build the missing pieces: `--device`, Beijing with real gaps, the AQI-36 month split, and the forecast mode.

## 6. Decisions for the team

1. **Beijing:** UCI `beijing_air` (CC BY 4.0, open; CSDI has no setup for it, so we use CSDI's scoring style) or AQI-36 (CSDI's exact data, but the licence is unclear)?
2. **Currency:** the LSTNet `fx` file or the FRED file (PR #11)? Check the licence of whichever we pick.
3. **Fill:** `noise` (CSDI's way) for every model, or keep `zeros` (our old runs)?
4. **Block:** the drifting 13/12 block for the new datasets (my suggestion), or 12/12 everywhere for consistency with `electricity_mixed`?
5. **Size and cost:** 20 series per dataset, 16 draws plus one equal-compute check, 3 seeds. OK, or should any of these change?
6. **Who builds the code** in section 5, and does the paper check run before the main table?
