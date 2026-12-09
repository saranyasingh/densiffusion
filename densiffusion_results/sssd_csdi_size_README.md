# SSSD with a CSDI-size model: grouped against one-shot

`scripts/modal_csdi_size.py --model sssd` at commit `79291e9` (branch `claude/optimal-masking`), run on 2026-12-09 on Modal L4s, seeds 0, 1 and 2.
- Model: SSSD, 64 wide, 4 layers, about 547,000–579,000 parameters, depending on the data set's channels. SSSD's own noise schedule: 200 steps, linear to 0.02.
- Training: 200 epochs, with at least SSSD's 10,000 steps.
- Everything else is the suite's setup for each data set.
- The suite's SSSD was 32 wide and 2 layers (79,688 parameters), trained for 10,000 steps (`earn/grouped-suite-sssd`).
- The last column is Jeffrey's CSDI at CSDI size, for reference.
- Files: `<dataset>_sssd_csdi_size/` holds `summary.md` (the suite's tables), `summary.json`, `seed<k>.json` and `run.json` (commit and arguments). The models and draws stay on the Modal volume `densiffusion-grouped-suite`. The suite SSSD numbers come from `earn/grouped-suite-sssd`, and the CSDI-size CSDI numbers from `jeffrey/grouped-suite-results` (`csdi_size_README.md`).

Negative means grouped sampling is better. The last column but one is the team rule: at least 2% better in every seed.

| Data set | Steps | One-shot CRPS, suite SSSD | One-shot CRPS, SSSD CSDI-size | Change, suite SSSD | Change, SSSD CSDI-size (per seed); seeds better | 2% every seed? | Change, CSDI CSDI-size |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `electricity_mixed` | 10,000 | 0.139 | 0.123 | -13.8% | -11.6% (-6.5, -15.3, -13.1); 3/3 | yes | -0.7% |
| `electricity` | 51,000 | 0.162 | 0.143 | -3.4% | +2.8% (+4.7, +1.2, +2.6); 0/3 | no | -4.5% |
| `traffic` | 35,000 | 0.362 | 0.286 | -3.1% | +4.0% (+1.2, +1.5, +9.3); 0/3 | no | -0.3% |
| `physionet` | 34,000 | 0.779 | 0.590 | -1.6% | +1.6% (+1.0, +1.6, +2.3); 0/3 | no | +4.4% |
| `aqi36` | 70,000 | 1.115 | 0.187 | -4.1% | +11.0% (+8.3, +13.6, +11.0); 0/3 | no | +1.5% |
| `beijing_air` | 12,000 | 0.495 | 0.427 | -3.4% | -0.3% (-3.1, -2.9, +5.2); 2/3 | no | -0.3% |
| Mean of data sets | | | | -4.9% | +1.3% (6 done) | | +0.0% |

- At CSDI size, grouped sampling averages 1.3% worse (it was 4.9% better with the suite's SSSD). It is worse in every seed on four of six data sets: electricity, traffic, physionet and aqi36.
- Only electricity_mixed keeps a gain: 11.6% better, and it passes the rule.
  - SSSD's one-shot score there is still 2.0× the CSDI-size CSDI's, so this is still a weak model.
  - Its training stayed at 10,000 steps, the same as the suite's, because of the 10,000-step minimum. Only the width and depth changed.
- aqi36: one-shot CRPS improved from 1.115 to 0.187, and grouped sampling went from 4.1% better to 11.0% worse.
- The CSDI-size CSDI's one surviving gain (electricity, −4.5%) does not carry over: SSSD is worse with grouping there in all three seeds.
- Over all 90 runs (suite CSDI/PriSTI/SSSD, CSDI-size CSDI, CSDI-size SSSD), the weaker the one-shot model relative to the CSDI-size CSDI, the bigger the gain (Spearman −0.33):

  | One-shot score vs CSDI-size CSDI | Runs | Mean change | At least 2% better | Worse |
  | --- | ---: | ---: | ---: | ---: |
  | within 15% | 29 | −0.1% | 9 | 16 |
  | 1.15× to 2× | 46 | −1.3% | 20 | 19 |
  | 2× or worse | 15 | −5.8% | 11 | 3 |

- Run cost: about 7.5 L4-hours (roughly $10), 12:15 to 14:25. Modal ran 4 containers at a time.

## Setup and assumptions

| Setting | SSSD at CSDI size (this run) | Suite SSSD (baseline column) |
| --- | --- | --- |
| Width, layers | 64, 4 | 32, 2 |
| Parameters | 546,568 to 578,852 (depends on channels) | 79,688 (8 channels) |
| Training steps | 200 epochs at batch 16, at least 10,000 (see table) | 10,000 |
| Hardware | Modal L4 GPU, 4 CPUs, 32 GB, one container per seed | CPU, 4 threads |
| Code | `79291e9`, `scripts/modal_csdi_size.py --model sssd` | `ae5348a`, `scripts/run_grouped_suite.py` |

Shared by both:
- **Noise schedule:** SSSD's own, 200 diffusion steps, linear from 0.0001 to 0.02.
- **Training:** Adam, learning rate 0.001, divided by 10 at 75% and 90% of training; batch 16.
- **Training masks:** even mix over 5 arms (bernoulli, uniform, gap, historical, mix), 20% each.
- **Fill:** cells with no reading get scaled noise as model input.
- **Samplers:** one trained model per seed. One-shot and grouped draws come from the same checkpoint and are scored on the same cells. Grouped uses 3 groups made of whole gap runs, at every diffusion step.
- **Draws:** 4 per window.
- **Score:** CRPS, CSDI's formula (19 quantile levels, divided by the sum of absolute true values). The change is grouped minus one-shot, relative to one-shot.
- **Seeds:** 0, 1 and 2. Mask seed 0, so every run hides the same cells.
- **Data, masks, windows and splits:** the suite's, per data set.

Assumptions and limits:
- "CSDI size" means the CSDI paper's width and training length (Jeffrey's run), applied to SSSD. The SSSD paper's own model is much larger (36 layers, 256 channels).
- electricity_mixed trains for 10,000 steps, the same as the suite, because of SSSD's 10,000-step minimum. So it tests a bigger model, not longer training.
- These are not suite results and have no settings id. The suite column comes from CPU runs and this run from GPUs, so the last digits can differ.
- Three seeds and four draws. The standard error over windows for each seed is 0.4 to 5.4 points (`summary.md` in each `<dataset>_sssd_csdi_size/` folder).
- The cost is estimated from container time at L4 rates, not read from Modal's billing.
