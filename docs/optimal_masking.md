# Optimal masking for self-supervised imputation: what the sparse data can tell you

This note asks why no learned mask schedule beats even mix, what the optimal
mask distribution is in the model of Ye & Chen
([arXiv:2510.02216](https://arxiv.org/abs/2510.02216)), and what can be
changed instead. Everything that steers training or sampling is computed from
the sparse data. The dense series is used for scoring and nowhere else.

## Summary

**What is new: grouped sampling (section 2.3).** It fills the missing cells
in three groups and shows the network the other missing cells the way
training showed natural gaps. Nothing is retrained. On the electricity
benchmark, with the same checkpoint and the same number of draws, against
sampling all missing cells at once:

- Small lab model, even mix trained with CSDI's own fill: CRPS lower in 5 of
  5 seeds, by 4.5% to 16.4%. That meets the team rule (at least 2% in every
  paired seed), and the spread across seeds halves.
- Lab model, checkpoints of the current pipeline: lower in 4 of 4 seeds, by
  7% to 33%.
- `scripts/run_csdi_chronos2_bandit.py` with model and data cut to CPU size,
  checkpoints of the current pipeline: `base_test_csdi_crps` lower in 3 of 3
  seeds, by 8.4% to 31.8%. The per-cell median that goes to Chronos-2 has
  9.7% to 29.6% less error, and the draws are closer to calibrated.
- Same runner, noise-fill checkpoints: lower in 3 of 3 seeds, by 5.7% to
  10.6%.

**How much to expect.** The gain is largest for models that came out badly.
The lab model with the largest gain (16.4%) is 21% better in one shot when it
is trained three times as long, and grouped sampling then adds 5.5%. With the
suite's architecture at full size (hidden size 64, four layers) grouped
sampling lowers CRPS in 6 of 6 models, by 3.5% to 13.3%, and by 1.2% to 11.4%
at equal cost and 16 draws (section 2.6). For a model that came out well,
about 4% to 8% at the same number of draws is the realistic expectation.

**Where it does not help (section 2.7).** On a second data set, LSTNet
traffic, grouped sampling changes CRPS by +4.1%, -0.1%, +6.8% and -1.1% in
four small models: no gain, and a loss in two. The noise fill makes no
difference there either. The gain is established for the electricity
benchmark and not as a general property of the method. Why the two data sets
differ is not established.

**What it costs (section 2.5).** Three sampling passes for a draw. For
noise-fill models, grouping only at the low-noise steps
(`--sampling-group-below 30`) cuts that to 2.2 passes and keeps the gain: 99%
to 112% of it in 5 of 5 lab seeds, 94% to 110% in the three runner seeds. The
same compute spent on more one-shot draws also lowers CRPS, so the fair
comparison is at equal cost. At the suite's 16 draws the 2.2-pass sampler is
still ahead of one-shot sampling in all eight noise-fill models, by 2.1% to
14.8%. Grouping at every step is ahead at equal cost by 1.0% to 32.1%, and
by at least 2% in 10 of 12 models. With the 4 or 8 draws used here, extra
draws are worth as much as the grouping for the models whose one-shot
sampling was already good.

**Why a mask policy cannot do the same.** In training, the cells that were
never recorded hold a fill; in sampling, every missing cell holds a noised
value. Proposition 5 shows that no choice of training targets changes this,
and that splitting the test task into groups does.

**Why no learned mask schedule beats even mix.**

1. On `electricity_mixed` 81% of the scored cells lie in hours that are never
   observed. No mask, reward or bandit can learn them (Proposition 1), and
   the benchmark score is decided there. A 13-hour block removes the problem
   (section 1).
2. In the Gaussian model of Ye & Chen the risk of a mask policy has an exact
   formula and a lower bound, and a chain policy attains the bound
   (Proposition 4). Even mix is within 0.4% to 16% of the bound, and the best
   re-weighting of the five arms gains 0.2% to 6.7% (section 4). On the
   network, six policies are within 3.4% of each other on one seed, and the
   chain policy ties even mix over three seeds (section 5).
3. A reward or validation score computed as a denoising loss with training
   inputs does not see a factor of two in the true error. Scores computed by
   sampling do (section 5.5).

**A correction that is not new.** This repository puts an exact zero at the
never-recorded cells during training; the original CSDI code puts noise
there. Restoring that (`--unavailable-fill noise`) lowers the mean error and
removes the bad seeds: with the small models it is better in 5 of 5 lab
seeds, by 9% to 48%, and in 2 of 3 runner seeds (-7%, -35% and +4%). It is
not a consistent gain for a model that came out well: with the full-size
architecture it is 6% worse on one seed and 18% better on the other
(sections 2.2, 2.6 and 5.6).

**What did not help:** the chain policy, importance weights computed from
the mask geometry, the arm mixture with the largest coverage of the real
task, and a proxy for kappa (its error can be bounded, and the bound is
vacuous at this data length).

**What to change:**

1. On the electricity benchmark, sample with `--sampling-groups 3`. It works
   on existing checkpoints. On other data compare the two samplers first: it
   did not help on traffic.
2. Consider training with `--unavailable-fill noise`: better in 8 of 10
   paired seeds, 4% and 6% worse in the other two. For those models
   `--sampling-groups 3 --sampling-group-below 30` is the cheaper sampler.
3. Benchmark with `--block-length 13 --observe-length 12`, or report the
   score separately for learnable and unlearnable cells.
4. Keep even mix as the training policy.
5. Compute rewards and validation scores by sampling.

**Not checked:** the forecast metric (no GPU and no Chronos-2 weights here)
and the suite's own full runs (20 channels, 200 epochs). Section 5.7 lists
the limits, and section 6 what is and is not new.

## 1. The benchmark cannot separate mask policies

### 1.1 Most of the scored cells are never observed

`electricity_mixed` hides a shared block of 12 hours after every 12 observed
hours, in every channel, starting at midnight. The period is exactly one day,
so the same hours are hidden every day. Measured on the suite's own mask
(`artificial_observation_mask`, seed 0, 26,304 hours, 20 channels):

| Quantity | Value |
| --- | ---: |
| Observed share of all cells | 43.6% |
| Observed share, hours 0-11 | 87% |
| Observed share, hours 12-22 | 0% in every channel |
| Observed share, hour 23 | 0.1% (the last step of the series only) |
| Missing cells that fall in never-observed hours | 81.3% |
| Share of the straight-line fill's absolute error from those cells | 85.0% |
| Window positions (of 97, stride 48) that never hold a training target | 48 |

Seeds 1 and 2 give 80.8% and 81.1%. The straight-line fill scores 1.0293 on
this mask, the same number as `base_all_linear_crps` in the committed seed-0
results, so the reconstruction of the benchmark is exact. Its error is 1.076 on
the never-observed hours and 0.826 on the other missing cells.

What is hidden is the whole afternoon and evening. In units of the observed
cells, the dense series dips to -0.74 at 04:00, climbs to +1.66 by 11:00,
stays between +1.63 and +1.95 over hours 12-21 and falls back to +0.42 by
hour 23. The observed cells show the morning rise and nothing after it. A
straight line from 11:00 to midnight misses the plateau by about one unit.

    uv run python scripts/run_mask_design_lab.py --data data/electricity.npz \
        --n-channels 20 --block-length 12 --design-only

prints the audit. It counts a slot as dead when it is observed less than 1% of
the time, which adds hour 23: 240 of 480 hour-by-channel slots are dead and
they hold 88.7% of the missing cells.

### 1.2 No mask policy can reach those cells

**Proposition 1 (unlearnable cells).** Let the observation pattern `O` be
independent of the series `x`, and let `D` be a set of cells with
`P(O ∩ D = ∅) = 1`. Then the distribution of the sparse data `(O, x_O)` is the
same for every law of `x` that has the same marginal on the cells outside `D`.
Consequently, for every imputer built from the sparse data by any procedure,
and every `Δ > 0`, there are two Gaussian laws with identical sparse data under
which the imputer's expected absolute error on each cell of `D` is at least `Δ`
under one of them.

*Proof.* The sparse data never contain a coordinate in `D`, so their law is a
function of the marginal of `x` outside `D`. Take any Gaussian law and shift
the mean of `x_D` by `+Δ` or `-Δ`. The sparse data have the same law in both
cases, so the imputed value `a` for a cell `t` in `D` has the same law. With
`y` the unshifted value, `E|a - (y + Δ)| + E|a - (y - Δ)| ≥ 2Δ` by the triangle
inequality, so one of the two errors is at least `Δ`. ∎

A mask policy, a bandit, a reward and a validation score are all functions of
the sparse data, so none of them can act on the error in `D`. On this
benchmark `D` holds 81% of the scored cells. The consequences match what the
suite shows:

- the self-supervised score (0.10) is ten times smaller than the true score
  (1.06): self-supervised targets all lie in hours 0-11;
- CSDI is no better than a straight line (1.06 against 1.03): on the
  never-observed hours its output was never trained;
- two seeds of the same arm differ by about 10%: untrained outputs vary with
  the seed;
- the reward cannot tell arms apart (Kruskal-Wallis p = 0.86) and the bandit
  stays near uniform: a reward that respects the no-oracle rule is graded on
  recorded cells, and all of them lie in hours 0-11.

The forecast metric inherits the problem, because the Chronos-2 context is the
filled history.

The small lab model of section 5 shows the same thing directly when it is run
on this benchmark (8 channels, seed 0, 5,753 scored cells; mean absolute error
of the median, in units of the observed cells):

| Imputer | All scored cells | Learnable cells (569) | Never-observed hours (5,184) |
| --- | ---: | ---: | ---: |
| Straight line | 1.01 | 1.09 | 1.00 |
| Even mix, current inputs | 2.05 | 1.21 | 2.14 |
| Even mix, current inputs, grouped sampling (section 2.3) | 1.28 | 0.66 | 1.35 |
| Even mix, noise fill (section 2.2) | 1.43 | 0.42 | 1.54 |
| Even mix, noise fill, grouped sampling | 1.21 | 0.36 | 1.31 |
| Historical arm, noise fill | 3.09 | 1.42 | 3.28 |

Ninety percent of the scored cells are in never-observed hours. There every
row is worse than a straight line, and in one-shot sampling the three models
differ by a factor of two. The total follows those cells: the improvement
from 1.21 to 0.42 on the cells that can be learned changes the total by 0.08,
and the differences on the never-observed hours change it by 0.5 and 1.6. The
held-out self-supervised loss is 0.268, 0.268 and 0.269 for the three models:
it does not see any of this.

Grouped sampling lowers the error in both columns for both even-mix models.
In CRPS the current-input model goes from 1.70 to 1.07 over all scored cells
and from 0.93 to 0.53 on the learnable ones. On the never-observed hours the
output becomes less wild and stays worse than a straight line, which is all
Proposition 1 allows. (One seed each; the point is the size of the two
columns, not the ranking.)

### 1.3 Fix: let the hidden block drift against the day

With `--block-length 13 --observe-length 12` the hidden block moves by one
hour per day, every hour of the day is observed 42 to 44% of the time, and
the audit reports no dead slot. The experiments in section 5 use this variant. A second
change to the suite is cheap and worth making regardless: report the base score
separately for learnable and unlearnable cells
(`positivity_audit(...)["learnable"]`).

## 2. Training and sampling see different inputs

### 2.1 The mismatch, and why no mask policy removes it

`training._loss` and `bandit_masking._loss` put an exact zero in the noisy
input plane at every cell that has no value (the natural gaps), and noise only
at the self-supervised targets. At sampling time every hidden cell carries
noise. In the 12-on / 13-off benchmark a training window has noise at about
22% of its cells and exact zeros at 57%; a test window has noise at 57% and no
zeros. The network has never seen its test-time input.

**Proposition 5 (the test input is outside every self-supervised training
law; a decomposed sampler is inside it).** Train a denoiser on sparse data
with any self-supervised policy: in a window with observed set `O`, the
targets `S ⊂ O` carry the noised value, the cells of `O \ S` carry the clean
value, and the cells outside `O` carry a fill that does not depend on the data
(a zero, or pure noise). The mask plane marks every cell outside `O \ S`.

(a) One-shot sampling of the missing cells `M` shows the network a window in
which every marked cell carries a noised value. With a zero fill that input
has probability zero under the training law. With a noise fill the two laws
differ at the cells of `M`, given the values, by a Kullback-Leibler divergence
of `ᾱ_t ‖x_M‖² / (2 (1 - ᾱ_t))`: negligible at the highest noise levels and
unbounded as the noise level goes to zero. Neither statement involves the
policy, because no choice of targets inside `O` changes what the cells outside
`O` hold.

(b) Let `M = G_1 ∪ … ∪ G_K` be a partition chosen from the mask. Sample the
groups one at a time, and while `G_k` is sampled let the other missing cells
carry the training fill. Every query then has the three kinds of cell the
training loss is defined on: clean, noised and filled. Suppose the network
answers such a query the way the minimiser of that loss does when it can tell
the filled cells from the noised ones: with the conditional mean of the noise
at the noised cells given the clean cells. Then the draw for `G_k` is a draw
from `p(x_{G_k} | x_O)`. The conditional law of every missing cell given the
observed values is then exact, and so is everything computed cell by cell
from the draws: CRPS, absolute error, and the per-cell median that the suite
passes to the forecaster. Draws of different groups are independent given
`x_O`; dependence between groups is not reproduced.

*Proof.* (a) With a zero fill the training input is exactly zero on the
non-empty set of cells outside `O`, and the sampler's state has a density
there. With a noise fill the two laws at those cells are Gaussians with the
same covariance `(1 - ᾱ_t) I` and means `0` and `sqrt(ᾱ_t) x_M`. (b) The
minimiser of the denoising loss with targets `G`, conditioning `C` and a fill
independent of the data, for a network that knows which cells hold the fill,
is the conditional mean of the noise given the noised `x_G` and the clean
`x_C`, which is the score of the noised law of `x_G` given `x_C` up to a
factor; the fill carries no information and drops out. With `C = O` and
`G = G_k` the reverse process driven by that score samples
`p(x_{G_k} | x_O)`. ∎

In the terms of Ye & Chen, (a) is a distribution shift between training and
test inputs that is infinite for the zero fill and for which the mask policy
is not a free parameter. Changing the training masks moves the conditioning
and the targets around inside `O`; it cannot make the cells outside `O` look
the way they will look in sampling.

Two things stand between (b) and a trained network.

- The split queries have the kinds of cell of a training input and not its
  geometry: the sampled cells are natural gaps, and the conditioning is all
  of `O`, which is denser than any training example. Section 3 measures that
  kind of difference, and section 5.3 shows the network tolerates it here.
- The mask plane does not say which marked cells hold the fill. With the zero
  fill the content says it. With the noise fill nothing does, in training or
  in sampling: the network has to infer it from position and content, and
  the minimiser of the training loss averages over what it cannot tell
  apart. (b) is then exact only as far as that inference is.

So (b) says what grouped sampling aims at, and sections 2.4 and 2.5 measure
what it reaches. `tests/test_grouped_sampling.py` checks (b) itself on a
Gaussian window with the exact denoiser in place of the network: every filled
cell has the mean and the standard deviation of its conditional law (to the
accuracy of 150 diffusion steps), cells of one group have the right
correlation, and cells of different groups have none. The same file checks
that no hidden value reaches the network.

### 2.2 The fill that original CSDI uses

The original CSDI code noises a zero-filled array, so the natural gaps hold
`sqrt(1 - alpha_bar) * noise` during training. This repository's zero is a
deviation from it, so this part is a correction and not a new method. It is
`TrainingConfig(unavailable_fill="noise")`, `--unavailable-fill noise` in
`scripts/run_csdi_chronos2_bandit.py` and `--fill noise` in the lab. The
default is unchanged (`zeros`). By Proposition 5(a) the fill removes the
mismatch at the high-noise steps, where the coarse shape of the fill is
decided, and leaves it at the low-noise steps: with the 50-step schedule used
here the divergence per cell of unit size is 0.0025 at step 40, 0.064 at
step 30, 0.53 at step 20 and 5.0 at step 10 (steps count from 0). No value
the sparse data do not contain is read: `tests/test_mask_design.py` checks
that the value at a natural gap reaches neither input plane under either
fill.

### 2.3 Grouped sampling

Proposition 5(b) as an algorithm. It is
`densiffusion.grouped_sampling.GroupedDDPMSampler`, a drop-in for
`DDPMSampler` when filling masked cells, `--sampling-groups 3` in the runner
and `--groups 3` in the lab.

1. Split the missing cells of a window into `K` groups, from the mask alone.
   The default keeps every gap (a run of missing steps in a channel) in one
   group, and gaps that start at the same time share a group, so a block that
   is missing in all channels is filled in one piece. `cells` assigns every
   cell at random.
2. For each group, run the usual reverse diffusion for its cells. At every
   step the other missing cells are shown the way training showed natural
   gaps: zeros for a zero-fill model, scaled noise for a noise-fill model.
3. Put the groups together.

It needs no retraining and works on existing checkpoints. The cost is `K`
sampling passes. `K` is chosen from the masks: a training window has noised
values at `E|S|` cells (22% of the window for even mix here), one-shot
sampling at all missing cells (57%), and `K` groups at 57% / `K`. `K = 3`
gives 19%.

The groups are drawn independently given the observed values. The suite
reads the draws cell by cell (CRPS, and the per-cell median of
`aggregate_imputations` that goes to Chronos-2), so nothing downstream in it
depends on how the groups move together. Sampling the groups in sequence,
each conditioned on the ones already filled, would restore that dependence by
the chain rule. It was not implemented, because every pass after the first
would condition on sampled values, in a window denser than any in training.

**Grouping only where the mismatch is.** With the noise fill, Proposition
5(a) puts what is left of the mismatch at the low-noise steps. `group_below=t`
(`--sampling-group-below t` in the runner, `--group-below t` in the lab) runs
the steps above `t` once for all missing cells, as one-shot sampling does,
and groups only below `t`, inside one reverse pass: at a grouped step the
denoiser is called once per group and every cell takes the prediction of the
call that showed its own group. A draw then costs `(T - t) + K t` denoiser
calls instead of `K T`: with `T = 50` and `K = 3`, 2.2 passes for `t = 30`
and 1.8 for `t = 20`. If the network is right at the steps above `t`, where
(a) says the one-shot input is closest to the training law, the state at step
`t` has the right law for every group, and each group continues from there
with its own conditional law. The per-cell laws are then exact under the
assumption of (b), and the exact-denoiser test covers this variant too. It is
meant for noise-fill models. A zero-fill model has the mismatch at every
step.

The usual way to reduce the shift of Ye & Chen is to move the training masks
towards the test pattern, which is what the arms, the bandit and section 3
all try. Grouped sampling goes the other way: it splits the test task into
pieces that already lie inside the training distribution.

### 2.4 Results

Even mix on the benchmark with the drifting block (lab setup of section 5.1;
CRPS, lower is better; the straight-line fill has absolute error 0.738):

| Seed | Current inputs | Current + grouped | Noise fill | Noise fill + grouped | Grouped against noise fill | Both against current |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.4261 | not run | 0.2215 | 0.2115 | -4.5% | -50.4% |
| 1 | 0.3529 | 0.2499 | 0.2876 | 0.2404 | -16.4% | -31.9% |
| 2 | 0.2452 | 0.2291 | 0.2236 | 0.2128 | -4.8% | -13.2% |
| 3 | 0.4178 | 0.2802 | 0.2346 | 0.2202 | -6.2% | -47.3% |
| 4 | 0.4629 | 0.3200 | 0.2581 | 0.2295 | -11.1% | -50.4% |
| Mean | 0.3810 | | 0.2451 | 0.2229 | -9.1% | -41.5% |
| Standard deviation | 0.086 | | 0.028 | 0.012 | | |

(Three groups. Grouped sampling on the current-input models used random
cells for seeds 1 and 2 and whole gaps for seeds 3 and 4; the seed-0 model was
not kept. The noise-fill models all use whole gaps.)

- **Grouped sampling against one-shot sampling, same noise-fill model:**
  better in all five seeds, by 4.5% to 16.4%; the mean CRPS falls by 9.1%
  (paired t = 3.1, p = 0.035). That meets the team rule of 2% in every
  paired seed. The spread across seeds falls from 0.028 to 0.012: the seeds
  that came out badly gain most.
- The same comparison on the per-cell median, which is what the suite passes
  to the forecaster: its absolute error falls in all five seeds, by 4.8% to
  15.9%. The root-mean-square error of the per-cell mean falls by 1.7% to
  8.6%, and the width of the draws by 4% to 9%. Section 5.6 checks on the
  runner's outputs that the narrower draws are not overconfident.
- **Grouped sampling on the current checkpoints, no retraining:** better in
  the four seeds where it was run, by 7% to 33%.
- **Noise fill against the current inputs** (the correction of section 2.2):
  better in all five seeds, by 9% to 48%; the mean CRPS falls by 36%
  (paired t = 3.5, p = 0.024).
- **Both against the current pipeline:** 13% to 50% lower in every seed;
  the mean CRPS falls by 42%.
- Section 2.6 repeats the comparison for a model trained three times as
  long and for the suite's architecture at full size.
- Sampling noise is about 1%. Sampling the same model again with other
  random numbers gave 0.2346, 0.2382 and 0.2325 for the noise-fill model of
  seed 3, and 0.4178 and 0.4263 for the zero-fill one.
- Number of groups, seed-3 models. Noise fill: 0.2346 in one shot, 0.2224 with
  two groups, 0.2202 with three, 0.2200 with five. Zero fill: 0.4178 in one
  shot, 0.3037 with two groups, 0.2802 with three, 0.2681 with five. The rule
  of section 2.3 gives three (57% / 22% = 2.6). Beyond three the noise-fill
  model gains nothing; the zero-fill model gains another 4% from five groups
  and stays well behind.
- The damage of the zero fill is at the high-noise steps. The denoising error
  on the truly missing cells of the test windows, for seed 0, is 0.035 against
  0.026 at step 30 of 50 and 0.008 against 0.004 at step 40; at step 2 the two
  models are within 2% of each other. That is where Proposition 5(a) puts the
  part of the mismatch that the noise fill removes.
- Putting a noised straight-line fill at the natural gaps instead of pure
  noise (`--fill linear`) changes nothing on seed 0 (0.2237 against 0.2215).
- On the current benchmark the noise fill takes the error on the learnable
  cells from 1.21 to 0.42 (table in section 1.2).

### 2.5 Cost: the same compute spent on more draws

Grouped sampling runs three passes for every draw. The same compute could buy
three times as many one-shot draws, and more draws lower the score of any
sampler: the ensemble CRPS of `n` draws has expectation `A - (n - 1) / (2n) ·
B`, where `A` is the mean distance from a draw to the truth and `B` the mean
distance between two draws. Both are properties of the sampler and not of `n`,
so the draws of one run give the score that any other number of draws would
have had (`abs_error` and `pair_distance` in the lab output; the runner saves
its draws). The suite's default is 16 draws. The lab used 8 and the runner
experiments 4.

Change in CRPS, grouped against one-shot sampling of the same model (all
scored cells):

| Model | Passes | Same draws, as run | Same cost, as run | Same draws, 16 | Same cost, 16 | Unlimited draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lab, noise fill, seed 0 | 3.0 | -4.5% | +2.0% | -4.4% | -1.0% | -4.2% |
| Lab, noise fill, seed 1 | 3.0 | -16.4% | -12.0% | -16.8% | -14.5% | -17.2% |
| Lab, noise fill, seed 2 | 3.0 | -4.8% | +1.0% | -4.9% | -1.9% | -5.0% |
| Lab, noise fill, seed 3 | 3.0 | -6.2% | -0.9% | -6.1% | -3.4% | -6.0% |
| Lab, noise fill, seed 4 | 3.0 | -11.1% | -6.3% | -11.3% | -8.9% | -11.5% |
| Lab, current inputs, seed 3 | 3.0 | -32.9% | -30.3% | -33.4% | -32.1% | -34.0% |
| Runner, current checkpoint, seed 0 | 3.0 | -14.0% | -3.3% | -14.2% | -11.4% | -14.3% |
| Runner, current checkpoint, seed 1 | 3.0 | -30.6% | -22.6% | -31.7% | -29.6% | -32.1% |
| Runner, current checkpoint, seed 2 | 3.0 | -9.6% | +2.0% | -9.9% | -6.9% | -10.0% |
| Runner, noise-fill checkpoint, seed 0 | 3.0 | -7.9% | +3.6% | -8.1% | -5.1% | -8.1% |
| Runner, noise-fill checkpoint, seed 1 | 3.0 | -9.0% | +3.4% | -8.9% | -5.7% | -8.9% |
| Runner, noise-fill checkpoint, seed 2 | 3.0 | -10.7% | +1.2% | -10.9% | -7.8% | -11.0% |

("Same cost" gives one-shot sampling as many times the draws as grouped
sampling runs passes: 8 against 24 in the lab, 4 against 12 in the runner, 16
against 48 in the fifth column.)

- At the same number of draws the gain is 4.4% to 33.4% over the 12 models,
  whatever the number.
- With unlimited draws for both it is 4.2% to 34.0%. The sampler itself is
  better in every model.
- At the same cost and the suite's 16 draws it is 1.0% to 32.1%: at least 2%
  in 10 of 12 models. The exceptions are lab models whose one-shot sampling
  was already good.
- At the same cost and the 4 or 8 draws of these experiments it is between
  -30.3% and +3.6%: at least 2% in 5 of 12 models and worse than one-shot
  sampling in 6. With so few draws the penalty `B / (2n)` is large, and extra
  draws remove it as well as grouping removes the mismatch.
- Direct check on the noise-fill model of seed 3: one-shot sampling with 24
  draws scores 0.2221, and the formula applied to the 8-draw run gives 0.2223.
  Grouped sampling with 8 draws scores 0.2202. The absolute error of the
  per-cell median, which is what the forecaster reads, is 0.3064 for one-shot
  sampling with 8 draws, 0.2977 with 24, and 0.2844 for grouped sampling with
  8: at the same cost the median is still 4.5% better.

Grouping only at the low-noise steps (section 2.3) is cheaper. Lab, noise-fill
models, 8 draws, CRPS with the change against one-shot sampling in brackets;
the number of passes is in the heading:

| Seed | One-shot | All steps (3.0 passes) | Below step 30 (2.2) | Below step 20 (1.8) | Below step 10 (1.4) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.2215 | 0.2115 (-4.5%) | 0.2108 (-4.8%) | 0.2122 (-4.2%) | not run |
| 1 | 0.2876 | 0.2404 (-16.4%) | 0.2407 (-16.3%) | 0.2497 (-13.2%) | 0.2717 (-5.5%) |
| 2 | 0.2236 | 0.2128 (-4.8%) | 0.2115 (-5.4%) | 0.2129 (-4.8%) | not run |
| 3 | 0.2346 | 0.2202 (-6.2%) | 0.2191 (-6.6%) | 0.2199 (-6.3%) | not run |
| 4 | 0.2581 | 0.2295 (-11.1%) | 0.2287 (-11.4%) | 0.2362 (-8.5%) | not run |

- Below step 30: 99% to 112% of the gain of grouping at every step (5 seeds),
  at 2.2 passes. At the same cost and 16 draws: -2.1%, -14.8%, -3.0%, -4.4%,
  -9.7%.
- Below step 20: 76% to 102% of the gain of grouping at every step (5 seeds),
  at 1.8 passes. At the same cost and 16 draws: -2.0%, -11.9%, -2.8%, -4.5%,
  -7.1%.
- Below step 10: 34% of the gain of grouping at every step (1 seed), at 1.4
  passes. At the same cost and 16 draws: -4.6%.
- A zero-fill model needs the grouping at every step, as expected: for seed 3,
  0.4178 in one shot, 0.2802 with three groups at every step and 0.3461 with
  groups below step 20.
- Suite runner, noise-fill checkpoints, all missing cells, 3 seeds: grouping
  below step 30 changes CRPS by -7.9%, -8.6% and -8.9% at the same 4 draws
  (grouping at every step: -7.9%, -9.0% and -10.7%). At the same cost and 16
  draws: -5.6%, -5.7% and -6.5% (grouping at every step: -5.1%, -5.7% and
  -7.8%).
- The divergence of Proposition 5(a) per cell of unit size is 0.064 at step
  30, 0.53 at step 20 and 5.0 at step 10. The gain is kept where the grouping
  starts before that divergence is large.

### 2.6 A larger model and longer training

Whether the gain belongs to small or unfinished models. Lab setup, eight
channels; CRPS of the same checkpoint with one-shot and with grouped sampling
at the same number of draws. "Equal cost" gives one-shot sampling as many
times the draws as the grouped sampler runs passes (section 2.5).

| Model | Seed | Draws | One-shot | Grouped | Change | Median fill | Equal cost, 16 draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small, 6,000 steps, noise fill, groups below step 30 | 1 | 8 | 0.2277 | 0.2151 | -5.5% | -4.4% | -3.8% |
| Full size, noise fill, groups below step 30 | 0 | 8 | 0.2025 | 0.1865 | -7.9% | -7.1% | -6.2% |
| Full size, noise fill, groups below step 30 | 1 | 8 | 0.1916 | 0.1838 | -4.0% | -3.9% | -1.8% |
| Full size, noise fill, groups below step 30 | 2 | 8 | 0.1820 | 0.1756 | -3.5% | -3.6% | -1.2% |
| Full size, noise fill, groups below step 30 | 3 | 8 | 0.2000 | 0.1866 | -6.7% | -5.8% | -5.1% |
| Full size, current inputs, groups at every step | 0 | 4 | 0.2042 | 0.1938 | -5.1% | -5.0% | -2.9% |
| Full size, current inputs, groups at every step | 1 | 4 | 0.2493 | 0.2163 | -13.3% | -13.2% | -11.4% |

("Full size" is the suite's architecture: hidden size 64, four layers, eight
heads, 414,000 parameters against 104,000, trained for 2,000 steps.)

- Longer training. The small model of seed 1 scores 0.2876 in one shot after
  2,000 steps and 0.2277 after 6,000. Grouping below step 30 then lowers CRPS
  by 5.5%, against 16.3% after 2,000 steps. The largest gain in section 2.4
  belonged to a model that was far from converged; about 5% is left once it is
  trained longer. One seed.
- Full size. Grouped sampling lowers CRPS in 6 of 6 models, by 3.5% to 13.3%,
  and the error of the per-cell median by 3.6% to 13.2%. The smallest change
  is above the 2% of the team rule.
- At equal cost and 16 draws the gain is 1.2% to 11.4%, and at least 2% in 4
  of 6 models.
- The noise fill does not help the full-size model consistently. In one shot
  and at 8 draws (formula of section 2.5 for the 4-draw runs), the
  current-input models of seeds 0 and 1 score 0.1907 and 0.2328 and the
  noise-fill models 0.2025 and 0.1916: +6.2% and -17.7%. With grouped sampling
  the difference is +3.2% and -8.7%. The large gains of the noise fill in
  section 2.4 come from models whose zero-fill training came out badly. Where
  it comes out well the fill matters little, as for seed 2 of the runner
  (section 5.6).

### 2.7 A second data set

LSTNet traffic: hourly road occupancy, 17,544 hours
(`scripts/prepare_traffic.py`). The channels are the first eight of the 20
sensors with the largest variance, chosen the way
`scripts/prepare_electricity.py` chooses clients. The mask, the small model
and every setting are those of section 5.1. 3,969 scored cells; the
straight-line fill has absolute error 0.762.

| Model | Seed | One-shot | Grouped | Change | Median fill | Equal cost, 16 draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Noise fill, groups below step 30 | 0 | 0.3215 | 0.3346 | +4.1% | +3.3% | +7.2% |
| Noise fill, groups below step 30 | 1 | 0.3417 | 0.3415 | -0.1% | +0.8% | +2.6% |
| Current inputs, groups at every step | 0 | 0.3203 | 0.3420 | +6.8% | +5.6% | +11.1% |
| Current inputs, groups at every step | 1 | 0.3487 | 0.3449 | -1.1% | -1.4% | +2.1% |

- Grouped sampling does not help on this data set. The change in CRPS is
  +4.1%, -0.1%, +6.8% and -1.1%: no model gains 2%, and 2 lose 4.1% to 6.8%.
  At equal cost and 16 draws the change is +7.2%, +2.6%, +11.1% and +2.1%.
- The noise fill makes no difference either: +0.4% and -2.0% against the
  current inputs in one shot (seeds 0 and 1). The zero-fill models did not
  come out badly here.
- What separates the two data sets is not established. One difference that can
  be read off: the traffic models are less accurate. Their one-shot CRPS is
  42% to 46% of the straight-line error, against 30% to 39% for the noise-fill
  models on electricity. The gain of sections 2.4 to 2.6 is therefore
  established for the electricity benchmark and not as a property of the
  method on any data.

## 3. What "optimal masking" means when the training data are sparse

Ye & Chen assume fully observed training sequences. With sparse training data
two things change: a self-supervised target must be an observed cell, and the
model's conditioning is always a strict subset of the observed cells. The
following statements say what can still be guaranteed.

### 3.1 The real task is visible in the mask

A *task* is a pair `(C, t)`: conditioning cells `C` and a target cell `t`
outside `C`. For an imputer `f` and a loss, write `r_f(C, t)` for the expected
loss on that task under the law of `x`.

- Real risk: `R*(f) = E r_f(O, t)` with `t` uniform over the missing cells. Its
  task distribution `Q*` is known exactly: it is the natural missingness.
- Self-supervised risk under a policy `π` that draws targets `S ⊂ O` from the
  mask alone: `R_π(f) = E r_f(O \ S, t)` with `t` uniform over `S`. Its task
  distribution `Q_π` is also known exactly: simulate the policy on the masks.

**Lemma 1 (a gap is a gap).** If `O` is independent of `x` and `S` is chosen
from `O` without looking at values, then the expected loss of `f` on a
self-supervised target equals `r_f(O \ S, t)`, the same function that defines
the real risk. *Proof.* Given `(O, S)`, `x` still has its marginal law. ∎

**Proposition 2 (importance weighting in mask space).** Let `φ(C, t)` be a
description of the task geometry such that `r_f(C, t)` depends on `(C, t)`
only through `φ` (always true for `φ` = identity). Let `q*` and `q_π` be the
laws of `φ` under `Q*` and `Q_π`. If `q*` is absolutely continuous with respect
to `q_π`, then with `w = q*/q_π`

    R*(f) = E_{Q_π}[ w(φ) · r_f ]        for every imputer f.

The weight `w` depends on the mask distribution only, so it is computed from
the masks by simulation to any accuracy, without values and without a model.
For a loss bounded by `B`, a weighted average over `m` independent held-out
target cells is unbiased for `R*(f)` with variance at most
`B² · d₂(q* ‖ q_π) / m`, where `d₂ = Σ q*² / q_π`. By Chebyshev's inequality
and a union bound, the best of `M` candidate imputers by this score has real
risk within `2B · sqrt(d₂ M / (m δ))` of the best candidate with probability
`1 - δ`. *Proof.* Lemma 1 and a change of measure; the variance bound is
`E_{q_π}[w² r²] ≤ B² E_{q*}[w]`. ∎

Three remarks.

1. `max w` is the distribution-shift coefficient of Ye & Chen's Corollary 1
   restricted to functions of the geometry, and `d₂` is the variance inflation
   of the weighted score. Both are properties of the masks.
2. The condition can fail in two ways. Proposition 1 is the first: a slot is
   never observed. The second is geometric: if observed runs are shorter than
   the gaps (12 against 13 hours here), the middle of a real gap cannot be
   produced by hiding observed cells, because there is no observed stretch
   long enough to carve the gap from. Then the real task is outside the support
   of every policy and the result depends on how the network extrapolates.
3. A self-supervised task always has less conditioning than the real task
   (`O \ S` is a strict subset of `O`), so with `φ` = identity the condition
   never holds. Any use of Proposition 2 therefore rests on a choice of `φ`:
   an assumption about which differences between tasks matter.

`densiffusion.mask_design` implements this with a coarse `φ`: distance to the
nearer and to the farther observed cell in the same channel, whether other
channels are observed at the same time step, and the observed share within 12
steps. `compare` reports `uncovered` (real-task mass no arm produces),
`max_ratio`, `renyi2` and `coverage` (real-task mass reproduced with weights
of at most 10); `fit_mask_design` returns the arm mixture with the largest
coverage and the per-cell weights.

On the 12-on / 13-off electricity benchmark (8 channels, windows of 73 hours):

| Policy | Coverage at weights ≤ 10 | Uncovered | `renyi2` |
| --- | ---: | ---: | ---: |
| even mix of the five family arms | 0.51 | 0.14 | 255 |
| `uniform` alone | 0.24 | 0.45 | 4,725 |
| `historical` alone | 0.73 | 0.15 | 87 |
| largest-coverage mixture (historical 75%, short all-channel runs 20%, grown gaps 5%) | 0.74 | 0.14 | 91 |

The uncovered 14% is almost entirely one geometry, the middle of a 13-hour
block (5-8 hours from both ends, no other channel observed). It is 13.5% of
the real task and no arm produces it. Section 5 tests whether a higher
coverage gives a lower true error.

### 3.2 A proxy for kappa, and why it is not the thing to steer by

With Gaussian data the covariance is identified by pairs: if every pair of
cells is observed together with positive probability, the pairwise-complete
covariance is unbiased, and the conditional covariance of any pattern follows
by plugging in (`lag_covariance`, `conditional_covariance`).

**Proposition 3 (error of the plug-in conditional covariance).** Let
`Σ̂ = Σ + E` on the cells of a task with conditioning block `c` and target
block `t`, `Σ̂_cc` positive definite, `S` and `Ŝ` the true and plug-in
conditional covariances, `B̂ = Σ̂_tc Σ̂_cc⁻¹` and `e = ‖E‖₂`. Then

    Ŝ - e (1 + (‖Σ̂_tt‖ + e) / (λ_min(Σ̂_cc) - e)) I  ⪯  S  ⪯  Ŝ + e (1 + ‖B̂‖²) I

(the left side needs `e < λ_min(Σ̂_cc)`). Every eigenvalue of `S`, and so
`κ(S)`, lies in a band computed from the estimate and `e`.

*Proof.* For a positive definite conditioning block the conditional covariance
is a minimum in the positive semidefinite order:
`S = min_B [I, -B] Σ [I, -B]ᵀ`, attained at `B* = Σ_tc Σ_cc⁻¹`. Evaluating the
quadratic form of `Σ` at `B̂` gives `S ⪯ Ŝ - [I, -B̂] E [I, -B̂]ᵀ`, and that of
`Σ̂` at `B*` gives `Ŝ ⪯ S + [I, -B*] E [I, -B*]ᵀ`. Both error terms are bounded
by `e (1 + ‖B‖²)`, and `‖B*‖² ≤ ‖Σ_tt‖ / λ_min(Σ_cc)` because
`B* Σ_cc B*ᵀ ⪯ Σ_tt`. ∎ `kappa_interval` computes the band;
`tests/test_mask_design.py` checks it on 200 random instances.

So the error of a kappa proxy can be bounded. Whether the bound is useful is a
different matter. `scripts/kappa_proxy_check.py` simulates a Laplace-kernel
series, hides half of it in random blocks and estimates kappa of four patterns
that miss 16 of 96 steps:

| Kernel scale | True kappa (tail block of 16) | Plug-in, 20,000 steps | Plug-in, 200,000 steps | Plug-in, 2,000,000 steps |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 46.2 | 46.0 (43.7-50.9) | 46.9 (45.1-48.2) | 46.3 (45.6-46.7) |
| 16 | 207.2 | 245.0 (221.5-310.2) | 214.3 (202.1-222.8) | 207.9 (205.1-211.3) |
| 128 (the paper's example) | 394.9 | not positive definite | not positive definite | 424.8 (392.6-474.7) |

(Median and 10th-90th percentile over 20 replicates; "not positive definite"
means the plug-in conditional covariance had a non-positive eigenvalue in most
replicates. The paper reports 415.4 for its own tail-block pattern; this
reconstruction gives 394.9, so the pattern or the kernel indexing differs
slightly.) The plug-in estimate is accurate when the series is long compared
with its correlation length: 20,000 steps are enough for scale 4, and scale
128 needs millions. The electricity series has 26,304 steps. The guaranteed
band is `[0, ∞)` in every cell of the table: `κ` is governed by the smallest
eigenvalue of the conditional covariance, the worst-case bound needs
`‖Σ̂ - Σ‖` below that eigenvalue, and that takes roughly
`(‖Σ‖ / λ_min)²` correlation lengths of data (billions of steps for the
scale-128 kernel). The spread over replicates in the table is what a block
bootstrap would estimate; one is not implemented here. Nothing gives a usable
interval for a kernel as smooth as the paper's at the length of this data.

More importantly kappa is not what decides the best mask. It bounds how hard a
pattern is; section 4 shows the quantity that ranks policies is a ratio of
Fisher informations, which is stable to estimate and almost flat.

## 4. The Gaussian model has an exact answer

Take Ye & Chen's model: `x ~ N(0, Σ(θ))`, a block-missing mask independent of
`x`. Consider a learner that maximises the average conditional log-likelihood
of its self-supervised tasks. This is a composite likelihood, and its
behaviour is classical.

**Proposition 4 (risk of a mask policy).** Let `u_π(x, O)` be the gradient of
`E_π[log p_θ(x_S | x_C)]` at the truth (the task average is over the policy's
draws for one window), `H = E[I_{S|C}]` the mean conditional Fisher
information, `J = Var(u_π)`, and `H* = E[I_full - I_O]` the Fisher information
of the real task (missing cells given observed cells). With `N` windows, the
expected excess Kullback-Leibler risk on the real task is

    trace(H* · H⁻¹ J H⁻¹) / (2N) + o(1/N).

(a) For every policy, `H⁻¹ J H⁻¹ ⪰ I_obs⁻¹`, where `I_obs = E[I_O]` is the
Fisher information of the sparse data. No policy can do better than
`trace(H* I_obs⁻¹) / (2N)`.

(b) Equality holds for a *telescoping* policy: the tasks of a window form a
chain `∅ = A_0 ⊂ A_1 ⊂ … ⊂ A_K = O`, with step `k` predicting
`A_k \ A_{k-1}` from `A_{k-1}` and ignoring the remaining observed cells.

(c) A telescoping policy is therefore optimal for every real task at once. In
this model the best mask distribution does not depend on the test pattern.

*Proof.* The formula is the sandwich covariance of an M-estimator and a
second-order expansion of the risk. (a) Differentiating `E_θ[u_π] = 0` gives
`H = Cov(u_π, u)` with `u` the score of the sparse data; the joint covariance
of `(u_π, u)` is positive semidefinite, so `I_obs ⪰ H J⁻¹ H`. (b) By the chain
rule the steps add up to `log p_θ(x_O)`, so the learner is the maximum
likelihood estimator. (c) follows because (b) does not involve `H*`. ∎

Relation to Ye & Chen: with `DS = λ_max(H⁻¹ᐟ² H* H⁻¹ᐟ²)`, the formula is at
most `DS` times the training excess risk, which is their bound "estimation
error times the distribution-shift coefficient" in exact form. The trade-off
of their Remark 1 (easy masks estimate well but transfer badly) does not arise
in this parametric model under a telescoping policy. Whether it arises for a
network depends on its capacity, which their bound tracks through depth.

`scripts/gaussian_mask_efficiency.py` evaluates the formula on 24-step windows.
The telescoping policy reproduces the bound to four digits or better in every
setting. Efficiency is the bound divided by the policy's risk; the values are
Monte Carlo averages over 300 masks (120 for the last row) and moved by at
most 0.003 when the first and the fourth row were repeated with another seed.

| Setting | bernoulli | uniform | gap | historical | mix | even mix | best mixture | gain over even mix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 6 on / 7 off, Laplace scale 8 | 0.888 | 0.954 | 0.906 | 0.980 | 0.972 | 0.960 | historical 100% | 2.0% |
| 6 on / 7 off, Laplace scale 32 | 0.799 | 0.917 | 0.845 | 0.945 | 0.938 | 0.915 | historical 100% | 3.2% |
| 9 on / 4 off, Laplace scale 8 | 0.856 | 0.949 | 0.887 | 0.892 | 0.932 | 0.923 | uniform 61%, gap 39% | 3.1% |
| 9 on / 4 off, Laplace scale 32 | 0.742 | 0.904 | 0.790 | 0.764 | 0.865 | 0.843 | uniform 100% | 6.7% |
| 9 on / 4 off, 24 free lag covariances | 0.993 | 0.997 | 0.975 | 0.994 | 0.996 | 0.996 | uniform 100% | 0.2% |

Reading the table:

- Every arm teaches the same parameters, so the arms differ only in
  efficiency: they sit 0.3 to 26 points below the limit. Even mix is within
  0.4 to 16% of it.
- The best mixture of the menu gains 0.2% to 6.7% of excess risk over even
  mix. The suite's seed-to-seed spread is about 10%. A bandit that found the
  best mixture exactly would not be distinguishable from even mix in 20 seeds.
- The best mixture is a corner (one arm) or close to one, and which arm it is
  depends on the instance: `historical` when gaps are longer than observed
  runs, `uniform` when they are shorter.
- The bound holds for every policy, including masks that are not on the menu.
  In these settings nothing can beat even mix by more than 0.4% to 16%.

The table describes a learner that can represent the truth, and whose
conditionals for different masks all come from one joint law. A CSDI denoiser
has neither property. Nothing in its parametrisation ties the answer it gives
for one conditioning pattern to the answer it gives for another, so it has to
see conditioning patterns like the real one during training. That is the
distribution-shift term of Ye & Chen, and section 3 measures it. Proposition 4
adds the other half: among policies that do cover the real task, re-weighting
changes the amount of information extracted from the data by a few percent.

`telescoping_tasks` builds a chain for real masks by thinning a window with
donor missing patterns (the historical arm applied repeatedly, then one step
that predicts what is left from nothing). `--policy chain` in the lab trains
on one random step per window, weighted so that the steps add up to the
observed-data likelihood. Section 5 reports what it does for the network.

## 5. Experiments on the real network

### 5.1 Setup

`scripts/run_mask_design_lab.py` trains a small CSDI (104,000 parameters:
hidden size 32, two layers, four heads, 50 diffusion steps) on the first
eight of the 20 clients in the suite's electricity file. The mask is the
suite's `mixed` mask with 12 observed and 13 hidden hours (43% observed, no
dead slot). Training uses the first 70% of the series (765 windows of 73
hours), 2,000 Adam steps of batch 16. The score is on the last 15%: the
central day of 54 windows, 5,781 missing cells, eight draws per window. CRPS
and the absolute error of the median are in units of the observed cells; the
straight-line fill has error 0.738. The dense values enter the score and
nothing else. A run takes about a quarter of an hour on one CPU core, and
scoring grouped sampling as well adds about eight minutes.

This is a small model on one data set. It is enough to see effects of tens of
percent and not enough to rank policies that differ by a few percent.
Sections 2.6 and 2.7 add a larger model and a second data set for the
sampler.

### 5.2 Mask policies with the noise fill

With noise fill and one-shot sampling, seed 0 (CRPS; absolute error of the
median in brackets):

| Policy | Seed 0 |
| --- | ---: |
| Even mix of the five family arms | 0.2215 (0.292) |
| Bernoulli 0.5 | 0.2216 (0.286) |
| Historical | 0.2235 (0.295) |
| CSDI uniform | 0.2237 (0.291) |
| Chain (section 4) | 0.2270 (0.299) |
| Largest-coverage mixture (section 3) | 0.2290 (0.302) |

The six policies span 3.4%, even mix has the lowest CRPS, and none beats it by
the 2% of the team rule. Even mix itself gives 0.2215, 0.2876, 0.2236, 0.2346
and 0.2581 over five seeds (standard deviation 0.028, or 11%), so one seed
cannot order policies that are this close. It can say that no policy is far
ahead.

With the current inputs the same comparison looks different: 0.426 for even
mix, 0.267 for historical and 0.279 for uniform on seed 0, while even mix
alone ranges from 0.245 to 0.463 over the five seeds. Differences between
policies measured on the current pipeline are of the size of its own
seed-to-seed spread.

### 5.3 The mask-space design does not help

Section 3 gives a mixture of arms that covers more of the real task, and
per-cell weights that remove the rest of the gap. Neither improved the fill
(seed 0, CRPS):

| Training | Current inputs | Noise fill |
| --- | ---: | ---: |
| Even mix | 0.4261 | 0.2215 |
| Even mix, targets weighted by the density ratio | 0.4125 | not run |
| Largest-coverage mixture | not run | 0.2290 |
| Largest-coverage mixture, weighted | 0.5333 | 0.2732 |

The weights put up to ten times the loss on a few rare geometries, which
shrinks the effective sample. That is the likely cause of the damage; it was
not tested separately. The error by gap position shows why there was nothing
to gain. With noise fill and even mix (seed 0), in the five geometries that
hold 80% of the scored cells, the absolute error is 0.27 one step from the
nearest observed cell of the channel, 0.29 at two steps, 0.30 at three to
four and 0.30 at five to eight. The fifth is the centre of a 13-hour block
(18% of the scored cells), the one geometry no mask can produce: its error is
0.31, about the same as its neighbours. The distribution-shift coefficient of
that geometry is infinite, and the network extrapolates across it without
trouble on this data. A worst-case bound is the wrong guide for choosing the
mixture here.

### 5.4 The chain policy

`--policy chain` trains on the telescoping tasks of section 4. For every
training window it draws three missing patterns from other training windows,
shifts each in time by a random offset and hides them one after the other.
One step of the resulting chain is drawn at random: the cells removed at that
step are the targets, the cells still visible are the conditioning, and the
cells removed earlier are treated as unavailable. The last step predicts what
is left from nothing. Each example is weighted by the number of steps in its
chain, so that the expected loss is the sum over the steps. An example has
about 97 targets and 51 conditioning cells on average (even mix: 127 and
120), and 39% of the examples have no conditioning cell at all.

Noise fill, CRPS, with one-shot sampling and with the grouped sampling of
section 2.3:

| Seed | Even mix | Chain | Change | Even mix + grouped | Chain + grouped | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.2215 | 0.2270 | +2.5% | 0.2115 | 0.2210 | +4.5% |
| 1 | 0.2876 | 0.2680 | -6.8% | 0.2404 | 0.2443 | +1.6% |
| 2 | 0.2236 | 0.2239 | +0.1% | 0.2128 | 0.2256 | +6.0% |
| Mean | 0.2442 | 0.2396 | -1.9% | 0.2215 | 0.2303 | +4.0% |

With one-shot sampling the policy that is optimal in the Gaussian model is
level with even mix: better in one seed, worse in one and equal in one, with a
mean difference far inside the seed-to-seed spread. With grouped sampling it
is worse in all three seeds, because grouped sampling helps the chain models
less (-2.6%, -8.8%, +0.8%) than the even-mix models (-4.5%, -16.4%,
-4.8%). A possible reason, not tested: a chain example has less than half
the conditioning of an even-mix example, and grouped sampling conditions on
every observed cell. The chain does not meet the team rule in either column
and there is no reason to prefer it over even mix.

Its tasks are very different from those of even mix (four examples in ten
are unconditional) and with one-shot sampling the fill is the same. That is
the flatness Proposition 4 describes: policies that each extract most of the
information in the sparse data end up close together, and the choice among
them is not where the error comes from.

### 5.5 What a score without dense data can see

The validation loss and the loss-based rewards (`probe_loss`,
`probe_progress`) are denoising losses computed with the inputs training
uses. For the seven models whose weights were kept, next to two scores that
use the sampler's inputs (validation split; the first column is the test
score and needs the dense series, the other four do not, except where noted):

| Model | True CRPS (test) | Held-out loss, training inputs | Same loss, sampler inputs, step 40 | Loss on truly missing cells, step 40 (dense) | Sampled score on held-out observed cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| Even mix, current inputs, seed 3 | 0.4178 | 0.2720 | 0.0071 | 0.0070 | 0.4686 |
| Even mix, current inputs, seed 4 | 0.4629 | 0.2735 | 0.0058 | 0.0062 | 0.4556 |
| Even mix, noise fill, seed 3 | 0.2346 | 0.2723 | 0.0032 | 0.0030 | 0.2324 |
| Even mix, noise fill, seed 4 | 0.2581 | 0.2754 | 0.0027 | 0.0026 | 0.2447 |
| Chain, noise fill, seed 0 | 0.2270 | 0.2800 | 0.0044 | 0.0038 | 0.2531 |
| Chain, noise fill, seed 1 | 0.2680 | 0.2815 | 0.0036 | 0.0031 | 0.2724 |
| Chain, noise fill, seed 2 | 0.2239 | 0.2837 | 0.0033 | 0.0029 | 0.2476 |

- The held-out loss with training inputs is the same for the four even-mix
  models. A reward built on it cannot see a factor of two in the true error.
  Over the 23 lab models trained on the drifting-block benchmark its rank
  correlation with the true CRPS is -0.13 (+0.10 with the density-ratio
  weights of section 3).
- The same loss computed with the inputs the sampler will show (scaled noise
  at the natural gaps, `ssl_sampler` in the lab output) separates the two
  fills at the high-noise steps, and it is close to the loss on the truly
  missing cells, which needs the dense series.
- The sampled score (`--ssl-sampled`: hide observed cells of the validation
  windows, sample them together with the natural gaps, score the hidden
  observed cells) is 0.46 to 0.47 for the two models with the mismatch and
  0.23 to 0.27 for the five without it. It sees the factor of two.
- None of the scores orders the five models without the mismatch (rank
  correlation of the sampled score with the true CRPS: +0.68 over all seven,
  +0.20 over those five). Their true scores differ by up to 20%, mostly
  between seeds. The scores are also not neutral between policies: the chain
  models have a higher held-out loss and a higher sampled score than the
  even-mix models at a similar true error, because the held-out tasks are
  drawn the way even mix draws them.

So the mismatch of section 2 can be seen without the dense series, but not by
a loss evaluated the way training evaluates it. A reward or a model-selection
score should be computed by sampling, as the test is. The `ssl_impute_loss`
reward and the suite's `ssl_*_csdi_crps` already are. A dense-free score can
find a large fault. It cannot rank mask policies that differ by a few percent,
and it favours the policy whose tasks it was built from.

### 5.6 The suite runner

The same comparison in `scripts/run_csdi_chronos2_bandit.py`, with its own
training loop, its own sampler and its own scores (`--mask-strategy even_mix
--impute-only`). The model and the data are cut to what a CPU can train: the
first eight channels, the 13-hour block, hidden size 32, two layers, 42 epochs
(2,016 steps), four draws. `base_*` scores the missing cells against the
dense series (`test` is the last 15% of the series, `all` the whole of it).
`ssl_test` scores held-out observed cells and needs no dense data. The median
fill is the per-cell median of the four draws, scored on all missing cells.
CRPS or absolute error, change against the current pipeline in brackets:

| Seed | Score | Straight line | Current | Current + grouped | Noise fill | Noise fill + grouped |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `base_test_csdi_crps` | 0.7516 | 0.2896 | 0.2616 (-9.7%) | 0.2691 (-7.1%) | 0.2537 (-12.4%) |
| 0 | `base_all_csdi_crps` | 0.7435 | 0.2726 | 0.2345 (-14.0%) | 0.2456 (-9.9%) | 0.2261 (-17.1%) |
| 0 | median fill, absolute error | 0.7435 | 0.3456 | 0.2972 (-14.0%) | 0.3119 (-9.7%) | 0.2868 (-17.0%) |
| 0 | `ssl_test_csdi_crps` | 0.5105 | 0.3221 | 0.2790 (-13.4%) | 0.2563 (-20.4%) | 0.2529 (-21.5%) |
| 1 | `base_test_csdi_crps` | 0.7718 | 0.4232 | 0.2885 (-31.8%) | 0.2758 (-34.8%) | 0.2516 (-40.5%) |
| 1 | `base_all_csdi_crps` | 0.7504 | 0.3890 | 0.2701 (-30.6%) | 0.2508 (-35.5%) | 0.2281 (-41.4%) |
| 1 | median fill, absolute error | 0.7504 | 0.4825 | 0.3394 (-29.6%) | 0.3176 (-34.2%) | 0.2883 (-40.3%) |
| 1 | `ssl_test_csdi_crps` | 0.4974 | 0.3762 | 0.2801 (-25.5%) | 0.2569 (-31.7%) | 0.2595 (-31.0%) |
| 2 | `base_test_csdi_crps` | 0.7600 | 0.2655 | 0.2431 (-8.4%) | 0.2760 (+4.0%) | 0.2468 (-7.0%) |
| 2 | `base_all_csdi_crps` | 0.7649 | 0.2378 | 0.2150 (-9.6%) | 0.2503 (+5.3%) | 0.2235 (-6.0%) |
| 2 | median fill, absolute error | 0.7649 | 0.3022 | 0.2728 (-9.7%) | 0.3152 (+4.3%) | 0.2811 (-7.0%) |
| 2 | `ssl_test_csdi_crps` | 0.4813 | 0.2482 | 0.2315 (-6.7%) | 0.2376 (-4.3%) | 0.2276 (-8.3%) |

"Current + grouped" loads the checkpoint of the "Current" column and changes
nothing but `--sampling-groups 3`; "Noise fill + grouped" does the same with
the noise-fill checkpoint.

- **Grouped sampling on the current checkpoints.** `base_test_csdi_crps` falls
  in all three seeds, by 8.4% to 31.8%; `base_all_csdi_crps` by 9.6% to 30.6%.
  Nothing was retrained, so the comparison within a seed has no training
  noise. The smallest change is 8.4%, against the 2% of the team rule. This is
  at the same number of draws; section 2.5 has the comparison at the same
  sampling cost.
- **The median fill**, which is the series Chronos-2 reads, has 9.7% to 29.6%
  less absolute error. The gain is in the centre of the draws and not only in
  their spread.
- **Without dense data.** On the current checkpoints `ssl_test_csdi_crps`
  falls by 6.7% to 25.5%, so there the change can be seen from the sparse
  series alone. On the noise-fill checkpoints it changes by -1.3%, +1.0% and
  -4.2% while the true score changes by -5.7%, -8.8% and -10.6%: the
  dense-free score sees the large effect and much less of the smaller one, as
  in section 5.5.
- **Calibration.** A calibrated sampler puts the true value inside the range
  of its four draws at 60% of the cells. One-shot sampling on the current
  checkpoints does so at 49%, 48% and 53% of the missing cells, grouped
  sampling at 53%, 54% and 55%. The grouped draws are narrower and closer to
  calibrated, so the gain is not bought with overconfidence.
- **By position in the gap.** The error of the median fill falls by about the
  same share at every distance from the nearest observed cell of the channel.
  At 1, 2, 3 to 4 and 5 to 7 steps: -14%, -14%, -14% and -15% for the current
  checkpoint of seed 0; -29%, -30%, -31% and -31% for the current checkpoint
  of seed 1; -10%, -9%, -9% and -11% for the current checkpoint of seed 2; and
  between -8% and -12% at every distance for the 3 noise-fill checkpoints. The
  change acts on the whole gap, as the removal of an input mismatch would, and
  not on its centre alone.
- **Noise fill** (retrained): `base_test_csdi_crps` is lower than the current
  pipeline's in 2 of 3 seeds (-7.1%, -34.8%, +4.0%).
- **Grouped sampling on the noise-fill checkpoints:** lower in 3 of 3 seeds
  (-5.7%, -8.8%, -10.6%). Both changes together against the current pipeline:
  -12.4%, -40.5%, -7.0%.
- **Grouping only below step 30** (`--sampling-group-below 30`, 2.2 passes) on
  the noise-fill checkpoints: `base_test_csdi_crps` 0.2522, 0.2530 and 0.2479,
  against 0.2691, 0.2758 and 0.2760 in one shot and 0.2537, 0.2516 and 0.2468
  with the grouping at every step. That is 110%, 94% and 96% of the gain.
- The model here is the suite's architecture at a fraction of its size, and
  the forecast step was not run. The same paired check on the full-size
  checkpoints needs no training.

### 5.7 Limits

- Two data sets, eight channels each, and the gain appears on one of them
  (section 2.7). Most runs use a 104,000-parameter model and 2,000 training
  steps; a few use the suite's architecture at full size and one trains
  three times as long (section 2.6). The suite's own runs have 20 channels
  and 200 epochs, and the sizes of the effects will differ there. The check
  is a paired run of the suite with `--sampling-groups 3` (no retraining
  needed) and with `--unavailable-fill noise`.
- Five paired lab seeds for the noise fill and for grouped sampling, three
  for the chain, one for the other mask policies; three runner seeds for the
  current checkpoints and three for the noise-fill ones. A difference of a
  few percent between mask policies is not resolved.
- The forecast metric was not run: this environment has no GPU and no
  Chronos-2 weights. Whether a better fill gives a better forecast is open.
- Grouped sampling costs three passes for a draw, or 2.2 when it groups only
  below step 30 (noise-fill models). Section 2.5 compares it with spending
  that compute on more draws: with few draws and a model that was already
  good, the extra draws are worth as much.
- Grouped sampling draws the groups independently given the observed values.
  Scores per cell and the per-cell median do not see that. A use of single
  draws as whole series would.
- Proposition 5(b) assumes a network that answers the split queries exactly
  and can tell fill from noised values. The experiments show that the split
  queries are answered better than the one-shot query. They do not show that
  they are answered exactly, and they do not say why the zero-fill models
  stay behind the noise-fill models under grouped sampling.
- The numbers for the current benchmark in section 1.2 come from the small
  model. The shares of unlearnable cells are properties of the mask and do
  not depend on any model.
- Proposition 4 is exact for Gaussian data and a learner that can represent
  the truth. For a network it explains why weights matter little; it does not
  rule out that a mask outside the menu helps.

## 6. What has been tried before, for reference

Not repeated here: fixed families (Bernoulli, CSDI uniform, gap, historical,
CSDI mix, PriSTI point / block / hybrid, the test pattern itself); even mixes
of 5, 11 and 21 arms; discounted Thompson sampling with informed, flat and
empirical priors; Gaussian-process Thompson sampling over the rate; EXP3 with
a learning-progress reward; population-based training of the mixture; replay
of a bandit schedule; rewards from probe loss, probe progress, gradient
alignment, a seasonal-naive or Chronos-2 forecast, the DR I-Score and a
sparse-input self-supervised probe; a dense-region training subset; training
a second round on the model's own imputations (`bootstrap_csdi.py`, images).

New here: the positivity audit and Proposition 1; Proposition 5 and grouped
sampling, with the variant that groups only at the low-noise steps; the exact
Gaussian comparison of policies, its lower bound and the chain policy that
attains it; the mask-space density ratios with the mixture and weights
derived from them; the kappa proxy with its error band. Not new: the noise
fill, which is what the original CSDI code does.

Closest work found in a short search (not a literature review): "Incomplete
Data, Complete Dynamics: A Diffusion Approach"
([arXiv:2509.20098](https://arxiv.org/abs/2509.20098)) also trains a
diffusion model on incomplete data with a context/query split of the observed
entries, and also points out that the mask at sampling time is not
distributed like the context mask in training. As far as the paper was read
here, its remedy is to average the network's predictions over several random
subsets of the observed entries at each denoising step, so every pass hides
some observed entries, and its bound keeps an information-gap term. Grouped
sampling splits the missing entries instead and keeps every observed entry in
every pass, which is why Proposition 5(b) has no such term. Two rounds of
queries (splitting or block-wise sampling of the missing entries, Gibbs-style
sweeps over blocks, the difference between training and sampling inputs)
found no paper that splits the missing entries this way; that is not proof
that none exists.

## 7. Reproducing

Statements and their checks:

    uv run pytest tests/test_mask_design.py tests/test_grouped_sampling.py
    uv run python scripts/gaussian_mask_efficiency.py --kernel laplace
    uv run python scripts/gaussian_mask_efficiency.py --kernel toeplitz --run 9 --gap 4 --masks 120
    uv run python scripts/kappa_proxy_check.py --scale 16

The audit and the mask-space report, without training (`--block-length 12`
is the current benchmark, the default 13 is the drifting block):

    uv run python scripts/run_mask_design_lab.py --data data/electricity.npz \
        --n-channels 20 --block-length 12 --design-only

The second data set of section 2.7 (pass it to the lab with `--data`):

    uv run python scripts/prepare_traffic.py --output data/traffic.npz

One lab run (about a quarter of an hour on one core; add
`--groups 3 --group-mode runs` to score grouped sampling as well, with
`--group-below 30` to group only at the low-noise steps, and `--policy chain`
for the chain policy):

    uv run python scripts/run_mask_design_lab.py --data data/electricity.npz \
        --policy even_mix --fill noise --seed 0 --out outputs/lab/even_mix_noise_s0.json

The suite runner with the fixes. Both switches are off by default, and
`--impute-only` stops after the fill scores (no Chronos-2 needed):

    uv run python scripts/run_csdi_chronos2_bandit.py --preset electricity_mixed \
        --mask-strategy even_mix --block-length 13 --observe-length 12 \
        --unavailable-fill noise --output outputs/even_mix_noise
    uv run python scripts/run_csdi_chronos2_bandit.py --preset electricity_mixed \
        --mask-strategy even_mix --block-length 13 --observe-length 12 \
        --sampling-groups 3 --allow-stale-checkpoint --output outputs/even_mix_grouped

`--sampling-groups` and `--sampling-group-below` are not part of the
checkpoint fingerprint, so they can be tried on an existing checkpoint: copy
`csdi.pt` and `csdi.pt.meta.json` into a fresh `--output` (the forecast path
reuses a cached `imputed.npz`) and run with the arguments the checkpoint was
trained with. A checkpoint trained before this change needs
`--allow-stale-checkpoint`, because the code hash and the argument list
changed. For a noise-fill checkpoint, `--sampling-groups 3
--sampling-group-below 30` is the cheaper variant (the index refers to the
checkpoint's own number of diffusion steps; 30 of 50 here).
