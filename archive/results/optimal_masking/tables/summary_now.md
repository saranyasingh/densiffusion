## Summary

**What is proposed: grouped sampling (section 2.3).** It fills the missing
cells in three groups and shows the network the other missing cells the way
training showed natural gaps. Nothing is retrained. The mechanism is known
from multi-view image generation (CAT3D, which also uses the name; section
6). Its use for an imputer trained on sparse data, the reason for it
(Proposition 5) and the test for it (section 2.8) are what this note adds. On
the electricity benchmark with CSDI, with the same checkpoint and the same
number of draws, against sampling all missing cells at once:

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

**Where it does next to nothing (section 2.7).** On a second data set,
LSTNet traffic, four small models were scored over the whole series. Grouped
sampling changes CRPS by -0.6% ± 1.2, -0.5% ± 1.3, +0.3% ± 1.3 and -3.3% ±
1.3 at the same number of draws, and at equal cost none of the four is ahead
of one-shot sampling. The noise fill makes no difference there either. The
gain is established for the electricity benchmark and not as a general
property of the method. Why the two data sets differ is not established.
Section 2.9 has one measurement on it: the traffic models read the other
missing cells too, but the sampler's own state there does not hurt them.

**Other architectures (section 2.9).** On the same electricity setup, grouped
sampling lowers CRPS for PriSTI in 6 of 6 models, by 8.5% to 23.6%, and for
SSSD in 4 of 4, by 10.7% to 17.4%. It does nothing for TimeAutoDiff: six
models between -3.6% and +2.1%, none two standard errors from zero. A
measurement says why. TimeAutoDiff's fill of a cell does not depend on what
the other missing cells hold: at most 1.1% of a change there reaches it, so
the two samplers are the same computation for it. CSDI, PriSTI and SSSD do
read those cells, and their fills get worse the more wrong the content there
is. In one-shot sampling that content is the sampler's own output: shown a
noised draw of its own at those cells, CSDI loses 84% to 104% of what it loses
in one shot. The check of section 2.8 is right for 5 of the 6 models it was
run on: it keeps one-shot sampling for TimeAutoDiff and passes over one real
gain.

**How to choose without dense data (section 2.8).** Hide some observed cells
in gaps shaped like the real ones, fill them with both samplers from the same
checkpoint, and compare the scores on the hidden cells. No dense value is
read. The comparison is exact for a thinned copy of the task and has a
standard error (Proposition 6). The suite already computes the score, as
`ssl_all_csdi_crps`. On electricity it falls by 5% to 33% with grouped
sampling in 9 of 9 checkpoint comparisons, each time by more than four
standard errors, where the true score falls by 8% to 31%. On traffic it does
not move for the three models whose true score does not move (-0.4% ± 1.3,
+1.1% ± 1.2, -0.4% ± 1.2), and it reads -2.5% ± 1.3 for the fourth. Two
conditions matter. The hidden cells have to be drawn from the gap pattern:
drawn from the training mix they gave the wrong sign for 2 of 7 models. And
the check needs the whole series: on the validation split alone its error is
2.5 to 5.3 points.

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

1. Choose the sampler per data set with the check of section 2.8: run the
   imputation from one checkpoint with `--sampling-groups 1` and with
   `--sampling-groups 3`, and use grouped sampling if it lowers
   `ssl_all_csdi_crps` by more than two standard errors
   (`scripts/compare_samplers.py` prints the change and its error from the
   two runs). No retraining is needed. On the electricity benchmark that is
   grouped sampling. On traffic the lab's version of the check keeps one-shot
   sampling for all four models. The check errs towards the cheaper sampler:
   among the other architectures of section 2.9 it passes over a gain that
   is real. A change that is negative and short of two standard errors
   leaves the question open.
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
