# Forecast suite v2: results (2026-12-06, 20 seeds added 2026-12-07)

The bandit (forecast delta reward) against CSDI even mix, 6 paired seeds on
`electricity_mixed`, scored with zero-shot Chronos-2 on 158 test weeks. Design
and fixes: [forecast_suite.md](forecast_suite.md). Predictions written before
the run: [forecast_suite_predictions.md](forecast_suite_predictions.md).

**Update (2026-12-07):** 14 more seeds were run with the same code and
settings. With 20 seeds the result is still a tie, and the bandit's average
edge shrank. See [20 seeds](#update-20-seeds-2026-12-07). The sections after it
are the original 6-seed write-up.

- **Code:** commit `fdbadb9` (clean tree), Modal L4, `--run-name forecast_suite_v2_l4`.
- **Raw results:** [`densiffusion_results/forecast_suite_v2_l4/`](../densiffusion_results/forecast_suite_v2_l4/)
  (one folder per job, plus `analysis/` with the full report and figures).
- **Time and cost:** bandit about 54 min and even mix about 43 min per job;
  about $10 for the 12 jobs. The smoke test and two pilots added about $3.
- **Repeatability:** seed 0 reproduced the second pilot to the last digit for
  both arms, so the seed-to-seed swings come from the seed, not GPU noise.

## Update: 20 seeds (2026-12-07)

Seeds 6 to 19 were added to check whether the bandit's average edge holds up.
They ran at the same commit as seeds 0 to 5 (`fdbadb9`, clean tree), on Modal
L4 with the same settings, so all 20 seeds are pooled. Only the seed differs.

- **Code:** commit `fdbadb9`, `--run-name forecast_suite_v2_seeds6_19_l4_samecode --seeds 6-19`.
- **Raw results:** [`densiffusion_results/forecast_suite_v2_seeds6_19_l4_samecode/`](../densiffusion_results/forecast_suite_v2_seeds6_19_l4_samecode/)
  (one folder per job). The report and figures over all 20 seeds are in its
  [`analysis_20_seeds/`](../densiffusion_results/forecast_suite_v2_seeds6_19_l4_samecode/analysis_20_seeds/report.md) folder.
- **Time and cost:** about 6 hours on 4 GPUs, about $24 for the 28 jobs
  (bandit about 53 min and even mix about 42 min per job, as before).
- **Interruptions:** Modal preempted the bandit jobs for seeds 9 and 19 after
  their training had finished. Each restart loaded the saved final weights and
  redid only the scoring, with the same fixed seeds, so the numbers match an
  uninterrupted run. Their `results.json` files have no bandit history, so the
  bandit-choice numbers below use 18 seeds. Their `training.log` files still
  record every pick and reward.

### Answer

**Still a tie.** The 95% interval includes zero on every metric, and the
bandit's edge shrank as seeds were added: seeds 0 to 5 averaged −6.0% (base
CRPS) and −5.6% (MAE); seeds 6 to 19 averaged −2.0% and −0.5%.

| Metric | Mean change | 95% t-interval | Bandit better in | Paired t-test p / sign-flip p | Team rule |
|---|---|---|---|---|---|
| Base CRPS | −3.2% | −8.1% to +1.8% | 12 of 20 | 0.20 / 0.15 | tie |
| Forecast MASE | −2.0% | −7.0% to +2.9% | 11 of 20 | 0.40 / 0.33 | tie |
| Forecast MAE | −2.0% | −7.0% to +2.9% | 11 of 20 | 0.40 / 0.31 | tie |

Per-seed change, bandit vs even mix (negative favors the bandit; MASE changes
equal the MAE changes):

| Seed | Base CRPS | Forecast MAE |
|---|---|---|
| 0 | +4.5% | +7.6% |
| 1 | −14.6% | −13.7% |
| 2 | −14.5% | −9.1% |
| 3 | +1.3% | −2.9% |
| 4 | +4.3% | +5.5% |
| 5 | −16.8% | −21.2% |
| 6 | +7.4% | +8.5% |
| 7 | −2.3% | +4.1% |
| 8 | +8.5% | +12.5% |
| 9 | −2.1% | −1.7% |
| 10 | −12.6% | −13.2% |
| 11 | −12.6% | −10.7% |
| 12 | −3.0% | −3.1% |
| 13 | +15.0% | +17.2% |
| 14 | −22.9% | −18.7% |
| 15 | −13.0% | −8.2% |
| 16 | +6.9% | +4.1% |
| 17 | −7.0% | −6.6% |
| 18 | +11.2% | +8.9% |
| 19 | −0.8% | +0.1% |

### What changed from the 6-seed answer

- **The edge is smaller and not proven.** The interval rules out the bandit
  being more than about 2 to 3% worse than even mix. It does not rule out a
  real edge of up to about 7 to 8%. With the seed-to-seed spread seen here (sd
  about 10.6%), narrowing the interval to ±2% would take about 110 seed pairs
  in total, about 90 more than now (about $150 on L4).
- **The bandit is no steadier.** Over 20 seeds its base CRPS varies as much as
  even mix's (sd 0.088 vs 0.091; range 0.95 to 1.25 vs 1.01 to 1.34).
- **The bandit still did not learn a schedule.** Its reward cannot tell the
  mask families apart (Kruskal-Wallis p = 0.86 over 864 rounds, 18 seeds). It
  spent 21%, 21%, 21%, 17% and 21% of its bursts on bernoulli, uniform, gap,
  historical and mix. Any edge does not come from its choices.
- **The fill results hold.** Against forecasting from the gappy week, the
  straight-line fill helps in all 20 seeds (mean −9.5%; seed 18 is −1.95%, just
  short of the 2% bar). The CSDI fills hurt on average (bandit +5.9%, even mix
  +8.6%) and help in only 4 and 3 of 20 seeds. The straight line beats the
  CSDI fill in 18 of 20 seeds (bandit) and 20 of 20 (even mix).
- **The look-ahead stays small** for CSDI: at most 1.5% in any seed.

## Answer in four lines (first 6 seeds)

1. **Bandit vs even mix is a tie by the team rule** on base CRPS, MASE and MAE.
   The bandit is about 6% better on average, but it flips direction between
   seeds, and the 95% interval includes zero.
2. **The bandit did not learn a schedule.** Its reward cannot tell the mask
   families apart (Kruskal-Wallis p = 0.77 over 288 rounds), and its final pick
   probabilities are about 20% per family. Its noise setting also kept it close
   to random (see [The bandit's choices](#the-bandits-choices)).
3. **A straight-line fill gives the best forecasts**, in 5 of 6 seeds. On
   average both CSDI fills forecast worse than leaving the gaps empty.
4. **The old look-ahead was small for CSDI** (at most 1.1% in any seed). The
   large "peek" gap in the first pilot was the window clock bug, not look-ahead.

## Team rule

At least 2% better in every paired seed is a win; at least 2% worse in every
seed is a loss; anything else is a tie. Negative means the bandit is better.

| Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Verdict |
|---|---|---|---|---|---|---|---|
| Base CRPS | +4.5% | −14.6% | −14.5% | +1.3% | +4.3% | −16.8% | tie |
| Forecast MASE | +7.6% | −13.7% | −9.1% | −2.9% | +5.5% | −21.2% | tie |
| Forecast MAE | +7.6% | −13.7% | −9.1% | −2.9% | +5.5% | −21.2% | tie |

## Per-seed values

Base CRPS (normalized units, lower is better):

| | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Mean |
|---|---|---|---|---|---|---|---|
| Bandit | 1.060 | 1.062 | 1.097 | 1.109 | 1.127 | **0.945** | 1.067 |
| Even mix | **1.014** | 1.243 | 1.283 | 1.095 | 1.080 | 1.136 | 1.142 |
| Straight line | 1.029 | **1.037** | **1.033** | **1.037** | **1.033** | 1.040 | 1.035 |

Forecast MAE (original units, lower is better):

| | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Mean |
|---|---|---|---|---|---|---|---|
| CSDI fill, bandit | 7,383 | 7,100 | 7,570 | 7,375 | 7,946 | **6,232** | 7,268 |
| CSDI fill, even mix | 6,861 | 8,229 | 8,327 | 7,593 | 7,531 | 7,906 | 7,741 |
| Straight-line fill | **6,108** | **6,713** | **6,344** | **6,473** | **6,617** | 6,443 | 6,450 |
| Gappy week, no fill | 7,114 | 7,014 | 7,014 | 7,084 | 7,130 | 7,063 | 7,070 |
| Complete week (oracle) | 1,544 | 1,544 | 1,544 | 1,544 | 1,544 | 1,544 | 1,544 |

The bandit is steadier than even mix: its CRPS ranges from 0.95 to 1.13,
while even mix ranges from 1.01 to 1.28. Even mix is worse than the straight
line in 5 of 6 seeds. This pattern was noticed after looking at the results,
so treat it as a lead, not a finding.

## How sure are we?

Per-seed change, bandit vs even mix (negative favors the bandit):

| | Base CRPS | Forecast MAE |
|---|---|---|
| Mean change | −6.0% | −5.6% |
| Spread across seeds (sd) | 10.3% | 11.2% |
| 95% t-interval | −16.8% to +4.9% | −17.4% to +6.1% |
| Paired t-test p / sign-flip p | 0.22 / 0.25 | 0.27 / 0.28 |
| Bandit better in | 3 of 6 seeds | 4 of 6 seeds |

**Probabilities, with a flat prior (an upper bound):** an 86–89% chance that
the bandit is better on average, and about a 10–12% chance it would pass the
team rule in a fresh 6-seed run. The seed-to-seed spread (about 11%) is
larger than the effect (about 6%), so even a real edge would rarely be 2%
better in every seed.

The 86–89% is generous to the bandit, for three reasons:

- **The flat prior ignores earlier results.** Every earlier learned schedule
  (SSSD, CSDI, PriSTI, several bandits, a 21-mask menu) tied or lost to even
  mix. With a prior that the effect is probably within ±2–3%, the chance of
  "better at all" drops to about 70–80%. The chance of "better by at least 2%"
  drops to about 25–50%.
- **The bandit's choices cannot be the cause.** Its picks were close to
  random, so any edge comes from training in 100-step bursts, from the mix
  proportions it happened to use, or from noise.
- **The average rests on a few seeds.** It is driven by even mix's bad seeds
  (1, 2 and 5), not by a steady shift, so six seeds give a shaky average.

**To settle the average:** if the true effect were about −6% with this spread,
about 20 to 30 seeds would narrow the interval to about ±4 to 5% (14 to 24 more
seed pairs, about $25 to $40 on L4).

## Do fills help the forecast?

Each fill against forecasting from the gappy week (negative means the fill
helps):

| Fill | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Mean |
|---|---|---|---|---|---|---|---|
| Straight line | −14.1% | −4.3% | −9.5% | −8.6% | −7.2% | −8.8% | **−8.8%** |
| CSDI, bandit | +3.8% | +1.2% | +7.9% | +4.1% | +11.5% | −11.8% | +2.8% |
| CSDI, even mix | −3.5% | +17.3% | +18.7% | +7.2% | +5.6% | +11.9% | +9.5% |

Only the straight line helps in every seed (at least 4% in each, so it passes
the team rule). CSDI's fills are more accurate than the straight line (fill
error 0.77 vs 0.98 on 12 test weeks, with the pilot's even-mix model), yet they
give worse forecasts. Better fills do not
turn into better Chronos-2 forecasts here.

The gap to the complete week is about the same at every level of recent
coverage. Forecasts from the gappy week are about 4.5 times worse than from the
complete week, whether 0–25% or 50–75% of the last day was recorded. So the gap
is not mainly about poorly recorded last days.

## How big was the look-ahead?

Whole-series fill (v1, sees hours after the start point) against the week-only
fill (v2). Negative means the look-ahead fill looked better.

| Fill | Seeds 0–5 | Verdict |
|---|---|---|
| CSDI, bandit | +0.1, +0.8, +0.2, +1.1, −0.0, +0.2% | tie |
| CSDI, even mix | +0.7, +0.3, +0.3, +0.5, +0.3, +0.3% | tie |
| Straight line | +3.7, +3.1, +3.9, +2.2, +1.0, +4.0% | tie (look-ahead slightly worse) |

The look-ahead fix was still right to make, but it did not change CSDI's
numbers. In the first pilot the whole-series fill looked about 43% better than
the week-only one. That gap was the window clock bug (see
[forecast_suite.md](forecast_suite.md), "Week-only fills were off the clock").

## The bandit's choices

Share of post-warm-up bursts per family, and the chance the bandit would pick
each family at the end of training (its final Thompson posterior, rebuilt from
the logged rewards; the rebuild picks the same best arm as the log in 6 of 6
seeds):

| | bernoulli | uniform | gap | historical | mix |
|---|---|---|---|---|---|
| Share of bursts (mean of 6 seeds) | 23% | 21% | 22% | 15% | 19% |
| Final pick probability (mean) | 18% | 20% | 20% | 22% | 19% |
| Final pick probability (range) | 17–20% | 18–24% | 19–22% | 20–27% | 18–23% |

**Why it stayed near 20%.** `--auto-noise` and the flat empirical prior pool
*all* rewards, warm-up included. The first warm-up reward measures the drop
from an untrained model and is 0.3 to 4.7, while later rewards are about
±0.02. Even after discounting, it sets the Thompson noise at 0.09 to 0.33
(sd), 10 to 20 times the real per-burst reward spread (0.01 to 0.02). It also
lifts every arm's prior mean to +0.01 to +0.02, against a real mean of about
0.0005. With that much noise, no reward difference could move the picks.

Leaving warm-up rewards out of the pooled statistics would fix this, but it
would probably not rescue the bandit: the rewards themselves do not separate
the families (p = 0.77), so a sharper bandit would commit to whichever family
got lucky. The final posterior ranked gap best in 5 of 6 seeds (about 1% by
pure chance), which may be a weak signal; the reward test does not support it.

## What to try next

- **Bursty even mix (about $5).** Even mix, but switching family at random
  every 100 steps, like the bandit. If it matches the bandit, the bandit's
  small edge and steadiness come from burst training, not from its choices.
- **Bandit noise fix.** Pool only post-warm-up rewards for `--auto-noise` and
  the empirical prior, with a test. Worth doing before any further bandit run.
- **More seeds:** done, see [20 seeds](#update-20-seeds-2026-12-07). Still a tie.
