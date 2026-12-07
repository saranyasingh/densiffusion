# Forecast suite v2: predictions, written before any run (2026-12-06 13:35 EST)

Nothing below has been run yet. The design and the fixes are in
[forecast_suite.md](forecast_suite.md) (section "What changed in v2").

## Questions

1. **Bandit vs even mix.** Does a CSDI trained with the forecast-rewarded bandit
   give better test forecasts than a CSDI trained on an even mix of the same five
   mask families?
2. **Do fills help at all?** Once the test no longer peeks at the future, do CSDI
   fills give better Chronos-2 forecasts than the gappy week itself?
3. **How big was the peek?** How much better did the filled contexts look when
   the whole series was filled at once (v1) than when each week is filled on its
   own (v2)?

## Rule

A **win** needs at least 2% lower error in **every** seed (the team rule), on the
v2 forecast MAE (`forecast.zeroshot_csdi.mae`). The paired statistics in the
report are kept as a second view.

## Predictions

1. **Bandit vs even mix: tie.** No every-seed win on forecast MAE or on fill CRPS.
   In our dense-history runs the training mask moved forecasts by about 1%,
   smaller than the seed-to-seed spread, and no learned mask schedule beat an
   even mix.
2. **Fills barely help without the peek.** CSDI's gain over the gappy week
   (`zeroshot_sparse.mae - zeroshot_csdi.mae`) is within 2% of the gappy-week
   error in most seeds. The straight-line fill is no better than CSDI.
3. **The peek was helping the fills.** In every seed the v1-style (whole-series)
   CSDI context forecasts better than the v2 (week-only) CSDI context.
4. **The 4x gap is mostly real.** Most of the distance between the gappy week and
   the complete week comes from start points whose last 24 hours are mostly
   unrecorded (the per-origin table will show it).
5. **The reward can't separate the families.** In the bandit's history, the
   average reward per family differs by less than its own noise, so the bandit's
   choices stay close to even after warm-up.

## How to read the result

- A bandit win in every seed would be the first learned mask schedule in this
  project to beat an even mix, and the first sign that forecast-based rewards
  can steer an imputer.
- A tie together with prediction 5 means the reward is too noisy to steer
  anything, not that forecast rewards can never work.
- If prediction 3 fails (no peek effect), the v1 numbers were not inflated and
  the 4x gap needs another explanation.

## Outcome (full run, 2026-12-06 evening)

Six seeds on L4, commit `fdbadb9`. Details:
[forecast_suite_results.md](forecast_suite_results.md).

| Prediction | Outcome | Right? |
|---|---|---|
| 1. Bandit vs even mix: tie | Tie on base CRPS, MASE and MAE. The bandit was better in 3 to 4 of 6 seeds, by about 6% on average (95% interval includes zero). | Yes |
| 2. Fills barely help; the straight line is no better than CSDI | CSDI fills made forecasts worse than the gappy week on average (+2.8% bandit, +9.5% even mix). The straight line helped in every seed (−8.8% on average) and beat both CSDI fills. | No: fills hurt, and the straight line is clearly better |
| 3. The peek was helping the fills | The whole-series (peek) CSDI fill was within 1.1% of the week-only one in every seed. | No |
| 4. The 4x gap comes from poorly recorded last days | The gappy-to-complete gap is about 4.5x in every coverage bin (0–25% to 50–75% of the last day recorded). | No |
| 5. The reward can't separate the families; picks stay near even | Kruskal-Wallis p = 0.77 over 288 rounds; final pick probabilities about 20% per family. Part of the reason is the bandit's inflated noise (warm-up rewards in `--auto-noise`). | Yes |

Following the reading guide above: a tie with prediction 5 means the reward is
too noisy to steer anything. Prediction 3 failed, so the v1 numbers were not
inflated by the peek, and the 4x gap needs another explanation. It is not
driven by recent coverage.
