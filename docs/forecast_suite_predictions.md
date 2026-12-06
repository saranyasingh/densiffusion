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
