# SSSD on the grouped-sampling suite: results (2026-12-08)

All 18 runs are done: 6 data sets × seeds 0, 1, 2. They ran on Modal at commit `ae5348a` with a clean tree, CPU only, one container (4 cores) per seed. Every seed's settings id matches section 7 of `docs/grouped_suite.md`. No seed failed, and the logs have no NaNs or errors.

## CRPS change against one-shot (the even-mix baseline)

Negative means better than one-shot. ± is the standard error over windows. Re-paired has exactly the same CRPS as grouped, because re-pairing only reorders the grouped values within each cell. So one column covers both.

| Data set | Settings id | Seed 0 | Seed 1 | Seed 2 | Mean | ≥2% better in every seed? |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| electricity_mixed | `c553d9d9bc21` | −6.22 ± 3.75 | −10.12 ± 2.35 | −25.01 ± 2.56 | −13.8 | **Yes** |
| electricity | `38150ae12d54` | −5.89 ± 2.03 | −2.17 ± 1.66 | −2.11 ± 2.53 | −3.4 | **Yes, barely** |
| traffic | `267b22b1d746` | −2.62 ± 2.24 | −6.46 ± 2.61 | −0.17 ± 2.06 | −3.1 | No (seed 2) |
| physionet | `e6d0de858d0e` | −1.97 ± 0.41 | −1.28 ± 0.42 | −1.55 ± 0.42 | −1.6 | No (every seed under 2%) |
| aqi36 | `b8d74bd01b25` | −5.02 ± 1.04 | −3.21 ± 0.96 | −4.12 ± 1.16 | −4.1 | **Yes** |
| beijing_air | `902fc819302c` | −5.31 ± 2.04 | −4.86 ± 2.53 | −0.12 ± 2.68 | −3.4 | No (seed 2) |

Unrounded values the rule turns on:
- physionet seed 0 is −1.9728%. `summary.md` prints it as −2.0% because it rounds to one decimal, but it does not pass.
- electricity seeds 1 and 2 are −2.1702% and −2.1128%. They pass by about 0.1 point, well inside one standard error.

**How much to trust a single seed.** Each window gets only 4 draws, so a single seed is noisy.
- Per-seed standard errors are 1 to 4 points on the 8 to 12 channel sets. That is as large as the effects near the 2% bar.
- Physionet has 599 test windows, so its standard error is 0.4. Its 1.3 to 2.0% gain is real but small.
- The one-shot baseline also moves a lot between seeds. On electricity_mixed, one-shot CRPS is 0.110, 0.114 and 0.192. Seed 2's one-shot model is weak, and that is what produces the −25%.

Grouped wins by the team rule on 3 of 6 data sets: electricity_mixed, electricity (barely) and aqi36. It is better on average everywhere (−1.6% to −13.8%). Traffic and beijing_air fail on one seed. Physionet is better in every seed but by less than 2%.

## Which sampler to report (the doc's coherence rule)

The rule: report re-paired when grouped's coherence gap is above one-shot's by more than 2 standard errors.
- **Report re-paired for physionet** (every seed, 6.6 to 12.7 SE), **aqi36** (every seed) and **beijing_air** (seeds 1 and 2, on the pairs drawn in different groups). **Electricity** trips it in one seed only (seed 1, 2.4 SE, every-pair table).
- **Report grouped for electricity_mixed and traffic.**
- The CRPS verdicts above do not change, since re-paired CRPS equals grouped CRPS.

What re-pairing does to coherence, on the pairs drawn in different groups:
- **physionet:** it removes grouped's loss entirely (re-paired minus one-shot is about 0).
- **aqi36:** it removes only part of it (3.4 to 5.6 points remain).
- **beijing_air:** it overshoots. The draws then move together more than the truth does (re-paired minus one-shot is −29, −13 and −10 points).

## Time and cost

- **Wall time:** 49 minutes for the 18 seeds (22:39 to 23:29), at most 4 containers at once. The smoke test took another 2.6 minutes.
- **Per seed:** 5 to 8 minutes of training and 1 to 6 minutes of scoring. Physionet scoring takes 5 to 6 minutes because it has 599 windows. Each app took 7 to 17 minutes, including queueing.
- **Cost (Modal billing, Densiffusion environment, re-checked at 00:10 after both billing hours had closed):** $1.37 in total. That is CPU $0.62, memory $0.75 and network egress under $0.01. Of it, $1.35 is the 18 seeds and $0.015 the smoke test.
  - Memory is more than half the bill. The wrapper reserves 32 GiB per container, and Modal bills the reservation.
- **My estimate before the run was too high** (3 to 4 h, about $5). Over only 20 steps, start-up time dominated the smoke test, so training looked about 5× slower per step than it is (0.21 s against 0.04 s).

## Data, runs and licences

- **Results:** `outputs/grouped_suite/<dataset>/sssd/`, with `summary.md`, `summary.json`, and `seed<k>.json`, `.log` and `.run.json` for each seed. Every score, per sampler and per metric, is in `sssd_all_metrics.md` next to this file.
- **Models and draws** (`seed<k>.pt`, `seed<k>_draws.npz`) are not in git. They are on the Modal volume `densiffusion-grouped-suite`, under `outputs/<dataset>/sssd/`, next to the six prepared data files under `data/`.
- **Licences:**
  - PhysioNet 2012: ODC-By 1.0.
  - UCI Beijing, UCI electricity, and UCI PEMS-SF (the source of the GluonTS traffic file): CC BY 4.0.
  - AQI-36: Microsoft's ST-MVL release has no licence, only "released for research purposes". The professor approved it for Modal.
- **No FASRC was used.** Everything ran on Modal, CPU only.
