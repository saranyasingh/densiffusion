"""Shared definition of the bandit-vs-even-mix forecast suite (no Modal imports).

The suite is 2 arms x 6 seeds = 12 jobs, all on the ``electricity_mixed`` preset
(dense electricity + artificial mixed block / channel-gap missingness):

- ``bandit_forecast``: discounted-Thompson bandit over the mask-family menu whose
  reward is the *forecast-only* loss (``--reward-mode forecast_loss``: Chronos-2
  forecast gain from adding the current CSDI imputations to the sparse context;
  no SSL / probe-loss term), taken as a delta (``--reward-transform delta``):
  how much the coach's forecast error dropped over the burst that mask family
  was trained on, so arm credit is not confounded with training progress. Flat
  empirical prior and reward-scaled Thompson noise. The coach is zero-shot
  Chronos-2, like the final judge (``--probe-finetune auto``), and scores 10
  validation start points x all 20 channels, each context the median of 4 CSDI
  draws from that week alone, graded only on recorded future hours. See
  ``BANDIT_FLAGS``.
- ``csdi_even_mix``: no bandit. Every training window draws one arm of the same
  menu uniformly at random (``--mask-strategy even_mix``). The only control:
  the question is whether the bandit's choices beat picking at random from
  the same menu.

Each job trains CSDI, imputes the series, backtests zero-shot Chronos-2, and
writes ``results.json``. Headline metrics, compared per seed (lower is better):

- **base CRPS**: CSDI CRPS on the base-missing cells vs dense ground truth
  (``imputation.base_all_csdi_crps``, normalized units),
- **forecast MASE**: Chronos-2 MASE from the CSDI-imputed context
  (``forecast.zeroshot_csdi.mase``; scale-free, so high-load channels do not
  dominate),
- **forecast MAE**: the same in original units (``forecast.zeroshot_csdi.mae``).

Each forecast context is filled from its own week only
(``forecast_protocol.fill == "week_only"``); results from before that fix
filled contexts using the future and are refused.

Win rule (the team's): an arm wins only if it is at least 2% better in every
paired seed; at least 2% worse in every seed is a loss; anything else a tie.

For a given seed both arms see the same data, mask and train/val/test split, so
the comparison is paired by seed.

Used by ``modal_forecast_suite.py`` (execution) and
``analyze_forecast_suite.py`` (statistics and figures).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

PRESET = "electricity_mixed"
DATA = "data/electricity.npz"
RUNNER = "scripts/run_csdi_chronos2_bandit.py"
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)

# Treatment first, control second: paired differences are treatment - control.
TREATMENT = "bandit_forecast"
CONTROL = "csdi_even_mix"

# Bandit settings for the suite (see docs/forecast_suite.md, "Bandit settings").
BANDIT_POLICY_FLAGS: tuple[str, ...] = (
    "--prior-mode",
    "flat",
    "--auto-noise",
    "--reward-transform",
    "delta",
    "--burst-batches",
    "100",
)
BANDIT_FLAGS: tuple[str, ...] = (
    *BANDIT_POLICY_FLAGS,
    "--forecast-probe-origins",
    "10",
    "--forecast-probe-channels",
    "20",
    "--forecast-probe-draws",
    "4",
)

# Fixed bandit (arm ``bandit_level``): the suite settings above, except that
# warmup rewards stay out of the pooled noise and prior, and the reward is the
# score against a causal trend. The discount is kept at the runner default so
# the two fixes are tested alone; change it here (e.g. 0.99) once the
# fixed-family check is in.
FIXED_BANDIT_DISCOUNT = 0.95
FIXED_BANDIT_FLAGS: tuple[str, ...] = (
    "--prior-mode",
    "flat",
    "--auto-noise",
    "--pool-after-warmup",
    "--reward-transform",
    "level",
    "--trend-window",
    "8",
    "--discount",
    str(FIXED_BANDIT_DISCOUNT),
    "--burst-batches",
    "100",
    "--forecast-probe-origins",
    "10",
    "--forecast-probe-channels",
    "20",
    "--forecast-probe-draws",
    "4",
)

# Probe logging for non-bandit arms: score the bandit's own Chronos probe (same
# origins, channels and draws as BANDIT_FLAGS) every burst, recording only, so
# fixed-family and even-mix runs show what the bandit's reward would have seen.
PROBE_LOG_EVERY = 100
PROBE_LOG_FLAGS: tuple[str, ...] = (
    "--probe-log-every",
    str(PROBE_LOG_EVERY),
    "--forecast-probe-origins",
    "10",
    "--forecast-probe-channels",
    "20",
    "--forecast-probe-draws",
    "4",
)

# The team's win rule: at least this much better in every paired seed.
WIN_MARGIN = 0.02


@dataclass(frozen=True)
class Arm:
    name: str
    label: str
    flags: tuple[str, ...]
    # Keys of results["args"] that must match, so a mislabeled run is caught.
    expect: tuple[tuple[str, object], ...]


ARMS: dict[str, Arm] = {
    TREATMENT: Arm(
        name=TREATMENT,
        label="Bandit (forecast-only reward)",
        flags=(
            "--mask-strategy",
            "bandit",
            "--reward-mode",
            "forecast_loss",
            *BANDIT_FLAGS,
        ),
        expect=(
            ("mask_strategy", "bandit"),
            ("reward_mode", "forecast_loss"),
            ("prior_mode", "flat"),
            ("reward_transform", "delta"),
        ),
    ),
    CONTROL: Arm(
        name=CONTROL,
        label="CSDI even-mix (no bandit)",
        flags=("--mask-strategy", "even_mix"),
        expect=(("mask_strategy", "even_mix"), ("menu_families", None)),
    ),
}

# Fixed-family check (not part of the default suite): CSDI trained on one family
# of the same menu, with the same arm settings. If no family beats even mix by
# the team rule, a bandit choosing among them has nothing to find.
FAMILIES: tuple[str, ...] = ("bernoulli", "uniform", "gap", "historical", "mix")
FAMILY_ARMS: dict[str, Arm] = {
    f"family_{family}": Arm(
        name=f"family_{family}",
        label=f"CSDI, {family} family only",
        flags=(
            "--mask-strategy",
            "even_mix",
            "--menu-families",
            family,
            *PROBE_LOG_FLAGS,
        ),
        expect=(
            ("mask_strategy", "even_mix"),
            ("menu_families", [family]),
            ("probe_log_every", PROBE_LOG_EVERY),
        ),
    )
    for family in FAMILIES
}
# Even mix with the same probe logging, as the baseline curve for the family
# arms. ``csdi_even_mix`` itself stays unlogged so it can replicate earlier runs.
CHECK_ARMS: dict[str, Arm] = {}
CHECK_ARMS["csdi_even_mix_probed"] = Arm(
    name="csdi_even_mix_probed",
    label="CSDI even-mix, probe logged",
    flags=("--mask-strategy", "even_mix", *PROBE_LOG_FLAGS),
    expect=(
        ("mask_strategy", "even_mix"),
        ("menu_families", None),
        ("probe_log_every", PROBE_LOG_EVERY),
    ),
)

# I-Score pilot (not part of the default suite): the same bandit, rewarded by
# the drop in DR I-Score loss of its fills of the recorded validation series
# over each burst (no oracle, no hidden recorded cells).
REWARD_ARMS: dict[str, Arm] = {
    "bandit_iscore": Arm(
        name="bandit_iscore",
        label="Bandit (I-Score reward)",
        flags=(
            "--mask-strategy",
            "bandit",
            "--reward-mode",
            "iscore_loss",
            *BANDIT_POLICY_FLAGS,
        ),
        expect=(
            ("mask_strategy", "bandit"),
            ("reward_mode", "iscore_loss"),
            ("prior_mode", "flat"),
            ("reward_transform", "delta"),
        ),
    ),
    # The forecast bandit with the two reward fixes (docs/forecast_suite.md,
    # "Fixed bandit"): warmup rewards kept out of the pooled noise and prior,
    # and each burst credited against a trend through earlier bursts instead
    # of the previous burst. Same probe and bursts as bandit_forecast.
    "bandit_level": Arm(
        name="bandit_level",
        label="Bandit (trend-adjusted reward, warmup kept out of noise)",
        flags=(
            "--mask-strategy",
            "bandit",
            "--reward-mode",
            "forecast_loss",
            *FIXED_BANDIT_FLAGS,
        ),
        expect=(
            ("mask_strategy", "bandit"),
            ("reward_mode", "forecast_loss"),
            ("prior_mode", "flat"),
            ("reward_transform", "level"),
            ("pool_after_warmup", True),
            ("discount", FIXED_BANDIT_DISCOUNT),
        ),
    ),
}

# Curriculum test (docs/forecast_suite.md, "Curriculum test"). Every arm here
# reseeds torch just before building CSDI, so all of them start from the same
# weights for a given seed; earlier arms did not, because building the Chronos
# probe draws from the global generator first (probed and unprobed even mix
# with seed 0 differed by 12% in base CRPS for that reason alone).
RESEED_FLAGS: tuple[str, ...] = ("--reseed-before-model",)
# Fixed curriculum: random-shape families first, structured ones after. In the
# fixed-family check (seeds 0-2) bernoulli/uniform led the probe early and
# historical/mix led from ~70% of training on; switching at half is my pick.
CURRICULUM_EARLY: tuple[str, ...] = ("bernoulli", "uniform")
CURRICULUM_LATE: tuple[str, ...] = ("historical", "mix")
CURRICULUM_SWITCH = 0.5
# Adaptive bandit: the fixed bandit's reward, a shorter memory so early
# verdicts fade (0.8 per burst: weight 0.33 after 5 bursts), and more forced
# exploration, so families that pay off late are still tried late.
ADAPTIVE_BANDIT_DISCOUNT = 0.8
ADAPTIVE_BANDIT_FLOOR = 0.2
_DISCOUNT_AT = FIXED_BANDIT_FLAGS.index("--discount")
ADAPTIVE_BANDIT_FLAGS: tuple[str, ...] = (
    *FIXED_BANDIT_FLAGS[:_DISCOUNT_AT],
    "--discount",
    str(ADAPTIVE_BANDIT_DISCOUNT),
    *FIXED_BANDIT_FLAGS[_DISCOUNT_AT + 2 :],
    "--floor",
    str(ADAPTIVE_BANDIT_FLOOR),
)


def _reseed_family(family: str) -> Arm:
    return Arm(
        name=f"family_{family}_reseed",
        label=f"CSDI, {family} family only (reseeded)",
        flags=(
            "--mask-strategy",
            "even_mix",
            "--menu-families",
            family,
            *PROBE_LOG_FLAGS,
            *RESEED_FLAGS,
        ),
        expect=(
            ("mask_strategy", "even_mix"),
            ("menu_families", [family]),
            ("reseed_before_model", True),
        ),
    )


CURRICULUM_ARMS: dict[str, Arm] = {
    # The control for this test: even mix, probe logged, reseeded.
    "csdi_even_mix_reseed": Arm(
        name="csdi_even_mix_reseed",
        label="CSDI even-mix (reseeded, probe logged)",
        flags=("--mask-strategy", "even_mix", *PROBE_LOG_FLAGS, *RESEED_FLAGS),
        expect=(
            ("mask_strategy", "even_mix"),
            ("menu_families", None),
            ("curriculum_late_families", None),
            ("reseed_before_model", True),
        ),
    ),
    # Same, without the probe: must match csdi_even_mix_reseed exactly for a
    # seed, which checks the reseed fix (run it as one --extra job).
    "csdi_even_mix_reseed_unprobed": Arm(
        name="csdi_even_mix_reseed_unprobed",
        label="CSDI even-mix (reseeded, no probe)",
        flags=("--mask-strategy", "even_mix", *RESEED_FLAGS),
        expect=(
            ("mask_strategy", "even_mix"),
            ("probe_log_every", 0),
            ("reseed_before_model", True),
        ),
    ),
    "family_historical_reseed": _reseed_family("historical"),
    "family_mix_reseed": _reseed_family("mix"),
    "csdi_curriculum": Arm(
        name="csdi_curriculum",
        label="CSDI curriculum (bernoulli/uniform, then historical/mix)",
        flags=(
            "--mask-strategy",
            "even_mix",
            "--menu-families",
            *CURRICULUM_EARLY,
            "--curriculum-late-families",
            *CURRICULUM_LATE,
            "--curriculum-switch",
            str(CURRICULUM_SWITCH),
            *PROBE_LOG_FLAGS,
            *RESEED_FLAGS,
        ),
        expect=(
            ("mask_strategy", "even_mix"),
            ("menu_families", list(CURRICULUM_EARLY)),
            ("curriculum_late_families", list(CURRICULUM_LATE)),
            ("curriculum_switch", CURRICULUM_SWITCH),
            ("reseed_before_model", True),
        ),
    ),
    "bandit_adaptive": Arm(
        name="bandit_adaptive",
        label="Bandit (trend-adjusted reward, short memory, more exploration)",
        flags=(
            "--mask-strategy",
            "bandit",
            "--reward-mode",
            "forecast_loss",
            *ADAPTIVE_BANDIT_FLAGS,
            *RESEED_FLAGS,
        ),
        expect=(
            ("mask_strategy", "bandit"),
            ("reward_mode", "forecast_loss"),
            ("reward_transform", "level"),
            ("pool_after_warmup", True),
            ("discount", ADAPTIVE_BANDIT_DISCOUNT),
            ("floor", ADAPTIVE_BANDIT_FLOOR),
            ("reseed_before_model", True),
        ),
    ),
}
# Every arm a job or results folder may name.
ALL_ARMS: dict[str, Arm] = {
    **ARMS,
    **FAMILY_ARMS,
    **CHECK_ARMS,
    **REWARD_ARMS,
    **CURRICULUM_ARMS,
}


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    unit: str


# Headline metrics, lower is better for all.
HEADLINE = (
    Metric("base_crps", "Base CRPS", "normalized units"),
    Metric("forecast_mase", "Forecast MASE", "scale-free"),
    Metric("forecast_mae", "Forecast MAE", "original units"),
)
METRIC_BY_KEY = {m.key: m for m in HEADLINE}


@dataclass(frozen=True)
class Job:
    arm: str
    seed: int

    @property
    def run_id(self) -> str:
        return f"{self.arm}_seed{self.seed}"

    def argv(
        self,
        output: str | Path,
        *,
        device: str = "cuda",
        data: str = DATA,
        quick: bool = False,
    ) -> list[str]:
        """CLI args for ``scripts/run_csdi_chronos2_bandit.py``."""
        argv = [
            "--preset",
            PRESET,
            "--data",
            data,
            "--output",
            str(output),
            "--device",
            device,
            "--seed",
            str(self.seed),
            *ALL_ARMS[self.arm].flags,
        ]
        if quick:
            argv.append("--quick")
        return argv


def build_jobs(
    seeds: tuple[int, ...] | list[int] = SEEDS,
    arms: tuple[str, ...] | list[str] | None = None,
    extra: tuple[Job, ...] | list[Job] = (),
) -> list[Job]:
    """Seed-major job list so both arms of a seed are scheduled together.

    ``extra`` jobs (e.g. one control seed rerun as a check) go first, and are
    not repeated if the arm x seed grid also contains them.
    """
    arms = list(ARMS) if arms is None else list(arms)
    unknown = [a for a in arms if a not in ALL_ARMS]
    if unknown:
        raise ValueError(f"unknown arms {unknown}; choose from {sorted(ALL_ARMS)}")
    seeds = [int(s) for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds in {seeds}")
    jobs = list(dict.fromkeys(extra))
    return jobs + [
        job
        for job in (Job(arm, seed) for seed in seeds for arm in arms)
        if job not in jobs
    ]


def parse_seeds(text: str) -> list[int]:
    """``"0,1,4"`` or ``"0-5"`` (inclusive) or a mix, e.g. ``"0-2,5"``."""
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ValueError(f"no seeds in {text!r}")
    return seeds


def parse_run_id(name: str) -> tuple[str, int]:
    match = re.fullmatch(r"(?P<arm>.+)_seed(?P<seed>\d+)", name)
    if match is None or match["arm"] not in ALL_ARMS:
        raise ValueError(f"not a suite run directory: {name!r}")
    return match["arm"], int(match["seed"])


def parse_job_ids(text: str) -> list[Job]:
    """``"csdi_even_mix_seed0,family_gap_seed2"`` -> jobs."""
    jobs = [
        Job(*parse_run_id(part.strip())) for part in text.split(",") if part.strip()
    ]
    if not jobs:
        raise ValueError(f"no jobs in {text!r}")
    return jobs


def extract_metrics(results: dict) -> dict[str, float]:
    """Pull headline and reference metrics out of a runner ``results.json``.

    ``base_crps`` / ``forecast_mae`` are required; everything else is optional
    context (reference forecasters, SSL CRPS, runtime) and omitted when absent.
    Results whose forecast contexts were not filled week-only are refused:
    those fills used values from after each start point. So are week-only
    fills whose windows were not on the training grid (the first v2 pilot).
    """
    # NOTE: ``imputation.csdi_crps`` is deliberately not used. The full-pipeline
    # runner scores it against the zero-filled series, not dense ground truth;
    # ``base_all_csdi_crps`` (added by ``add_base_crps``) is the real base CRPS.
    try:
        metrics = {
            "base_crps": float(results["imputation"]["base_all_csdi_crps"]),
            "forecast_mae": float(results["forecast"]["zeroshot_csdi"]["mae"]),
        }
    except KeyError as exc:
        raise KeyError(
            f"results.json is missing {exc}; was the run impute-only, on a "
            "natural-missing dataset, or produced before add_base_crps existed "
            "(only the zero-truth `imputation.csdi_crps`)?"
        ) from exc
    protocol = results.get("forecast_protocol", {})
    fill = protocol.get("fill")
    if fill != "week_only":
        raise ValueError(
            f"forecast contexts were filled with fill={fill!r}, not 'week_only'; "
            "runs from before the look-ahead fix used the future and are not "
            "comparable"
        )
    if not protocol.get("window_grid"):
        raise ValueError(
            "forecast contexts were filled with windows off the training clock "
            "grid (no forecast_protocol.window_grid): CSDI reads the time of day "
            "from window position, so those fills are not comparable"
        )

    imputation = results.get("imputation", {})
    forecast = results.get("forecast", {})

    def mae(name: str):
        return forecast.get(name, {}).get("mae")

    optional = {
        "base_crps_test": imputation.get("base_test_csdi_crps"),
        "linear_crps": imputation.get("base_all_linear_crps"),
        "ssl_crps": imputation.get("ssl_crps"),
        "forecast_mase": forecast.get("zeroshot_csdi", {}).get("mase"),
        "forecast_wql": forecast.get("zeroshot_csdi", {}).get("wql"),
        "sparse_mae": mae("zeroshot_sparse"),
        "linear_mae": mae("zeroshot_linear"),
        "peek_mae": mae("zeroshot_csdi_peek"),
        "linear_peek_mae": mae("zeroshot_linear_peek"),
        "oracle_mae": mae("dense_oracle"),
        "seasonal_naive_mae": mae("seasonal_naive"),
        "last_value_mae": mae("last_value"),
        "oracle_seasonal_naive_mae": mae("oracle_seasonal_naive"),
        "oracle_last_value_mae": mae("oracle_last_value"),
        "observed_fraction": results.get("observed_fraction"),
        "n_origins": results.get("n_origins"),
        "elapsed_sec": results.get("elapsed_sec"),
    }
    metrics.update({k: float(v) for k, v in optional.items() if v is not None})
    if "sparse_mae" in metrics:
        sparse = metrics["sparse_mae"]
        metrics["gain_vs_sparse_pct"] = (
            (metrics["forecast_mae"] - sparse) / sparse * 100
        )
    return metrics


def validate_run(arm: str, seed: int, results: dict) -> None:
    """Raise if ``results`` was not produced by the config this arm promises."""
    args = results.get("args", {})
    if int(args.get("seed", seed)) != seed:
        raise ValueError(f"{arm}_seed{seed}: results were run with seed {args['seed']}")
    if args.get("preset", PRESET) != PRESET:
        raise ValueError(f"{arm}_seed{seed}: preset is {args['preset']!r}")
    for key, want in ALL_ARMS[arm].expect:
        if args.get(key) != want:
            raise ValueError(
                f"{arm}_seed{seed}: args.{key}={args.get(key)!r}, expected {want!r}"
            )


@dataclass
class Run:
    arm: str
    seed: int
    path: Path
    metrics: dict[str, float]
    history: list[dict]
    # One row per forecast start point (``results["forecast_per_origin"]``).
    per_origin: list[dict] = field(default_factory=list)

    @property
    def run_id(self) -> str:
        return f"{self.arm}_seed{self.seed}"


def load_runs(root: str | Path, *, validate: bool = True) -> list[Run]:
    """Load every ``<root>/<arm>_seed<k>/results.json`` that exists."""
    root = Path(root)
    runs: list[Run] = []
    for results_path in sorted(root.glob("*_seed*/results.json")):
        try:
            arm, seed = parse_run_id(results_path.parent.name)
        except ValueError:
            continue
        results = json.loads(results_path.read_text())
        if validate:
            validate_run(arm, seed, results)
        runs.append(
            Run(
                arm=arm,
                seed=seed,
                path=results_path,
                metrics=extract_metrics(results),
                history=list(results.get("ssl_masks", {}).get("history") or []),
                per_origin=list(results.get("forecast_per_origin") or []),
            )
        )
    runs.sort(key=lambda r: (r.seed, list(ALL_ARMS).index(r.arm)))
    return runs
