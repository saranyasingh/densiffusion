"""Shared definition of the bandit-vs-even-mix forecast suite (no Modal imports).

The suite is 3 arms x 6 seeds = 18 jobs, all on the ``electricity_mixed`` preset
(dense electricity + artificial mixed block / channel-gap missingness):

- ``bandit_forecast``: discounted-Thompson bandit over the mask-family menu whose
  reward is the *forecast-only* loss (``--reward-mode forecast_loss``: Chronos-2
  forecast gain from adding the current CSDI imputations to the sparse context;
  no SSL / probe-loss term). Flat empirical prior, reward-scaled Thompson noise,
  and a delta reward (change in gain over each burst) so arm credit is not
  confounded with training progress. See ``BANDIT_FLAGS``.
- ``csdi_even_mix``: no bandit. Every training window draws one arm of the same
  menu uniformly at random (``--mask-strategy even_mix``). Primary control.
- ``csdi_uniform``: plain CSDI masking (``--mask-strategy uniform``), the
  standard reference. Shows whether either curriculum beats ordinary CSDI.

Each job trains CSDI, imputes the series, backtests zero-shot Chronos-2, and
writes ``results.json``. Headline metrics, compared per seed (lower is better):

- **base CRPS**: CSDI CRPS on the base-missing cells vs dense ground truth
  (``imputation.base_all_csdi_crps``, normalized units),
- **forecast MASE**: Chronos-2 MASE from the CSDI-imputed context
  (``forecast.zeroshot_csdi.mase``; scale-free, so high-load channels do not
  dominate),
- **forecast MAE**: the same in original units (``forecast.zeroshot_csdi.mae``).

For a given seed both arms see the same data, mask and train/val/test split, so
the comparison is paired by seed.

Used by ``modal_forecast_suite.py`` (execution) and
``analyze_forecast_suite.py`` (statistics and figures).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

PRESET = "electricity_mixed"
DATA = "data/electricity.npz"
RUNNER = "scripts/run_csdi_chronos2_bandit.py"
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)

# Treatment first, control second: paired differences are treatment - control.
TREATMENT = "bandit_forecast"
CONTROL = "csdi_even_mix"
# Secondary comparison: standard CSDI masking.
REFERENCE = "csdi_uniform"

# Bandit settings for the suite (see docs/forecast_suite.md, "Bandit settings").
BANDIT_FLAGS: tuple[str, ...] = (
    "--prior-mode",
    "flat",
    "--auto-noise",
    "--reward-transform",
    "delta",
    "--burst-batches",
    "100",
    "--forecast-probe-origins",
    "10",
    "--forecast-probe-channels",
    "20",
    "--forecast-probe-draws",
    "4",
)


@dataclass(frozen=True)
class Arm:
    name: str
    label: str
    flags: tuple[str, ...]
    # Keys of results["args"] that must match, so a mislabeled run is caught.
    expect: tuple[tuple[str, str], ...]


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
        expect=(("mask_strategy", "even_mix"),),
    ),
    REFERENCE: Arm(
        name=REFERENCE,
        label="CSDI uniform (standard)",
        flags=("--mask-strategy", "uniform"),
        expect=(("mask_strategy", "uniform"),),
    ),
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
            *ARMS[self.arm].flags,
        ]
        if quick:
            argv.append("--quick")
        return argv


def build_jobs(
    seeds: tuple[int, ...] | list[int] = SEEDS,
    arms: tuple[str, ...] | list[str] | None = None,
) -> list[Job]:
    """Seed-major job list so both arms of a seed are scheduled together."""
    arms = list(ARMS) if arms is None else list(arms)
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise ValueError(f"unknown arms {unknown}; choose from {sorted(ARMS)}")
    seeds = [int(s) for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds in {seeds}")
    return [Job(arm, seed) for seed in seeds for arm in arms]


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
    if match is None or match["arm"] not in ARMS:
        raise ValueError(f"not a suite run directory: {name!r}")
    return match["arm"], int(match["seed"])


def extract_metrics(results: dict) -> dict[str, float]:
    """Pull headline and reference metrics out of a runner ``results.json``.

    ``base_crps`` / ``forecast_mae`` are required; everything else is optional
    context (reference forecasters, SSL CRPS, runtime) and omitted when absent.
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

    imputation = results.get("imputation", {})
    forecast = results.get("forecast", {})
    optional = {
        "base_crps_test": imputation.get("base_test_csdi_crps"),
        "linear_crps": imputation.get("base_all_linear_crps"),
        "ssl_crps": imputation.get("ssl_crps"),
        "forecast_mase": forecast.get("zeroshot_csdi", {}).get("mase"),
        "forecast_wql": forecast.get("zeroshot_csdi", {}).get("wql"),
        "sparse_mae": forecast.get("zeroshot_sparse", {}).get("mae"),
        "linear_mae": forecast.get("zeroshot_linear", {}).get("mae"),
        "oracle_mae": forecast.get("dense_oracle", {}).get("mae"),
        "seasonal_naive_mae": forecast.get("seasonal_naive", {}).get("mae"),
        "observed_fraction": results.get("observed_fraction"),
        "n_origins": results.get("n_origins"),
        "elapsed_sec": results.get("elapsed_sec"),
    }
    metrics.update({k: float(v) for k, v in optional.items() if v is not None})
    return metrics


def validate_run(arm: str, seed: int, results: dict) -> None:
    """Raise if ``results`` was not produced by the config this arm promises."""
    args = results.get("args", {})
    if int(args.get("seed", seed)) != seed:
        raise ValueError(f"{arm}_seed{seed}: results were run with seed {args['seed']}")
    if args.get("preset", PRESET) != PRESET:
        raise ValueError(f"{arm}_seed{seed}: preset is {args['preset']!r}")
    for key, want in ARMS[arm].expect:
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
            )
        )
    runs.sort(key=lambda r: (r.seed, list(ARMS).index(r.arm)))
    return runs
