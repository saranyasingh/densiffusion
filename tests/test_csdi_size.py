"""The local CSDI-size runner and the block-missing mask."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_csdi_size as runner  # noqa: E402
import run_grouped_suite as suite  # noqa: E402
import run_mask_design_lab as lab  # noqa: E402


def modal_script():
    """scripts/modal_csdi_size.py, imported without Modal installed."""

    class Anything:
        def __getattr__(self, name):
            return Anything()

        def __call__(self, *args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]  # used as a plain decorator
            return Anything()

    stub = types.ModuleType("modal")
    stub.App = stub.Volume = stub.Image = Anything()
    sys.modules.setdefault("modal", stub)
    return importlib.import_module("modal_csdi_size")


def test_arguments_are_the_modal_scripts():
    modal = modal_script()
    for dataset in (*modal.STEPS, "aqi36"):
        for model in runner.MODELS:
            theirs = modal.job_arguments(dataset, model, runner.DRAWS, False, suite)
            assert runner.job_arguments(dataset, model, "cuda") == theirs
            assert runner.folder(dataset, model) == modal._name(
                dataset, False, runner.DRAWS, model
            )


def test_block_missing_sets_use_the_epoch_rule():
    for dataset in (
        "metr_la_block",
        "pems_bay_block",
        "aqi36_block",
        "intel_lab_block",
    ):
        arguments = runner.job_arguments(dataset, "sssd", "cuda")
        assert "--block-missing" in arguments and "--steps" not in arguments
        at = arguments.index("--epochs")
        assert arguments[at : at + 4] == ["--epochs", "200", "--min-steps", "10000"]
        assert arguments.count("--fault-min") == 1


def test_block_missing_mask():
    kwargs = dict(fault_rate=0.0015, point_rate=0.05, fault_min=12, fault_max=48)
    hidden = lab.block_missing_mask(20000, 40, seed=0, **kwargs)
    assert np.array_equal(hidden, lab.block_missing_mask(20000, 40, seed=0, **kwargs))
    assert 0.07 < hidden.mean() < 0.11  # GRIN reports about 9% for this setting
    only_points = lab.block_missing_mask(
        20000, 40, seed=0, fault_rate=0.0, point_rate=0.05, fault_min=12, fault_max=48
    )
    assert 0.045 < only_points.mean() < 0.055
    # Without single points every hidden run is at least fault_min long, and
    # all faults of a sensor share one length below fault_max (or merge).
    blocks = lab.block_missing_mask(
        20000, 40, seed=0, fault_rate=0.0015, point_rate=0.0, fault_min=12, fault_max=48
    )
    for channel in range(blocks.shape[1]):
        edges = np.diff(np.r_[0, blocks[:, channel].astype(np.int8), 0])
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        inside = stops < blocks.shape[0]  # a run cut by the end may be shorter
        runs = (stops - starts)[inside]
        if len(runs):
            assert runs.min() >= 12 and 12 <= np.bincount(runs).argmax() < 48


def test_sample_variant_changes_only_its_flags():
    import run_csdi_size_sample as sample

    trained = runner.job_arguments("traffic", "pristi", "cuda")
    spans = sample.with_variant(trained, "spans")
    assert spans[spans.index("--group-mode") + 1] == "spans"
    at = spans.index("--group-mode") + 1
    assert spans[:at] + spans[at + 1 :] == trained[:at] + trained[at + 1 :]
    late = sample.with_variant(trained, "below30")
    assert late == [*trained, "--group-below", "30"]


def test_third_variants_give_grouped_a_third_of_the_steps():
    import run_csdi_size_sample as sample

    for model, steps in (("csdi", "17"), ("pristi", "17"), ("sssd", "67")):
        trained = runner.job_arguments("traffic", model, "cuda")
        third = sample.with_variant(trained, "third")
        assert third == [*trained, "--grouped-sample-steps", steps]
        both = sample.with_variant(trained, "spans_third")
        assert both[both.index("--group-mode") + 1] == "spans"
        assert both[both.index("--grouped-sample-steps") + 1] == steps
        assert "--sample-steps" not in both
