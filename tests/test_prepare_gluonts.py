import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load():
    spec = importlib.util.spec_from_file_location(
        "prepare_gluonts", SCRIPTS / "prepare_gluonts.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _archive(folder, truth, *, train_steps, roll, categories=True):
    """A GluonTS set on disk: one training row per series and rolling test rows.

    Every test row starts where the training row starts and is ``roll`` steps
    longer than the one before, as in the sets of Salinas et al.
    """
    steps, series = truth.shape
    for part in ("train", "test"):
        (folder / part).mkdir(parents=True)

    def row(index, length):
        out = {"start": "2014-01-01 00:00:00", "target": truth[:length, index].tolist()}
        if categories:
            out["feat_static_cat"] = [index]
        return json.dumps(out)

    (folder / "train" / "data.json").write_text(
        "\n".join(row(index, train_steps) for index in range(series)) + "\n"
    )
    lengths = range(train_steps + roll, steps + 1, roll)
    (folder / "test" / "data.json").write_text(
        "\n".join(row(index, length) for length in lengths for index in range(series))
        + "\n"
    )
    (folder / "metadata.json").write_text("{}")  # not a train or test file


def test_rows_are_put_back_on_one_time_axis(tmp_path):
    module = _load()
    truth = np.random.default_rng(0).normal(size=(16, 3))
    for categories in (True, False):
        folder = tmp_path / f"set_{categories}"
        _archive(folder, truth, train_steps=10, roll=2, categories=categories)
        parts = module.read_parts(str(folder))
        assert len(parts["train"]) == 3 and len(parts["test"]) == 9
        np.testing.assert_allclose(module.assemble(parts, 1.0), truth)

    # The same from a .tar.gz.
    with tarfile.open(tmp_path / "set.tar.gz", "w:gz") as tar:
        tar.add(folder, arcname="set")
    parts = module.read_parts(str(tmp_path / "set.tar.gz"))
    np.testing.assert_allclose(module.assemble(parts, 1.0), truth)


def test_rows_that_disagree_where_they_overlap_are_refused(tmp_path):
    module = _load()
    truth = np.random.default_rng(1).normal(size=(16, 3))
    _archive(tmp_path / "set", truth, train_steps=10, roll=2)
    parts = module.read_parts(str(tmp_path / "set"))
    parts["test"][4]["target"][3] += 1.0
    with pytest.raises(ValueError, match="overlapping rows disagree"):
        module.assemble(parts, 1.0)
    # A start between two steps of the grid is refused too.
    parts = module.read_parts(str(tmp_path / "set"))
    parts["test"][0]["start"] = "2014-01-01 00:20:00"
    with pytest.raises(ValueError, match="not on the time grid"):
        module.assemble(parts, 1.0)


def test_the_longer_of_two_separate_periods_is_kept():
    module = _load()
    rng = np.random.default_rng(2)
    early, late = rng.normal(size=(6, 2)), rng.normal(size=(10, 2))
    parts = {
        "train": [
            {
                "start": "2015-01-01 00:00:00",
                "feat_static_cat": [k],
                "target": early[:, k],
            }
            for k in range(2)
        ],
        "test": [
            {
                "start": "2016-01-01 00:00:00",
                "feat_static_cat": [k],
                "target": late[:, k],
            }
            for k in range(2)
        ],
    }
    np.testing.assert_allclose(module.assemble(parts, 2.0), late)


def test_main_keeps_the_series_that_vary_most(tmp_path, monkeypatch, capsys):
    module = _load()
    rng = np.random.default_rng(3)
    scale = np.array([1.0, 5.0, 0.1, 3.0])
    truth = rng.normal(size=(40, 4)) * scale
    truth[7, 2] = 500.0  # one spike: the largest variance, a small spread otherwise
    _archive(tmp_path / "set", truth, train_steps=30, roll=5)
    monkeypatch.setitem(module.DATASETS, "solar", ("solar_nips", 1.0, 4, "test"))

    def run(*extra):
        output = tmp_path / f"out{len(extra)}.npz"
        monkeypatch.setattr(
            sys,
            "argv",
            ["prepare_gluonts.py", "--dataset", "solar", "--source"]
            + [str(tmp_path / "set"), "--output", str(output), "--n-channels", "2"]
            + list(extra),
        )
        module.main()
        capsys.readouterr()
        with np.load(output, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    by_variance = run()
    assert by_variance["values"].shape == (1, 40, 2)
    assert list(by_variance["channels"]) == ["series_0001", "series_0002"]
    np.testing.assert_allclose(by_variance["values"][0], truth[:, [1, 2]])
    by_range = run("--selection", "iqr")
    assert list(by_range["channels"]) == ["series_0001", "series_0003"]
    config = json.loads(str(by_range["config"]))
    assert config["series_ids"] == [1, 3] and config["n_steps"] == 40
    assert config["selection"] == "highest_iqr"
    with pytest.raises(SystemExit, match="already exists"):
        run("--selection", "iqr")
