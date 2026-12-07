"""DR I-Score probe in ``densiffusion.iscores``."""

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("torch")

from torch import nn  # noqa: E402

import densiffusion.iscores as iscores  # noqa: E402
from densiffusion.training import TrainingConfig  # noqa: E402


class PositionSampler:
    """Fills each hidden cell with its position in the window (+1000 per draw)."""

    def sample(self, conditioning, *, factor, n_samples, dt, rng, mask):
        batch, length, channels = conditioning.shape
        position = np.arange(length, dtype=float)[None, None, :, None]
        draw = 1000.0 * np.arange(n_samples, dtype=float)[None, :, None, None]
        filled = np.broadcast_to(position + draw, (batch, n_samples, length, channels))
        return np.where(mask[:, None], filled, conditioning[:, None]).copy()


def probe_series(length=40, channels=2):
    values = np.arange(length * channels, dtype=float).reshape(1, length, channels)
    hidden = np.zeros(values.shape, dtype=bool)
    hidden[0, [1, 5, 9, 17, 22, 30, 38], 0] = True
    hidden[0, [3, 12, 26], 1] = True
    return np.where(hidden, np.nan, values), hidden[0]


def test_iscore_probe_fills_on_the_training_clock(monkeypatch):
    # The validation series starts at hour `offset`, off the training grid.
    # CSDI reads the time of day from an hour's position in its window, so each
    # filled hour must sit at the position (mod grid) it has in training windows.
    sparse, hidden = probe_series()
    seen = {}
    real_fill = iscores.fill_context_draws

    def spy(*args, **kwargs):
        seen["draws"] = real_fill(*args, **kwargs)
        return seen["draws"]

    monkeypatch.setattr(iscores, "fill_context_draws", spy)
    monkeypatch.setattr(iscores, "DDPMSampler", lambda model, config: PositionSampler())
    monkeypatch.setattr(iscores, "dr_iscore_loss", lambda X_na, X_imp, **kw: 0.0)
    probe = iscores.IScoreProbe(sparse=sparse, window=10, n_draws=2, offset=37, grid=8)
    iscores.iscore_probe_loss(nn.Linear(1, 1), TrainingConfig(), probe)

    hours = 37 + np.nonzero(hidden)[0]
    for draw in seen["draws"]:
        np.testing.assert_array_equal(draw[hidden] % 8, hours % 8)


def test_iscore_probe_rejects_a_bad_clock():
    sparse, _ = probe_series()
    with pytest.raises(ValueError):
        iscores.IScoreProbe(sparse=sparse, window=10, offset=-1, grid=8)
    with pytest.raises(ValueError):
        iscores.IScoreProbe(sparse=sparse, window=10, offset=0, grid=0)
