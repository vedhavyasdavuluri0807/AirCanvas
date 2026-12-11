"""Tests for 2D coordinate smoothing filters."""

import math
import pytest

from core.smoothing import EMASmoother2D, OneEuroFilter2D


def test_one_euro_reduces_stationary_jitter():
    clock = [0.0]
    filt = OneEuroFilter2D(min_cutoff=1.0, beta=0.01, time_provider=lambda: clock[0])

    # Alternating +/- 6px tremor around (200, 300)
    outputs = []
    for i in range(20):
        clock[0] += 1.0 / 30.0
        jitter = 6.0 if i % 2 == 0 else -6.0
        outputs.append(filt.update(200.0 + jitter, 300.0 - jitter))

    # Later smoothed samples should stay well within the raw +/-6px oscillation
    max_dev_x = max(abs(x - 200.0) for x, _ in outputs[5:])
    max_dev_y = max(abs(y - 300.0) for _, y in outputs[5:])
    assert max_dev_x < 2.5
    assert max_dev_y < 2.5


def test_one_euro_tracks_fast_movement_and_resets():
    clock = [0.0]
    filt = OneEuroFilter2D(min_cutoff=1.0, beta=0.05, time_provider=lambda: clock[0])

    filt.update(10.0, 10.0)
    for _ in range(5):
        clock[0] += 1.0 / 30.0
        sx, sy = filt.update(500.0, 400.0)

    assert sx > 450.0
    assert sy > 360.0

    # After reset, a new point starts cleanly without pulling toward old position
    filt.reset()
    clock[0] += 1.0 / 30.0
    nx, ny = filt.update(50.0, 60.0)
    assert (nx, ny) == (50.0, 60.0)


def test_one_euro_validation():
    with pytest.raises(ValueError):
        OneEuroFilter2D(min_cutoff=0.0)
    with pytest.raises(ValueError):
        OneEuroFilter2D(beta=-0.1)
    with pytest.raises(ValueError):
        OneEuroFilter2D(d_cutoff=0.0)

    filt = OneEuroFilter2D()
    with pytest.raises(ValueError):
        filt.update(math.nan, 10.0)


def test_ema_smoother_behavior():
    ema = EMASmoother2D(alpha=0.5)
    assert ema.update(100.0, 200.0) == (100.0, 200.0)
    assert ema.update(200.0, 100.0) == (150.0, 150.0)
    ema.reset()
    assert ema.update(10.0, 20.0) == (10.0, 20.0)

    with pytest.raises(ValueError):
        EMASmoother2D(alpha=0.0)
