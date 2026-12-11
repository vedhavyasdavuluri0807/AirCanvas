"""Tests for 2D coordinate smoothing, jump rejection, and coordinate mapping."""

import math
import pytest

from core.smoothing import EMASmoother2D, OneEuroFilter2D, map_normalized_to_canvas


def test_one_euro_reduces_stationary_jitter():
    clock = [0.0]
    filt = OneEuroFilter2D(min_cutoff=1.0, beta=0.01, time_provider=lambda: clock[0])

    outputs = []
    for i in range(20):
        clock[0] += 1.0 / 30.0
        jitter = 6.0 if i % 2 == 0 else -6.0
        outputs.append(filt.update(200.0 + jitter, 300.0 - jitter))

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

    filt.reset()
    clock[0] += 1.0 / 30.0
    nx, ny = filt.update(50.0, 60.0)
    assert (nx, ny) == (50.0, 60.0)


def test_one_euro_rejects_single_frame_spike_and_recovers():
    clock = [0.0]
    filt = OneEuroFilter2D(
        min_cutoff=1.15,
        beta=0.02,
        max_jump_px=150.0,
        outlier_confirm_frames=2,
        time_provider=lambda: clock[0],
    )
    filt.update(100.0, 100.0)
    clock[0] += 1.0 / 30.0

    # Single-frame implausible spike to (900, 700) must be rejected.
    sx, sy = filt.update(900.0, 700.0)
    assert (sx, sy) == (100.0, 100.0)
    assert filt.rejected_jumps == 1

    # Returning to normal neighborhood works cleanly.
    clock[0] += 1.0 / 30.0
    nx, ny = filt.update(112.0, 108.0)
    assert 100.0 < nx <= 112.0
    assert 100.0 < ny <= 108.0


def test_map_normalized_to_canvas():
    assert map_normalized_to_canvas(0.0, 1.0, 1280, 720) == (0.0, 719.0)
    assert map_normalized_to_canvas(1.5, -0.2, 640, 480) == (639.0, 0.0)


def test_one_euro_validation():
    with pytest.raises(ValueError):
        OneEuroFilter2D(min_cutoff=0.0)
    with pytest.raises(ValueError):
        OneEuroFilter2D(beta=-0.1)
    with pytest.raises(ValueError):
        OneEuroFilter2D(d_cutoff=0.0)
    with pytest.raises(ValueError):
        OneEuroFilter2D(max_jump_px=0.0)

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
