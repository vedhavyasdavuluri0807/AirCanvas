"""Real-time 2D coordinate smoothing filters for AirCanvas."""

from __future__ import annotations

import math
import time
from typing import Callable


def _smoothing_alpha(cutoff: float, dt: float) -> float:
    """Compute exponential smoothing factor from cutoff frequency and timestep."""
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class _LowPassFilter:
    """Single-axis first-order low-pass filter."""

    def __init__(self) -> None:
        self._initialized = False
        self._hat_x = 0.0
        self._raw_prev = 0.0

    def reset(self) -> None:
        """Reset filter state."""
        self._initialized = False
        self._hat_x = 0.0
        self._raw_prev = 0.0

    @property
    def last_filtered(self) -> float:
        return self._hat_x

    def filter(self, value: float, alpha: float) -> float:
        """Filter a new sample with smoothing factor alpha in (0, 1]."""
        if not self._initialized:
            self._initialized = True
            self._hat_x = value
            self._raw_prev = value
            return value

        self._hat_x = alpha * value + (1.0 - alpha) * self._hat_x
        self._raw_prev = value
        return self._hat_x


class OneEuroFilter2D:
    """Adaptive 2D One Euro Filter for low-jitter, low-lag fingertip tracking.

    Slow movements receive heavy smoothing to eliminate hand tremor, while fast
    movements dynamically raise the cutoff frequency to keep stroke lag minimal.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.015,
        d_cutoff: float = 1.0,
        time_provider: Callable[[], float] | None = None,
    ) -> None:
        if min_cutoff <= 0.0:
            raise ValueError("min_cutoff must be positive.")
        if beta < 0.0:
            raise ValueError("beta must be non-negative.")
        if d_cutoff <= 0.0:
            raise ValueError("d_cutoff must be positive.")

        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._time_provider = time_provider or time.perf_counter

        self._x_filter = _LowPassFilter()
        self._y_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._dy_filter = _LowPassFilter()
        self._last_time: float | None = None
        self._last_point: tuple[float, float] | None = None

    def reset(self) -> None:
        """Reset filter history (call on tracking loss or gesture boundary)."""
        self._x_filter.reset()
        self._y_filter.reset()
        self._dx_filter.reset()
        self._dy_filter.reset()
        self._last_time = None
        self._last_point = None

    def update(
        self,
        x: float,
        y: float,
        timestamp: float | None = None,
    ) -> tuple[float, float]:
        """Filter a 2D coordinate and return smoothed (x, y)."""
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Coordinates must be finite numbers.")

        now = self._time_provider() if timestamp is None else timestamp
        if self._last_time is None or self._last_point is None:
            self._last_time = now
            self._last_point = (x, y)
            self._x_filter.filter(x, 1.0)
            self._y_filter.filter(y, 1.0)
            self._dx_filter.filter(0.0, 1.0)
            self._dy_filter.filter(0.0, 1.0)
            return x, y

        dt = max(now - self._last_time, 1e-4)
        self._last_time = now

        dx = (x - self._x_filter.last_filtered) / dt
        dy = (y - self._y_filter.last_filtered) / dt

        alpha_d = _smoothing_alpha(self.d_cutoff, dt)
        edx = self._dx_filter.filter(dx, alpha_d)
        edy = self._dy_filter.filter(dy, alpha_d)

        speed = math.hypot(edx, edy)
        cutoff = self.min_cutoff + self.beta * speed
        alpha = _smoothing_alpha(cutoff, dt)

        sx = self._x_filter.filter(x, alpha)
        sy = self._y_filter.filter(y, alpha)
        self._last_point = (sx, sy)
        return sx, sy


class EMASmoother2D:
    """Simple fixed-alpha Exponential Moving Average 2D smoother."""

    def __init__(self, alpha: float = 0.45) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0.0, 1.0].")
        self.alpha = alpha
        self._state: tuple[float, float] | None = None

    def reset(self) -> None:
        """Reset smoother state."""
        self._state = None

    def update(self, x: float, y: float) -> tuple[float, float]:
        """Filter a 2D coordinate and return smoothed (x, y)."""
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Coordinates must be finite numbers.")
        if self._state is None:
            self._state = (x, y)
            return x, y

        px, py = self._state
        sx = self.alpha * x + (1.0 - self.alpha) * px
        sy = self.alpha * y + (1.0 - self.alpha) * py
        self._state = (sx, sy)
        return sx, sy
