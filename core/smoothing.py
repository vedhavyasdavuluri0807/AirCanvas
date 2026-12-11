"""Real-time 2D coordinate smoothing, outlier rejection, and resolution mapping."""

from __future__ import annotations

import math
import time
from typing import Callable


def _smoothing_alpha(cutoff: float, dt: float) -> float:
    """Compute exponential smoothing factor from cutoff frequency and timestep."""
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def map_normalized_to_canvas(
    norm_x: float,
    norm_y: float,
    canvas_width: int,
    canvas_height: int,
) -> tuple[float, float]:
    """Map normalized [0, 1] landmark coordinates to sub-pixel canvas coordinates."""
    cx = min(max(norm_x, 0.0), 1.0) * max(canvas_width - 1, 0)
    cy = min(max(norm_y, 0.0), 1.0) * max(canvas_height - 1, 0)
    return cx, cy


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
    """Velocity-aware 2D One Euro Filter with single-frame jump rejection.

    Slow movements receive strong jitter damping, fast movements raise the
    cutoff frequency proportionally to fingertip speed, and isolated 1-frame
    landmark spikes beyond `max_jump_px` are rejected before corrupting strokes.
    """

    def __init__(
        self,
        min_cutoff: float = 1.15,
        beta: float = 0.02,
        d_cutoff: float = 1.0,
        max_jump_px: float | None = 220.0,
        outlier_confirm_frames: int = 2,
        time_provider: Callable[[], float] | None = None,
    ) -> None:
        if min_cutoff <= 0.0:
            raise ValueError("min_cutoff must be positive.")
        if beta < 0.0:
            raise ValueError("beta must be non-negative.")
        if d_cutoff <= 0.0:
            raise ValueError("d_cutoff must be positive.")
        if max_jump_px is not None and max_jump_px <= 0.0:
            raise ValueError("max_jump_px must be positive when provided.")
        if outlier_confirm_frames < 1:
            raise ValueError("outlier_confirm_frames must be at least 1.")

        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.max_jump_px = max_jump_px
        self.outlier_confirm_frames = outlier_confirm_frames
        self._time_provider = time_provider or time.perf_counter

        self._x_filter = _LowPassFilter()
        self._y_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._dy_filter = _LowPassFilter()
        self._last_time: float | None = None
        self._last_point: tuple[float, float] | None = None
        self._last_speed: float = 0.0
        self._outlier_count: int = 0
        self._rejected_jumps: int = 0

    @property
    def last_speed(self) -> float:
        """Latest estimated fingertip speed in pixels per second."""
        return self._last_speed

    @property
    def rejected_jumps(self) -> int:
        """Count of rejected single-frame landmark jump spikes."""
        return self._rejected_jumps

    def configure(self, min_cutoff: float, beta: float) -> None:
        """Update filter responsiveness parameters dynamically (e.g. via presets)."""
        if min_cutoff <= 0.0 or beta < 0.0:
            raise ValueError("Invalid filter parameters.")
        self.min_cutoff = min_cutoff
        self.beta = beta

    def reset(self) -> None:
        """Reset filter history (call on tracking loss or gesture boundary)."""
        self._x_filter.reset()
        self._y_filter.reset()
        self._dx_filter.reset()
        self._dy_filter.reset()
        self._last_time = None
        self._last_point = None
        self._last_speed = 0.0
        self._outlier_count = 0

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
            self._last_speed = 0.0
            self._outlier_count = 0
            return x, y

        dt = max(now - self._last_time, 1e-4)

        # Outlier jump rejection scaled gracefully with elapsed dt.
        if self.max_jump_px is not None:
            jump_dist = math.hypot(x - self._last_point[0], y - self._last_point[1])
            dt_scale = max(1.0, dt / (1.0 / 30.0))
            if jump_dist > self.max_jump_px * dt_scale:
                self._outlier_count += 1
                if self._outlier_count < self.outlier_confirm_frames:
                    self._rejected_jumps += 1
                    self._last_time = now
                    return self._last_point
                # Confirmed shift to a new hand position: snap cleanly without dragging.
                self.reset()
                return self.update(x, y, timestamp=now)
            self._outlier_count = 0

        self._last_time = now
        dx = (x - self._x_filter.last_filtered) / dt
        dy = (y - self._y_filter.last_filtered) / dt

        alpha_d = _smoothing_alpha(self.d_cutoff, dt)
        edx = self._dx_filter.filter(dx, alpha_d)
        edy = self._dy_filter.filter(dy, alpha_d)

        speed = math.hypot(edx, edy)
        self._last_speed = speed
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
