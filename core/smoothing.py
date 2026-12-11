"""Real-time 2D velocity-aware smoothing, adaptive motion validation, and resolution mapping."""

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
    """Velocity-aware 2D One Euro Filter with adaptive motion validation.

    - Stationary/slow motion: strong jitter damping via `min_cutoff`.
    - Fast motion: raises cutoff proportionally to speed (`beta`) for low lag.
    - Sudden direction changes: higher `d_cutoff` tracks turns without overshoot.
    - Outlier rejection: adapts plausible displacement bounds to elapsed `dt`,
      canvas resolution, hand size, movement direction, and landmark geometry
      consistency instead of rejecting legitimate rapid swipes at a fixed pixel cap.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.045,
        d_cutoff: float = 1.0,
        max_diag_speeds_per_sec: float | None = 9.0,
        max_jump_px: float | None = None,
        outlier_confirm_frames: int = 2,
        time_provider: Callable[[], float] | None = None,
    ) -> None:
        if min_cutoff <= 0.0:
            raise ValueError("min_cutoff must be positive.")
        if beta < 0.0:
            raise ValueError("beta must be non-negative.")
        if d_cutoff <= 0.0:
            raise ValueError("d_cutoff must be positive.")
        if max_diag_speeds_per_sec is not None and max_diag_speeds_per_sec <= 0.0:
            raise ValueError("max_diag_speeds_per_sec must be positive when provided.")
        if max_jump_px is not None and max_jump_px <= 0.0:
            raise ValueError("max_jump_px must be positive when provided.")
        if outlier_confirm_frames < 1:
            raise ValueError("outlier_confirm_frames must be at least 1.")

        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.max_diag_speeds_per_sec = max_diag_speeds_per_sec
        self.max_jump_px = max_jump_px
        self.outlier_confirm_frames = outlier_confirm_frames
        self._time_provider = time_provider or time.perf_counter

        self._x_filter = _LowPassFilter()
        self._y_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._dy_filter = _LowPassFilter()
        self._last_time: float | None = None
        self._last_raw: tuple[float, float] | None = None
        self._last_point: tuple[float, float] | None = None
        self._last_velocity: tuple[float, float] = (0.0, 0.0)
        self._last_speed: float = 0.0
        self._outlier_count: int = 0
        self._rejected_jumps: int = 0
        self._accepted_samples: int = 0

    @property
    def last_speed(self) -> float:
        """Latest estimated fingertip speed in pixels per second."""
        return self._last_speed

    @property
    def rejected_jumps(self) -> int:
        """Count of rejected isolated landmark spike samples."""
        return self._rejected_jumps

    @property
    def accepted_samples(self) -> int:
        """Count of accepted fingertip samples."""
        return self._accepted_samples

    def configure(
        self,
        min_cutoff: float,
        beta: float,
        d_cutoff: float | None = None,
    ) -> None:
        """Update filter responsiveness parameters dynamically."""
        if min_cutoff <= 0.0 or beta < 0.0:
            raise ValueError("Invalid filter parameters.")
        self.min_cutoff = min_cutoff
        self.beta = beta
        if d_cutoff is not None and d_cutoff > 0.0:
            self.d_cutoff = d_cutoff

    def reset(self) -> None:
        """Reset filter history (call on genuine tracking loss or stroke break)."""
        self._x_filter.reset()
        self._y_filter.reset()
        self._dx_filter.reset()
        self._dy_filter.reset()
        self._last_time = None
        self._last_raw = None
        self._last_point = None
        self._last_velocity = (0.0, 0.0)
        self._last_speed = 0.0
        self._outlier_count = 0

    def _is_implausible_jump(
        self,
        x: float,
        y: float,
        dt: float,
        canvas_width: int,
        canvas_height: int,
        hand_size_norm: float,
        landmark_consistent: bool,
    ) -> bool:
        """Adaptive motion validation distinguishing rapid sweeps from isolated glitches."""
        if self._last_raw is None or self._last_point is None:
            return False

        # Measure displacement against the previous *raw* sample (not lagged filter output)
        # so filtering lag never falsely triggers jump rejection during fast motion.
        step_x = x - self._last_raw[0]
        step_y = y - self._last_raw[1]
        step_dist = math.hypot(step_x, step_y)

        if self.max_jump_px is not None:
            dt_scale = max(1.0, dt / (1.0 / 30.0))
            if step_dist > self.max_jump_px * dt_scale:
                return True

        if self.max_diag_speeds_per_sec is None:
            return False

        canvas_diag = max(math.hypot(canvas_width, canvas_height), 100.0)
        hand_scale = min(max(hand_size_norm / 0.18, 0.65), 1.8)
        consistency_scale = 1.0 if landmark_consistent else 0.50

        # Consistent movement direction gets extra headroom; valid consistent corners are not penalized.
        dir_scale = 1.0
        vx, vy = self._last_velocity
        prev_speed = math.hypot(vx, vy)
        if prev_speed > 120.0 and step_dist > 1e-3:
            cos_dir = (step_x * vx + step_y * vy) / (step_dist * prev_speed)
            if cos_dir > 0.35:
                dir_scale = 1.25
            elif not landmark_consistent and cos_dir < -0.75 and step_dist > 0.25 * canvas_diag:
                dir_scale = 0.70

        max_speed_px_s = (
            self.max_diag_speeds_per_sec
            * canvas_diag
            * hand_scale
            * consistency_scale
            * dir_scale
        )
        max_step_px = max_speed_px_s * max(dt, 1.0 / 60.0)
        return step_dist > max_step_px

    def update(
        self,
        x: float,
        y: float,
        timestamp: float | None = None,
        canvas_width: int = 1280,
        canvas_height: int = 720,
        hand_size_norm: float = 0.18,
        landmark_consistent: bool = True,
    ) -> tuple[float, float]:
        """Filter a 2D coordinate with adaptive motion validation and return smoothed (x, y)."""
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Coordinates must be finite numbers.")

        now = self._time_provider() if timestamp is None else timestamp
        if self._last_time is None or self._last_point is None or self._last_raw is None:
            self._last_time = now
            self._last_raw = (x, y)
            self._last_point = (x, y)
            self._x_filter.filter(x, 1.0)
            self._y_filter.filter(y, 1.0)
            self._dx_filter.filter(0.0, 1.0)
            self._dy_filter.filter(0.0, 1.0)
            self._last_velocity = (0.0, 0.0)
            self._last_speed = 0.0
            self._outlier_count = 0
            self._accepted_samples += 1
            return x, y

        dt = max(now - self._last_time, 1e-4)

        if self._is_implausible_jump(
            x=x,
            y=y,
            dt=dt,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            hand_size_norm=hand_size_norm,
            landmark_consistent=landmark_consistent,
        ):
            self._outlier_count += 1
            if self._outlier_count < self.outlier_confirm_frames:
                self._rejected_jumps += 1
                self._last_time = now
                return self._last_point
            # Confirmed shift to a new hand location: re-anchor without trailing artifacts.
            self.reset()
            return self.update(
                x,
                y,
                timestamp=now,
                canvas_width=canvas_width,
                canvas_height=canvas_height,
                hand_size_norm=hand_size_norm,
                landmark_consistent=landmark_consistent,
            )

        self._outlier_count = 0
        self._last_time = now
        self._last_raw = (x, y)
        self._accepted_samples += 1

        # Compute raw velocity from filtered baseline for accurate adaptive cutoff.
        dx = (x - self._x_filter.last_filtered) / dt
        dy = (y - self._y_filter.last_filtered) / dt

        alpha_d = _smoothing_alpha(self.d_cutoff, dt)
        edx = self._dx_filter.filter(dx, alpha_d)
        edy = self._dy_filter.filter(dy, alpha_d)

        speed = math.hypot(edx, edy)
        self._last_velocity = (edx, edy)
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
