"""Cross-platform webcam capture and FPS tracking utilities for AirCanvas."""

from __future__ import annotations

import sys
import time
from collections import deque
from typing import Callable

import cv2
import numpy as np


def default_camera_backend() -> int | None:
    """Select the preferred native OpenCV capture backend for the host OS."""
    if sys.platform == "darwin":
        return getattr(cv2, "CAP_AVFOUNDATION", None)
    if sys.platform.startswith("win"):
        # Default MSMF handles MJPG USB cameras cleanly; DSHOW is used as fallback.
        return None
    if sys.platform.startswith("linux"):
        return getattr(cv2, "CAP_V4L2", None)
    return None


class FPSCounter:
    """Sliding-window frames-per-second estimator using monotonic time."""

    def __init__(
        self,
        window_size: int = 20,
        time_provider: Callable[[], float] | None = None,
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be at least 2.")
        self._timestamps: deque[float] = deque(maxlen=window_size)
        self._time_provider = time_provider or time.perf_counter

    def tick(self) -> float:
        """Record a frame timestamp and return current estimated FPS."""
        now = self._time_provider()
        self._timestamps.append(now)
        return self.fps

    @property
    def fps(self) -> float:
        """Return current FPS over the sliding window."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        """Clear recorded timestamps."""
        self._timestamps.clear()


class WebcamCapture:
    """Manages local OpenCV webcam capture with cross-platform backend selection."""

    def __init__(
        self,
        device_index: int = 0,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
        mirror: bool = True,
        backend: int | None = None,
    ) -> None:
        self.device_index = device_index
        self.requested_width = width
        self.requested_height = height
        self.target_fps = target_fps
        self.mirror = mirror
        self.backend = backend

        self._cap: cv2.VideoCapture | None = None
        self._fps_counter = FPSCounter()

    def _open_capture(self, backend: int | None) -> cv2.VideoCapture:
        if backend is not None:
            return cv2.VideoCapture(self.device_index, backend)
        return cv2.VideoCapture(self.device_index)

    def open(self) -> bool:
        """Open the webcam device using native backend and apply capture properties."""
        if self.is_opened():
            return True

        preferred_backend = (
            self.backend if self.backend is not None else default_camera_backend()
        )
        cap = self._open_capture(preferred_backend)

        # Fallback on Windows to DirectShow if default backend failed.
        if not cap.isOpened() and self.backend is None and sys.platform.startswith("win"):
            cap.release()
            dshow = getattr(cv2, "CAP_DSHOW", None)
            if dshow is not None:
                cap = self._open_capture(dshow)

        if not cap.isOpened():
            cap.release()
            return False

        # Avoid Windows-specific MJPG/buffer tweaks on macOS AVFoundation.
        if sys.platform != "darwin":
            cap.set(cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG")))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))
        cap.set(cv2.CAP_PROP_FPS, float(self.target_fps))

        self._cap = cap
        self._fps_counter.reset()
        return True

    def is_opened(self) -> bool:
        """Return True if the capture device is currently open."""
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read a single BGR frame (mirrored if enabled) and update FPS."""
        if not self.is_opened() or self._cap is None:
            return False, None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None

        if self.mirror:
            frame = cv2.flip(frame, 1)

        self._fps_counter.tick()
        return True, frame

    @property
    def width(self) -> int:
        """Return actual frame width reported by OpenCV."""
        if not self.is_opened() or self._cap is None:
            return self.requested_width
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.requested_width

    @property
    def height(self) -> int:
        """Return actual frame height reported by OpenCV."""
        if not self.is_opened() or self._cap is None:
            return self.requested_height
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.requested_height

    @property
    def fps(self) -> float:
        """Return measured capture FPS."""
        return self._fps_counter.fps

    def release(self) -> None:
        """Release the webcam resource safely."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._fps_counter.reset()

    def __enter__(self) -> "WebcamCapture":
        if not self.open():
            raise RuntimeError(
                f"Unable to open webcam device at index {self.device_index}."
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
