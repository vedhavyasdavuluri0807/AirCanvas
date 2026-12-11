"""Asynchronous camera capture and ordered hand-inference pipeline for AirCanvas."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from core.camera import FPSCounter
from core.hand_tracker import HandDetection, HandTracker
from core.preprocessing import AdaptivePreprocessor


class FrameSource(Protocol):
    """Minimal frame-source protocol satisfied by WebcamCapture and test sources."""

    def read(self) -> tuple[bool, np.ndarray | None]:
        ...


@dataclass(frozen=True)
class QueuedFrame:
    """Timestamped frame inside the latest-frame buffer."""

    frame_id: int
    timestamp: float
    frame_bgr: np.ndarray


@dataclass(frozen=True)
class InferenceSnapshot:
    """Completed hand-tracking result produced by InferenceWorker."""

    frame_id: int
    capture_timestamp: float
    completed_timestamp: float
    inference_ms: float
    detections: tuple[HandDetection, ...]
    preprocessed_bypassed: bool
    mean_luma: float
    blur_score: float = 0.0
    motion_blurred: bool = False


class LatestFrameSlot:
    """Thread-safe 1-slot bounded input buffer that drops unconsumed frames without busy-waiting."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._slot: QueuedFrame | None = None
        self._frame_seq = 0
        self.submitted_count = 0
        self.dropped_count = 0

    def put(self, frame_bgr: np.ndarray, timestamp: float | None = None) -> int:
        """Store the newest frame, overwriting any unconsumed older frame."""
        ts = time.monotonic() if timestamp is None else timestamp
        with self._cond:
            if self._slot is not None:
                self.dropped_count += 1
            self._frame_seq += 1
            self.submitted_count += 1
            self._slot = QueuedFrame(
                frame_id=self._frame_seq,
                timestamp=ts,
                frame_bgr=frame_bgr,
            )
            self._cond.notify_all()
            return self._frame_seq

    def wait_and_pop(
        self,
        stop_event: threading.Event,
        timeout: float = 0.05,
    ) -> QueuedFrame | None:
        """Block cleanly until a frame arrives or stop_event is set."""
        with self._cond:
            while self._slot is None and not stop_event.is_set():
                self._cond.wait(timeout=timeout)
            if stop_event.is_set() and self._slot is None:
                return None
            item = self._slot
            self._slot = None
            return item

    def wake_all(self) -> None:
        """Wake any waiting worker threads (called during shutdown)."""
        with self._cond:
            self._cond.notify_all()


class AsyncVisionPipeline:
    """Separates camera capture and hand-landmark inference onto background threads.

    Input capture frames pass through a 1-slot latest-frame buffer so inference
    never falls behind. Completed valid inference snapshots are buffered in a
    small bounded chronological queue (`maxlen=8`) so intermediate fingertip
    points during rapid motion are processed once each in strict time order.
    """

    def __init__(
        self,
        camera: FrameSource,
        tracker: HandTracker,
        preprocessor: AdaptivePreprocessor | None = None,
        stale_timeout_seconds: float = 0.25,
        completed_queue_size: int = 8,
    ) -> None:
        self.camera = camera
        self.tracker = tracker
        self.preprocessor = preprocessor or AdaptivePreprocessor()
        self.stale_timeout_seconds = stale_timeout_seconds

        self._stop_event = threading.Event()
        self._inference_slot = LatestFrameSlot()

        self._display_lock = threading.Lock()
        self._display_cond = threading.Condition(self._display_lock)
        self._latest_display_frame: QueuedFrame | None = None
        self._display_seq = 0
        self._camera_eof = False

        self._result_lock = threading.Lock()
        self._latest_snapshot: InferenceSnapshot | None = None
        self._completed_queue: deque[InferenceSnapshot] = deque(maxlen=max(2, completed_queue_size))
        self._queue_overflow_drops = 0
        self._last_enqueued_frame_id = 0

        self._camera_fps = FPSCounter()
        self._inference_fps = FPSCounter()

        self._camera_thread: threading.Thread | None = None
        self._inference_thread: threading.Thread | None = None

    @property
    def camera_fps(self) -> float:
        """Measured capture thread FPS."""
        return self._camera_fps.fps

    @property
    def inference_fps(self) -> float:
        """Measured inference worker FPS."""
        return self._inference_fps.fps

    @property
    def dropped_frames(self) -> int:
        """Number of unconsumed camera frames dropped before inference."""
        return self._inference_slot.dropped_count + self._queue_overflow_drops

    @property
    def is_running(self) -> bool:
        """Return True while worker threads are alive."""
        return (
            not self._stop_event.is_set()
            and self._camera_thread is not None
            and self._camera_thread.is_alive()
        )

    def start(self) -> None:
        """Start camera capture and inference background threads."""
        if self._camera_thread is not None and self._camera_thread.is_alive():
            return

        self._stop_event.clear()
        self._camera_eof = False
        self._camera_fps.reset()
        self._inference_fps.reset()
        with self._result_lock:
            self._completed_queue.clear()
            self._latest_snapshot = None
            self._last_enqueued_frame_id = 0
            self._queue_overflow_drops = 0

        self._camera_thread = threading.Thread(
            target=self._camera_loop,
            name="AirCanvas-CameraWorker",
            daemon=True,
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="AirCanvas-InferenceWorker",
            daemon=True,
        )
        self._camera_thread.start()
        self._inference_thread.start()

    def _camera_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self.camera.read()
            if not ok or frame is None:
                with self._display_cond:
                    self._camera_eof = True
                    self._display_cond.notify_all()
                break

            now = time.monotonic()
            self._camera_fps.tick()

            with self._display_cond:
                self._display_seq += 1
                self._latest_display_frame = QueuedFrame(
                    frame_id=self._display_seq,
                    timestamp=now,
                    frame_bgr=frame,
                )
                self._display_cond.notify_all()

            self._inference_slot.put(frame, timestamp=now)

    def _inference_loop(self) -> None:
        while not self._stop_event.is_set():
            queued = self._inference_slot.wait_and_pop(self._stop_event, timeout=0.05)
            if queued is None:
                continue

            t0 = time.perf_counter()
            prep = self.preprocessor.process(queued.frame_bgr)
            ts_ms = max(1, int(queued.timestamp * 1000.0))
            detections = self.tracker.process(prep.frame_bgr, timestamp_ms=ts_ms)
            t1 = time.perf_counter()

            src_h, src_w = queued.frame_bgr.shape[:2]
            mapped_detections: list[HandDetection] = []
            for det in detections:
                px_landmarks = tuple(
                    (
                        int(min(max(round(lm.x * (src_w - 1)), 0), src_w - 1)),
                        int(min(max(round(lm.y * (src_h - 1)), 0), src_h - 1)),
                    )
                    for lm in det.landmarks
                )
                mapped_detections.append(
                    HandDetection(
                        handedness=det.handedness,
                        confidence=det.confidence,
                        landmarks=det.landmarks,
                        pixel_landmarks=px_landmarks,
                        index_tip=px_landmarks[8],
                        finger_states=det.finger_states,
                        hand_size=det.hand_size,
                        geometry_consistent=det.geometry_consistent,
                    )
                )

            self._inference_fps.tick()
            snapshot = InferenceSnapshot(
                frame_id=queued.frame_id,
                capture_timestamp=queued.timestamp,
                completed_timestamp=time.monotonic(),
                inference_ms=(t1 - t0) * 1000.0,
                detections=tuple(mapped_detections),
                preprocessed_bypassed=prep.bypassed,
                mean_luma=prep.mean_luma,
                blur_score=prep.blur_score,
                motion_blurred=prep.motion_blurred,
            )
            with self._result_lock:
                # Enforce strict chronological frame ordering.
                if snapshot.frame_id <= self._last_enqueued_frame_id:
                    continue
                self._last_enqueued_frame_id = snapshot.frame_id
                if len(self._completed_queue) == self._completed_queue.maxlen:
                    self._queue_overflow_drops += 1
                self._completed_queue.append(snapshot)
                self._latest_snapshot = snapshot

    def wait_for_display_frame(
        self,
        last_seen_id: int = 0,
        timeout: float = 0.05,
    ) -> tuple[QueuedFrame | None, bool]:
        """Wait for a newer camera frame than `last_seen_id` without busy-waiting."""
        with self._display_cond:
            deadline = time.monotonic() + timeout
            while (
                (
                    self._latest_display_frame is None
                    or self._latest_display_frame.frame_id <= last_seen_id
                )
                and not self._camera_eof
                and not self._stop_event.is_set()
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._display_cond.wait(timeout=remaining)

            return self._latest_display_frame, self._camera_eof

    def pop_completed_snapshots(
        self,
        now: float | None = None,
    ) -> tuple[list[InferenceSnapshot], InferenceSnapshot | None, int, bool]:
        """Drain newly completed snapshots in chronological order.

        Returns `(fresh_snapshots, latest_snapshot, stale_count, is_latest_stale)`.
        Each completed inference result is returned at most once.
        """
        ts = time.monotonic() if now is None else now
        with self._result_lock:
            queued = list(self._completed_queue)
            self._completed_queue.clear()
            latest = self._latest_snapshot

        fresh: list[InferenceSnapshot] = []
        stale_count = 0
        for snap in queued:
            if (ts - snap.completed_timestamp) > self.stale_timeout_seconds:
                stale_count += 1
            else:
                fresh.append(snap)

        is_latest_stale = (
            latest is not None
            and (ts - latest.completed_timestamp) > self.stale_timeout_seconds
        )
        return fresh, latest, stale_count, is_latest_stale

    def get_latest_inference(
        self,
        now: float | None = None,
    ) -> tuple[InferenceSnapshot | None, bool]:
        """Return `(latest_snapshot, is_stale)` without draining the queue."""
        ts = time.monotonic() if now is None else now
        with self._result_lock:
            snap = self._latest_snapshot
        if snap is None:
            return None, False
        is_stale = (ts - snap.completed_timestamp) > self.stale_timeout_seconds
        return snap, is_stale

    def stop(self, timeout: float = 2.0) -> None:
        """Signal workers to exit and join both threads gracefully."""
        self._stop_event.set()
        self._inference_slot.wake_all()
        with self._display_cond:
            self._display_cond.notify_all()

        if self._camera_thread is not None and self._camera_thread.is_alive():
            self._camera_thread.join(timeout=timeout)
        if self._inference_thread is not None and self._inference_thread.is_alive():
            self._inference_thread.join(timeout=timeout)

        self._camera_thread = None
        self._inference_thread = None
