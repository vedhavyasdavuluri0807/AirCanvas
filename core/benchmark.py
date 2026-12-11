"""Reusable automated benchmark suite for AirCanvas v0.1.2."""

from __future__ import annotations

import csv
import ctypes
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import mediapipe as mp
import numpy as np

from core.drawing_engine import DrawingEngine
from core.gesture_engine import Gesture, GestureEngine, classify_hand_pose
from core.hand_tracker import FingerStates, HandTracker, Landmark, detect_finger_states
from core.pipeline import AsyncVisionPipeline
from core.preprocessing import AdaptivePreprocessor
from core.presets import QualityPreset, resolve_preset_config
from core.smoothing import OneEuroFilter2D


@dataclass(frozen=True)
class CoverageBenchmark:
    """Compositing latency and throughput at a specific canvas fill percentage."""

    coverage_percent: int
    avg_ms: float
    p95_ms: float
    throughput_fps: float


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete reproducible AirCanvas benchmark report."""

    timestamp_utc: str
    app_version: str
    preset: str
    resolution: str
    source_mode: str
    os_platform: str
    architecture: str
    processor: str
    cpu_count: int
    python_version: str
    opencv_version: str
    mediapipe_version: str
    numpy_version: str
    camera_fps: float
    inference_fps: float
    rendering_fps: float
    inference_avg_ms: float
    inference_p95_ms: float
    rendering_avg_ms: float
    rendering_p95_ms: float
    end_to_end_avg_ms: float
    end_to_end_p95_ms: float
    preprocessing_avg_ms: float
    preprocessing_low_light_avg_ms: float
    raw_jitter_rms_px: float
    smoothed_jitter_rms_px: float
    jitter_reduction_percent: float
    gesture_accuracy_percent: float
    gesture_samples: int
    tracking_recovery_ms: float
    tracking_recovery_frames: int
    dropped_frames: int
    process_cpu_percent: float
    process_ram_mb: float
    canvas_coverage: tuple[CoverageBenchmark, ...]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return float(ordered[idx])


def _process_ram_mb() -> float:
    """Measure current process resident memory in MB without external dependencies."""
    if sys.platform.startswith("win"):
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = kernel32.GetCurrentProcess()
            get_mem = getattr(kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
            get_mem.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
            get_mem.restype = ctypes.c_int
            if get_mem(handle, ctypes.byref(counters), counters.cb):
                return counters.WorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            return 0.0
        return 0.0

    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux reports in KiB.
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return float(rss) / divisor
    except Exception:
        return 0.0


class _SyntheticFrameSource:
    """Deterministic 30 FPS synthetic BGR source for reproducible offline benchmarks."""

    def __init__(self, width: int, height: int, target_fps: float = 30.0) -> None:
        self.width = width
        self.height = height
        self.period = 1.0 / max(target_fps, 1.0)
        self._next_tick = time.perf_counter()
        self._frame_a = np.full((height, width, 3), 115, dtype=np.uint8)
        cv2.circle(self._frame_a, (width // 2, height // 2), 90, (140, 160, 190), -1)
        self._frame_b = self._frame_a.copy()
        cv2.circle(self._frame_b, (width // 2 + 12, height // 2), 90, (145, 165, 195), -1)
        self._toggle = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        now = time.perf_counter()
        sleep_s = self._next_tick - now
        if sleep_s > 0.0:
            time.sleep(sleep_s)
        self._next_tick = max(time.perf_counter(), self._next_tick + self.period)
        self._toggle = not self._toggle
        return True, self._frame_b if self._toggle else self._frame_a


def _synthetic_pose_landmarks(
    thumb: bool,
    index: bool,
    middle: bool,
    ring: bool,
    pinky: bool,
    mirror_x: bool = False,
    tilt_rad: float = 0.0,
) -> list[Landmark]:
    pts: list[tuple[float, float]] = [(0.50, 0.85)] * 21
    pts[0] = (0.50, 0.85)
    if thumb:
        pts[1:5] = [(0.43, 0.78), (0.37, 0.70), (0.31, 0.63), (0.25, 0.56)]
    else:
        pts[1:5] = [(0.44, 0.78), (0.43, 0.71), (0.47, 0.67), (0.52, 0.66)]

    for mcp_i, bx, ext in (
        (5, 0.43, index),
        (9, 0.49, middle),
        (13, 0.55, ring),
        (17, 0.61, pinky),
    ):
        by = 0.60
        pts[mcp_i] = (bx, by)
        if ext:
            pts[mcp_i + 1] = (bx, by - 0.10)
            pts[mcp_i + 2] = (bx, by - 0.18)
            pts[mcp_i + 3] = (bx, by - 0.25)
        else:
            pts[mcp_i + 1] = (bx, by - 0.05)
            pts[mcp_i + 2] = (bx, by + 0.02)
            pts[mcp_i + 3] = (bx, by + 0.06)

    if tilt_rad != 0.0:
        cx, cy = 0.50, 0.65
        cos_t, sin_t = math.cos(tilt_rad), math.sin(tilt_rad)
        pts = [
            (cx + (x - cx) * cos_t - (y - cy) * sin_t, cy + (x - cx) * sin_t + (y - cy) * cos_t)
            for x, y in pts
        ]
    if mirror_x:
        pts = [(1.0 - x, y) for x, y in pts]
    return [Landmark(x=x, y=y, z=0.0) for x, y in pts]


def benchmark_gesture_accuracy() -> tuple[float, int]:
    """Evaluate geometric + gesture classification accuracy on labelled poses."""
    labelled_cases = [
        ((False, True, False, False, False), Gesture.DRAW),
        ((True, True, False, False, False), Gesture.DRAW),
        ((False, True, True, False, False), Gesture.SELECT),
        ((False, False, False, False, False), Gesture.PAUSE),
        ((True, True, True, True, True), Gesture.CLEAR_HOLD),
        ((False, False, False, False, True), Gesture.IDLE),
        ((False, True, True, True, False), Gesture.IDLE),
    ]
    total = 0
    correct = 0
    for pose_tuple, expected in labelled_cases:
        for handedness, mirror_x in (("Right", False), ("Left", True)):
            for tilt in (0.0, 0.25, -0.25):
                lms = _synthetic_pose_landmarks(*pose_tuple, mirror_x=mirror_x, tilt_rad=tilt)
                states = detect_finger_states(lms, handedness=handedness)
                predicted = classify_hand_pose(states)
                total += 1
                if predicted == expected:
                    correct += 1
    accuracy = (correct / total) * 100.0 if total else 0.0
    return accuracy, total


def benchmark_stationary_jitter(min_cutoff: float, beta: float) -> tuple[float, float, float]:
    """Measure RMS fingertip jitter reduction on a synthetic stationary tremor trace."""
    rng = np.random.default_rng(seed=42)
    clock = [0.0]
    filt = OneEuroFilter2D(
        min_cutoff=min_cutoff,
        beta=beta,
        time_provider=lambda: clock[0],
    )
    raw_errors: list[float] = []
    smooth_errors: list[float] = []
    center_x, center_y = 640.0, 360.0

    for i in range(120):
        clock[0] += 1.0 / 30.0
        nx = float(rng.normal(0.0, 4.5))
        ny = float(rng.normal(0.0, 4.5))
        rx, ry = center_x + nx, center_y + ny
        sx, sy = filt.update(rx, ry)
        if i >= 10:
            raw_errors.append(nx * nx + ny * ny)
            smooth_errors.append((sx - center_x) ** 2 + (sy - center_y) ** 2)

    raw_rms = math.sqrt(sum(raw_errors) / len(raw_errors))
    smooth_rms = math.sqrt(sum(smooth_errors) / len(smooth_errors))
    reduction = max(0.0, (1.0 - smooth_rms / raw_rms) * 100.0) if raw_rms > 0 else 0.0
    return raw_rms, smooth_rms, reduction


def benchmark_tracking_recovery(debounce_frames: int = 3) -> tuple[float, int]:
    """Measure deterministic frames and time needed to recover tracking after loss."""
    clock = [0.0]
    engine = GestureEngine(debounce_frames=debounce_frames, time_provider=lambda: clock[0])
    draw_pose = FingerStates(False, True, False, False, False)

    # Active -> lost -> recover
    for _ in range(debounce_frames):
        clock[0] += 1.0 / 30.0
        engine.update(draw_pose)
    clock[0] += 1.0 / 30.0
    engine.update(None)

    recovery_start = clock[0]
    frames = 0
    while True:
        clock[0] += 1.0 / 30.0
        frames += 1
        state = engine.update(draw_pose)
        if state.is_drawing:
            break
    recovery_ms = (clock[0] - recovery_start) * 1000.0
    return recovery_ms, frames


def benchmark_canvas_coverage(width: int = 1280, height: int = 720, iterations: int = 40) -> tuple[CoverageBenchmark, ...]:
    """Benchmark DrawingEngine compositing across 0%, 25%, 50%, 75%, and 100% coverage."""
    engine = DrawingEngine(width=width, height=height)
    frame = np.full((height, width, 3), 120, dtype=np.uint8)
    dst = np.empty_like(frame)
    results: list[CoverageBenchmark] = []

    for pct in (0, 25, 50, 75, 100):
        engine.canvas.fill(0)
        rows = int(height * (pct / 100.0))
        if rows > 0:
            engine.canvas[:rows, :, :] = (255, 200, 0, 200)
        engine.sync_cache_full()

        samples_ms: list[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            engine.composite_onto(frame, dst=dst)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)

        avg_ms = sum(samples_ms) / len(samples_ms)
        p95_ms = _percentile(samples_ms, 95.0)
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        results.append(
            CoverageBenchmark(
                coverage_percent=pct,
                avg_ms=round(avg_ms, 3),
                p95_ms=round(p95_ms, 3),
                throughput_fps=round(fps, 1),
            )
        )
    return tuple(results)


def run_benchmark(
    preset: QualityPreset | str = QualityPreset.BALANCED,
    width: int = 1280,
    height: int = 720,
    frames: int = 60,
    model_path: str | Path = "models/hand_landmarker.task",
    camera_index: int | None = None,
    video_path: str | Path | None = None,
) -> BenchmarkReport:
    """Execute full reproducible AirCanvas benchmark and return a structured report."""
    cfg = resolve_preset_config(preset)
    preprocessor = AdaptivePreprocessor(
        enabled=cfg.adaptive_preprocessing,
        target_width=cfg.inference_width,
        target_height=cfg.inference_height,
    )

    # Measure preprocessing latency on well-lit and low-light inputs.
    bright_frame = np.full((height, width, 3), 130, dtype=np.uint8)
    dark_frame = np.full((height, width, 3), 30, dtype=np.uint8)
    prep_bright_samples: list[float] = []
    prep_dark_samples: list[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        preprocessor.process(bright_frame)
        prep_bright_samples.append((time.perf_counter() - t0) * 1000.0)

        prep_enabled = AdaptivePreprocessor(
            enabled=True,
            target_width=cfg.inference_width,
            target_height=cfg.inference_height,
        )
        t0 = time.perf_counter()
        prep_enabled.process(dark_frame)
        prep_dark_samples.append((time.perf_counter() - t0) * 1000.0)

    # Setup frame source (never saves webcam footage).
    cap_to_release = None
    if video_path is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open supplied test recording: {video_path}")
        cap_to_release = cap
        source_mode = f"recording:{Path(video_path).name}"
        frame_source = cap
    elif camera_index is not None:
        from core.camera import WebcamCapture

        cam = WebcamCapture(device_index=camera_index, width=width, height=height, target_fps=30)
        if not cam.open():
            raise RuntimeError(f"Failed to open camera index {camera_index}")
        cap_to_release = cam
        source_mode = f"live_camera:{camera_index}"
        frame_source = cam
    else:
        source_mode = "synthetic_30fps"
        frame_source = _SyntheticFrameSource(width=width, height=height, target_fps=30.0)

    tracker = HandTracker(
        model_path=model_path,
        num_hands=1,
        min_detection_confidence=cfg.min_detection_confidence,
        min_presence_confidence=cfg.min_presence_confidence,
        min_tracking_confidence=cfg.min_tracking_confidence,
        running_mode="VIDEO",
    )
    drawing = DrawingEngine(width=width, height=height)
    # Draw realistic strokes covering ~40% of canvas bounding box during end-to-end bench.
    for row_y in range(120, height - 120, 40):
        drawing.start_stroke(120, row_y)
        drawing.continue_stroke(width - 120, row_y)
        drawing.end_stroke()

    dst_buf = np.empty((height, width, 3), dtype=np.uint8)
    pipeline = AsyncVisionPipeline(
        camera=frame_source,
        tracker=tracker,
        preprocessor=preprocessor,
    )

    inf_samples: list[float] = []
    render_samples: list[float] = []
    e2e_samples: list[float] = []
    render_fps_timestamps: list[float] = []

    cpu_t0 = time.process_time()
    wall_t0 = time.perf_counter()
    pipeline.start()
    try:
        seen_id = 0
        last_snap_id = -1
        processed = 0
        while processed < frames:
            queued, eof = pipeline.wait_for_display_frame(last_seen_id=seen_id, timeout=0.1)
            if queued is None or queued.frame_id == seen_id:
                if eof:
                    break
                continue
            seen_id = queued.frame_id

            t_r0 = time.perf_counter()
            drawing.composite_onto(queued.frame_bgr, dst=dst_buf)
            t_r1 = time.perf_counter()
            render_ms = (t_r1 - t_r0) * 1000.0
            render_samples.append(render_ms)
            render_fps_timestamps.append(t_r1)

            snap, _ = pipeline.get_latest_inference()
            if snap is not None and snap.frame_id != last_snap_id:
                last_snap_id = snap.frame_id
                inf_samples.append(snap.inference_ms)
                e2e_samples.append((snap.completed_timestamp - snap.capture_timestamp) * 1000.0)
            processed += 1
    finally:
        pipeline.stop()
        tracker.close()
        if cap_to_release is not None:
            cap_to_release.release()

    wall_elapsed = max(time.perf_counter() - wall_t0, 1e-6)
    cpu_elapsed = max(time.process_time() - cpu_t0, 0.0)
    cpu_pct = (cpu_elapsed / wall_elapsed) * 100.0

    cam_fps = pipeline.camera_fps
    inf_fps = pipeline.inference_fps
    if len(render_fps_timestamps) >= 2:
        span = render_fps_timestamps[-1] - render_fps_timestamps[0]
        ren_fps = (len(render_fps_timestamps) - 1) / span if span > 0 else 0.0
    else:
        ren_fps = 0.0

    raw_rms, smooth_rms, jitter_red = benchmark_stationary_jitter(
        cfg.smoothing_min_cutoff, cfg.smoothing_beta
    )
    gesture_acc, gesture_n = benchmark_gesture_accuracy()
    rec_ms, rec_frames = benchmark_tracking_recovery()
    coverage = benchmark_canvas_coverage(width=width, height=height)

    return BenchmarkReport(
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        app_version="0.1.2",
        preset=cfg.tier.value,
        resolution=f"{width}x{height}",
        source_mode=source_mode,
        os_platform=platform.platform(),
        architecture=platform.machine(),
        processor=platform.processor() or "unknown",
        cpu_count=os.cpu_count() or 1,
        python_version=platform.python_version(),
        opencv_version=cv2.__version__,
        mediapipe_version=mp.__version__,
        numpy_version=np.__version__,
        camera_fps=round(cam_fps, 2),
        inference_fps=round(inf_fps, 2),
        rendering_fps=round(ren_fps, 2),
        inference_avg_ms=round(sum(inf_samples) / max(len(inf_samples), 1), 2),
        inference_p95_ms=round(_percentile(inf_samples, 95.0), 2),
        rendering_avg_ms=round(sum(render_samples) / max(len(render_samples), 1), 3),
        rendering_p95_ms=round(_percentile(render_samples, 95.0), 3),
        end_to_end_avg_ms=round(sum(e2e_samples) / max(len(e2e_samples), 1), 2),
        end_to_end_p95_ms=round(_percentile(e2e_samples, 95.0), 2),
        preprocessing_avg_ms=round(sum(prep_bright_samples) / len(prep_bright_samples), 3),
        preprocessing_low_light_avg_ms=round(sum(prep_dark_samples) / len(prep_dark_samples), 3),
        raw_jitter_rms_px=round(raw_rms, 3),
        smoothed_jitter_rms_px=round(smooth_rms, 3),
        jitter_reduction_percent=round(jitter_red, 2),
        gesture_accuracy_percent=round(gesture_acc, 2),
        gesture_samples=gesture_n,
        tracking_recovery_ms=round(rec_ms, 2),
        tracking_recovery_frames=rec_frames,
        dropped_frames=pipeline.dropped_frames,
        process_cpu_percent=round(cpu_pct, 1),
        process_ram_mb=round(_process_ram_mb(), 1),
        canvas_coverage=coverage,
    )


def export_report_json(report: BenchmarkReport, path: str | Path) -> Path:
    """Write BenchmarkReport to a formatted JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return target


def export_report_csv(report: BenchmarkReport, path: str | Path) -> Path:
    """Write flattened BenchmarkReport summary and coverage table to CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(report)
    coverage = data.pop("canvas_coverage")
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key, value in data.items():
            writer.writerow([key, value])
        for entry in coverage:
            pct = entry["coverage_percent"]
            writer.writerow([f"coverage_{pct}pct_avg_ms", entry["avg_ms"]])
            writer.writerow([f"coverage_{pct}pct_p95_ms", entry["p95_ms"]])
            writer.writerow([f"coverage_{pct}pct_fps", entry["throughput_fps"]])
    return target
