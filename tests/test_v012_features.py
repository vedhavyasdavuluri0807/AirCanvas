"""Tests for preprocessing, quality presets, async pipeline threading, and benchmark exports."""

import json
import time
import numpy as np

from core.benchmark import export_report_csv, export_report_json, run_benchmark
from core.hand_tracker import HandTracker
from core.pipeline import AsyncVisionPipeline, LatestFrameSlot
from core.preprocessing import AdaptivePreprocessor
from core.presets import AutoPresetController, QualityPreset


def test_adaptive_preprocessor_bypass_and_low_light():
    prep = AdaptivePreprocessor(enabled=True, target_width=640, target_height=360)

    # Well-lit textured frame should bypass enhancement.
    bright = np.tile(np.linspace(60, 210, 1280, dtype=np.uint8), (720, 1))
    bright_bgr = np.stack([bright, bright, bright], axis=2)
    bright_copy = bright_bgr.copy()
    res_bright = prep.process(bright_bgr)
    assert res_bright.bypassed is True
    assert res_bright.frame_bgr.shape == (360, 640, 3)
    assert np.array_equal(bright_bgr, bright_copy)

    # Very dark frame should trigger enhancement and increase luma without mutating input.
    dark_bgr = np.full((720, 1280, 3), 24, dtype=np.uint8)
    dark_copy = dark_bgr.copy()
    res_dark = prep.process(dark_bgr)
    assert res_dark.bypassed is False
    assert res_dark.frame_bgr.shape == (360, 640, 3)
    assert float(res_dark.frame_bgr.mean()) > float(dark_bgr.mean())
    assert np.array_equal(dark_bgr, dark_copy)


def test_auto_preset_controller_downgrades_and_upgrades():
    ctrl = AutoPresetController(requested_preset=QualityPreset.AUTO, window_size=5, cooldown_frames=1)
    assert ctrl.active_tier == QualityPreset.BALANCED

    # Low FPS triggers downgrade to PERFORMANCE.
    for _ in range(5):
        ctrl.observe(fps=18.0, frame_time_ms=52.0)
    assert ctrl.active_tier == QualityPreset.PERFORMANCE

    # Cooldown ticks once, then sustained 30 FPS upgrades back to BALANCED.
    ctrl.observe(fps=30.0, frame_time_ms=15.0)
    for _ in range(5):
        ctrl.observe(fps=30.0, frame_time_ms=15.0)
    assert ctrl.active_tier == QualityPreset.BALANCED


class _MockSource:
    def __init__(self, count: int = 12) -> None:
        self._remaining = count
        self._frame = np.full((360, 640, 3), 100, dtype=np.uint8)

    def read(self):
        if self._remaining <= 0:
            return False, None
        self._remaining -= 1
        time.sleep(0.01)
        return True, self._frame


def test_latest_frame_slot_drops_outdated_frames():
    slot = LatestFrameSlot()
    f = np.zeros((10, 10, 3), dtype=np.uint8)
    slot.put(f, timestamp=1.0)
    slot.put(f, timestamp=2.0)
    slot.put(f, timestamp=3.0)
    assert slot.submitted_count == 3
    assert slot.dropped_count == 2


def test_async_pipeline_runs_and_shuts_down_cleanly():
    tracker = HandTracker(model_path="models/hand_landmarker.task", running_mode="VIDEO")
    source = _MockSource(count=10)
    pipeline = AsyncVisionPipeline(camera=source, tracker=tracker, stale_timeout_seconds=0.5)
    try:
        pipeline.start()
        seen = 0
        frames_received = 0
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            queued, eof = pipeline.wait_for_display_frame(last_seen_id=seen, timeout=0.1)
            if queued is not None and queued.frame_id > seen:
                seen = queued.frame_id
                frames_received += 1
            if eof and frames_received >= 10:
                break
        assert frames_received == 10
    finally:
        pipeline.stop(timeout=2.0)
        tracker.close()
        assert not pipeline.is_running


def test_benchmark_runner_and_exports(tmp_path):
    report = run_benchmark(preset=QualityPreset.PERFORMANCE, width=640, height=360, frames=12)
    assert report.gesture_accuracy_percent == 100.0
    assert report.jitter_reduction_percent > 50.0
    assert len(report.canvas_coverage) == 5
    assert [c.coverage_percent for c in report.canvas_coverage] == [0, 25, 50, 75, 100]

    json_file = export_report_json(report, tmp_path / "bench.json")
    csv_file = export_report_csv(report, tmp_path / "bench.csv")
    parsed = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed["app_version"] == "0.1.2"
    assert parsed["preset"] == "performance"
    assert csv_file.is_file()
