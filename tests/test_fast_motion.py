"""Comprehensive fast-motion tracking, gesture, smoothing, and stroke tests (v0.1.3)."""

import math
import time
import numpy as np
import pytest

from core.drawing_engine import DrawingEngine
from core.gesture_engine import Gesture, GestureEngine
from core.hand_tracker import FingerStates, HandDetection, HandTracker, Landmark
from core.pipeline import AsyncVisionPipeline
from core.presets import QualityPreset, resolve_preset_config
from core.smoothing import OneEuroFilter2D
from main import AirCanvasApp

DRAW_POSE = FingerStates(False, True, False, False, False)
SELECT_POSE = FingerStates(False, True, True, False, False)
IDLE_POSE = FingerStates(False, False, False, False, True)


def _run_trajectory(
    points: list[tuple[float, float]],
    fps: float = 24.0,
    hand_size_norm: float = 0.18,
    preset: QualityPreset = QualityPreset.FAST_MOTION,
) -> tuple[list[tuple[float, float]], OneEuroFilter2D]:
    cfg = resolve_preset_config(preset)
    filt = OneEuroFilter2D(
        min_cutoff=cfg.smoothing_min_cutoff,
        beta=cfg.smoothing_beta,
        d_cutoff=cfg.smoothing_d_cutoff,
        max_diag_speeds_per_sec=cfg.max_diag_speeds_per_sec,
    )
    dt = 1.0 / fps
    ts = 1.0
    outputs: list[tuple[float, float]] = []
    for x, y in points:
        ts += dt
        outputs.append(
            filt.update(
                x,
                y,
                timestamp=ts,
                canvas_width=1280,
                canvas_height=720,
                hand_size_norm=hand_size_norm,
                landmark_consistent=True,
            )
        )
    return outputs, filt


@pytest.mark.parametrize(
    "name,points",
    [
        ("horizontal_gt220", [(80 + i * 250, 360) for i in range(5)]),
        ("vertical_gt220", [(640, 60 + i * 160) for i in range(4)]),
        ("diagonal_gt220", [(100 + i * 220, 80 + i * 140) for i in range(5)]),
    ],
)
def test_rapid_linear_movements_exceeding_220px_zero_rejections(name, points):
    outputs, filt = _run_trajectory(points, fps=24.0)
    assert filt.rejected_jumps == 0, f"{name} unexpectedly rejected valid samples"
    assert filt.accepted_samples == len(points)
    # Filtered endpoint must track closely with low lag (< 35px at 24fps).
    assert math.hypot(outputs[-1][0] - points[-1][0], outputs[-1][1] - points[-1][1]) < 35.0


def test_fast_circle_and_curve_continuity():
    # Fast circle (~1.5 revolutions/sec at 24 FPS -> large chord steps)
    pts = []
    for i in range(18):
        angle = i * (2.0 * math.pi / 16.0)
        pts.append((640.0 + 260.0 * math.cos(angle), 360.0 + 220.0 * math.sin(angle)))

    outputs, filt = _run_trajectory(pts, fps=24.0)
    assert filt.rejected_jumps == 0

    engine = DrawingEngine(width=1280, height=720, brush_thickness=8, curve_interpolation=True)
    engine.start_stroke(*outputs[0])
    for pt in outputs[1:]:
        engine.continue_stroke(*pt)
    engine.end_stroke()

    # Curve should form a continuous non-broken ring around the circle perimeter.
    assert engine.has_content()
    mid_arc_alpha = engine.canvas[int(360 + 220 * math.sin(0.4)), int(640 + 260 * math.cos(0.4)), 3]
    # Check nearby neighborhood has painted pixels
    roi = engine.canvas[340:590, 620:910, 3]
    assert np.count_nonzero(roi) > 300


def test_zigzag_and_sudden_direction_changes_minimal_overshoot():
    # Sharp alternating vertical reversals (zigzag)
    pts = [(150.0 + i * 110.0, 150.0 if i % 2 == 0 else 550.0) for i in range(9)]
    outputs, filt = _run_trajectory(pts, fps=30.0)
    assert filt.rejected_jumps == 0

    # Ensure no wild overshoot outside [110, 590] in Y
    ys = [y for _, y in outputs]
    assert min(ys) >= 120.0
    assert max(ys) <= 580.0

    # Draw zigzag onto canvas and ensure corners exist without breaking stroke
    engine = DrawingEngine(width=1280, height=720, curve_interpolation=True)
    engine.start_stroke(*outputs[0])
    for pt in outputs[1:]:
        engine.continue_stroke(*pt)
    engine.end_stroke()
    assert engine.has_content()


@pytest.mark.parametrize("hand_size", [0.08, 0.18, 0.35])
@pytest.mark.parametrize("fps", [15.0, 24.0, 30.0, 60.0])
def test_adaptive_validation_across_hand_sizes_and_frame_rates(hand_size, fps):
    # Cross 1000 px smoothly over 0.4s regardless of inference frame rate
    num_steps = max(5, int(round(0.4 * fps)))
    pts = [(100.0 + (1000.0 * i / (num_steps - 1)), 360.0) for i in range(num_steps)]
    outputs, filt = _run_trajectory(pts, fps=fps, hand_size_norm=hand_size)
    assert filt.rejected_jumps == 0
    assert abs(outputs[-1][0] - 1100.0) < 40.0


def test_isolated_erroneous_jump_rejected_while_consistent_motion_accepted():
    filt = OneEuroFilter2D(
        min_cutoff=1.45,
        beta=0.08,
        d_cutoff=2.2,
        max_diag_speeds_per_sec=6.5,
        outlier_confirm_frames=2,
    )
    dt = 1.0 / 30.0
    t = 1.0
    filt.update(200.0, 360.0, timestamp=t, hand_size_norm=0.18, landmark_consistent=True)
    t += dt
    filt.update(280.0, 360.0, timestamp=t, hand_size_norm=0.18, landmark_consistent=True)

    # Single-frame impossible spike (> 950 px in 33 ms with inconsistent geometry)
    t += dt
    sx, sy = filt.update(
        1250.0,
        50.0,
        timestamp=t,
        hand_size_norm=0.18,
        landmark_consistent=False,
    )
    assert filt.rejected_jumps == 1
    assert sx < 320.0

    # Recovery to valid trajectory continues smoothly
    t += dt
    rx, _ = filt.update(360.0, 360.0, timestamp=t, hand_size_norm=0.18, landmark_consistent=True)
    assert rx > 320.0


def test_temporary_tracking_loss_never_connects_unrelated_positions():
    engine = DrawingEngine(width=640, height=480, brush_thickness=8)
    gesture = GestureEngine(debounce_frames=2)

    # Draw left segment
    for i, x in enumerate((80, 120, 160, 200)):
        st = gesture.update(DRAW_POSE, timestamp=i * 0.03)
        if st.stroke_action == "start":
            engine.start_stroke(x, 240)
        elif st.is_drawing:
            engine.continue_stroke(x, 240)

    # Temporary tracking loss
    lost = gesture.update(None, timestamp=0.15)
    assert lost.stroke_action == "end"
    engine.end_stroke()

    # Re-acquire far on the right side
    for i, x in enumerate((460, 500, 540)):
        st = gesture.update(DRAW_POSE, timestamp=0.20 + i * 0.03)
        if st.stroke_action == "start":
            engine.start_stroke(x, 240)
        elif st.is_drawing:
            engine.continue_stroke(x, 240)
    engine.end_stroke()

    # Middle gap (x=300..360) must remain completely empty!
    assert np.all(engine.canvas[230:250, 260:400, 3] == 0)


def test_accidental_one_frame_blur_during_drawing_vs_intentional_switch():
    ge = GestureEngine(debounce_frames=2, draw_idle_grace_frames=1)
    ge.update(DRAW_POSE, timestamp=0.0)
    s_start = ge.update(DRAW_POSE, timestamp=0.03)
    assert s_start.is_drawing

    # 1-frame IDLE motion-blur flicker should NOT shatter the stroke
    s_blur = ge.update(IDLE_POSE, timestamp=0.06)
    assert s_blur.is_drawing

    # Recovering to DRAW keeps stroke continuous
    s_rec = ge.update(DRAW_POSE, timestamp=0.09)
    assert s_rec.is_drawing and s_rec.stroke_action == "continue"

    # Intentionally switching to SELECT immediately breaks drawing
    s_sel = ge.update(SELECT_POSE, timestamp=0.12)
    assert not s_sel.is_drawing and s_sel.stroke_action == "end"


class _BurstMockSource:
    def __init__(self, count: int = 8) -> None:
        self._rem = count
        self._frame = np.full((270, 480, 3), 110, dtype=np.uint8)

    def read(self):
        if self._rem <= 0:
            return False, None
        self._rem -= 1
        time.sleep(0.008)
        return True, self._frame


def test_async_pipeline_preserves_chronological_snapshots_without_duplicates():
    tracker = HandTracker(model_path="models/hand_landmarker.task", running_mode="VIDEO")
    source = _BurstMockSource(count=8)
    pipeline = AsyncVisionPipeline(camera=source, tracker=tracker, stale_timeout_seconds=1.0)
    seen_ids: list[int] = []
    try:
        pipeline.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            fresh, _, _, _ = pipeline.pop_completed_snapshots()
            for snap in fresh:
                seen_ids.append(snap.frame_id)
            _, eof = pipeline.wait_for_display_frame(last_seen_id=0, timeout=0.02)
            if eof and len(seen_ids) > 0:
                time.sleep(0.08)
                fresh2, _, _, _ = pipeline.pop_completed_snapshots()
                seen_ids.extend(s.frame_id for s in fresh2)
                break
        assert len(seen_ids) >= 1
        assert seen_ids == sorted(seen_ids)
        assert len(seen_ids) == len(set(seen_ids))
    finally:
        pipeline.stop(timeout=2.0)
        tracker.close()


def test_fast_motion_preset_and_debug_counters(tmp_path):
    cfg = resolve_preset_config("fast_motion")
    assert cfg.tier == QualityPreset.FAST_MOTION
    assert cfg.max_diag_speeds_per_sec >= 8.0

    app = AirCanvasApp(
        width=640,
        height=360,
        preset=QualityPreset.FAST_MOTION,
        debug=True,
        export_dir=tmp_path,
    )
    try:
        frame = np.full((360, 640, 3), 100, dtype=np.uint8)
        out = app.process_frame(frame, timestamp_ms=50)
        assert out.shape == (360, 640, 3)
        assert app.debug_counters.processed_inferences == 1
    finally:
        app.close()
