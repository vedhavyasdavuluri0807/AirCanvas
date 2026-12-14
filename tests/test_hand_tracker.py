"""Tests for geometric finger-state detection and CPU HandTracker."""

import math
from pathlib import Path
import numpy as np
import pytest

from core.gesture_engine import Gesture, classify_hand_pose
from core.hand_tracker import (
    FingerStates,
    HandDetection,
    HandTracker,
    Landmark,
    compute_hand_size_and_consistency,
    detect_finger_states,
)
from main import AirCanvasApp


def _make_hand_landmarks(
    thumb_ext: bool,
    index_ext: bool,
    middle_ext: bool,
    ring_ext: bool,
    pinky_ext: bool,
    mirror_x: bool = False,
) -> list[Landmark]:
    """Synthesize a realistic 21-landmark hand pose for testing."""
    pts: list[tuple[float, float]] = [(0.50, 0.85)] * 21

    # Wrist
    pts[0] = (0.50, 0.85)

    # Thumb (CMC, MCP, IP, TIP)
    if thumb_ext:
        pts[1] = (0.43, 0.78)
        pts[2] = (0.37, 0.70)
        pts[3] = (0.31, 0.63)
        pts[4] = (0.25, 0.56)
    else:
        pts[1] = (0.44, 0.78)
        pts[2] = (0.43, 0.71)
        pts[3] = (0.47, 0.67)
        pts[4] = (0.52, 0.66)

    def _set_finger(mcp_i: int, base_x: float, extended: bool) -> None:
        mcp_y = 0.60
        pts[mcp_i] = (base_x, mcp_y)
        if extended:
            pts[mcp_i + 1] = (base_x, mcp_y - 0.10)
            pts[mcp_i + 2] = (base_x, mcp_y - 0.18)
            pts[mcp_i + 3] = (base_x, mcp_y - 0.25)
        else:
            pts[mcp_i + 1] = (base_x, mcp_y - 0.05)
            pts[mcp_i + 2] = (base_x, mcp_y + 0.02)
            pts[mcp_i + 3] = (base_x, mcp_y + 0.06)

    _set_finger(5, 0.43, index_ext)
    _set_finger(9, 0.49, middle_ext)
    _set_finger(13, 0.55, ring_ext)
    _set_finger(17, 0.61, pinky_ext)

    if mirror_x:
        pts = [(1.0 - x, y) for x, y in pts]

    return [Landmark(x=x, y=y, z=0.0) for x, y in pts]


@pytest.mark.parametrize("handedness,mirror_x", [("Right", False), ("Left", True)])
@pytest.mark.parametrize(
    "pose",
    [
        (False, True, False, False, False),   # Draw (index)
        (False, True, True, False, False),    # Select (index + middle)
        (False, False, False, False, False),  # Closed fist
        (True, True, True, True, True),       # Open palm
    ],
)
def test_detect_finger_states_left_and_right(handedness, mirror_x, pose):
    lms = _make_hand_landmarks(*pose, mirror_x=mirror_x)
    states = detect_finger_states(lms, handedness=handedness)
    assert states == FingerStates(*pose)


def test_detect_finger_states_requires_21_landmarks():
    with pytest.raises(ValueError):
        detect_finger_states([Landmark(0.0, 0.0)] * 10)


def test_hand_tracker_initializes_cpu_and_handles_empty_frame():
    model_path = Path("models/hand_landmarker.task")
    assert model_path.is_file(), "hand_landmarker.task must exist in models/"

    with HandTracker(model_path=model_path, running_mode="VIDEO") as tracker:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = tracker.process(blank, timestamp_ms=10)
        assert detections == []
        assert tracker.select_primary_hand(detections) is None


def test_hand_tracker_missing_model_raises():
    with pytest.raises(FileNotFoundError):
        HandTracker(model_path="models/nonexistent_model.task")


def test_draw_landmarks_renders_without_error():
    lms = _make_hand_landmarks(True, True, True, True, True)
    px = tuple((int(lm.x * 640), int(lm.y * 480)) for lm in lms)
    det = HandDetection(
        handedness="Right",
        confidence=0.98,
        landmarks=tuple(lms),
        pixel_landmarks=px,
        index_tip=px[8],
        finger_states=FingerStates(True, True, True, True, True),
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = HandTracker.draw_landmarks(frame, det)
    assert out.shape == (480, 640, 3)
    assert np.any(out > 0)


def _make_3d_tilted_pointing_hand(
    mcp_pitch_deg: float = 0.0,
    mcp_yaw_deg: float = 0.0,
    pip_bend_deg: float = 0.0,
    dip_bend_deg: float = 0.0,
    hand_pitch_deg: float = 0.0,
    hand_roll_deg: float = 0.0,
    z_scale: float = 1.0,
    aspect_ratio: float = 16.0 / 9.0,
    middle_flat_fold: bool = False,
) -> list[Landmark]:
    """Synthesize a 3D pointing hand (index extended/tilted, others folded) for 16:9 frames."""
    pts: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * 21
    pts[0] = (0.0, 0.0, 0.0)
    pts[1:5] = [
        (-0.26, -0.32, 0.0),
        (-0.30, -0.60, -0.04),
        (-0.12, -0.78, -0.08),
        (0.10, -0.82, -0.10),
    ]
    pts[5] = (-0.28, -0.95, 0.0)
    pts[9] = (-0.06, -1.00, 0.0)
    pts[13] = (0.16, -0.95, 0.0)
    pts[17] = (0.36, -0.86, 0.0)

    def _seg(
        p0: tuple[float, float, float],
        length: float,
        pitch_deg: float,
        yaw_deg: float,
    ) -> tuple[float, float, float]:
        zr = math.radians(yaw_deg)
        pr = math.radians(pitch_deg)
        x0 = math.sin(zr)
        y0 = -math.cos(zr)
        return (
            p0[0] + length * x0,
            p0[1] + length * y0 * math.cos(pr),
            p0[2] + length * y0 * math.sin(pr) * z_scale,
        )

    pts[6] = _seg(pts[5], 0.42, mcp_pitch_deg, mcp_yaw_deg)
    pts[7] = _seg(pts[6], 0.30, mcp_pitch_deg + pip_bend_deg, mcp_yaw_deg)
    pts[8] = _seg(pts[7], 0.28, mcp_pitch_deg + pip_bend_deg + dip_bend_deg, mcp_yaw_deg)

    for idx_m in (9, 13, 17):
        bx, by, bz = pts[idx_m]
        if middle_flat_fold and idx_m == 9:
            pts[idx_m + 1] = _seg((bx, by, bz), 0.40, 145.0, 0.0)
            pts[idx_m + 2] = _seg(pts[idx_m + 1], 0.28, 165.0, 0.0)
            pts[idx_m + 3] = _seg(pts[idx_m + 2], 0.24, 180.0, 0.0)
        else:
            pts[idx_m + 1] = (bx, by - 0.18, bz - 0.12)
            pts[idx_m + 2] = (bx, by + 0.08, bz - 0.18)
            pts[idx_m + 3] = (bx, by + 0.25, bz - 0.08)

    rp, rr = math.radians(hand_pitch_deg), math.radians(hand_roll_deg)
    scale = 0.20
    out: list[Landmark] = []
    for x, y, z in pts:
        y1 = y * math.cos(rp) - z * math.sin(rp)
        z1 = y * math.sin(rp) + z * math.cos(rp)
        x2 = x * math.cos(rr) - y1 * math.sin(rr)
        y2 = x * math.sin(rr) + y1 * math.cos(rr)
        out.append(
            Landmark(
                x=0.50 + x2 * scale,
                y=0.72 + y2 * scale * aspect_ratio,
                z=z1 * scale,
            )
        )
    return out


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mcp_pitch_deg": 60.0},
        {"mcp_pitch_deg": 80.0},
        {"mcp_pitch_deg": 105.0},
        {"mcp_pitch_deg": 75.0, "pip_bend_deg": 20.0, "dip_bend_deg": 15.0, "z_scale": 0.5},
        {"mcp_yaw_deg": 90.0},
        {"mcp_yaw_deg": 115.0},
        {"hand_roll_deg": 90.0, "mcp_pitch_deg": 70.0},
        {"hand_pitch_deg": 75.0, "mcp_pitch_deg": 15.0},
    ],
)
def test_tilted_index_finger_still_classifies_as_draw(kwargs):
    aspect = 16.0 / 9.0
    lms = _make_3d_tilted_pointing_hand(aspect_ratio=aspect, **kwargs)
    states = detect_finger_states(lms, handedness="Right", aspect_ratio=aspect)
    assert states.index is True
    assert states.middle is False
    assert states.ring is False
    assert states.pinky is False
    assert classify_hand_pose(states) == Gesture.DRAW

    hand_size, consistent = compute_hand_size_and_consistency(lms, aspect_ratio=aspect)
    assert hand_size > 0.05
    assert consistent is True


def test_flat_folded_and_curled_fingers_remain_folded():
    aspect = 16.0 / 9.0
    lms = _make_3d_tilted_pointing_hand(
        mcp_pitch_deg=45.0,
        aspect_ratio=aspect,
        middle_flat_fold=True,
    )
    states = detect_finger_states(lms, handedness="Right", aspect_ratio=aspect)
    assert states.index is True
    assert states.middle is False
    assert states.ring is False
    assert states.pinky is False


def test_tilted_finger_continues_drawing_on_canvas(tmp_path):
    app = AirCanvasApp(
        width=1280,
        height=720,
        model_path="models/hand_landmarker.task",
        export_dir=tmp_path,
    )
    try:
        aspect = 1280.0 / 720.0
        tilts = [0.0, 30.0, 60.0, 80.0, 65.0, 45.0]
        ts = 1.0
        drawn_states = []
        for idx, pitch in enumerate(tilts):
            ts += 0.033
            lms = _make_3d_tilted_pointing_hand(
                mcp_pitch_deg=pitch,
                mcp_yaw_deg=idx * 15.0,
                pip_bend_deg=15.0,
                dip_bend_deg=10.0,
                aspect_ratio=aspect,
            )
            # Shift hand across canvas horizontally so stroke spans visible pixels
            shifted = tuple(
                Landmark(x=lm.x - 0.20 + idx * 0.08, y=lm.y, z=lm.z)
                for lm in lms
            )
            px = tuple((int(lm.x * 1279), int(lm.y * 719)) for lm in shifted)
            states = detect_finger_states(shifted, handedness="Right", aspect_ratio=aspect)
            hand_size, consistent = compute_hand_size_and_consistency(
                shifted, aspect_ratio=aspect
            )
            det = HandDetection(
                handedness="Right",
                confidence=0.95,
                landmarks=shifted,
                pixel_landmarks=px,
                index_tip=px[8],
                finger_states=states,
                hand_size=hand_size,
                geometry_consistent=consistent,
            )
            _, _, g_state = app._consume_inference_sample([det], ts, 1280, 720)
            drawn_states.append(g_state.is_drawing)

        assert all(drawn_states[2:])
        assert app.drawing_engine.has_content()
    finally:
        app.close()
