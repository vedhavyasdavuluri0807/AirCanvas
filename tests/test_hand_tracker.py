"""Tests for geometric finger-state detection and CPU HandTracker."""

from pathlib import Path
import numpy as np
import pytest

from core.hand_tracker import (
    FingerStates,
    HandDetection,
    HandTracker,
    Landmark,
    detect_finger_states,
)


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
