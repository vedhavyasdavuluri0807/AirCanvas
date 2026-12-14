"""Tests for two-hand heart, finger-heart, reaction gestures, and EmojiEffectsEngine."""

import numpy as np
import pytest

from core.effects import EmojiEffectsEngine
from core.gesture_engine import Gesture, GestureEngine, classify_hand_pose
from core.hand_tracker import (
    FingerStates,
    HandDetection,
    Landmark,
    detect_finger_states,
    detect_single_hand_pose_override,
    detect_two_hand_heart,
)
from main import AirCanvasApp


def _make_blank_landmarks() -> list[Landmark]:
    return [Landmark(0.5, 0.5, 0.0) for _ in range(21)]


def _make_hand_detection_for_two_hand_heart(side: str) -> HandDetection:
    """Construct realistic Left/Right half of a two-hand heart in normalized 16:9 space."""
    sign = -1.0 if side == "Left" else 1.0
    cx = 0.50
    pts: list[tuple[float, float]] = [(cx, 0.50)] * 21

    # Wrist wide apart, thumb tips meet at bottom center (0.50, 0.62)
    pts[0] = (cx + sign * 0.16, 0.68)
    pts[1] = (cx + sign * 0.11, 0.66)
    pts[2] = (cx + sign * 0.07, 0.64)
    pts[3] = (cx + sign * 0.04, 0.63)
    pts[4] = (cx + sign * 0.015, 0.62)

    # Index/middle knuckles spread forming heart lobes, tips curve inward to meet at top (0.50, 0.36)
    pts[5] = (cx + sign * 0.12, 0.44)
    pts[6] = (cx + sign * 0.09, 0.35)
    pts[7] = (cx + sign * 0.045, 0.33)
    pts[8] = (cx + sign * 0.012, 0.36)

    pts[9] = (cx + sign * 0.13, 0.47)
    pts[10] = (cx + sign * 0.095, 0.37)
    pts[11] = (cx + sign * 0.05, 0.35)
    pts[12] = (cx + sign * 0.015, 0.38)

    for m, yoff in ((13, 0.52), (17, 0.57)):
        pts[m] = (cx + sign * 0.14, yoff)
        pts[m + 1] = (cx + sign * 0.10, yoff - 0.03)
        pts[m + 2] = (cx + sign * 0.06, yoff - 0.01)
        pts[m + 3] = (cx + sign * 0.03, yoff + 0.02)

    lms = tuple(Landmark(x=x, y=y, z=0.0) for x, y in pts)
    px = tuple((int(x * 1279), int(y * 719)) for x, y in pts)
    return HandDetection(
        handedness=side,
        confidence=0.95,
        landmarks=lms,
        pixel_landmarks=px,
        index_tip=px[8],
        finger_states=FingerStates(True, False, False, False, False),
    )


def _make_finger_heart_landmarks() -> list[Landmark]:
    """Construct a one-hand Korean finger-heart pose (thumb & index crossed above knuckle)."""
    pts = [(0.50, 0.80)] * 21
    pts[0] = (0.50, 0.82)
    # Thumb raised & angled across toward index tip
    pts[1] = (0.44, 0.74)
    pts[2] = (0.41, 0.65)
    pts[3] = (0.44, 0.57)
    pts[4] = (0.47, 0.51)
    # Index raised past knuckle and pinched/crossed near thumb tip
    pts[5] = (0.45, 0.61)
    pts[6] = (0.45, 0.52)
    pts[7] = (0.46, 0.49)
    pts[8] = (0.475, 0.515)
    # Middle, ring, pinky folded
    for m, bx in ((9, 0.50), (13, 0.55), (17, 0.60)):
        pts[m] = (bx, 0.61)
        pts[m + 1] = (bx, 0.57)
        pts[m + 2] = (bx, 0.65)
        pts[m + 3] = (bx, 0.69)
    return [Landmark(x=x, y=y, z=0.0) for x, y in pts]


def test_two_hand_heart_detection_and_rejection():
    left = _make_hand_detection_for_two_hand_heart("Left")
    right = _make_hand_detection_for_two_hand_heart("Right")
    detected, center = detect_two_hand_heart([left, right], aspect_ratio=16.0 / 9.0)
    assert detected is True
    assert center is not None
    assert 0.45 <= center[0] <= 0.55
    assert 0.45 <= center[1] <= 0.55

    # Two hands far apart should NOT trigger two-hand heart
    shifted_right = HandDetection(
        handedness="Right",
        confidence=0.95,
        landmarks=tuple(Landmark(lm.x + 0.30, lm.y, lm.z) for lm in right.landmarks),
        pixel_landmarks=right.pixel_landmarks,
        index_tip=right.index_tip,
        finger_states=right.finger_states,
    )
    detected_far, _ = detect_two_hand_heart([left, shifted_right], aspect_ratio=16.0 / 9.0)
    assert detected_far is False


def test_finger_heart_ok_and_thumbs_up_pose_overrides():
    fh_lms = _make_finger_heart_landmarks()
    fh_states = FingerStates(False, False, False, False, False)
    assert detect_single_hand_pose_override(fh_lms, fh_states, aspect_ratio=1.0) == "HEART"

    # Closed fist (index tip curled near palm) must NOT trigger finger heart
    fist_lms = _make_blank_landmarks()
    fist_lms[0] = Landmark(0.50, 0.85)
    fist_lms[1] = Landmark(0.44, 0.78)
    fist_lms[4] = Landmark(0.47, 0.68)
    fist_lms[5] = Landmark(0.45, 0.62)
    fist_lms[6] = Landmark(0.45, 0.58)
    fist_lms[8] = Landmark(0.46, 0.66)
    fist_lms[9] = Landmark(0.50, 0.62)
    fist_lms[17] = Landmark(0.59, 0.64)
    assert detect_single_hand_pose_override(fist_lms, fh_states, aspect_ratio=1.0) is None

    # OK sign: thumb+index pinched with middle/ring/pinky extended
    ok_states = FingerStates(True, False, True, True, True)
    assert detect_single_hand_pose_override(fh_lms, ok_states, aspect_ratio=1.0) == "OK"

    # Thumbs-up orientation check
    thumb_up_lms = _make_blank_landmarks()
    thumb_up_lms[0] = Landmark(0.50, 0.70)
    thumb_up_lms[1] = Landmark(0.48, 0.62)
    thumb_up_lms[3] = Landmark(0.48, 0.50)
    thumb_up_lms[4] = Landmark(0.48, 0.42)
    thumb_up_lms[5] = Landmark(0.54, 0.60)
    thumb_up_lms[9] = Landmark(0.55, 0.64)
    thumb_up_lms[17] = Landmark(0.55, 0.72)
    thumb_only = FingerStates(True, False, False, False, False)
    assert detect_single_hand_pose_override(thumb_up_lms, thumb_only, aspect_ratio=1.0) is None

    # Sideways resting thumb should suppress THUMBS_UP to IDLE
    thumb_side_lms = list(thumb_up_lms)
    thumb_side_lms[3] = Landmark(0.40, 0.62)
    thumb_side_lms[4] = Landmark(0.32, 0.62)
    assert detect_single_hand_pose_override(thumb_side_lms, thumb_only, aspect_ratio=1.0) == "IDLE"


def test_classify_new_reaction_gestures_and_draw_guard():
    assert classify_hand_pose(FingerStates(True, False, False, False, False)) == Gesture.THUMBS_UP
    assert classify_hand_pose(FingerStates(True, True, False, False, True)) == Gesture.LOVE
    assert classify_hand_pose(FingerStates(False, True, False, False, True)) == Gesture.ROCK
    assert classify_hand_pose(FingerStates(True, False, False, False, True)) == Gesture.PARTY
    assert classify_hand_pose(FingerStates(False, False, True, False, False)) == Gesture.MIDDLE_FINGER
    assert classify_hand_pose(FingerStates(True, False, True, False, False)) == Gesture.MIDDLE_FINGER

    ge = GestureEngine(debounce_frames=2, post_select_extra_frames=2)
    ge.update(FingerStates(True, True, False, False, True), timestamp=0.0)
    s_love = ge.update(FingerStates(True, True, False, False, True), timestamp=0.03)
    assert s_love.active_gesture == Gesture.LOVE
    assert s_love.is_reaction is True
    assert not s_love.is_drawing

    # Switching from LOVE back to DRAW enforces post-reaction guard frames
    draw_pose = FingerStates(False, True, False, False, False)
    for idx in range(3):
        st = ge.update(draw_pose, timestamp=0.06 + idx * 0.03)
        assert not st.is_drawing
    st_draw = ge.update(draw_pose, timestamp=0.15)
    assert st_draw.is_drawing


def test_emoji_effects_engine_spawns_renders_and_expires():
    clock = [10.0]
    fx = EmojiEffectsEngine(max_particles=24, emit_interval=0.10, time_provider=lambda: clock[0], seed=7)

    spawned = fx.emit_for_gesture(Gesture.HEART, (320, 240))
    assert spawned == 7
    assert fx.active_count == 7

    # Throttled until emit_interval elapses
    assert fx.emit_for_gesture(Gesture.HEART, (320, 240)) == 0
    clock[0] += 0.12
    assert fx.emit_for_gesture(Gesture.HEART, (320, 240)) == 1
    assert fx.active_count == 8

    # Renders colorful pixels onto frame
    clock[0] += 0.25
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = fx.update_and_render(frame)
    assert np.any(out > 0)

    # All particles expire cleanly after lifetime
    clock[0] += 3.0
    frame2 = np.zeros((480, 640, 3), dtype=np.uint8)
    fx.update_and_render(frame2)
    assert fx.active_count == 0


@pytest.mark.parametrize(
    "gesture,finger_states",
    [
        (Gesture.THUMBS_UP, FingerStates(True, False, False, False, False)),
        (Gesture.LOVE, FingerStates(True, True, False, False, True)),
        (Gesture.ROCK, FingerStates(False, True, False, False, True)),
        (Gesture.PARTY, FingerStates(True, False, False, False, True)),
        (Gesture.MIDDLE_FINGER, FingerStates(False, False, True, False, False)),
    ],
)
def test_app_emits_emojis_for_reaction_gestures_without_drawing_strokes(
    tmp_path, gesture, finger_states
):
    app = AirCanvasApp(
        width=640,
        height=360,
        model_path="models/hand_landmarker.task",
        export_dir=tmp_path,
    )
    try:
        lms = _make_blank_landmarks()
        lms[0] = Landmark(0.50, 0.72)
        lms[1] = Landmark(0.46, 0.64)
        lms[3] = Landmark(0.45, 0.52)
        lms[4] = Landmark(0.45, 0.42)
        lms[5] = Landmark(0.52, 0.58)
        lms[8] = Landmark(0.52, 0.42)
        lms[9] = Landmark(0.55, 0.58)
        lms[17] = Landmark(0.60, 0.62)
        px = tuple((int(lm.x * 639), int(lm.y * 359)) for lm in lms)
        det = HandDetection(
            handedness="Right",
            confidence=0.95,
            landmarks=tuple(lms),
            pixel_landmarks=px,
            index_tip=px[8],
            finger_states=finger_states,
        )

        ts = 1.0
        for _ in range(4):
            ts += 0.03
            _, _, st = app._consume_inference_sample([det], ts, 640, 360)

        assert st.active_gesture == gesture
        assert not app.drawing_engine.has_content()
        assert app.effects.active_count > 0

        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        rendered = app._render_composite(
            frame_bgr=blank,
            detections=[det],
            primary=det,
            cursor_pos=(320, 180),
            gesture_state=st,
            tracking_status="TRACKING",
            render_fps=30.0,
            cam_fps=30.0,
            inf_fps=30.0,
        )
        assert rendered.shape == (360, 640, 3)
        assert np.any(rendered > 0)
    finally:
        app.close()


def test_app_two_hand_heart_spawns_heart_emojis(tmp_path):
    app = AirCanvasApp(
        width=1280,
        height=720,
        model_path="models/hand_landmarker.task",
        export_dir=tmp_path,
    )
    try:
        left = _make_hand_detection_for_two_hand_heart("Left")
        right = _make_hand_detection_for_two_hand_heart("Right")
        ts = 2.0
        for _ in range(4):
            ts += 0.03
            _, _, st = app._consume_inference_sample([left, right], ts, 1280, 720)

        assert st.active_gesture == Gesture.HEART
        assert app._heart_overlay_center is not None
        assert app.effects.active_count >= 7
        assert not app.drawing_engine.has_content()
    finally:
        app.close()


def _make_simple_detection(
    side: str,
    wx: float,
    wy: float,
    finger_states: FingerStates,
    confidence: float = 0.90,
) -> HandDetection:
    lms = _make_blank_landmarks()
    lms[0] = Landmark(wx, wy)
    lms[1] = Landmark(wx - 0.04, wy - 0.06)
    lms[3] = Landmark(wx - 0.06, wy - 0.12)
    lms[4] = Landmark(wx - 0.08, wy - 0.16)
    lms[5] = Landmark(wx - 0.02, wy - 0.16)
    lms[6] = Landmark(wx - 0.02, wy - 0.24)
    lms[8] = Landmark(wx - 0.02, wy - 0.34)
    lms[9] = Landmark(wx + 0.02, wy - 0.17)
    lms[17] = Landmark(wx + 0.08, wy - 0.13)
    px = tuple((int(lm.x * 1279), int(lm.y * 719)) for lm in lms)
    return HandDetection(
        handedness=side,
        confidence=confidence,
        landmarks=tuple(lms),
        pixel_landmarks=px,
        index_tip=px[8],
        finger_states=finger_states,
    )


def test_two_hand_heart_with_touching_wrists_and_prayer_rejection():
    left = _make_hand_detection_for_two_hand_heart("Left")
    right = _make_hand_detection_for_two_hand_heart("Right")
    # Bring wrists close together at the bottom of the heart
    lms_l = list(left.landmarks)
    lms_r = list(right.landmarks)
    lms_l[0] = Landmark(0.48, 0.70)
    lms_r[0] = Landmark(0.52, 0.70)
    left_close = HandDetection("Left", 0.95, tuple(lms_l), left.pixel_landmarks, left.index_tip, left.finger_states)
    right_close = HandDetection("Right", 0.95, tuple(lms_r), right.pixel_landmarks, right.index_tip, right.finger_states)

    detected, _ = detect_two_hand_heart([left_close, right_close], aspect_ratio=16.0 / 9.0)
    assert detected is True

    # Flat prayer hands (index MCPs pressed closely together) must NOT trigger heart
    lms_pl = list(lms_l)
    lms_pr = list(lms_r)
    for i in range(21):
        lms_pl[i] = Landmark(0.495, lms_pl[i].y)
        lms_pr[i] = Landmark(0.505, lms_pr[i].y)
    prayer_l = HandDetection("Left", 0.95, tuple(lms_pl), left.pixel_landmarks, left.index_tip, left.finger_states)
    prayer_r = HandDetection("Right", 0.95, tuple(lms_pr), right.pixel_landmarks, right.index_tip, right.finger_states)
    detected_prayer, _ = detect_two_hand_heart([prayer_l, prayer_r], aspect_ratio=16.0 / 9.0)
    assert detected_prayer is False


def test_two_hands_keeps_active_draw_and_select_locked_without_jumping(tmp_path):
    app = AirCanvasApp(
        width=1280,
        height=720,
        model_path="models/hand_landmarker.task",
        export_dir=tmp_path,
    )
    try:
        draw_pose = FingerStates(False, True, False, False, False)
        select_pose = FingerStates(False, True, True, False, False)
        idle_pose = FingerStates(False, False, False, False, True)

        ts = 1.0
        # Active drawing right hand at x=0.75 (0.90 conf) vs higher-conf idle left hand at x=0.25 (0.98 conf)
        for step in range(5):
            ts += 0.03
            active_r = _make_simple_detection("Right", 0.75 + step * 0.02, 0.70, draw_pose, confidence=0.90)
            idle_l = _make_simple_detection("Left", 0.25, 0.70, idle_pose, confidence=0.98)
            primary, cursor, st = app._consume_inference_sample([idle_l, active_r], ts, 1280, 720)
            assert primary is active_r
            assert cursor is not None and cursor[0] > 700

        assert st.is_drawing is True
        assert app.drawing_engine.has_content()

        # Two-finger SELECT hand stays locked even when idle hand has higher confidence
        for _ in range(4):
            ts += 0.03
            select_r = _make_simple_detection("Right", 0.80, 0.70, select_pose, confidence=0.88)
            idle_l = _make_simple_detection("Left", 0.25, 0.70, idle_pose, confidence=0.99)
            primary, cursor, st = app._consume_inference_sample([idle_l, select_r], ts, 1280, 720)
            assert primary is select_r
            assert cursor is not None and cursor[0] > 700
        assert st.active_gesture == Gesture.SELECT

        # Switching active drawing to Left hand (Right becomes IDLE) resets stroke cleanly without bridging
        for step in range(4):
            ts += 0.03
            idle_r = _make_simple_detection("Right", 0.80, 0.70, idle_pose, confidence=0.95)
            active_l = _make_simple_detection("Left", 0.25 + step * 0.02, 0.70, draw_pose, confidence=0.92)
            primary, cursor, st = app._consume_inference_sample([idle_r, active_l], ts, 1280, 720)
            assert primary is active_l
            assert cursor is not None and cursor[0] < 500
        assert st.is_drawing is True
        # Middle gap between x=550 and x=850 must remain completely blank (no cross-hand line)
        assert np.all(app.drawing_engine.canvas[:, 550:850, 3] == 0)
    finally:
        app.close()
