"""Tests for gesture classification, hysteresis, debouncing, and 3s clear hold."""

from core.gesture_engine import Gesture, GestureEngine, classify_hand_pose
from core.hand_tracker import FingerStates

DRAW_POSE = FingerStates(False, True, False, False, False)
SELECT_POSE = FingerStates(False, True, True, False, False)
PAUSE_POSE = FingerStates(False, False, False, False, False)
OPEN_PALM_POSE = FingerStates(True, True, True, True, True)


def test_classify_hand_pose():
    assert classify_hand_pose(None) == Gesture.NONE
    assert classify_hand_pose(DRAW_POSE) == Gesture.DRAW
    assert classify_hand_pose(SELECT_POSE) == Gesture.SELECT
    assert classify_hand_pose(PAUSE_POSE) == Gesture.PAUSE
    assert classify_hand_pose(OPEN_PALM_POSE) == Gesture.CLEAR_HOLD
    assert classify_hand_pose(FingerStates(False, False, False, False, True)) == Gesture.IDLE


def test_gesture_debouncing_and_no_stray_lines_on_switch():
    clock = [0.0]
    engine = GestureEngine(debounce_frames=3, clear_hold_seconds=3.0, time_provider=lambda: clock[0])

    s1 = engine.update(DRAW_POSE)
    s2 = engine.update(DRAW_POSE)
    assert not s1.is_drawing
    assert not s2.is_drawing

    s3 = engine.update(DRAW_POSE)
    assert s3.active_gesture == Gesture.DRAW
    assert s3.is_drawing
    assert s3.stroke_action == "start"

    s4 = engine.update(DRAW_POSE)
    assert s4.is_drawing
    assert s4.stroke_action == "continue"

    s5 = engine.update(SELECT_POSE)
    assert not s5.is_drawing
    assert s5.stroke_action == "end"

    engine.update(SELECT_POSE)
    s7 = engine.update(SELECT_POSE)
    assert s7.active_gesture == Gesture.SELECT
    assert not s7.is_drawing


def test_hysteresis_separates_select_from_draw():
    engine = GestureEngine(debounce_frames=3, post_select_extra_frames=2)
    for _ in range(3):
        engine.update(SELECT_POSE, timestamp=0.0)
    assert engine.active_gesture == Gesture.SELECT

    # Lowering middle finger after SELECT requires debounce_frames + post_select_extra_frames (5).
    for _ in range(4):
        st = engine.update(DRAW_POSE, timestamp=0.1)
        assert not st.is_drawing
    st_fifth = engine.update(DRAW_POSE, timestamp=0.15)
    assert st_fifth.is_drawing
    assert st_fifth.stroke_action == "start"


def test_tracking_loss_ends_stroke_immediately():
    engine = GestureEngine(debounce_frames=2)
    engine.update(DRAW_POSE, timestamp=0.0)
    started = engine.update(DRAW_POSE, timestamp=0.03)
    assert started.is_drawing and started.stroke_action == "start"

    lost = engine.update(None, timestamp=0.06)
    assert lost.active_gesture == Gesture.NONE
    assert not lost.is_drawing
    assert lost.stroke_action == "end"


def test_open_palm_three_second_clear_hold():
    clock = [10.0]
    engine = GestureEngine(debounce_frames=2, clear_hold_seconds=3.0, time_provider=lambda: clock[0])

    engine.update(OPEN_PALM_POSE)
    s_active = engine.update(OPEN_PALM_POSE)
    assert s_active.active_gesture == Gesture.CLEAR_HOLD
    assert not s_active.should_clear
    assert s_active.clear_progress == 0.0

    clock[0] += 1.5
    s_mid = engine.update(OPEN_PALM_POSE)
    assert abs(s_mid.clear_progress - 0.5) < 1e-6
    assert not s_mid.should_clear

    clock[0] += 1.5
    s_done = engine.update(OPEN_PALM_POSE)
    assert s_done.clear_progress == 1.0
    assert s_done.should_clear

    clock[0] += 0.2
    s_extra = engine.update(OPEN_PALM_POSE)
    assert not s_extra.should_clear

    engine.update(PAUSE_POSE)
    engine.update(PAUSE_POSE)
    clock[0] += 1.0
    engine.update(OPEN_PALM_POSE)
    rearmed = engine.update(OPEN_PALM_POSE)
    assert rearmed.clear_progress == 0.0
    assert not rearmed.should_clear
