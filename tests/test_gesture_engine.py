"""Tests for gesture classification, debouncing, stroke breaks, and 3s clear hold."""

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

    # First two frames of DRAW_POSE shouldn't activate drawing yet
    s1 = engine.update(DRAW_POSE)
    s2 = engine.update(DRAW_POSE)
    assert not s1.is_drawing
    assert not s2.is_drawing

    # 3rd frame activates DRAW and starts stroke
    s3 = engine.update(DRAW_POSE)
    assert s3.active_gesture == Gesture.DRAW
    assert s3.is_drawing
    assert s3.stroke_action == "start"

    # 4th frame continues stroke
    s4 = engine.update(DRAW_POSE)
    assert s4.is_drawing
    assert s4.stroke_action == "continue"

    # Switching immediately to SELECT_POSE must stop drawing on that very frame
    s5 = engine.update(SELECT_POSE)
    assert not s5.is_drawing
    assert s5.stroke_action == "end"

    # After debounce_frames of SELECT_POSE, active gesture switches cleanly
    engine.update(SELECT_POSE)
    s7 = engine.update(SELECT_POSE)
    assert s7.active_gesture == Gesture.SELECT
    assert not s7.is_drawing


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

    # Activate CLEAR_HOLD
    engine.update(OPEN_PALM_POSE)
    s_active = engine.update(OPEN_PALM_POSE)
    assert s_active.active_gesture == Gesture.CLEAR_HOLD
    assert not s_active.should_clear
    assert s_active.clear_progress == 0.0

    # At +1.5s: 50% progress, not cleared yet
    clock[0] += 1.5
    s_mid = engine.update(OPEN_PALM_POSE)
    assert abs(s_mid.clear_progress - 0.5) < 1e-6
    assert not s_mid.should_clear

    # At +3.0s: triggers clear once
    clock[0] += 1.5
    s_done = engine.update(OPEN_PALM_POSE)
    assert s_done.clear_progress == 1.0
    assert s_done.should_clear

    # Holding slightly longer in the same hold does NOT double-clear
    clock[0] += 0.2
    s_extra = engine.update(OPEN_PALM_POSE)
    assert not s_extra.should_clear

    # Dropping to PAUSE and re-holding open palm re-arms the 3-second timer
    engine.update(PAUSE_POSE)
    engine.update(PAUSE_POSE)
    clock[0] += 1.0
    engine.update(OPEN_PALM_POSE)
    rearmed = engine.update(OPEN_PALM_POSE)
    assert rearmed.clear_progress == 0.0
    assert not rearmed.should_clear
