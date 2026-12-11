"""Tests for DrawingEngine canvas layers, strokes, eraser, undo/redo, clear, and PNG export."""

import cv2
import numpy as np

from core.drawing_engine import DrawingEngine


def test_stroke_drawing_and_separate_webcam_layer():
    engine = DrawingEngine(width=320, height=240, brush_thickness=8)
    assert not engine.has_content()

    engine.start_stroke(40, 120)
    engine.continue_stroke(200, 120)
    engine.end_stroke()

    assert engine.has_content()
    # Center of horizontal line must be opaque with active color
    b, g, r, a = engine.canvas[120, 120]
    assert a == 255
    assert (b, g, r) == engine.active_color.bgr

    # Compositing must not mutate the input webcam frame
    webcam_frame = np.full((240, 320, 3), 50, dtype=np.uint8)
    webcam_copy = webcam_frame.copy()
    composited = engine.composite_onto(webcam_frame)

    assert np.array_equal(webcam_frame, webcam_copy)
    assert tuple(composited[120, 120]) == engine.active_color.bgr
    assert tuple(composited[10, 10]) == (50, 50, 50)


def test_undo_redo_and_clear_with_undo():
    engine = DrawingEngine(width=200, height=200)

    # Clearing empty canvas is a no-op
    assert not engine.clear()
    assert not engine.can_undo()

    # Stroke 1
    engine.start_stroke(20, 20)
    engine.continue_stroke(80, 20)
    engine.end_stroke()
    assert engine.canvas[20, 50, 3] == 255

    # Clear with undo support
    assert engine.clear()
    assert not engine.has_content()
    assert engine.can_undo()

    # Undo restores Stroke 1
    assert engine.undo()
    assert engine.has_content()
    assert engine.canvas[20, 50, 3] == 255
    assert engine.can_redo()

    # Redo clears again
    assert engine.redo()
    assert not engine.has_content()

    # Undo back to Stroke 1, then undo Stroke 1 itself
    assert engine.undo()
    assert engine.undo()
    assert not engine.has_content()


def test_eraser_and_thickness_controls():
    engine = DrawingEngine(width=200, height=200, brush_thickness=10, eraser_thickness=20)
    engine.select_color(2)
    assert not engine.eraser_mode

    engine.start_stroke(50, 100)
    engine.continue_stroke(150, 100)
    engine.end_stroke()
    assert engine.canvas[100, 100, 3] == 255

    engine.set_eraser(True)
    assert engine.eraser_mode
    engine.start_stroke(100, 80)
    engine.continue_stroke(100, 120)
    engine.end_stroke()
    assert engine.canvas[100, 100, 3] == 0

    # Thickness adjustments clamp properly
    engine.set_eraser(False)
    assert engine.adjust_thickness(100) == engine.MAX_BRUSH_THICKNESS
    assert engine.adjust_thickness(-100) == engine.MIN_BRUSH_THICKNESS


def test_save_png_all_backgrounds(tmp_path):
    engine = DrawingEngine(width=160, height=120)
    engine.select_color(3)  # Yellow
    engine.start_stroke(20, 60)
    engine.continue_stroke(140, 60)
    engine.end_stroke()

    dark_path = engine.save_png(tmp_path / "dark.png", background="dark")
    white_path = engine.save_png(tmp_path / "white.png", background="white")
    trans_path = engine.save_png(tmp_path / "trans.png", background="transparent")

    dark_img = cv2.imread(str(dark_path), cv2.IMREAD_UNCHANGED)
    white_img = cv2.imread(str(white_path), cv2.IMREAD_UNCHANGED)
    trans_img = cv2.imread(str(trans_path), cv2.IMREAD_UNCHANGED)

    assert dark_img.shape == (120, 160, 3)
    assert white_img.shape == (120, 160, 3)
    assert trans_img.shape == (120, 160, 4)
    assert trans_img[0, 0, 3] == 0
    assert trans_img[60, 80, 3] == 255
