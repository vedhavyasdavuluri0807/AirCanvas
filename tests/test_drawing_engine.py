"""Regression tests for DrawingEngine cached compositing, memory efficiency, undo/redo, and PNG export."""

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
    b, g, r, a = engine.canvas[120, 120]
    assert a == 255
    assert (b, g, r) == engine.active_color.bgr

    webcam_frame = np.full((240, 320, 3), 50, dtype=np.uint8)
    webcam_copy = webcam_frame.copy()
    dst = np.empty_like(webcam_frame)
    composited = engine.composite_onto(webcam_frame, dst=dst)

    assert composited is dst
    assert np.array_equal(webcam_frame, webcam_copy)
    assert tuple(composited[120, 120]) == engine.active_color.bgr
    assert tuple(composited[10, 10]) == (50, 50, 50)


def test_compositing_matches_reference_alpha_blend_across_coverages():
    engine = DrawingEngine(width=320, height=240)
    frame = np.random.default_rng(7).integers(20, 220, size=(240, 320, 3), dtype=np.uint8)

    for cov in (0.0, 0.25, 0.5, 0.75, 1.0):
        engine.canvas.fill(0)
        rows = int(240 * cov)
        if rows > 0:
            engine.canvas[:rows, :, :] = (100, 160, 40, 180)
        engine.sync_cache_full()

        out = engine.composite_onto(frame)

        # Reference premultiplied alpha blend
        alpha = engine.canvas[:, :, 3:4].astype(np.float32) / 255.0
        expected = np.clip(
            engine.canvas[:, :, :3].astype(np.float32) + frame.astype(np.float32) * (1.0 - alpha),
            0,
            255,
        ).astype(np.uint8)
        assert np.max(np.abs(out.astype(np.int16) - expected.astype(np.int16))) <= 1


def test_undo_redo_memory_efficiency_and_clear():
    engine = DrawingEngine(width=1280, height=720)

    assert not engine.clear()
    assert not engine.can_undo()

    # Draw 10 strokes; compressed dirty-tile history must remain tiny vs raw full-frame copies (~37 MB).
    for i in range(10):
        y = 50 + i * 50
        engine.start_stroke(100, y)
        engine.continue_stroke(400, y)
        engine.end_stroke()

    assert engine.history_memory_bytes() < 2 * 1024 * 1024

    # Clear with undo support
    assert engine.clear()
    assert not engine.has_content()
    assert engine.can_undo()

    # Undo restores all 10 strokes
    assert engine.undo()
    assert engine.has_content()
    assert engine.canvas[50, 250, 3] == 255
    assert engine.can_redo()

    assert engine.redo()
    assert not engine.has_content()

    assert engine.undo()
    for _ in range(10):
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

    engine.set_eraser(False)
    assert engine.adjust_thickness(100) == engine.MAX_BRUSH_THICKNESS
    assert engine.adjust_thickness(-100) == engine.MIN_BRUSH_THICKNESS


def test_save_png_all_backgrounds(tmp_path):
    engine = DrawingEngine(width=160, height=120)
    engine.select_color(3)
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
