"""Integration smoke tests for AirCanvasApp pipeline, toolbar, and shortcuts."""

import cv2
import numpy as np

from main import AirCanvasApp


def test_dependencies_and_app_pipeline(tmp_path):
    app = AirCanvasApp(
        width=640,
        height=480,
        model_path="models/hand_landmarker.task",
        export_dir=tmp_path,
    )
    try:
        frame = np.full((480, 640, 3), 30, dtype=np.uint8)
        rendered = app.process_frame(frame, timestamp_ms=100)
        assert rendered.shape == (480, 640, 3)

        # Draw programmatically via DrawingEngine and test keyboard shortcuts
        app.drawing_engine.start_stroke(100, 200)
        app.drawing_engine.continue_stroke(250, 200)
        app.drawing_engine.end_stroke()
        assert app.drawing_engine.has_content()

        # Undo (Z), Redo (Y), Save (S), Clear (C), Quit (Q)
        assert app.handle_key(ord("z")) is True
        assert not app.drawing_engine.has_content()

        assert app.handle_key(ord("y")) is True
        assert app.drawing_engine.has_content()

        assert app.handle_key(ord("s")) is True
        saved_files = list(tmp_path.glob("aircanvas_*.png"))
        assert len(saved_files) == 1
        saved_img = cv2.imread(str(saved_files[0]))
        assert saved_img is not None and saved_img.shape == (480, 640, 3)

        assert app.handle_key(ord("c")) is True
        assert not app.drawing_engine.has_content()

        assert app.handle_key(ord("q")) is False
    finally:
        app.close()


def test_toolbar_hit_testing(tmp_path):
    app = AirCanvasApp(
        width=1280,
        height=720,
        model_path="models/hand_landmarker.task",
        export_dir=tmp_path,
    )
    try:
        # Click the 2nd color swatch using its button center
        second_swatch = app.toolbar.buttons[1]
        cx = (second_swatch.x1 + second_swatch.x2) // 2
        cy = (second_swatch.y1 + second_swatch.y2) // 2
        result = app.toolbar.hit_test(cx, cy, app.drawing_engine, now=1.0)
        assert result is not None and "Color:" in result
        assert app.drawing_engine.active_color_index == 1
    finally:
        app.close()
