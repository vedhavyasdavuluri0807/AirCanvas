"""AirCanvas — Draw beyond the screen.

Offline real-time air-drawing desktop application powered by OpenCV and MediaPipe.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from core.camera import WebcamCapture
from core.drawing_engine import DrawingEngine
from core.gesture_engine import Gesture, GestureEngine, GestureState
from core.hand_tracker import HandDetection, HandTracker
from core.smoothing import OneEuroFilter2D

APP_NAME = "AirCanvas"
APP_TAGLINE = "Draw beyond the screen."
WINDOW_TITLE = f"{APP_NAME} - {APP_TAGLINE}"


@dataclass(frozen=True)
class ToolbarButton:
    """Interactive toolbar button rectangle and action identifier."""

    action: str
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    color_index: int | None = None

    def contains(self, x: int, y: int) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


class ToolbarUI:
    """Computes layout, hit-testing, and OpenCV HUD rendering for AirCanvas."""

    HEIGHT = 74

    def __init__(self, width: int, engine: DrawingEngine) -> None:
        self.width = width
        self.buttons: list[ToolbarButton] = []
        self._last_trigger_time: dict[str, float] = {}
        self._build_layout(width, engine)

    def _build_layout(self, width: int, engine: DrawingEngine) -> None:
        self.buttons.clear()
        padding = 10
        y1, y2 = 12, self.HEIGHT - 12
        x = 14

        # Palette color swatches
        swatch_w = max(32, min(48, (width - 420) // max(len(engine.palette), 1)))
        for idx, color in enumerate(engine.palette):
            self.buttons.append(
                ToolbarButton(
                    action=f"color:{idx}",
                    label=color.name,
                    x1=x,
                    y1=y1,
                    x2=x + swatch_w,
                    y2=y2,
                    color_index=idx,
                )
            )
            x += swatch_w + 8

        x += 8
        tool_buttons = [
            ("eraser", "ERASE", 68),
            ("size_down", "S-", 42),
            ("size_up", "S+", 42),
            ("undo", "UNDO", 62),
            ("redo", "REDO", 62),
            ("clear", "CLR", 54),
            ("save", "SAVE", 62),
        ]
        for action, label, btn_w in tool_buttons:
            if x + btn_w > width - 110:
                break
            self.buttons.append(
                ToolbarButton(
                    action=action,
                    label=label,
                    x1=x,
                    y1=y1,
                    x2=x + btn_w,
                    y2=y2,
                )
            )
            x += btn_w + padding

    def ensure_width(self, width: int, engine: DrawingEngine) -> None:
        """Rebuild toolbar geometry if window/frame width changes."""
        if width != self.width:
            self.width = width
            self._build_layout(width, engine)

    def hit_test(
        self,
        x: int,
        y: int,
        engine: DrawingEngine,
        now: float | None = None,
    ) -> str | None:
        """Trigger toolbar action if (x, y) is inside a button and off cooldown."""
        if y > self.HEIGHT:
            return None

        ts = time.monotonic() if now is None else now
        for btn in self.buttons:
            if not btn.contains(x, y):
                continue
            cooldown = 0.65 if btn.action in ("undo", "redo", "clear", "save", "eraser") else 0.30
            last = self._last_trigger_time.get(btn.action, 0.0)
            if ts - last < cooldown:
                return None
            self._last_trigger_time[btn.action] = ts
            return self._apply_action(btn, engine)
        return None

    @staticmethod
    def _apply_action(btn: ToolbarButton, engine: DrawingEngine) -> str:
        if btn.color_index is not None:
            color = engine.select_color(btn.color_index)
            return f"Color: {color.name}"
        if btn.action == "eraser":
            enabled = engine.toggle_eraser()
            return "Eraser ON" if enabled else f"Brush: {engine.active_color.name}"
        if btn.action == "size_down":
            size = engine.adjust_thickness(-2)
            return f"Size: {size}px"
        if btn.action == "size_up":
            size = engine.adjust_thickness(2)
            return f"Size: {size}px"
        if btn.action == "undo":
            return "Undo" if engine.undo() else "Nothing to undo"
        if btn.action == "redo":
            return "Redo" if engine.redo() else "Nothing to redo"
        if btn.action == "clear":
            return "Canvas cleared" if engine.clear() else "Canvas already empty"
        if btn.action == "save":
            return "SAVE_REQUEST"
        return ""

    def render(
        self,
        frame: np.ndarray,
        engine: DrawingEngine,
        fps: float,
        cursor_pos: tuple[int, int] | None,
        gesture_state: GestureState,
    ) -> None:
        """Draw the top toolbar, FPS readout, and active tool highlights onto frame."""
        h, w = frame.shape[:2]
        self.ensure_width(w, engine)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, self.HEIGHT), (20, 22, 28), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0.0, frame)
        cv2.line(frame, (0, self.HEIGHT), (w, self.HEIGHT), (70, 75, 90), 1)

        hovering_select = (
            gesture_state.active_gesture == Gesture.SELECT and cursor_pos is not None
        )

        for btn in self.buttons:
            hovered = hovering_select and btn.contains(cursor_pos[0], cursor_pos[1])
            if btn.color_index is not None:
                bgr = engine.palette[btn.color_index].bgr
                is_selected = (not engine.eraser_mode) and (
                    engine.active_color_index == btn.color_index
                )
                cv2.rectangle(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), bgr, -1)
                border_color = (255, 255, 255) if (is_selected or hovered) else (55, 58, 68)
                border_w = 3 if is_selected else (2 if hovered else 1)
                cv2.rectangle(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), border_color, border_w)
            else:
                is_active = btn.action == "eraser" and engine.eraser_mode
                fill = (85, 95, 130) if is_active else ((68, 72, 86) if hovered else (42, 46, 56))
                cv2.rectangle(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), fill, -1)
                border = (0, 225, 255) if (is_active or hovered) else (90, 96, 112)
                cv2.rectangle(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), border, 1)

                text_size, _ = cv2.getTextSize(btn.label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                tx = btn.x1 + (btn.x2 - btn.x1 - text_size[0]) // 2
                ty = btn.y1 + (btn.y2 - btn.y1 + text_size[1]) // 2
                cv2.putText(
                    frame,
                    btn.label,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (240, 242, 248),
                    1,
                    cv2.LINE_AA,
                )

        # FPS counter on the right side of the toolbar
        fps_text = f"FPS: {fps:4.1f}"
        cv2.putText(
            frame,
            fps_text,
            (max(w - 102, 10), 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (130, 240, 170),
            2,
            cv2.LINE_AA,
        )


def _draw_status_hud(
    frame: np.ndarray,
    gesture_state: GestureState,
    engine: DrawingEngine,
    handedness: str | None,
    status_message: str,
    show_landmarks: bool,
) -> None:
    """Render bottom status bar, gesture pill, clear-hold progress, and shortcuts."""
    h, w = frame.shape[:2]
    bar_h = 46
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (18, 20, 26), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0.0, frame)
    cv2.line(frame, (0, h - bar_h), (w, h - bar_h), (70, 75, 90), 1)

    badge_colors = {
        Gesture.DRAW: (80, 220, 120),
        Gesture.SELECT: (0, 220, 255),
        Gesture.PAUSE: (80, 165, 255),
        Gesture.CLEAR_HOLD: (80, 95, 255),
        Gesture.NONE: (130, 135, 150),
        Gesture.IDLE: (170, 175, 190),
    }
    pill_color = badge_colors.get(gesture_state.active_gesture, (170, 175, 190))

    hand_tag = f" | {handedness}" if handedness else ""
    tool_tag = (
        f"Eraser {engine.eraser_thickness}px"
        if engine.eraser_mode
        else f"{engine.active_color.name} {engine.brush_thickness}px"
    )
    gesture_text = f"Gesture: {gesture_state.display_label}{hand_tag}  |  Tool: {tool_tag}"

    cv2.circle(frame, (22, h - bar_h // 2), 7, pill_color, -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        gesture_text,
        (38, h - 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (238, 240, 246),
        1,
        cv2.LINE_AA,
    )

    hint_text = (
        f"S:Save  Z:Undo  Y:Redo  C:Clear  E:Erase  +/-:Size  L:Landmarks({'ON' if show_landmarks else 'OFF'})  Q:Quit"
    )
    hint_size, _ = cv2.getTextSize(hint_text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    if w - hint_size[0] - 14 > 540:
        cv2.putText(
            frame,
            hint_text,
            (w - hint_size[0] - 14, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (175, 180, 195),
            1,
            cv2.LINE_AA,
        )

    # Clear-hold progress bar above the bottom status bar
    if gesture_state.active_gesture == Gesture.CLEAR_HOLD and gesture_state.clear_progress > 0.0:
        bar_w = min(360, w - 80)
        bx1 = (w - bar_w) // 2
        by1 = h - bar_h - 26
        cv2.rectangle(frame, (bx1, by1), (bx1 + bar_w, by1 + 14), (35, 38, 48), -1)
        fill_w = int(bar_w * gesture_state.clear_progress)
        cv2.rectangle(frame, (bx1, by1), (bx1 + fill_w, by1 + 14), (70, 95, 255), -1)
        cv2.rectangle(frame, (bx1, by1), (bx1 + bar_w, by1 + 14), (220, 225, 235), 1)

    # Toast notification banner
    if status_message:
        text_size, _ = cv2.getTextSize(status_message, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        tx1 = max(14, (w - text_size[0]) // 2 - 14)
        ty1 = ToolbarUI.HEIGHT + 12
        tx2 = min(w - 14, tx1 + text_size[0] + 28)
        ty2 = ty1 + 32
        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), (24, 28, 36), -1)
        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), (0, 220, 255), 1)
        cv2.putText(
            frame,
            status_message,
            (tx1 + 14, ty1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 250),
            1,
            cv2.LINE_AA,
        )


def _draw_cursor(
    frame: np.ndarray,
    cursor_pos: tuple[int, int] | None,
    gesture_state: GestureState,
    engine: DrawingEngine,
) -> None:
    """Draw a visual cursor at the smoothed index fingertip."""
    if cursor_pos is None:
        return
    cx, cy = cursor_pos
    radius = max(4, engine.current_thickness // 2)

    if gesture_state.is_drawing:
        color = (255, 255, 255) if engine.eraser_mode else engine.active_color.bgr
        cv2.circle(frame, (cx, cy), radius, color, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 3, color, -1, cv2.LINE_AA)
    elif gesture_state.active_gesture == Gesture.SELECT:
        cv2.circle(frame, (cx, cy), 12, (0, 225, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)
    else:
        cv2.circle(frame, (cx, cy), 8, (180, 185, 195), 1, cv2.LINE_AA)


class AirCanvasApp:
    """Coordinates webcam capture, hand tracking, gestures, smoothing, and canvas."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
        model_path: str | Path = "models/hand_landmarker.task",
        export_dir: str | Path = "exports",
    ) -> None:
        self.camera = WebcamCapture(
            device_index=camera_index,
            width=width,
            height=height,
            target_fps=target_fps,
            mirror=True,
        )
        self.tracker = HandTracker(
            model_path=model_path,
            num_hands=1,
            mirrored_input=True,
            running_mode="VIDEO",
        )
        self.smoother = OneEuroFilter2D(min_cutoff=1.3, beta=0.02, d_cutoff=1.0)
        self.gesture_engine = GestureEngine(debounce_frames=3, clear_hold_seconds=3.0)
        self.drawing_engine = DrawingEngine(width=width, height=height)
        self.toolbar = ToolbarUI(width=width, engine=self.drawing_engine)
        self.export_dir = Path(export_dir)

        self.show_landmarks = True
        self._toast_text = ""
        self._toast_until = 0.0

    def _set_toast(self, message: str, duration: float = 2.0) -> None:
        self._toast_text = message
        self._toast_until = time.monotonic() + duration

    def _save_artwork(self) -> Path:
        path = self.drawing_engine.save_png(
            self.export_dir / f"aircanvas_{time.strftime('%Y%m%d_%H%M%S')}.png",
            background="dark",
        )
        self._set_toast(f"Saved: {path.as_posix()}", duration=2.5)
        return path

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> np.ndarray:
        """Process one BGR frame through tracking, gestures, drawing, and HUD rendering."""
        h, w = frame_bgr.shape[:2]
        if w != self.drawing_engine.width or h != self.drawing_engine.height:
            self.drawing_engine.resize(w, h)

        detections: list[HandDetection] = self.tracker.process(frame_bgr, timestamp_ms=timestamp_ms)
        primary = self.tracker.select_primary_hand(detections)

        cursor_pos: tuple[int, int] | None = None
        handedness: str | None = None

        if primary is not None:
            handedness = primary.handedness
            sx, sy = self.smoother.update(
                float(primary.index_tip[0]),
                float(primary.index_tip[1]),
            )
            cursor_pos = (
                int(min(max(round(sx), 0), w - 1)),
                int(min(max(round(sy), 0), h - 1)),
            )
            gesture_state = self.gesture_engine.update(primary.finger_states)
        else:
            self.smoother.reset()
            gesture_state = self.gesture_engine.update(None)

        # Prevent strokes inside the top toolbar area when starting/continuing drawing.
        in_toolbar = cursor_pos is not None and cursor_pos[1] <= ToolbarUI.HEIGHT

        if gesture_state.should_clear:
            if self.drawing_engine.clear():
                self._set_toast("Canvas cleared (Z to undo)")
        elif gesture_state.active_gesture == Gesture.SELECT and cursor_pos is not None:
            self.drawing_engine.end_stroke()
            feedback = self.toolbar.hit_test(cursor_pos[0], cursor_pos[1], self.drawing_engine)
            if feedback == "SAVE_REQUEST":
                self._save_artwork()
            elif feedback:
                self._set_toast(feedback, duration=1.5)
        elif gesture_state.is_drawing and cursor_pos is not None and not in_toolbar:
            if gesture_state.stroke_action == "start":
                self.drawing_engine.start_stroke(cursor_pos[0], cursor_pos[1])
            else:
                self.drawing_engine.continue_stroke(cursor_pos[0], cursor_pos[1])
        else:
            self.drawing_engine.end_stroke()

        # Composite separate drawing layer onto a copy of the webcam frame.
        composited = self.drawing_engine.composite_onto(frame_bgr)

        if self.show_landmarks:
            for det in detections:
                self.tracker.draw_landmarks(composited, det, highlight_index=(det is primary))

        _draw_cursor(composited, cursor_pos, gesture_state, self.drawing_engine)
        self.toolbar.render(
            composited,
            self.drawing_engine,
            self.camera.fps,
            cursor_pos,
            gesture_state,
        )

        active_toast = self._toast_text if time.monotonic() < self._toast_until else ""
        _draw_status_hud(
            composited,
            gesture_state,
            self.drawing_engine,
            handedness,
            active_toast,
            self.show_landmarks,
        )
        return composited

    def handle_key(self, key_code: int) -> bool:
        """Handle keyboard shortcuts. Return False when the user requests exit."""
        if key_code < 0:
            return True

        key = key_code & 0xFF
        if key in (ord("q"), ord("Q"), 27):  # Q or ESC
            return False
        if key in (ord("s"), ord("S")):
            self._save_artwork()
        elif key in (ord("z"), ord("Z"), ord("u"), ord("U")):
            self._set_toast("Undo" if self.drawing_engine.undo() else "Nothing to undo")
        elif key in (ord("y"), ord("Y"), ord("r"), ord("R")):
            self._set_toast("Redo" if self.drawing_engine.redo() else "Nothing to redo")
        elif key in (ord("c"), ord("C")):
            self._set_toast(
                "Canvas cleared (Z to undo)"
                if self.drawing_engine.clear()
                else "Canvas already empty"
            )
        elif key in (ord("e"), ord("E")):
            enabled = self.drawing_engine.toggle_eraser()
            self._set_toast("Eraser ON" if enabled else f"Brush: {self.drawing_engine.active_color.name}")
        elif key in (ord("+"), ord("="), ord("]")):
            size = self.drawing_engine.adjust_thickness(2)
            self._set_toast(f"Size: {size}px")
        elif key in (ord("-"), ord("_"), ord("[")):
            size = self.drawing_engine.adjust_thickness(-2)
            self._set_toast(f"Size: {size}px")
        elif key in (ord("l"), ord("L")):
            self.show_landmarks = not self.show_landmarks
            self._set_toast(f"Landmarks {'ON' if self.show_landmarks else 'OFF'}")
        elif ord("1") <= key <= ord("9"):
            idx = key - ord("1")
            if idx < len(self.drawing_engine.palette):
                color = self.drawing_engine.select_color(idx)
                self._set_toast(f"Color: {color.name}")
        return True

    def run(
        self,
        max_frames: int | None = None,
        headless: bool = False,
        on_frame: Callable[[np.ndarray], None] | None = None,
    ) -> int:
        """Run the main AirCanvas capture and UI loop."""
        if not self.camera.open():
            raise RuntimeError(
                f"Failed to open webcam at index {self.camera.device_index}. "
                "Verify camera permissions and connection."
            )

        frame_count = 0
        try:
            if not headless:
                cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)

            while max_frames is None or frame_count < max_frames:
                ok, frame = self.camera.read()
                if not ok or frame is None:
                    break

                rendered = self.process_frame(frame)
                frame_count += 1
                if on_frame is not None:
                    on_frame(rendered)

                if not headless:
                    cv2.imshow(WINDOW_TITLE, rendered)
                    key = cv2.waitKey(1)
                    if not self.handle_key(key):
                        break
                    if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                        break
        finally:
            self.close()

        return frame_count

    def close(self) -> None:
        """Release camera, tracker, and OpenCV windows."""
        self.camera.release()
        self.tracker.close()
        cv2.destroyAllWindows()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for AirCanvas."""
    parser = argparse.ArgumentParser(
        prog="aircanvas",
        description=f"{APP_NAME} — {APP_TAGLINE}",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Target capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Target capture height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Target capture FPS (default: 30)")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/hand_landmarker.task"),
        help="Path to MediaPipe hand_landmarker.task model",
    )
    parser.add_argument(
        "--exports",
        type=Path,
        default=Path("exports"),
        help="Directory for saved PNG artworks",
    )
    parser.add_argument(
        "--headless-frames",
        type=int,
        default=None,
        help="Process N frames without opening a GUI window (for smoke verification)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for AirCanvas desktop application."""
    args = parse_args(argv)
    app = AirCanvasApp(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        model_path=args.model,
        export_dir=args.exports,
    )
    try:
        app.run(
            max_frames=args.headless_frames,
            headless=args.headless_frames is not None,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[{APP_NAME}] Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
