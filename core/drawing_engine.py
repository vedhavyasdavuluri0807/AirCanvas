"""Layered drawing canvas, stroke rendering, undo/redo history, and PNG export."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class ColorOption:
    """Palette color entry in BGR color space."""

    name: str
    bgr: tuple[int, int, int]


DEFAULT_PALETTE: tuple[ColorOption, ...] = (
    ColorOption("Cyan", (255, 220, 0)),
    ColorOption("Blue", (255, 115, 45)),
    ColorOption("Emerald", (95, 215, 90)),
    ColorOption("Yellow", (0, 225, 255)),
    ColorOption("Orange", (35, 140, 255)),
    ColorOption("Coral", (75, 75, 255)),
    ColorOption("Magenta", (225, 80, 225)),
    ColorOption("White", (245, 245, 245)),
)


class DrawingEngine:
    """Maintains an independent BGRA drawing layer with undo/redo and PNG export."""

    MIN_BRUSH_THICKNESS = 2
    MAX_BRUSH_THICKNESS = 48
    MIN_ERASER_THICKNESS = 8
    MAX_ERASER_THICKNESS = 96

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        palette: tuple[ColorOption, ...] = DEFAULT_PALETTE,
        brush_thickness: int = 8,
        eraser_thickness: int = 30,
        max_history: int = 30,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Canvas width and height must be positive.")
        if not palette:
            raise ValueError("Palette must contain at least one color.")
        if max_history < 1:
            raise ValueError("max_history must be at least 1.")

        self.width = width
        self.height = height
        self.palette = palette
        self.max_history = max_history

        self._active_color_index = 0
        self.eraser_mode = False
        self._brush_thickness = self._clamp(
            brush_thickness, self.MIN_BRUSH_THICKNESS, self.MAX_BRUSH_THICKNESS
        )
        self._eraser_thickness = self._clamp(
            eraser_thickness, self.MIN_ERASER_THICKNESS, self.MAX_ERASER_THICKNESS
        )

        # Separate BGRA drawing layer; alpha=0 marks untouched pixels.
        self.canvas: np.ndarray = np.zeros((height, width, 4), dtype=np.uint8)
        self._undo_stack: list[np.ndarray] = []
        self._redo_stack: list[np.ndarray] = []
        self._in_stroke = False
        self._last_point: tuple[int, int] | None = None

    @staticmethod
    def _clamp(value: int, low: int, high: int) -> int:
        return max(low, min(high, int(value)))

    @property
    def active_color(self) -> ColorOption:
        """Currently selected palette color."""
        return self.palette[self._active_color_index]

    @property
    def active_color_index(self) -> int:
        """Index of the active color in the palette."""
        return self._active_color_index

    @property
    def brush_thickness(self) -> int:
        """Current brush thickness in pixels."""
        return self._brush_thickness

    @brush_thickness.setter
    def brush_thickness(self, value: int) -> None:
        self._brush_thickness = self._clamp(
            value, self.MIN_BRUSH_THICKNESS, self.MAX_BRUSH_THICKNESS
        )

    @property
    def eraser_thickness(self) -> int:
        """Current eraser thickness in pixels."""
        return self._eraser_thickness

    @eraser_thickness.setter
    def eraser_thickness(self, value: int) -> None:
        self._eraser_thickness = self._clamp(
            value, self.MIN_ERASER_THICKNESS, self.MAX_ERASER_THICKNESS
        )

    @property
    def current_thickness(self) -> int:
        """Thickness of the currently active tool (brush or eraser)."""
        return self._eraser_thickness if self.eraser_mode else self._brush_thickness

    def adjust_thickness(self, delta: int) -> int:
        """Adjust active tool thickness by delta and return the new value."""
        if self.eraser_mode:
            self.eraser_thickness = self._eraser_thickness + delta
            return self._eraser_thickness
        self.brush_thickness = self._brush_thickness + delta
        return self._brush_thickness

    def select_color(self, index: int) -> ColorOption:
        """Select a palette color by index and exit eraser mode."""
        if not (0 <= index < len(self.palette)):
            raise IndexError(f"Color index {index} out of range.")
        self._active_color_index = index
        self.eraser_mode = False
        return self.active_color

    def set_eraser(self, enabled: bool = True) -> None:
        """Enable or disable eraser mode."""
        self.eraser_mode = enabled

    def toggle_eraser(self) -> bool:
        """Toggle eraser mode and return the new state."""
        self.eraser_mode = not self.eraser_mode
        return self.eraser_mode

    def _push_undo_snapshot(self) -> None:
        self._undo_stack.append(self.canvas.copy())
        if len(self._undo_stack) > self.max_history:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _clamp_point(self, x: float, y: float) -> tuple[int, int]:
        px = self._clamp(round(x), 0, self.width - 1)
        py = self._clamp(round(y), 0, self.height - 1)
        return px, py

    def _draw_segment(self, p1: tuple[int, int], p2: tuple[int, int] | None = None) -> None:
        if self.eraser_mode:
            bgra = (0, 0, 0, 0)
            thickness = self._eraser_thickness
        else:
            b, g, r = self.active_color.bgr
            bgra = (b, g, r, 255)
            thickness = self._brush_thickness

        if p2 is None or p1 == p2:
            cv2.circle(self.canvas, p1, max(1, thickness // 2), bgra, -1, cv2.LINE_AA)
        else:
            cv2.line(self.canvas, p1, p2, bgra, thickness, cv2.LINE_AA)

    def start_stroke(self, x: float, y: float) -> None:
        """Begin a new continuous stroke at (x, y), saving undo state."""
        point = self._clamp_point(x, y)
        if not self._in_stroke:
            self._push_undo_snapshot()
            self._in_stroke = True
        self._draw_segment(point)
        self._last_point = point

    def continue_stroke(self, x: float, y: float) -> None:
        """Extend the current stroke smoothly to (x, y)."""
        point = self._clamp_point(x, y)
        if not self._in_stroke or self._last_point is None:
            self.start_stroke(point[0], point[1])
            return
        self._draw_segment(self._last_point, point)
        self._last_point = point

    def end_stroke(self) -> None:
        """Finish the active stroke cleanly so the next stroke won't connect."""
        self._in_stroke = False
        self._last_point = None

    def has_content(self) -> bool:
        """Return True if any pixel on the drawing layer has non-zero alpha."""
        return bool(np.any(self.canvas[:, :, 3] > 0))

    def can_undo(self) -> bool:
        """Return True if an undo step is available."""
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        """Return True if a redo step is available."""
        return len(self._redo_stack) > 0

    def undo(self) -> bool:
        """Revert the canvas to the previous history snapshot."""
        if not self._undo_stack:
            return False
        self.end_stroke()
        self._redo_stack.append(self.canvas.copy())
        if len(self._redo_stack) > self.max_history:
            self._redo_stack.pop(0)
        self.canvas = self._undo_stack.pop()
        return True

    def redo(self) -> bool:
        """Reapply the most recently undone history snapshot."""
        if not self._redo_stack:
            return False
        self.end_stroke()
        self._undo_stack.append(self.canvas.copy())
        if len(self._undo_stack) > self.max_history:
            self._undo_stack.pop(0)
        self.canvas = self._redo_stack.pop()
        return True

    def clear(self) -> bool:
        """Clear the canvas while preserving undo support. Returns True if cleared."""
        self.end_stroke()
        if not self.has_content():
            return False
        self._push_undo_snapshot()
        self.canvas.fill(0)
        return True

    def resize(self, width: int, height: int) -> None:
        """Resize canvas dimensions, resetting history if dimensions change."""
        if width == self.width and height == self.height:
            return
        if width <= 0 or height <= 0:
            raise ValueError("Canvas width and height must be positive.")
        self.end_stroke()
        self.width = width
        self.height = height
        self.canvas = cv2.resize(self.canvas, (width, height), interpolation=cv2.INTER_NEAREST)
        self._undo_stack.clear()
        self._redo_stack.clear()

    def composite_onto(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Alpha-composite the drawing layer onto a BGR webcam frame without mutating it."""
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            layer = cv2.resize(
                self.canvas,
                (frame_bgr.shape[1], frame_bgr.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            layer = self.canvas

        # cv2.line/circle with LINE_AA on BGRA produces premultiplied BGR + alpha.
        out = frame_bgr.copy()
        mask = layer[:, :, 3] > 0
        if not np.any(mask):
            return out

        alpha = layer[mask, 3:4].astype(np.float32) / 255.0
        fg_premul = layer[mask, :3].astype(np.float32)
        bg = out[mask, :3].astype(np.float32)
        out[mask, :3] = np.clip(fg_premul + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        return out

    def render_export_image(self, background: str = "dark") -> np.ndarray:
        """Render the standalone drawing layer for saving ('transparent', 'dark', or 'white')."""
        mode = background.lower()
        if mode == "transparent":
            out = self.canvas.copy()
            alpha = out[:, :, 3:4].astype(np.float32) / 255.0
            nonzero = alpha[:, :, 0] > 0.0
            bgr = out[:, :, :3].astype(np.float32)
            bgr[nonzero] = np.clip(bgr[nonzero] / alpha[nonzero], 0, 255)
            out[:, :, :3] = bgr.astype(np.uint8)
            return out
        if mode == "dark":
            base = np.full((self.height, self.width, 3), (24, 20, 18), dtype=np.uint8)
            return self.composite_onto(base)
        if mode == "white":
            base = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
            return self.composite_onto(base)
        raise ValueError("background must be 'transparent', 'dark', or 'white'.")

    def save_png(
        self,
        output_path: str | Path | None = None,
        background: str = "dark",
    ) -> Path:
        """Save the drawing canvas as a PNG image and return the output path."""
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            target = Path("exports") / f"aircanvas_{timestamp}.png"
        else:
            target = Path(output_path)

        target.parent.mkdir(parents=True, exist_ok=True)
        image = self.render_export_image(background=background)
        ok = cv2.imwrite(str(target), image)
        if not ok:
            raise OSError(f"Failed to write PNG artwork to '{target}'.")
        return target
