"""Layered drawing canvas, smooth fast-curve strokes, cached compositing, and tile undo/redo."""

from __future__ import annotations

import math
import zlib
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


@dataclass(frozen=True)
class _CanvasPatch:
    """Compressed dirty-region diff for memory-efficient undo and redo."""

    y1: int
    y2: int
    x1: int
    x2: int
    before_zlib: bytes
    after_zlib: bytes
    prev_dirty_bbox: tuple[int, int, int, int] | None
    next_dirty_bbox: tuple[int, int, int, int] | None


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


def _merge_bboxes(
    a: tuple[int, int, int, int] | None,
    b: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    if a is None:
        return b
    if b is None:
        return a
    return (
        min(a[0], b[0]),
        max(a[1], b[1]),
        min(a[2], b[2]),
        max(a[3], b[3]),
    )


class DrawingEngine:
    """Maintains an independent BGRA drawing layer with curve interpolation and cached compositing."""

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
        curve_interpolation: bool = True,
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
        self.curve_interpolation = curve_interpolation

        self._active_color_index = 0
        self.eraser_mode = False
        self._brush_thickness = self._clamp(
            brush_thickness, self.MIN_BRUSH_THICKNESS, self.MAX_BRUSH_THICKNESS
        )
        self._eraser_thickness = self._clamp(
            eraser_thickness, self.MIN_ERASER_THICKNESS, self.MAX_ERASER_THICKNESS
        )

        # Premultiplied BGRA drawing layer; alpha=0 marks untouched pixels.
        self.canvas: np.ndarray = np.zeros((height, width, 4), dtype=np.uint8)

        # Preallocated compositing caches (updated strictly on dirty regions).
        self._fg_cache: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
        self._inv_alpha3_cache: np.ndarray = np.full((height, width, 3), 255, dtype=np.uint8)
        self._alpha1_scratch: np.ndarray = np.empty((height, width), dtype=np.uint8)
        self._composite_buf: np.ndarray = np.empty((height, width, 3), dtype=np.uint8)

        self._dirty_bbox: tuple[int, int, int, int] | None = None

        self._undo_stack: list[_CanvasPatch] = []
        self._redo_stack: list[_CanvasPatch] = []

        self._in_stroke = False
        self._prev_point: tuple[int, int] | None = None
        self._last_point: tuple[int, int] | None = None
        self._stroke_bbox: tuple[int, int, int, int] | None = None
        self._stroke_pre_dirty_bbox: tuple[int, int, int, int] | None = None
        self._stroke_baseline: np.ndarray | None = None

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

    def _sync_cache_region(self, y1: int, y2: int, x1: int, x2: int) -> None:
        if y2 <= y1 or x2 <= x1:
            return
        np.copyto(self._fg_cache[y1:y2, x1:x2], self.canvas[y1:y2, x1:x2, :3])
        inv_slice = self._alpha1_scratch[y1:y2, x1:x2]
        np.subtract(255, self.canvas[y1:y2, x1:x2, 3], out=inv_slice)
        self._inv_alpha3_cache[y1:y2, x1:x2, 0] = inv_slice
        self._inv_alpha3_cache[y1:y2, x1:x2, 1] = inv_slice
        self._inv_alpha3_cache[y1:y2, x1:x2, 2] = inv_slice

    def sync_cache_full(self) -> None:
        """Rebuild cached compositing buffers and dirty bounding box from `self.canvas`."""
        self._sync_cache_region(0, self.height, 0, self.width)
        ys, xs = np.nonzero(self.canvas[:, :, 3])
        if ys.size == 0:
            self._dirty_bbox = None
        else:
            self._dirty_bbox = (
                int(ys.min()),
                int(ys.max()) + 1,
                int(xs.min()),
                int(xs.max()) + 1,
            )

    def _refresh_dirty_bbox_after_erase(self) -> None:
        if self._dirty_bbox is None:
            return
        y1, y2, x1, x2 = self._dirty_bbox
        if not np.any(self.canvas[y1:y2, x1:x2, 3]):
            self._dirty_bbox = None

    def _clamp_point(self, x: float, y: float) -> tuple[int, int]:
        px = self._clamp(round(x), 0, self.width - 1)
        py = self._clamp(round(y), 0, self.height - 1)
        return px, py

    def _segment_bbox(
        self,
        p1: tuple[int, int],
        p2: tuple[int, int] | None,
        thickness: int,
    ) -> tuple[int, int, int, int]:
        pad = max(2, thickness // 2 + 2)
        if p2 is None:
            x_min, x_max = p1[0], p1[0]
            y_min, y_max = p1[1], p1[1]
        else:
            x_min, x_max = min(p1[0], p2[0]), max(p1[0], p2[0])
            y_min, y_max = min(p1[1], p2[1]), max(p1[1], p2[1])
        return (
            max(0, y_min - pad),
            min(self.height, y_max + pad + 1),
            max(0, x_min - pad),
            min(self.width, x_max + pad + 1),
        )

    def _draw_primitive(
        self,
        p1: tuple[int, int],
        p2: tuple[int, int] | None,
        bgra: tuple[int, int, int, int],
        thickness: int,
    ) -> None:
        if p2 is None or p1 == p2:
            cv2.circle(self.canvas, p1, max(1, thickness // 2), bgra, -1, cv2.LINE_AA)
        else:
            cv2.line(self.canvas, p1, p2, bgra, thickness, cv2.LINE_AA)

        seg_box = self._segment_bbox(p1, p2, thickness)
        self._sync_cache_region(*seg_box)
        self._stroke_bbox = _merge_bboxes(self._stroke_bbox, seg_box)
        if not self.eraser_mode:
            self._dirty_bbox = _merge_bboxes(self._dirty_bbox, seg_box)

    def _draw_segment(self, p1: tuple[int, int], p2: tuple[int, int] | None = None) -> None:
        if self.eraser_mode:
            bgra = (0, 0, 0, 0)
            thickness = self._eraser_thickness
        else:
            b, g, r = self.active_color.bgr
            bgra = (b, g, r, 255)
            thickness = self._brush_thickness

        if p2 is None or p1 == p2:
            self._draw_primitive(p1, None, bgra, thickness)
            return

        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if (
            self.curve_interpolation
            and not self.eraser_mode
            and self._prev_point is not None
            and dist >= 16.0
        ):
            p0 = self._prev_point
            v0x, v0y = p1[0] - p0[0], p1[1] - p0[1]
            v1x, v1y = p2[0] - p1[0], p2[1] - p1[1]
            n0 = math.hypot(v0x, v0y)
            n1 = dist
            if n0 >= 4.0:
                cos_turn = (v0x * v1x + v0y * v1y) / (n0 * n1)
                # Preserve sharp corners/zigzags; only smooth genuine fast curves.
                if 0.25 <= cos_turn < 0.996:
                    # Zero-lag cubic Hermite curve from p1 to p2 aligned with incoming tangent.
                    tx, ty = p2[0] - p0[0], p2[1] - p0[1]
                    t_norm = math.hypot(tx, ty)
                    if t_norm > 1e-4:
                        m1x = (tx / t_norm) * n1
                        m1y = (ty / t_norm) * n1
                        m2x, m2y = float(v1x), float(v1y)
                        steps = min(8, max(3, int(dist // 18)))
                        prev_pt = p1
                        for s in range(1, steps + 1):
                            u = s / steps
                            u2 = u * u
                            u3 = u2 * u
                            h00 = 2 * u3 - 3 * u2 + 1
                            h10 = u3 - 2 * u2 + u
                            h01 = -2 * u3 + 3 * u2
                            h11 = u3 - u2
                            qx = h00 * p1[0] + h10 * m1x + h01 * p2[0] + h11 * m2x
                            qy = h00 * p1[1] + h10 * m1y + h01 * p2[1] + h11 * m2y
                            cur_pt = self._clamp_point(qx, qy)
                            self._draw_primitive(prev_pt, cur_pt, bgra, thickness)
                            prev_pt = cur_pt
                        return

        self._draw_primitive(p1, p2, bgra, thickness)

    def _push_patch(self, patch: _CanvasPatch) -> None:
        self._undo_stack.append(patch)
        if len(self._undo_stack) > self.max_history:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _commit_active_stroke(self) -> None:
        if not self._in_stroke:
            return
        if self._stroke_bbox is not None and self._stroke_baseline is not None:
            y1, y2, x1, x2 = self._stroke_bbox
            before_tile = self._stroke_baseline[y1:y2, x1:x2]
            after_tile = self.canvas[y1:y2, x1:x2]
            if not np.array_equal(before_tile, after_tile):
                if self.eraser_mode:
                    self._refresh_dirty_bbox_after_erase()
                patch = _CanvasPatch(
                    y1=y1,
                    y2=y2,
                    x1=x1,
                    x2=x2,
                    before_zlib=zlib.compress(np.ascontiguousarray(before_tile).tobytes(), level=1),
                    after_zlib=zlib.compress(np.ascontiguousarray(after_tile).tobytes(), level=1),
                    prev_dirty_bbox=self._stroke_pre_dirty_bbox,
                    next_dirty_bbox=self._dirty_bbox,
                )
                self._push_patch(patch)
        self._in_stroke = False
        self._prev_point = None
        self._last_point = None
        self._stroke_bbox = None
        self._stroke_pre_dirty_bbox = None
        self._stroke_baseline = None

    def start_stroke(self, x: float, y: float) -> None:
        """Begin a new continuous stroke at (x, y), recording baseline for undo."""
        point = self._clamp_point(x, y)
        if not self._in_stroke:
            self._in_stroke = True
            self._prev_point = None
            self._stroke_bbox = None
            self._stroke_pre_dirty_bbox = self._dirty_bbox
            if self._stroke_baseline is None or self._stroke_baseline.shape != self.canvas.shape:
                self._stroke_baseline = self.canvas.copy()
            else:
                np.copyto(self._stroke_baseline, self.canvas)
        self._draw_segment(point)
        self._last_point = point

    def continue_stroke(self, x: float, y: float) -> None:
        """Extend the current stroke smoothly to (x, y)."""
        point = self._clamp_point(x, y)
        if not self._in_stroke or self._last_point is None:
            self.start_stroke(point[0], point[1])
            return
        self._draw_segment(self._last_point, point)
        self._prev_point = self._last_point
        self._last_point = point

    def end_stroke(self) -> None:
        """Finish the active stroke cleanly so unrelated positions are never connected."""
        self._commit_active_stroke()

    def has_content(self) -> bool:
        """Return True if any pixel on the drawing layer has non-zero alpha."""
        if self._dirty_bbox is None:
            return False
        y1, y2, x1, x2 = self._dirty_bbox
        return bool(np.any(self.canvas[y1:y2, x1:x2, 3] > 0))

    def can_undo(self) -> bool:
        """Return True if an undo step is available."""
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        """Return True if a redo step is available."""
        return len(self._redo_stack) > 0

    def history_memory_bytes(self) -> int:
        """Return total compressed bytes held by undo and redo history stacks."""
        total = 0
        for p in self._undo_stack:
            total += len(p.before_zlib) + len(p.after_zlib)
        for p in self._redo_stack:
            total += len(p.before_zlib) + len(p.after_zlib)
        return total

    def _apply_tile(self, y1: int, y2: int, x1: int, x2: int, raw_zlib: bytes) -> None:
        tile = np.frombuffer(zlib.decompress(raw_zlib), dtype=np.uint8).reshape(
            (y2 - y1, x2 - x1, 4)
        )
        self.canvas[y1:y2, x1:x2] = tile
        self._sync_cache_region(y1, y2, x1, x2)

    def undo(self) -> bool:
        """Revert the canvas to the previous history snapshot."""
        self.end_stroke()
        if not self._undo_stack:
            return False
        patch = self._undo_stack.pop()
        self._apply_tile(patch.y1, patch.y2, patch.x1, patch.x2, patch.before_zlib)
        self._dirty_bbox = patch.prev_dirty_bbox
        self._redo_stack.append(patch)
        if len(self._redo_stack) > self.max_history:
            self._redo_stack.pop(0)
        return True

    def redo(self) -> bool:
        """Reapply the most recently undone history snapshot."""
        self.end_stroke()
        if not self._redo_stack:
            return False
        patch = self._redo_stack.pop()
        self._apply_tile(patch.y1, patch.y2, patch.x1, patch.x2, patch.after_zlib)
        self._dirty_bbox = patch.next_dirty_bbox
        self._undo_stack.append(patch)
        if len(self._undo_stack) > self.max_history:
            self._undo_stack.pop(0)
        return True

    def clear(self) -> bool:
        """Clear the canvas while preserving undo support. Returns True if cleared."""
        self.end_stroke()
        if not self.has_content() or self._dirty_bbox is None:
            return False
        y1, y2, x1, x2 = self._dirty_bbox
        before_tile = np.ascontiguousarray(self.canvas[y1:y2, x1:x2])
        before_bytes = zlib.compress(before_tile.tobytes(), level=1)
        empty_tile = np.zeros_like(before_tile)
        after_bytes = zlib.compress(empty_tile.tobytes(), level=1)

        patch = _CanvasPatch(
            y1=y1,
            y2=y2,
            x1=x1,
            x2=x2,
            before_zlib=before_bytes,
            after_zlib=after_bytes,
            prev_dirty_bbox=self._dirty_bbox,
            next_dirty_bbox=None,
        )
        self._push_patch(patch)

        self.canvas[y1:y2, x1:x2] = 0
        self._fg_cache[y1:y2, x1:x2] = 0
        self._inv_alpha3_cache[y1:y2, x1:x2] = 255
        self._dirty_bbox = None
        return True

    def resize(self, width: int, height: int) -> None:
        """Resize canvas dimensions and cached buffers, resetting history."""
        if width == self.width and height == self.height:
            return
        if width <= 0 or height <= 0:
            raise ValueError("Canvas width and height must be positive.")
        self.end_stroke()
        self.width = width
        self.height = height
        self.canvas = cv2.resize(self.canvas, (width, height), interpolation=cv2.INTER_NEAREST)
        self._fg_cache = np.empty((height, width, 3), dtype=np.uint8)
        self._inv_alpha3_cache = np.empty((height, width, 3), dtype=np.uint8)
        self._alpha1_scratch = np.empty((height, width), dtype=np.uint8)
        self._composite_buf = np.empty((height, width, 3), dtype=np.uint8)
        self._stroke_baseline = None
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.sync_cache_full()

    def composite_onto(
        self,
        frame_bgr: np.ndarray,
        dst: np.ndarray | None = None,
    ) -> np.ndarray:
        """Alpha-composite the drawing layer onto a BGR frame using cached dirty-ROI SIMD ops."""
        h, w = frame_bgr.shape[:2]
        if w != self.width or h != self.height:
            layer = cv2.resize(self.canvas, (w, h), interpolation=cv2.INTER_LINEAR)
            inv3 = np.repeat(255 - layer[:, :, 3:4], 3, axis=2)
            out = dst if (dst is not None and dst.shape == (h, w, 3)) else np.empty((h, w, 3), dtype=np.uint8)
            cv2.multiply(frame_bgr, inv3, dst=out, scale=1.0 / 255.0)
            cv2.add(out, layer[:, :, :3], dst=out)
            return out

        out = dst if (dst is not None and dst.shape == (h, w, 3)) else self._composite_buf
        np.copyto(out, frame_bgr)

        if self._dirty_bbox is not None:
            y1, y2, x1, x2 = self._dirty_bbox
            out_roi = out[y1:y2, x1:x2]
            frame_roi = frame_bgr[y1:y2, x1:x2]
            inv_roi = self._inv_alpha3_cache[y1:y2, x1:x2]
            fg_roi = self._fg_cache[y1:y2, x1:x2]
            cv2.multiply(frame_roi, inv_roi, dst=out_roi, scale=1.0 / 255.0)
            cv2.add(out_roi, fg_roi, dst=out_roi)

        return out if dst is not None else out.copy()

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
