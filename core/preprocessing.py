"""Lightweight adaptive low-light preprocessing for hand inference frames."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessResult:
    """Processed BGR frame for inference plus diagnostic metadata."""

    frame_bgr: np.ndarray
    bypassed: bool
    mean_luma: float
    contrast_std: float


class AdaptivePreprocessor:
    """Conditionally enhances low-light / low-contrast inference frames.

    Always preserves aspect ratio and leaves the original camera display frame
    completely untouched. When lighting is already sufficient, enhancement is
    bypassed with zero extra filtering overhead.
    """

    def __init__(
        self,
        enabled: bool = True,
        target_width: int = 640,
        target_height: int = 360,
        luma_threshold: float = 82.0,
        contrast_threshold: float = 28.0,
        gamma: float = 0.72,
    ) -> None:
        self.enabled = enabled
        self.target_width = target_width
        self.target_height = target_height
        self.luma_threshold = luma_threshold
        self.contrast_threshold = contrast_threshold
        self.gamma = gamma

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self._gamma_lut = self._build_gamma_lut(gamma)
        self.last_bypassed: bool = True
        self.last_luma: float = 0.0

    @staticmethod
    def _build_gamma_lut(gamma: float) -> np.ndarray:
        inv = max(gamma, 0.1)
        table = np.array(
            [min(255, int(round(((i / 255.0) ** inv) * 255.0))) for i in range(256)],
            dtype=np.uint8,
        )
        return table

    def set_target_size(self, width: int, height: int) -> None:
        """Update target inference resolution bounds."""
        self.target_width = max(160, int(width))
        self.target_height = max(90, int(height))

    def _resize_aspect_preserving(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        if w <= self.target_width and h <= self.target_height:
            return frame_bgr

        scale = min(self.target_width / w, self.target_height / h)
        new_w = max(2, int(round(w * scale)))
        new_h = max(2, int(round(h * scale)))
        return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def measure_lighting(frame_bgr: np.ndarray) -> tuple[float, float]:
        """Compute fast mean luma and contrast std on a tiny grayscale thumbnail."""
        thumb = cv2.resize(frame_bgr, (64, 36), interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        mean_val, std_val = cv2.meanStdDev(gray)
        return float(mean_val[0][0]), float(std_val[0][0])

    def process(self, frame_bgr: np.ndarray) -> PreprocessResult:
        """Prepare a BGR frame for hand landmark inference without mutating input."""
        scaled = self._resize_aspect_preserving(frame_bgr)
        mean_luma, contrast_std = self.measure_lighting(scaled)
        self.last_luma = mean_luma

        needs_enhancement = self.enabled and (
            mean_luma < self.luma_threshold or contrast_std < self.contrast_threshold
        )
        if not needs_enhancement:
            self.last_bypassed = True
            return PreprocessResult(
                frame_bgr=scaled,
                bypassed=True,
                mean_luma=mean_luma,
                contrast_std=contrast_std,
            )

        self.last_bypassed = False
        work = scaled.copy() if scaled is frame_bgr else scaled

        # Gentle gamma lift only when frame is actually dark.
        if mean_luma < self.luma_threshold:
            cv2.LUT(work, self._gamma_lut, dst=work)

        # Lightweight CLAHE on luminance channel only to preserve natural skin color.
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = self._clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

        # Optional mild denoise only in very dark, noisy scenes.
        if mean_luma < 45.0:
            enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0.6)

        return PreprocessResult(
            frame_bgr=enhanced,
            bypassed=False,
            mean_luma=mean_luma,
            contrast_std=contrast_std,
        )
