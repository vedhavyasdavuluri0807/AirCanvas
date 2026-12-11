"""Lightweight adaptive low-light preprocessing and motion-blur diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessResult:
    """Processed BGR frame for inference plus lighting and blur diagnostics."""

    frame_bgr: np.ndarray
    bypassed: bool
    mean_luma: float
    contrast_std: float
    blur_score: float = 0.0
    motion_blurred: bool = False


class AdaptivePreprocessor:
    """Conditionally enhances low-light inference frames without smearing motion edges.

    Preserves image aspect ratio and leaves the displayed camera preview
    completely natural and independent.
    """

    def __init__(
        self,
        enabled: bool = True,
        target_width: int = 640,
        target_height: int = 360,
        luma_threshold: float = 82.0,
        contrast_threshold: float = 28.0,
        blur_threshold: float = 25.0,
        gamma: float = 0.72,
    ) -> None:
        self.enabled = enabled
        self.target_width = target_width
        self.target_height = target_height
        self.luma_threshold = luma_threshold
        self.contrast_threshold = contrast_threshold
        self.blur_threshold = blur_threshold
        self.gamma = gamma

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self._gamma_lut = self._build_gamma_lut(gamma)
        self.last_bypassed: bool = True
        self.last_luma: float = 0.0
        self.last_blur_score: float = 0.0
        self.last_motion_blurred: bool = False

    @staticmethod
    def _build_gamma_lut(gamma: float) -> np.ndarray:
        inv = max(gamma, 0.1)
        return np.array(
            [min(255, int(round(((i / 255.0) ** inv) * 255.0))) for i in range(256)],
            dtype=np.uint8,
        )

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
    def measure_frame_metrics(frame_bgr: np.ndarray) -> tuple[float, float, float]:
        """Compute fast mean luma, contrast std, and Laplacian sharpness score."""
        thumb = cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        mean_val, std_val = cv2.meanStdDev(gray)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        return float(mean_val[0][0]), float(std_val[0][0]), lap_var

    def process(self, frame_bgr: np.ndarray) -> PreprocessResult:
        """Prepare a BGR frame for hand landmark inference without mutating input."""
        scaled = self._resize_aspect_preserving(frame_bgr)
        mean_luma, contrast_std, blur_score = self.measure_frame_metrics(scaled)
        motion_blurred = contrast_std > 12.0 and blur_score < self.blur_threshold

        self.last_luma = mean_luma
        self.last_blur_score = blur_score
        self.last_motion_blurred = motion_blurred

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
                blur_score=blur_score,
                motion_blurred=motion_blurred,
            )

        self.last_bypassed = False
        work = scaled.copy() if scaled is frame_bgr else scaled

        if mean_luma < self.luma_threshold:
            cv2.LUT(work, self._gamma_lut, dst=work)

        # Luminance-only CLAHE preserves skin tones and avoids blurring fast edges.
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = self._clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

        return PreprocessResult(
            frame_bgr=enhanced,
            bypassed=False,
            mean_luma=mean_luma,
            contrast_std=contrast_std,
            blur_score=blur_score,
            motion_blurred=motion_blurred,
        )
