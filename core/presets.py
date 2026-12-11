"""Configurable vision quality presets and adaptive Auto preset controller."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum


class QualityPreset(str, Enum):
    """Selectable vision quality/performance tiers."""

    PERFORMANCE = "performance"
    BALANCED = "balanced"
    PRECISION = "precision"
    AUTO = "auto"


@dataclass(frozen=True)
class PresetConfig:
    """Runtime vision, preprocessing, smoothing, and overlay parameters."""

    tier: QualityPreset
    inference_width: int
    inference_height: int
    adaptive_preprocessing: bool
    smoothing_min_cutoff: float
    smoothing_beta: float
    minimal_overlays: bool
    min_detection_confidence: float
    min_presence_confidence: float
    min_tracking_confidence: float


PRESET_CONFIGS: dict[QualityPreset, PresetConfig] = {
    QualityPreset.PERFORMANCE: PresetConfig(
        tier=QualityPreset.PERFORMANCE,
        inference_width=480,
        inference_height=270,
        adaptive_preprocessing=False,
        smoothing_min_cutoff=1.35,
        smoothing_beta=0.025,
        minimal_overlays=True,
        min_detection_confidence=0.55,
        min_presence_confidence=0.55,
        min_tracking_confidence=0.50,
    ),
    QualityPreset.BALANCED: PresetConfig(
        tier=QualityPreset.BALANCED,
        inference_width=640,
        inference_height=360,
        adaptive_preprocessing=True,
        smoothing_min_cutoff=1.15,
        smoothing_beta=0.020,
        minimal_overlays=False,
        min_detection_confidence=0.60,
        min_presence_confidence=0.60,
        min_tracking_confidence=0.55,
    ),
    QualityPreset.PRECISION: PresetConfig(
        tier=QualityPreset.PRECISION,
        inference_width=960,
        inference_height=540,
        adaptive_preprocessing=True,
        smoothing_min_cutoff=0.95,
        smoothing_beta=0.015,
        minimal_overlays=False,
        min_detection_confidence=0.65,
        min_presence_confidence=0.65,
        min_tracking_confidence=0.60,
    ),
}


def resolve_preset_config(preset: QualityPreset | str) -> PresetConfig:
    """Resolve a QualityPreset (or string name) to its initial PresetConfig."""
    if isinstance(preset, str):
        preset = QualityPreset(preset.strip().lower())
    if preset == QualityPreset.AUTO:
        return PRESET_CONFIGS[QualityPreset.BALANCED]
    return PRESET_CONFIGS[preset]


class AutoPresetController:
    """Dynamically adjusts effective quality tier based on measured FPS and frame latency."""

    _TIER_ORDER = (
        QualityPreset.PERFORMANCE,
        QualityPreset.BALANCED,
        QualityPreset.PRECISION,
    )

    def __init__(
        self,
        requested_preset: QualityPreset | str = QualityPreset.AUTO,
        window_size: int = 30,
        cooldown_frames: int = 45,
    ) -> None:
        if isinstance(requested_preset, str):
            requested_preset = QualityPreset(requested_preset.strip().lower())
        self.requested_preset = requested_preset
        self._current_tier = (
            QualityPreset.BALANCED
            if requested_preset == QualityPreset.AUTO
            else requested_preset
        )
        self._fps_window: deque[float] = deque(maxlen=window_size)
        self._latency_window: deque[float] = deque(maxlen=window_size)
        self._cooldown = 0
        self._cooldown_frames = cooldown_frames

    @property
    def active_config(self) -> PresetConfig:
        """Current effective PresetConfig."""
        return PRESET_CONFIGS[self._current_tier]

    @property
    def active_tier(self) -> QualityPreset:
        """Current effective quality tier."""
        return self._current_tier

    def observe(self, fps: float, frame_time_ms: float) -> PresetConfig:
        """Record a measured frame and adjust active tier if AUTO is enabled."""
        if self.requested_preset != QualityPreset.AUTO:
            return self.active_config

        if fps > 0.0:
            self._fps_window.append(fps)
        if frame_time_ms >= 0.0:
            self._latency_window.append(frame_time_ms)

        if self._cooldown > 0:
            self._cooldown -= 1
            return self.active_config

        if len(self._fps_window) < self._fps_window.maxlen:
            return self.active_config

        avg_fps = sum(self._fps_window) / len(self._fps_window)
        avg_ms = (
            sum(self._latency_window) / len(self._latency_window)
            if self._latency_window
            else 0.0
        )
        idx = self._TIER_ORDER.index(self._current_tier)

        if (avg_fps < 23.0 or avg_ms > 42.0) and idx > 0:
            self._current_tier = self._TIER_ORDER[idx - 1]
            self._cooldown = self._cooldown_frames
            self._fps_window.clear()
            self._latency_window.clear()
        elif avg_fps >= 29.0 and avg_ms < 22.0 and idx < len(self._TIER_ORDER) - 1:
            self._current_tier = self._TIER_ORDER[idx + 1]
            self._cooldown = self._cooldown_frames
            self._fps_window.clear()
            self._latency_window.clear()

        return self.active_config
