"""Core computer vision, gesture, preprocessing, pipeline, and drawing modules for AirCanvas."""

from core.camera import FPSCounter, WebcamCapture, default_camera_backend
from core.drawing_engine import ColorOption, DrawingEngine
from core.gesture_engine import Gesture, GestureEngine, GestureState
from core.hand_tracker import FingerStates, HandDetection, HandTracker, Landmark
from core.pipeline import AsyncVisionPipeline, InferenceSnapshot, LatestFrameSlot
from core.preprocessing import AdaptivePreprocessor, PreprocessResult
from core.presets import (
    AutoPresetController,
    PresetConfig,
    QualityPreset,
    resolve_preset_config,
)
from core.smoothing import EMASmoother2D, OneEuroFilter2D, map_normalized_to_canvas

__all__ = [
    "AdaptivePreprocessor",
    "AsyncVisionPipeline",
    "AutoPresetController",
    "ColorOption",
    "DrawingEngine",
    "EMASmoother2D",
    "FPSCounter",
    "FingerStates",
    "Gesture",
    "GestureEngine",
    "GestureState",
    "HandDetection",
    "HandTracker",
    "InferenceSnapshot",
    "Landmark",
    "LatestFrameSlot",
    "OneEuroFilter2D",
    "PreprocessResult",
    "PresetConfig",
    "QualityPreset",
    "WebcamCapture",
    "default_camera_backend",
    "map_normalized_to_canvas",
    "resolve_preset_config",
]
