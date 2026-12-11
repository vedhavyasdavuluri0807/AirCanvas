"""Core computer vision, gesture, smoothing, and drawing modules for AirCanvas."""

from core.camera import FPSCounter, WebcamCapture
from core.drawing_engine import ColorOption, DrawingEngine
from core.gesture_engine import Gesture, GestureEngine, GestureState
from core.hand_tracker import FingerStates, HandDetection, HandTracker, Landmark
from core.smoothing import EMASmoother2D, OneEuroFilter2D

__all__ = [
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
    "Landmark",
    "OneEuroFilter2D",
    "WebcamCapture",
]
