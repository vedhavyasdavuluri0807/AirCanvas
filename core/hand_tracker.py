"""MediaPipe HandLandmarker wrapper and geometric finger-state detector."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# Canonical 21-landmark MediaPipe hand topology connections
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm arch
)

WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

_FINGER_INDICES: tuple[tuple[str, int, int, int, int], ...] = (
    ("index", INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    ("ring", RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    ("pinky", PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
)


@dataclass(frozen=True)
class Landmark:
    """Single normalized 3D hand landmark."""

    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class FingerStates:
    """Boolean extension state for each of the five fingers."""

    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool

    @property
    def extended_count(self) -> int:
        """Total number of extended fingers."""
        return int(self.thumb) + int(self.index) + int(self.middle) + int(self.ring) + int(self.pinky)

    def as_tuple(self) -> tuple[bool, bool, bool, bool, bool]:
        """Return (thumb, index, middle, ring, pinky)."""
        return (self.thumb, self.index, self.middle, self.ring, self.pinky)


@dataclass(frozen=True)
class HandDetection:
    """Detected hand landmarks, handedness, and derived finger states."""

    handedness: str
    confidence: float
    landmarks: tuple[Landmark, ...]
    pixel_landmarks: tuple[tuple[int, int], ...]
    index_tip: tuple[int, int]
    finger_states: FingerStates


def _dist2d(a: Landmark, b: Landmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _dot2d(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * bx + ay * by


def _is_finger_extended(
    landmarks: Sequence[Landmark],
    mcp_idx: int,
    pip_idx: int,
    dip_idx: int,
    tip_idx: int,
) -> bool:
    """Determine if a non-thumb finger is extended using orientation-invariant geometry."""
    wrist = landmarks[WRIST]
    mcp = landmarks[mcp_idx]
    pip = landmarks[pip_idx]
    dip = landmarks[dip_idx]
    tip = landmarks[tip_idx]

    dist_tip_wrist = _dist2d(tip, wrist)
    dist_pip_wrist = _dist2d(pip, wrist)
    dist_dip_wrist = _dist2d(dip, wrist)
    dist_tip_mcp = _dist2d(tip, mcp)
    dist_pip_mcp = _dist2d(pip, mcp)

    # Tip must reach noticeably past PIP both from the wrist and from the knuckle.
    radial_extended = (
        dist_tip_wrist > dist_pip_wrist * 1.12
        and dist_tip_wrist > dist_dip_wrist * 1.02
        and dist_tip_mcp > dist_pip_mcp * 1.20
    )
    if not radial_extended:
        return False

    # Proximal segment (MCP -> PIP) and distal segment (PIP -> TIP) should align forward.
    v1x, v1y = pip.x - mcp.x, pip.y - mcp.y
    v2x, v2y = tip.x - pip.x, tip.y - pip.y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return False
    cos_angle = _dot2d(v1x, v1y, v2x, v2y) / (n1 * n2)
    return cos_angle > 0.35


def _is_thumb_extended(landmarks: Sequence[Landmark]) -> bool:
    """Determine if the thumb is extended using mirror-invariant palm geometry."""
    wrist = landmarks[WRIST]
    cmc = landmarks[THUMB_CMC]
    mcp = landmarks[THUMB_MCP]
    ip = landmarks[THUMB_IP]
    tip = landmarks[THUMB_TIP]
    index_mcp = landmarks[INDEX_MCP]
    middle_mcp = landmarks[MIDDLE_MCP]
    pinky_mcp = landmarks[PINKY_MCP]

    palm_scale = max(_dist2d(wrist, middle_mcp), _dist2d(index_mcp, pinky_mcp), 1e-5)

    # Extended thumb moves away from both the index knuckle and the pinky knuckle.
    tip_to_pinky = _dist2d(tip, pinky_mcp)
    mcp_to_pinky = _dist2d(mcp, pinky_mcp)
    ip_to_pinky = _dist2d(ip, pinky_mcp)
    tip_to_index = _dist2d(tip, index_mcp)
    ip_to_index = _dist2d(ip, index_mcp)

    away_from_palm = (
        tip_to_pinky > mcp_to_pinky * 1.12
        and tip_to_pinky > ip_to_pinky * 1.03
        and tip_to_index > ip_to_index * 1.02
        and (tip_to_index / palm_scale) > 0.42
    )
    if not away_from_palm:
        return False

    v1x, v1y = mcp.x - cmc.x, mcp.y - cmc.y
    v2x, v2y = tip.x - ip.x, tip.y - ip.y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return False
    cos_angle = _dot2d(v1x, v1y, v2x, v2y) / (n1 * n2)
    return cos_angle > 0.20


def detect_finger_states(
    landmarks: Sequence[Landmark],
    handedness: str = "Right",
) -> FingerStates:
    """Classify all five fingers as extended (True) or folded (False).

    The `handedness` parameter is accepted for API symmetry; geometric ratios
    against palm landmarks work identically for left and right hands.
    """
    if len(landmarks) < 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}.")

    _ = handedness  # Symmetric palm geometry handles Left and Right identically.
    thumb = _is_thumb_extended(landmarks)
    states = {
        name: _is_finger_extended(landmarks, mcp, pip, dip, tip)
        for name, mcp, pip, dip, tip in _FINGER_INDICES
    }
    return FingerStates(
        thumb=thumb,
        index=states["index"],
        middle=states["middle"],
        ring=states["ring"],
        pinky=states["pinky"],
    )


def _normalize_handedness(raw_label: str, mirrored_input: bool) -> str:
    """Correct MediaPipe handedness label when the input frame was horizontally flipped."""
    label = raw_label.strip().title()
    if label not in ("Left", "Right"):
        return label or "Unknown"
    if not mirrored_input:
        return label
    return "Right" if label == "Left" else "Left"


class HandTracker:
    """CPU-only MediaPipe HandLandmarker wrapper supporting left and right hands."""

    def __init__(
        self,
        model_path: str | Path = "models/hand_landmarker.task",
        num_hands: int = 1,
        min_detection_confidence: float = 0.6,
        min_presence_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
        mirrored_input: bool = True,
        running_mode: str = "VIDEO",
    ) -> None:
        resolved_model = Path(model_path)
        if not resolved_model.is_file():
            raise FileNotFoundError(
                f"Hand landmarker model not found at '{resolved_model}'. "
                "Download hand_landmarker.task into the models/ directory."
            )

        mode_upper = running_mode.upper()
        if mode_upper == "VIDEO":
            mp_mode = mp_vision.RunningMode.VIDEO
        elif mode_upper == "IMAGE":
            mp_mode = mp_vision.RunningMode.IMAGE
        else:
            raise ValueError("running_mode must be 'VIDEO' or 'IMAGE'.")

        self.model_path = resolved_model
        self.mirrored_input = mirrored_input
        self._running_mode = mode_upper
        self._last_timestamp_ms = -1

        base_options = mp_python.BaseOptions(
            model_asset_path=str(resolved_model),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        )
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_mode,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def process(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> list[HandDetection]:
        """Detect hands in a BGR frame and return structured HandDetection objects."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        height, width = frame_bgr.shape[:2]
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        if self._running_mode == "VIDEO":
            if timestamp_ms is None:
                timestamp_ms = int(time.perf_counter() * 1000)
            if timestamp_ms <= self._last_timestamp_ms:
                timestamp_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = timestamp_ms
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return []

        detections: list[HandDetection] = []
        for idx, raw_landmarks in enumerate(result.hand_landmarks):
            raw_handedness = "Right"
            confidence = 1.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                category = result.handedness[idx][0]
                raw_handedness = getattr(category, "category_name", None) or getattr(
                    category, "display_name", "Right"
                )
                confidence = float(getattr(category, "score", 1.0))

            handedness = _normalize_handedness(raw_handedness, self.mirrored_input)
            landmarks = tuple(
                Landmark(x=float(lm.x), y=float(lm.y), z=float(lm.z))
                for lm in raw_landmarks
            )
            pixel_landmarks = tuple(
                (
                    int(min(max(round(lm.x * (width - 1)), 0), width - 1)),
                    int(min(max(round(lm.y * (height - 1)), 0), height - 1)),
                )
                for lm in landmarks
            )
            finger_states = detect_finger_states(landmarks, handedness=handedness)
            detections.append(
                HandDetection(
                    handedness=handedness,
                    confidence=confidence,
                    landmarks=landmarks,
                    pixel_landmarks=pixel_landmarks,
                    index_tip=pixel_landmarks[INDEX_TIP],
                    finger_states=finger_states,
                )
            )

        return detections

    @staticmethod
    def select_primary_hand(detections: Sequence[HandDetection]) -> HandDetection | None:
        """Select the highest-confidence detected hand, or None if no hands found."""
        if not detections:
            return None
        return max(detections, key=lambda d: d.confidence)

    @staticmethod
    def draw_landmarks(
        frame: np.ndarray,
        detection: HandDetection,
        highlight_index: bool = True,
    ) -> np.ndarray:
        """Render all 21 landmarks and skeleton connections onto a BGR frame."""
        points = detection.pixel_landmarks
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame,
                points[start_idx],
                points[end_idx],
                (200, 210, 220),
                2,
                cv2.LINE_AA,
            )

        for idx, pt in enumerate(points):
            if highlight_index and idx == INDEX_TIP:
                cv2.circle(frame, pt, 8, (0, 230, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 10, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.circle(frame, pt, 4, (70, 220, 120), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 5, (30, 30, 30), 1, cv2.LINE_AA)
        return frame

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
