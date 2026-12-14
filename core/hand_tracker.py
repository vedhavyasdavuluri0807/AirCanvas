"""MediaPipe HandLandmarker wrapper, geometric finger-state classifier, and skeleton renderer."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

PALM_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17),
)
FINGER_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (1, 2), (2, 3), (3, 4),        # Thumb
    (5, 6), (6, 7), (7, 8),        # Index
    (9, 10), (10, 11), (11, 12),   # Middle
    (13, 14), (14, 15), (15, 16),  # Ring
    (17, 18), (18, 19), (19, 20),  # Pinky
)
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = PALM_CONNECTIONS + FINGER_CONNECTIONS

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
        return (
            int(self.thumb)
            + int(self.index)
            + int(self.middle)
            + int(self.ring)
            + int(self.pinky)
        )

    def as_tuple(self) -> tuple[bool, bool, bool, bool, bool]:
        """Return (thumb, index, middle, ring, pinky)."""
        return (self.thumb, self.index, self.middle, self.ring, self.pinky)


@dataclass(frozen=True)
class HandDetection:
    """Detected hand landmarks, genuine model confidence, palm scale, and finger states."""

    handedness: str
    confidence: float
    landmarks: tuple[Landmark, ...]
    pixel_landmarks: tuple[tuple[int, int], ...]
    index_tip: tuple[int, int]
    finger_states: FingerStates
    hand_size: float = 0.18
    geometry_consistent: bool = True


def _to_isotropic(landmarks: Sequence[Landmark], aspect_ratio: float = 1.0) -> tuple[Landmark, ...]:
    """Convert normalized (x, y, z) landmarks to isotropic width-normalized 3D coordinates."""
    if abs(aspect_ratio - 1.0) < 1e-6 or aspect_ratio <= 1e-6:
        return tuple(landmarks)
    inv_aspect = 1.0 / aspect_ratio
    return tuple(Landmark(x=lm.x, y=lm.y * inv_aspect, z=lm.z) for lm in landmarks)


def _dist3d(a: Landmark, b: Landmark) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def _segment_cos3d(a: Landmark, b: Landmark, c: Landmark) -> float:
    """Cosine of angle between 3D vectors (b - a) and (c - b)."""
    v1x, v1y, v1z = b.x - a.x, b.y - a.y, b.z - a.z
    v2x, v2y, v2z = c.x - b.x, c.y - b.y, c.z - b.z
    n1 = math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
    n2 = math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)


def compute_hand_size_and_consistency(
    landmarks: Sequence[Landmark],
    aspect_ratio: float = 1.0,
) -> tuple[float, bool]:
    """Compute isotropic 3D palm scale and verify anatomical landmark consistency."""
    if len(landmarks) < 21:
        return 0.0, False
    iso = _to_isotropic(landmarks, aspect_ratio)
    palm_scale = max(
        _dist3d(iso[WRIST], iso[MIDDLE_MCP]),
        _dist3d(iso[INDEX_MCP], iso[PINKY_MCP]),
    )
    if not (0.015 <= palm_scale <= 0.85):
        return palm_scale, False

    index_span = _dist3d(iso[INDEX_MCP], iso[INDEX_TIP])
    ratio = index_span / max(palm_scale, 1e-5)
    consistent = 0.20 <= ratio <= 2.60
    return palm_scale, consistent


def _is_finger_extended(
    landmarks: Sequence[Landmark],
    mcp_idx: int,
    pip_idx: int,
    dip_idx: int,
    tip_idx: int,
    palm_scale: float,
) -> bool:
    """Classify non-thumb extension using 3D tilt-invariant distances and joint angles."""
    wrist = landmarks[WRIST]
    mcp = landmarks[mcp_idx]
    pip = landmarks[pip_idx]
    dip = landmarks[dip_idx]
    tip = landmarks[tip_idx]

    dist_tip_wrist = _dist3d(tip, wrist)
    dist_pip_wrist = _dist3d(pip, wrist)
    dist_dip_wrist = _dist3d(dip, wrist)
    dist_tip_mcp = _dist3d(tip, mcp)
    dist_pip_mcp = _dist3d(pip, mcp)
    dist_dip_mcp = _dist3d(dip, mcp)

    # Measure extension outward from MCP so forward/sideways/downward finger tilt
    # remains valid, while rejecting fingers folded flat onto the palm toward the wrist.
    radial_extended = (
        dist_tip_mcp > dist_pip_mcp * 1.15
        and dist_tip_mcp > dist_dip_mcp * 1.005
        and (dist_tip_mcp / palm_scale) > 0.24
        and dist_tip_wrist > dist_pip_wrist * 0.92
        and dist_tip_wrist > dist_dip_wrist * 0.92
    )
    if not radial_extended:
        return False

    cos_proximal = _segment_cos3d(mcp, pip, tip)
    cos_distal = _segment_cos3d(pip, dip, tip)
    cos_mcp_tilt = _segment_cos3d(wrist, mcp, tip)
    return cos_proximal > 0.22 and cos_distal > 0.15 and cos_mcp_tilt > -0.68


def _is_thumb_extended(landmarks: Sequence[Landmark], palm_scale: float) -> bool:
    """Classify thumb extension using mirror-invariant 3D palm ratios and joint alignment."""
    cmc = landmarks[THUMB_CMC]
    mcp = landmarks[THUMB_MCP]
    ip = landmarks[THUMB_IP]
    tip = landmarks[THUMB_TIP]
    index_mcp = landmarks[INDEX_MCP]
    pinky_mcp = landmarks[PINKY_MCP]

    tip_to_pinky = _dist3d(tip, pinky_mcp)
    mcp_to_pinky = _dist3d(mcp, pinky_mcp)
    ip_to_pinky = _dist3d(ip, pinky_mcp)
    tip_to_index = _dist3d(tip, index_mcp)
    ip_to_index = _dist3d(ip, index_mcp)

    away_from_palm = (
        tip_to_pinky > mcp_to_pinky * 1.12
        and tip_to_pinky > ip_to_pinky * 1.03
        and tip_to_index > ip_to_index * 1.02
        and (tip_to_index / palm_scale) > 0.42
    )
    if not away_from_palm:
        return False

    return _segment_cos3d(cmc, mcp, tip) > 0.20 and _segment_cos3d(mcp, ip, tip) > 0.20


def detect_finger_states(
    landmarks: Sequence[Landmark],
    handedness: str = "Right",
    aspect_ratio: float = 1.0,
) -> FingerStates:
    """Classify all five fingers as extended (True) or folded (False)."""
    if len(landmarks) < 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}.")

    _ = handedness
    iso = _to_isotropic(landmarks, aspect_ratio)
    palm_scale = max(
        _dist3d(iso[WRIST], iso[MIDDLE_MCP]),
        _dist3d(iso[INDEX_MCP], iso[PINKY_MCP]),
        1e-5,
    )
    thumb = _is_thumb_extended(iso, palm_scale)
    states = {
        name: _is_finger_extended(iso, mcp, pip, dip, tip, palm_scale)
        for name, mcp, pip, dip, tip in _FINGER_INDICES
    }
    return FingerStates(
        thumb=thumb,
        index=states["index"],
        middle=states["middle"],
        ring=states["ring"],
        pinky=states["pinky"],
    )


def _dist2d_iso(a: Landmark, b: Landmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def detect_two_hand_heart(
    detections: Sequence[HandDetection],
    aspect_ratio: float = 1.0,
) -> tuple[bool, tuple[float, float] | None]:
    """Detect a two-hand heart gesture and return `(detected, normalized_center)`."""
    if len(detections) < 2:
        return False, None

    ranked = sorted(detections, key=lambda d: d.confidence, reverse=True)
    a, b = ranked[0], ranked[1]
    if len(a.landmarks) < 21 or len(b.landmarks) < 21:
        return False, None

    iso_a = _to_isotropic(a.landmarks, aspect_ratio)
    iso_b = _to_isotropic(b.landmarks, aspect_ratio)
    palm_a = max(
        _dist3d(iso_a[WRIST], iso_a[MIDDLE_MCP]),
        _dist3d(iso_a[INDEX_MCP], iso_a[PINKY_MCP]),
        1e-5,
    )
    palm_b = max(
        _dist3d(iso_b[WRIST], iso_b[MIDDLE_MCP]),
        _dist3d(iso_b[INDEX_MCP], iso_b[PINKY_MCP]),
        1e-5,
    )
    avg_palm = 0.5 * (palm_a + palm_b)

    top_candidates = (
        (iso_a[INDEX_TIP], iso_b[INDEX_TIP], a.landmarks[INDEX_TIP], b.landmarks[INDEX_TIP]),
        (iso_a[MIDDLE_TIP], iso_b[MIDDLE_TIP], a.landmarks[MIDDLE_TIP], b.landmarks[MIDDLE_TIP]),
        (iso_a[INDEX_TIP], iso_b[MIDDLE_TIP], a.landmarks[INDEX_TIP], b.landmarks[MIDDLE_TIP]),
        (iso_a[MIDDLE_TIP], iso_b[INDEX_TIP], a.landmarks[MIDDLE_TIP], b.landmarks[INDEX_TIP]),
    )
    best_pair = min(top_candidates, key=lambda pair: _dist2d_iso(pair[0], pair[1]))
    top_dist = _dist2d_iso(best_pair[0], best_pair[1])
    thumb_dist = _dist2d_iso(iso_a[THUMB_TIP], iso_b[THUMB_TIP])
    mcp_sep = _dist2d_iso(iso_a[INDEX_MCP], iso_b[INDEX_MCP])

    top_y = 0.5 * (best_pair[0].y + best_pair[1].y)
    bot_y = 0.5 * (iso_a[THUMB_TIP].y + iso_b[THUMB_TIP].y)
    top_mid_x = 0.5 * (best_pair[0].x + best_pair[1].x)
    bot_mid_x = 0.5 * (iso_a[THUMB_TIP].x + iso_b[THUMB_TIP].x)
    heart_height = math.hypot(top_mid_x - bot_mid_x, top_y - bot_y)

    # Reject flat-pressed prayer hands (small knuckle spread) while allowing
    # touching wrists or thumb+index two-finger hearts.
    is_heart = (
        top_dist < 1.00 * avg_palm
        and thumb_dist < 1.00 * avg_palm
        and heart_height > 0.25 * avg_palm
        and (bot_y - top_y) > 0.08 * avg_palm
        and mcp_sep > 0.55 * avg_palm
        and top_dist < mcp_sep * 0.88
    )
    if not is_heart:
        return False, None

    top_cx = 0.5 * (best_pair[2].x + best_pair[3].x)
    top_cy = 0.5 * (best_pair[2].y + best_pair[3].y)
    bot_cx = 0.5 * (a.landmarks[THUMB_TIP].x + b.landmarks[THUMB_TIP].x)
    bot_cy = 0.5 * (a.landmarks[THUMB_TIP].y + b.landmarks[THUMB_TIP].y)
    cx = min(max(0.5 * (top_cx + bot_cx), 0.0), 1.0)
    cy = min(max(0.5 * (top_cy + bot_cy), 0.0), 1.0)
    return True, (cx, cy)


def detect_single_hand_pose_override(
    landmarks: Sequence[Landmark],
    finger_states: FingerStates,
    aspect_ratio: float = 1.0,
) -> str | None:
    """Detect landmark-specific poses ('HEART', 'OK', or 'IDLE') beyond boolean finger states."""
    if len(landmarks) < 21:
        return None

    iso = _to_isotropic(landmarks, aspect_ratio)
    palm_scale = max(
        _dist3d(iso[WRIST], iso[MIDDLE_MCP]),
        _dist3d(iso[INDEX_MCP], iso[PINKY_MCP]),
        1e-5,
    )
    pinch_dist = _dist3d(iso[THUMB_TIP], iso[INDEX_TIP])

    # OK sign: thumb and index pinched together while middle, ring, pinky stay extended.
    if (
        finger_states.middle
        and finger_states.ring
        and finger_states.pinky
        and pinch_dist < 0.40 * palm_scale
    ):
        return "OK"

    # Finger heart: thumb and index meet/cross above knuckle while other 3 fingers fold.
    heart_contact = min(pinch_dist, _dist3d(iso[THUMB_TIP], iso[INDEX_DIP]))
    if (
        not finger_states.middle
        and not finger_states.ring
        and not finger_states.pinky
        and pinch_dist < 0.48 * palm_scale
        and heart_contact < 0.36 * palm_scale
    ):
        raised_from_palm = (
            _dist3d(iso[INDEX_TIP], iso[WRIST]) > _dist3d(iso[INDEX_MCP], iso[WRIST]) * 1.10
            and _dist3d(iso[INDEX_TIP], iso[INDEX_MCP]) > 0.34 * palm_scale
            and _dist3d(iso[THUMB_TIP], iso[THUMB_CMC]) > 0.45 * palm_scale
            and _segment_cos3d(iso[WRIST], iso[INDEX_MCP], iso[INDEX_PIP]) > 0.05
        )
        if raised_from_palm:
            return "HEART"

    # Require upward thumb orientation for THUMBS_UP so resting sideways thumbs stay IDLE.
    if finger_states == FingerStates(True, False, False, False, False):
        pointing_up = (
            iso[THUMB_TIP].y < iso[THUMB_CMC].y - 0.12 * palm_scale
            and iso[THUMB_TIP].y < iso[THUMB_IP].y
        )
        if not pointing_up:
            return "IDLE"

    return None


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
        min_detection_confidence: float = 0.50,
        min_presence_confidence: float = 0.45,
        min_tracking_confidence: float = 0.35,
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
        if frame_bgr is None or frame_bgr.size == 0 or self._landmarker is None:
            return []

        height, width = frame_bgr.shape[:2]
        aspect_ratio = width / max(height, 1)
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        if self._running_mode == "VIDEO":
            if timestamp_ms is None:
                timestamp_ms = int(time.monotonic() * 1000)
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
            confidence = 0.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                category = result.handedness[idx][0]
                raw_handedness = getattr(category, "category_name", None) or getattr(
                    category, "display_name", "Right"
                )
                confidence = float(getattr(category, "score", 0.0))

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
            finger_states = detect_finger_states(
                landmarks,
                handedness=handedness,
                aspect_ratio=aspect_ratio,
            )
            hand_size, consistent = compute_hand_size_and_consistency(
                landmarks,
                aspect_ratio=aspect_ratio,
            )
            detections.append(
                HandDetection(
                    handedness=handedness,
                    confidence=confidence,
                    landmarks=landmarks,
                    pixel_landmarks=pixel_landmarks,
                    index_tip=pixel_landmarks[INDEX_TIP],
                    finger_states=finger_states,
                    hand_size=hand_size,
                    geometry_consistent=consistent,
                )
            )

        return detections

    @staticmethod
    def select_primary_hand(
        detections: Sequence[HandDetection],
        min_confidence: float = 0.0,
        preferred_wrist: tuple[float, float] | None = None,
        active_pose_fn: Callable[[HandDetection], float] | None = None,
    ) -> HandDetection | None:
        """Select primary hand using confidence, active-gesture priority, and wrist continuity."""
        valid = [d for d in detections if d.confidence >= min_confidence]
        if not valid:
            return None
        if len(valid) == 1:
            return valid[0]

        def _score(det: HandDetection) -> float:
            score = det.confidence
            if active_pose_fn is not None:
                score += active_pose_fn(det)
            if preferred_wrist is not None and len(det.landmarks) > WRIST:
                dist = math.hypot(
                    det.landmarks[WRIST].x - preferred_wrist[0],
                    det.landmarks[WRIST].y - preferred_wrist[1],
                )
                if dist < 0.25:
                    score += 1.5 * (1.0 - dist / 0.25)
            return score

        return max(valid, key=_score)

    @staticmethod
    def draw_landmarks(
        frame: np.ndarray,
        detection: HandDetection,
        highlight_index: bool = True,
        minimal: bool = False,
        show_confidence: bool = False,
    ) -> np.ndarray:
        """Render clean anti-aliased 21-landmark hand skeleton onto a BGR frame."""
        points = detection.pixel_landmarks
        if minimal:
            for start_idx, end_idx in FINGER_CONNECTIONS:
                cv2.line(frame, points[start_idx], points[end_idx], (185, 200, 215), 1, cv2.LINE_AA)
            if highlight_index:
                cv2.circle(frame, points[INDEX_TIP], 6, (0, 230, 255), -1, cv2.LINE_AA)
            return frame

        for start_idx, end_idx in PALM_CONNECTIONS:
            cv2.line(frame, points[start_idx], points[end_idx], (120, 145, 175), 2, cv2.LINE_AA)
        for start_idx, end_idx in FINGER_CONNECTIONS:
            cv2.line(frame, points[start_idx], points[end_idx], (210, 225, 238), 2, cv2.LINE_AA)

        for idx, pt in enumerate(points):
            if highlight_index and idx == INDEX_TIP:
                cv2.circle(frame, pt, 7, (0, 230, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 10, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.circle(frame, pt, 4, (75, 220, 130), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 5, (28, 30, 36), 1, cv2.LINE_AA)

        if show_confidence and detection.confidence > 0.0:
            wx, wy = points[WRIST]
            label = f"{detection.handedness} {detection.confidence * 100:.0f}%"
            cv2.putText(
                frame,
                label,
                (max(8, wx - 40), min(frame.shape[0] - 54, wy + 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (225, 240, 255),
                1,
                cv2.LINE_AA,
            )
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
