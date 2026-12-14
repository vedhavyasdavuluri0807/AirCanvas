"""Gesture classification, hysteresis debouncing, and 3-second clear-hold logic."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from core.hand_tracker import FingerStates


class Gesture(str, Enum):
    """Supported AirCanvas hand gesture states."""

    NONE = "NO HAND"
    DRAW = "DRAW"
    SELECT = "SELECT"
    PAUSE = "PAUSE"
    CLEAR_HOLD = "CLEAR HOLD"
    HEART = "HEART"
    THUMBS_UP = "THUMBS UP"
    LOVE = "LOVE"
    ROCK = "ROCK"
    PARTY = "PARTY"
    OK = "OK"
    MIDDLE_FINGER = "MIDDLE FINGER"
    IDLE = "IDLE"


REACTION_GESTURES: frozenset[Gesture] = frozenset(
    {
        Gesture.HEART,
        Gesture.THUMBS_UP,
        Gesture.LOVE,
        Gesture.ROCK,
        Gesture.PARTY,
        Gesture.OK,
        Gesture.MIDDLE_FINGER,
    }
)


@dataclass(frozen=True)
class GestureState:
    """Output state produced per frame by GestureEngine."""

    raw_gesture: Gesture
    active_gesture: Gesture
    is_drawing: bool
    stroke_action: str  # "none" | "start" | "continue" | "end"
    clear_progress: float
    should_clear: bool
    display_label: str
    is_reaction: bool = False


def classify_hand_pose(finger_states: FingerStates | None) -> Gesture:
    """Map finger extension booleans to a raw Gesture."""
    if finger_states is None:
        return Gesture.NONE

    thumb = finger_states.thumb
    index = finger_states.index
    middle = finger_states.middle
    ring = finger_states.ring
    pinky = finger_states.pinky

    # Index finger raised (middle, ring, pinky folded; thumb relaxed or folded)
    if index and not middle and not ring and not pinky:
        return Gesture.DRAW

    # Index and middle fingers raised (ring and pinky folded)
    if index and middle and not ring and not pinky:
        return Gesture.SELECT

    # Closed fist (all fingers folded)
    if not thumb and not index and not middle and not ring and not pinky:
        return Gesture.PAUSE

    # Open palm (all five fingers extended)
    if thumb and index and middle and ring and pinky:
        return Gesture.CLEAR_HOLD

    # Middle finger raised (index, ring, pinky folded; thumb relaxed or folded)
    if not index and middle and not ring and not pinky:
        return Gesture.MIDDLE_FINGER

    # Thumb + Index + Pinky ("I Love You" sign)
    if thumb and index and not middle and not ring and pinky:
        return Gesture.LOVE

    # Index + Pinky ("Rock On" sign)
    if not thumb and index and not middle and not ring and pinky:
        return Gesture.ROCK

    # Thumb + Pinky ("Shaka / Party" sign)
    if thumb and not index and not middle and not ring and pinky:
        return Gesture.PARTY

    # Thumb only raised
    if thumb and not index and not middle and not ring and not pinky:
        return Gesture.THUMBS_UP

    return Gesture.IDLE


class GestureEngine:
    """Debounces hand gestures with hysteresis, blur grace, and 3s palm clear."""

    def __init__(
        self,
        debounce_frames: int = 3,
        clear_hold_seconds: float = 3.0,
        post_select_extra_frames: int = 2,
        clear_grace_frames: int = 2,
        draw_idle_grace_frames: int = 1,
        time_provider: Callable[[], float] | None = None,
    ) -> None:
        if debounce_frames < 1:
            raise ValueError("debounce_frames must be at least 1.")
        if clear_hold_seconds <= 0.0:
            raise ValueError("clear_hold_seconds must be positive.")

        self.debounce_frames = debounce_frames
        self.clear_hold_seconds = clear_hold_seconds
        self.post_select_extra_frames = max(0, post_select_extra_frames)
        self.clear_grace_frames = max(1, clear_grace_frames)
        self.draw_idle_grace_frames = max(0, draw_idle_grace_frames)
        self._time_provider = time_provider or time.monotonic

        self._active_gesture: Gesture = Gesture.NONE
        self._candidate_gesture: Gesture = Gesture.NONE
        self._candidate_count: int = 0
        self._was_drawing: bool = False
        self._post_select_guard: bool = False
        self._draw_idle_miss_frames: int = 0

        self._clear_hold_start: float | None = None
        self._clear_triggered_this_hold: bool = False
        self._clear_miss_frames: int = 0

    @property
    def active_gesture(self) -> Gesture:
        """Current debounced gesture."""
        return self._active_gesture

    def reset(self) -> None:
        """Reset all debouncing, hysteresis, and clear-hold state."""
        self._active_gesture = Gesture.NONE
        self._candidate_gesture = Gesture.NONE
        self._candidate_count = 0
        self._was_drawing = False
        self._post_select_guard = False
        self._draw_idle_miss_frames = 0
        self._clear_hold_start = None
        self._clear_triggered_this_hold = False
        self._clear_miss_frames = 0

    def update(
        self,
        finger_states: FingerStates | None,
        timestamp: float | None = None,
        gesture_override: Gesture | None = None,
    ) -> GestureState:
        """Advance gesture state by one frame using real timestamps."""
        now = self._time_provider() if timestamp is None else timestamp
        raw_gesture = (
            gesture_override
            if gesture_override is not None
            else classify_hand_pose(finger_states)
        )

        # Handle tracking loss immediately so stray strokes never bridge lost frames.
        if raw_gesture == Gesture.NONE:
            self._candidate_gesture = Gesture.NONE
            self._candidate_count = 0
            self._active_gesture = Gesture.NONE
            self._post_select_guard = False
            self._draw_idle_miss_frames = 0
            self._clear_hold_start = None
            self._clear_triggered_this_hold = False
            self._clear_miss_frames = 0

            stroke_action = "end" if self._was_drawing else "none"
            self._was_drawing = False
            return GestureState(
                raw_gesture=raw_gesture,
                active_gesture=Gesture.NONE,
                is_drawing=False,
                stroke_action=stroke_action,
                clear_progress=0.0,
                should_clear=False,
                display_label=Gesture.NONE.value,
            )

        # Debounce candidate transitions with extra separation from SELECT/CLEAR -> DRAW.
        if raw_gesture == self._candidate_gesture:
            self._candidate_count += 1
        else:
            self._candidate_gesture = raw_gesture
            self._candidate_count = 1

        required_frames = self.debounce_frames
        if raw_gesture == Gesture.DRAW and self._post_select_guard:
            required_frames += self.post_select_extra_frames

        if self._candidate_count >= required_frames:
            if raw_gesture in (Gesture.SELECT, Gesture.CLEAR_HOLD) or raw_gesture in REACTION_GESTURES:
                self._post_select_guard = True
            elif raw_gesture in (Gesture.DRAW, Gesture.PAUSE):
                self._post_select_guard = False
            self._active_gesture = raw_gesture

        # Stop immediately on SELECT, PAUSE, or CLEAR_HOLD; tolerate brief 1-frame IDLE blur.
        if self._active_gesture == Gesture.DRAW and raw_gesture == Gesture.DRAW:
            self._draw_idle_miss_frames = 0
            is_drawing = True
        elif (
            self._active_gesture == Gesture.DRAW
            and raw_gesture == Gesture.IDLE
            and self._was_drawing
            and self._draw_idle_miss_frames < self.draw_idle_grace_frames
        ):
            self._draw_idle_miss_frames += 1
            is_drawing = True
        else:
            self._draw_idle_miss_frames = 0
            is_drawing = False

        if is_drawing and not self._was_drawing:
            stroke_action = "start"
        elif is_drawing and self._was_drawing:
            stroke_action = "continue"
        elif not is_drawing and self._was_drawing:
            stroke_action = "end"
        else:
            stroke_action = "none"
        self._was_drawing = is_drawing

        # Open palm 3-second hold timer with short flicker tolerance.
        clear_progress = 0.0
        should_clear = False
        if self._active_gesture == Gesture.CLEAR_HOLD:
            self._clear_miss_frames = 0
            if self._clear_hold_start is None:
                self._clear_hold_start = now
                self._clear_triggered_this_hold = False
            elapsed = max(0.0, now - self._clear_hold_start)
            clear_progress = min(elapsed / self.clear_hold_seconds, 1.0)
            if elapsed >= self.clear_hold_seconds and not self._clear_triggered_this_hold:
                should_clear = True
                self._clear_triggered_this_hold = True
        else:
            self._clear_miss_frames += 1
            if self._clear_miss_frames >= self.clear_grace_frames:
                self._clear_hold_start = None
                self._clear_triggered_this_hold = False

        if self._active_gesture == Gesture.CLEAR_HOLD:
            if should_clear or self._clear_triggered_this_hold:
                display_label = "CANVAS CLEARED"
            else:
                remaining = max(
                    0.0,
                    self.clear_hold_seconds - (clear_progress * self.clear_hold_seconds),
                )
                display_label = f"HOLD PALM TO CLEAR ({remaining:.1f}s)"
        else:
            display_label = self._active_gesture.value

        return GestureState(
            raw_gesture=raw_gesture,
            active_gesture=self._active_gesture,
            is_drawing=is_drawing,
            stroke_action=stroke_action,
            clear_progress=clear_progress,
            should_clear=should_clear,
            display_label=display_label,
            is_reaction=self._active_gesture in REACTION_GESTURES,
        )
