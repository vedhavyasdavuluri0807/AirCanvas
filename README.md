# AirCanvas

**Draw beyond the screen.**

AirCanvas is an open-source, fully offline desktop application that lets you draw in the air using real-time hand gestures and a standard webcam—with zero cloud APIs, zero telemetry, and CPU-only inference.

---

## Features (MVP)

- **Real-Time Hand Tracking (CPU-Only):** MediaPipe `HandLandmarker` tracks 21 3D hand landmarks for both **left and right hands** at a target of 30 FPS on mirrored webcam video.
- **Low-Jitter Smoothing:** Adaptive 2D One Euro Filter eliminates hand tremor during slow, precise drawing while keeping fast strokes responsive.
- **Gesture Controls with Debouncing:**
  - **Index finger raised:** Draw continuous anti-aliased strokes.
  - **Index + middle fingers raised:** Selection mode (hover over the top toolbar to pick colors, eraser, brush size, undo/redo, clear, or save).
  - **Closed fist:** Pause drawing cleanly without stray lines.
  - **Open palm held for 3 seconds:** Clear canvas (with visual countdown bar and full undo support).
- **Layered Drawing Engine:** Separate BGRA drawing layer composited over the live webcam feed, with color palette, adjustable brush/eraser thickness, multi-step undo/redo, and PNG export (`exports/`).

---

## Project Structure

```text
AirCanvas/
├── main.py                 # OpenCV MVP desktop interface & main event loop
├── core/
│   ├── __init__.py
│   ├── camera.py           # Webcam capture, mirroring, and FPS counter
│   ├── hand_tracker.py     # MediaPipe HandLandmarker wrapper & finger geometry
│   ├── gesture_engine.py   # Gesture classification, debouncing, 3s clear-hold
│   ├── drawing_engine.py   # Separate BGRA canvas, undo/redo, PNG export
│   └── smoothing.py        # Adaptive 2D One Euro Filter & EMA smoother
├── models/
│   └── hand_landmarker.task
├── assets/
├── tests/
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Create and activate a virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Model asset

AirCanvas uses MediaPipe's local `hand_landmarker.task` stored at `models/hand_landmarker.task` for 100% offline execution.

---

## Launch AirCanvas

```powershell
.\.venv\Scripts\python.exe main.py
```

Optional flags:

```powershell
.\.venv\Scripts\python.exe main.py --camera 0 --width 1280 --height 720 --fps 30
```

---

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `S` | Save artwork as PNG (`exports/`) |
| `Z` / `U` | Undo |
| `Y` / `R` | Redo |
| `C` | Clear canvas (undoable) |
| `E` | Toggle Eraser |
| `+` / `-` (or `]` / `[`) | Increase / decrease brush or eraser size |
| `1` – `8` | Quick-select palette color |
| `L` | Toggle hand landmark overlay |
| `Q` / `Esc` | Quit |

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Privacy

- Runs 100% locally on CPU.
- No cloud APIs, no telemetry, and no webcam video recording or uploading.
