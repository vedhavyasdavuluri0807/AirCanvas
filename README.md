# AirCanvas

**Draw beyond the screen.**

AirCanvas (`v0.1.3`) is an open-source, fully offline desktop application that lets you draw in the air using real-time hand gestures and a standard webcam—with zero cloud APIs, zero telemetry, and CPU-only inference.

---

## What's New in v0.1.3 (Fast Motion Tracking Update)

- **Adaptive Motion Validation (`OneEuroFilter2D`):** Replaces fixed `220 px` jump caps with velocity, elapsed-time, hand-size, canvas-resolution, movement-direction, and landmark-geometry validation—eliminating dropped valid fast swipes while still rejecting isolated single-frame spikes.
- **Chronological Async Inference Queue (`AsyncVisionPipeline`):** Drains completed valid inference snapshots in strict capture order using real monotonic timestamps, ensuring intermediate fingertip coordinates are processed once each without feeding duplicate points to the smoother.
- **Continuous Fast-Curve Strokes (`DrawingEngine`):** Zero-lag Hermite curve subdivision smooths fast arcs/circles while keeping sharp zigzag corners crisp and never bridging tracking-loss gaps.
- **Tuned MediaPipe Tracking & Motion Blur Handling:** Tuned confidence thresholds (`0.50 / 0.45 / 0.35`, and `0.42 / 0.38 / 0.28` in `fast_motion`), removed edge-smearing low-light Gaussian blur, added Laplacian blur telemetry, and added 60 → 30 FPS automatic camera negotiation.
- **3D Tilt-Invariant Tracking & Multi-Hand Continuity (`HandTracker`):** Uses aspect-ratio-corrected 3D `(x, y, z)` landmark geometry so tilted or foreshortened fingers continue drawing cleanly, while active-pose priority and wrist-continuity locking prevent cursor jumping when two hands are visible.
- **HD Emoji Gesture Reactions (`EmojiEffectsEngine`):** Two-hand hearts, one-hand finger hearts, and expressive hand gestures spawn supersampled 3D-shaded floating emoji reactions rendered smoothly over the live preview without modifying your artwork.
- **New `fast_motion` Preset & Separate `REN` / `TRK` FPS HUD:** Added `--preset fast_motion` (plus `P` key cycling) and debug counters (`Rej`, `Loss`, `Stale`, `Skip`, `Inf#`).

---

## Supported Hand Gestures

### Drawing & Canvas Controls

| Gesture | Hand Pose | Action |
| --- | --- | --- |
| `DRAW` | Index finger raised (straight or tilted) | Draw smoothly with active brush or eraser |
| `SELECT` | Index + middle fingers raised | Move cursor without drawing; hover top toolbar to pick colors/tools |
| `PAUSE` | Closed fist | Stop active stroke cleanly |
| `CLEAR HOLD` | Open palm held for 3 seconds | Clear the drawing canvas (undoable with `Z`) |

### Expressive Emoji Reactions

| Gesture | Hand Pose | Floating HD Emojis |
| --- | --- | --- |
| `HEART` | Two-hand heart (hands arched together) or one-hand finger heart (thumb & index crossed/pinched) | Red & pink 3D hearts + sparkles |
| `THUMBS UP` | Thumb raised upward (other fingers folded) | Thumbs-up + stars + sparkles |
| `LOVE` | Thumb + index + pinky extended (I Love You) | Pink & red hearts + sparkles |
| `ROCK` | Index + pinky extended | Fire + stars + sparkles |
| `PARTY` | Thumb + pinky extended (Shaka) | Party popper + confetti + stars |
| `OK` | Thumb & index pinched with middle, ring, pinky extended | Emerald check + sparkles + stars |
| `MIDDLE FINGER` | Middle finger raised (other fingers folded) | Middle-finger + fire emojis |

## Highlights from v0.1.2 (Preserved)

- **Fast Dirty-Region Compositing (`DrawingEngine`):** Cached premultiplied color and inverse-alpha buffers with OpenCV SIMD blending cut 100%-coverage 1280×720 canvas compositing from **164.35 ms** down to **~1.1–1.6 ms** while preserving anti-aliased strokes and transparency.
- **Compressed Tile Undo/Redo:** Stores zlib-compressed dirty bounding-box patches instead of full-frame 3.7 MB snapshots.
- **Asynchronous Capture & Inference (`AsyncVisionPipeline`):** Separates camera capture and MediaPipe inference onto worker threads using a bounded 1-slot latest-frame buffer (no busy-waiting, stale gesture protection, monotonic timestamps).
- **Adaptive Low-Light Preprocessing (`AdaptivePreprocessor`):** Automatically bypasses enhancement when lighting is sufficient, applying lightweight gamma/CLAHE only in dark/low-contrast scenes while keeping the displayed camera preview natural.
- **Precision Tracking & Gesture Hysteresis:** Velocity-aware 2D One Euro Filter with single-frame jump rejection, plus hysteresis separating `SELECT` from `DRAW` to prevent accidental dots/strokes.
- **Vision Quality Presets:** `performance`, `balanced`, `precision`, and `auto` (dynamic FPS-guided preset selection), plus a live technical debug HUD (`D` key or `--debug`).
- **Cross-Platform Backends:** Native Windows (`MSMF` / `DSHOW` fallback) and macOS Apple Silicon (`AVFoundation`) support.
- **Automated Benchmark Suite (`benchmark.py`):** Reproducible JSON/CSV benchmarks for FPS, latency, jitter reduction, gesture accuracy, CPU/RAM usage, and 0%–100% canvas coverage.

---

## Project Structure

```text
AirCanvas/
├── main.py                 # OpenCV MVP desktop interface & async/sync app loop
├── benchmark.py            # Automated performance & accuracy benchmark CLI
├── core/
│   ├── __init__.py
│   ├── benchmark.py        # Benchmark runner + JSON/CSV report exporters
│   ├── camera.py           # Cross-platform webcam capture & FPS counter
│   ├── drawing_engine.py   # Cached dirty-ROI BGRA canvas, tile undo/redo, PNG export
│   ├── effects.py          # HD 3D-shaded emoji sprite generator & SIMD particle system
│   ├── gesture_engine.py   # Gesture classification, hysteresis, 3s clear-hold
│   ├── hand_tracker.py     # MediaPipe HandLandmarker wrapper, 3D tilt & heart detection
│   ├── pipeline.py         # Async capture/inference workers & latest-frame buffer
│   ├── preprocessing.py    # Adaptive low-light inference preprocessor
│   ├── presets.py          # Quality presets & AutoPresetController
│   └── smoothing.py        # Velocity-aware One Euro Filter & jump rejection
├── models/
│   └── hand_landmarker.task
├── assets/
├── tests/
├── requirements.txt
└── README.md
```

---

## Installation

### Windows (x64)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS (Apple Silicon ARM64 / Native Python)

Ensure you are running native `arm64` Python (e.g., via Homebrew or python.org universal2):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

> **Note:** On macOS, grant Camera access to your terminal or IDE in **System Settings → Privacy & Security → Camera**. AirCanvas uses Apple's native `AVFoundation` backend without Windows-specific camera flags.

### Model Asset

AirCanvas uses MediaPipe's local `hand_landmarker.task` stored at `models/hand_landmarker.task` for 100% offline CPU execution.

---

## Launch AirCanvas

```powershell
# Windows (default: Auto preset, 1280x720, 30 FPS target)
.\.venv\Scripts\python.exe main.py
```

```bash
# macOS / Linux
python3 main.py
```

Optional flags:

```text
--preset {performance,balanced,precision,fast_motion,auto}   Vision quality preset (default: auto)
--debug                                                      Show live technical debug HUD & counters
--sync                                                       Run capture/inference synchronously
--camera 0                                                   Webcam device index
--width 1280 --height 720 --fps 60                           Capture dimensions and preferred FPS (auto-falls back to 30)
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
| `P` | Cycle vision quality preset (`AUTO` / `FAST_MOTION` / `PERFORMANCE` / `BALANCED` / `PRECISION`) |
| `D` | Toggle technical debug HUD |
| `L` | Toggle hand landmark overlay |
| `Q` / `Esc` | Quit |

---

## Running Tests & Benchmarks

```powershell
# Run full automated test suite
.\.venv\Scripts\python.exe -m pytest -v

# Run reproducible offline benchmark (exports JSON + CSV to benchmarks/)
.\.venv\Scripts\python.exe benchmark.py --preset fast_motion --frames 60
.\.venv\Scripts\python.exe benchmark.py --preset balanced --frames 60
.\.venv\Scripts\python.exe benchmark.py --preset performance --frames 60

# Optional: benchmark with a supplied local test video (never records webcam)
.\.venv\Scripts\python.exe benchmark.py --preset balanced --video path/to/test.mp4
```

### Measured Before vs. After Compositing & Pipeline Results (Windows 11, 14-core Intel, 1280×720)

| Metric | v0.1.0 Baseline | v0.1.2 (`balanced`) | v0.1.2 (`performance`) |
| --- | --- | --- | --- |
| 0% Canvas Composite | 2.34 ms | 0.227 ms | 0.253 ms |
| 25% Canvas Composite | 40.13 ms | 0.708 ms | 0.541 ms |
| 50% Canvas Composite | 72.27 ms | 1.130 ms | 0.820 ms |
| 75% Canvas Composite | 120.71 ms | 1.059 ms | 0.895 ms |
| 100% Canvas Composite | 164.35 ms | 1.606 ms | 1.066 ms |
| Rendering FPS (40% drawn canvas, synthetic 30 FPS) | — | 30.04 FPS | 29.99 FPS |

*Note: macOS Apple Silicon (`arm64`) execution path uses `CAP_AVFOUNDATION` in code and is ready for native verification on macOS hardware; all tests and benchmarks above were executed on Windows 11 x64.*

---

## Privacy

- Runs 100% locally on CPU.
- No cloud APIs, no telemetry, and no webcam video recording or uploading.
