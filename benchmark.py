"""CLI runner for AirCanvas v0.1.2 automated performance & accuracy benchmarks."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from core.benchmark import export_report_csv, export_report_json, run_benchmark
from core.presets import QualityPreset


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="aircanvas-benchmark",
        description="Automated offline benchmark suite for AirCanvas v0.1.3",
    )
    parser.add_argument(
        "--preset",
        choices=[
            QualityPreset.PERFORMANCE.value,
            QualityPreset.BALANCED.value,
            QualityPreset.PRECISION.value,
            QualityPreset.FAST_MOTION.value,
        ],
        default=QualityPreset.BALANCED.value,
        help="Vision preset to benchmark (default: balanced)",
    )
    parser.add_argument("--width", type=int, default=1280, help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Frame height (default: 720)")
    parser.add_argument("--frames", type=int, default=60, help="Number of pipeline frames (default: 60)")
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Optional live camera index (default: deterministic synthetic 30 FPS source)",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional pre-recorded local test video path",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/hand_landmarker.task"),
        help="Path to MediaPipe hand_landmarker.task model",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks"),
        help="Directory for exported JSON and CSV reports (default: benchmarks/)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_benchmark(
        preset=args.preset,
        width=args.width,
        height=args.height,
        frames=args.frames,
        model_path=args.model,
        camera_index=args.camera,
        video_path=args.video,
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"benchmark_{report.preset}_{report.resolution}_{stamp}"
    json_path = export_report_json(report, args.out_dir / f"{base}.json")
    csv_path = export_report_csv(report, args.out_dir / f"{base}.csv")

    print(f"AirCanvas Benchmark v{report.app_version} [{report.preset}] ({report.resolution})")
    print(f"OS: {report.os_platform} | CPU: {report.processor} ({report.cpu_count} cores)")
    print(f"Deps: Python {report.python_version}, OpenCV {report.opencv_version}, MediaPipe {report.mediapipe_version}, NumPy {report.numpy_version}")
    print(f"Camera FPS: {report.camera_fps} | Inference FPS: {report.inference_fps} | Rendering FPS: {report.rendering_fps}")
    print(f"Inference Latency: avg={report.inference_avg_ms} ms, p95={report.inference_p95_ms} ms")
    print(f"Rendering Latency: avg={report.rendering_avg_ms} ms, p95={report.rendering_p95_ms} ms")
    print(f"End-to-End Latency: avg={report.end_to_end_avg_ms} ms, p95={report.end_to_end_p95_ms} ms")
    print(f"Preprocessing: bypass={report.preprocessing_avg_ms} ms, low-light={report.preprocessing_low_light_avg_ms} ms")
    print(f"Fingertip Jitter: raw={report.raw_jitter_rms_px} px -> smoothed={report.smoothed_jitter_rms_px} px (-{report.jitter_reduction_percent}%)")
    print(f"Gesture Accuracy: {report.gesture_accuracy_percent}% ({report.gesture_samples} samples)")
    print(f"Tracking Recovery: {report.tracking_recovery_ms} ms ({report.tracking_recovery_frames} frames)")
    print(f"Dropped Frames: {report.dropped_frames} | CPU: {report.process_cpu_percent}% | RAM: {report.process_ram_mb} MB")
    print("Canvas Coverage:")
    for cov in report.canvas_coverage:
        print(f"  {cov.coverage_percent:>3}%: avg={cov.avg_ms} ms, p95={cov.p95_ms} ms ({cov.throughput_fps} FPS)")
    print(f"Exported JSON: {json_path.as_posix()}")
    print(f"Exported CSV:  {csv_path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
