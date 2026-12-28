"""Real local inference smoke test using actual YOLO11n weights and ByteTrack.

Usage:
    backend/.venv/bin/python -m backend.tests.smoke_test_local --video path/to/video.mp4
If --video is omitted, creates a minimal synthetic MP4 with OpenCV to validate
real model loading, MPS/CPU execution, ByteTrack wiring, and response structure.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from backend.config import get_settings
from backend.local_pipeline import LocalInferencePipeline


def _create_synthetic_video(path: Path, frames: int = 15, fps: float = 5.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("OpenCV failed to open VideoWriter")
    for i in range(frames):
        img = np.full((480, 640, 3), 24, dtype=np.uint8)
        x = 60 + i * 25
        cv2.rectangle(img, (x, 120), (x + 80, 360), (220, 220, 220), -1)
        cv2.putText(img, f"Frame {i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        writer.write(img)
    writer.release()
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", help="Optional path to a real CCTV video file.")
    parser.add_argument("--sample-fps", type=float, default=2.0)
    parser.add_argument("--max-frames", type=int, default=10)
    args = parser.parse_args()

    settings = get_settings()
    pipeline = LocalInferencePipeline(settings)

    if args.video:
        video_path = Path(args.video)
        result = pipeline.analyze_video_file(video_path, sample_fps=args.sample_fps, max_frames=args.max_frames)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            syn_video = _create_synthetic_video(Path(tmp) / "synthetic_smoke.mp4")
            result = pipeline.analyze_video_file(syn_video, sample_fps=args.sample_fps, max_frames=args.max_frames)

    print(json.dumps(result.model_dump(by_alias=True), indent=2))


if __name__ == "__main__":
    main()
