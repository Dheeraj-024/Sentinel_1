"""Streaming video/image decoder with PTS-preferred timestamps and safe resizing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from .upload_store import ALLOWED_IMAGE_EXTENSIONS


class InvalidMediaError(ValueError):
    """Raised when an image or video cannot be opened or decoded."""


@dataclass(frozen=True)
class MediaMetadata:
    width: int
    height: int
    nominal_fps: Optional[float]
    total_frames: Optional[int]
    duration_seconds: Optional[float]
    is_image: bool
    timestamp_method: str


@dataclass
class SampledFrame:
    frame_index: int
    sample_index: int
    media_time_seconds: float
    timestamp_method: str  # "PTS" | "ESTIMATED_FPS" | "SINGLE_IMAGE"
    original_width: int
    original_height: int
    width: int
    height: int
    frame: np.ndarray


def resize_long_edge(frame: np.ndarray, max_long_edge: int) -> np.ndarray:
    """Downscale frame preserving aspect ratio when its longest edge exceeds max_long_edge."""
    if max_long_edge <= 0:
        return frame
    h, w = frame.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_long_edge:
        return frame
    scale = max_long_edge / float(long_edge)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _is_image_path(path: Path) -> bool:
    return path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS


def probe_media(path: str | Path) -> MediaMetadata:
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise InvalidMediaError(f"Media file not found: {p.name}")

    if _is_image_path(p):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise InvalidMediaError(f"Unable to decode image file: {p.name}")
        h, w = img.shape[:2]
        return MediaMetadata(
            width=w,
            height=h,
            nominal_fps=None,
            total_frames=1,
            duration_seconds=0.0,
            is_image=True,
            timestamp_method="SINGLE_IMAGE",
        )

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise InvalidMediaError(f"Unable to open video file (corrupted or unsupported): {p.name}")
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if w <= 0 or h <= 0:
            raise InvalidMediaError(f"Video has invalid frame dimensions ({w}x{h}).")
        duration = round(total_frames / fps, 3) if (fps > 0 and total_frames > 0) else None
        return MediaMetadata(
            width=w,
            height=h,
            nominal_fps=round(fps, 3) if fps > 0 else None,
            total_frames=total_frames if total_frames > 0 else None,
            duration_seconds=duration,
            is_image=False,
            timestamp_method="PTS",
        )
    finally:
        cap.release()


def iter_sampled_frames(
    path: str | Path,
    sample_fps: float = 8.0,
    max_long_edge: int = 960,
    max_duration_s: float = 600.0,
) -> Iterator[SampledFrame]:
    """Stream timestamped sampled frames without loading the whole video into RAM."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise InvalidMediaError(f"Media file not found: {p.name}")

    if _is_image_path(p):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise InvalidMediaError(f"Unable to decode image file: {p.name}")
        orig_h, orig_w = img.shape[:2]
        resized = resize_long_edge(img, max_long_edge)
        h, w = resized.shape[:2]
        yield SampledFrame(
            frame_index=0,
            sample_index=0,
            media_time_seconds=0.0,
            timestamp_method="SINGLE_IMAGE",
            original_width=orig_w,
            original_height=orig_h,
            width=w,
            height=h,
            frame=resized,
        )
        return

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise InvalidMediaError(f"Unable to open video file (corrupted or unsupported): {p.name}")

    try:
        nominal_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        effective_fps = nominal_fps if nominal_fps > 0 else 30.0
        target_fps = sample_fps if sample_fps > 0 else 8.0
        stride = max(1, int(round(effective_fps / target_fps)))

        frame_index = 0
        sample_index = 0
        last_timestamp: Optional[float] = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if frame_index == 0 and pos_msec >= 0.0:
                media_time = pos_msec / 1000.0
                ts_method = "PTS"
            elif pos_msec > 0.0 and (last_timestamp is None or (pos_msec / 1000.0) > last_timestamp):
                media_time = pos_msec / 1000.0
                ts_method = "PTS"
            else:
                media_time = frame_index / effective_fps
                ts_method = "ESTIMATED_FPS"

            if last_timestamp is not None and media_time < last_timestamp:
                media_time = last_timestamp + (1.0 / effective_fps)
                ts_method = "ESTIMATED_FPS"

            if max_duration_s > 0 and media_time > max_duration_s:
                break

            last_timestamp = media_time

            if frame_index % stride == 0:
                orig_h, orig_w = frame.shape[:2]
                resized = resize_long_edge(frame, max_long_edge)
                h, w = resized.shape[:2]
                yield SampledFrame(
                    frame_index=frame_index,
                    sample_index=sample_index,
                    media_time_seconds=round(media_time, 4),
                    timestamp_method=ts_method,
                    original_width=orig_w,
                    original_height=orig_h,
                    width=w,
                    height=h,
                    frame=resized,
                )
                sample_index += 1

            frame_index += 1

        if sample_index == 0:
            raise InvalidMediaError(f"Video '{p.name}' contained no readable frames.")
    finally:
        cap.release()
