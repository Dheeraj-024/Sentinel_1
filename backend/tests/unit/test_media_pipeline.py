"""Unit tests for safe UploadStore and streaming PTS-preferred video decoder."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from backend.media.upload_store import UploadStore, UploadValidationError
from backend.media.video_decoder import (
    InvalidMediaError,
    iter_sampled_frames,
    probe_media,
    resize_long_edge,
)


def _create_video(path: Path, width: int = 1920, height: int = 1080, frames: int = 20, fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened(), "Failed to create test video"
    for i in range(frames):
        frame = np.full((height, width, 3), i * 10 % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _create_image(path: Path, width: int = 1600, height: int = 900) -> Path:
    img = np.full((height, width, 3), 120, dtype=np.uint8)
    ok = cv2.imwrite(str(path), img)
    assert ok
    return path


def test_path_traversal_filename_is_sanitized_to_uuid(tmp_path: Path):
    storage = tmp_path / "storage"
    store = UploadStore(storage)
    payload = b"\x00\x00\x00\x18ftypmp42test-payload"

    stored = store.save_upload("../../evil.mp4", io.BytesIO(payload), max_bytes=1024 * 1024)
    assert stored.stored_path.parent.resolve() == (storage / "uploads").resolve()
    assert "evil" not in stored.stored_path.name
    assert stored.stored_path.suffix == ".mp4"
    assert stored.size_bytes == len(payload)
    assert len(stored.sha256) == 64
    assert not (tmp_path / "evil.mp4").exists()

    # Delete cleans up cleanly
    store.delete(stored.upload_id)
    assert not stored.stored_path.exists()


def test_upload_rejects_empty_oversized_and_disallowed_extension_with_cleanup(tmp_path: Path):
    store = UploadStore(tmp_path / "storage")

    with pytest.raises(UploadValidationError):
        store.save_upload("empty.mp4", io.BytesIO(b""), max_bytes=1024)

    with pytest.raises(UploadValidationError):
        store.save_upload("big.mp4", io.BytesIO(b"a" * 2048), max_bytes=1024)

    with pytest.raises(UploadValidationError):
        store.save_upload("script.exe", io.BytesIO(b"mz"), max_bytes=1024)

    uploads_dir = tmp_path / "storage" / "uploads"
    assert list(uploads_dir.glob("*")) == []


def test_upload_get_path_rejects_traversal_id(tmp_path: Path):
    store = UploadStore(tmp_path / "storage")
    assert store.get_path("../../etc/passwd") is None


def test_corrupted_video_raises_invalid_media_error(tmp_path: Path):
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not-a-valid-video-stream")

    with pytest.raises(InvalidMediaError):
        probe_media(bad)

    with pytest.raises(InvalidMediaError):
        list(iter_sampled_frames(bad, sample_fps=4.0))


def test_video_streams_and_resizes_long_edge_to_960(tmp_path: Path):
    video = _create_video(tmp_path / "hd.mp4", width=1920, height=1080, frames=20, fps=10.0)
    meta = probe_media(video)
    assert meta.width == 1920
    assert meta.height == 1080
    assert meta.is_image is False

    frames = list(iter_sampled_frames(video, sample_fps=5.0, max_long_edge=960, max_duration_s=600.0))
    assert len(frames) >= 8
    first = frames[0]
    assert first.original_width == 1920
    assert first.original_height == 1080
    assert max(first.width, first.height) == 960
    assert first.width == 960
    assert first.height == 540
    assert first.timestamp_method == "CV2_POS_MSEC"
    # Timestamps must be strictly non-decreasing
    times = [f.media_time_seconds for f in frames]
    assert times == sorted(times)
    assert meta.decoder_backend is not None


def test_duplicate_or_non_monotonic_pos_msec_falls_back_strictly_increasing(tmp_path: Path):
    video = _create_video(tmp_path / "dup_pts.mp4", width=320, height=240, frames=6, fps=10.0)
    real_cap_cls = cv2.VideoCapture
    fake_msec = [0.0, 100.0, 100.0, 50.0, 200.0, 250.0]

    class _DupPtsCap:
        def __init__(self, path):
            self._cap = real_cap_cls(path)
            self._i = -1

        def isOpened(self):
            return self._cap.isOpened()

        def read(self):
            self._i += 1
            return self._cap.read()

        def get(self, prop):
            if prop == cv2.CAP_PROP_POS_MSEC:
                return fake_msec[min(self._i, len(fake_msec) - 1)]
            return self._cap.get(prop)

        def release(self):
            self._cap.release()

    with patch("backend.media.video_decoder.cv2.VideoCapture", _DupPtsCap):
        frames = list(iter_sampled_frames(video, sample_fps=10.0, max_long_edge=960))

    times = [f.media_time_seconds for f in frames]
    assert times == sorted(times)
    assert len(times) == len(set(times))  # strictly increasing
    assert frames[2].timestamp_method == "ESTIMATED_FPS"
    assert frames[3].timestamp_method == "ESTIMATED_FPS"


def test_missing_pts_falls_back_to_estimated_fps(tmp_path: Path):
    video = _create_video(tmp_path / "no_pts.mp4", width=320, height=240, frames=10, fps=10.0)
    real_cap_cls = cv2.VideoCapture

    class _NoPtsCap:
        def __init__(self, path):
            self._cap = real_cap_cls(path)

        def isOpened(self):
            return self._cap.isOpened()

        def read(self):
            return self._cap.read()

        def get(self, prop):
            if prop == cv2.CAP_PROP_POS_MSEC:
                return 0.0  # Simulate missing/broken PTS
            return self._cap.get(prop)

        def release(self):
            self._cap.release()

    with patch("backend.media.video_decoder.cv2.VideoCapture", _NoPtsCap):
        frames = list(iter_sampled_frames(video, sample_fps=5.0, max_long_edge=960))

    assert len(frames) >= 2
    assert all(f.timestamp_method == "ESTIMATED_FPS" for f in frames[1:])
    assert frames[1].media_time_seconds > 0.0


def test_single_image_yields_exactly_one_sampled_frame(tmp_path: Path):
    img_path = _create_image(tmp_path / "snap.jpg", width=1600, height=900)
    meta = probe_media(img_path)
    assert meta.is_image is True
    assert meta.width == 1600
    assert meta.height == 900

    frames = list(iter_sampled_frames(img_path, sample_fps=8.0, max_long_edge=960))
    assert len(frames) == 1
    f = frames[0]
    assert f.frame_index == 0
    assert f.sample_index == 0
    assert f.media_time_seconds == 0.0
    assert max(f.width, f.height) == 960
    assert f.original_width == 1600
    assert f.original_height == 900


def test_resize_long_edge_does_not_upscale_small_frame():
    small = np.zeros((240, 320, 3), dtype=np.uint8)
    out = resize_long_edge(small, 960)
    assert out.shape[:2] == (240, 320)
