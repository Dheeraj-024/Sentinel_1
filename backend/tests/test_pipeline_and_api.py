"""Backend API, ByteTrack integration, error handling, and benchmark tests.

Note: These tests use deterministic fake models for CI/contract verification.
They do NOT replace the real YOLO11n smoke test in backend/tests/smoke_test_local.py.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.benchmark import (
    evaluate_detection_ground_truth,
    evaluate_event_ground_truth,
    run_benchmark,
)
from backend.config import Settings
from backend.gemini_client import GeminiClient
from backend.local_pipeline import LocalInferencePipeline
from backend.main import create_app
from backend.schemas import AnalysisResponse, Detection, PerformanceMetrics, ThreatAssessment


class _FakeTensor:
    def __init__(self, values):
        self._values = values

    def cpu(self):
        return self

    def tolist(self):
        return self._values


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls, ids):
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)
        self.id = _FakeTensor(ids) if ids is not None else None

    def __len__(self):
        return len(self.xyxy._values)


class _FakeModel:
    """Deterministic fake YOLO model verifying ByteTrack call contract."""

    def __init__(self, empty: bool = False):
        self.empty = empty
        self.calls = 0
        self.tracker_resets = 0
        self.predictor = SimpleNamespace(
            trackers=[SimpleNamespace(reset=self._reset)]
        )

    def _reset(self):
        self.tracker_resets += 1

    def track(self, source, persist=True, tracker="bytetrack.yaml", **kwargs):
        self.calls += 1
        assert persist is True
        assert tracker == "bytetrack.yaml"
        if self.empty:
            return [SimpleNamespace(boxes=_FakeBoxes([], [], [], []), names={0: "person"})]
        shift = self.calls * 4.0
        return [
            SimpleNamespace(
                boxes=_FakeBoxes(
                    xyxy=[[10.0 + shift, 20.0, 110.0 + shift, 220.0]],
                    conf=[0.91],
                    cls=[0],
                    ids=[7],
                ),
                names={0: "person"},
            )
        ]


def _make_sample_video(path: Path, frames: int = 12, fps: float = 6.0) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (320, 240),
    )
    assert writer.isOpened(), "Failed to create test video"
    for i in range(frames):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 4, 20), (110 + i * 4, 220), (200, 200, 200), -1)
        writer.write(frame)
    writer.release()
    return path


def _make_jpeg_bytes() -> bytes:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


def test_health_endpoint():
    settings = Settings(preferred_device="cpu", gemini_api_key="")
    pipeline = LocalInferencePipeline(settings, model_factory=lambda _: _FakeModel())
    app = create_app(settings=settings, local_pipeline=pipeline)
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["local"]["model"] == "yolo11n.pt"
    assert body["local"]["device"] == "cpu"
    assert body["gemini"]["available"] is False


def test_file_analysis_local_with_bytetrack(tmp_path: Path):
    video = _make_sample_video(tmp_path / "test.mp4", frames=12, fps=6.0)
    fake_model = _FakeModel()
    settings = Settings(preferred_device="cpu", default_sample_fps=3.0)
    pipeline = LocalInferencePipeline(settings, model_factory=lambda _: fake_model)
    app = create_app(settings=settings, local_pipeline=pipeline)
    client = TestClient(app)

    with video.open("rb") as fh:
        resp = client.post(
            "/api/v1/analyze/file",
            files={"file": ("test.mp4", fh, "video/mp4")},
            data={"provider": "local", "camera_id": "CAM-1"},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider"] == "local"
    assert data["status"] == "success"
    assert data["unique_tracks"] == 1
    assert data["detections"][0]["track_id"] == 7
    assert data["detections"][0]["class"] == "person"
    assert data["threat_assessment"]["status"] == "not_evaluated"
    assert fake_model.tracker_resets == 1
    assert len(data["detections"]) == data["video_metadata"]["processed_frames"]


def test_file_analysis_empty_detections(tmp_path: Path):
    video = _make_sample_video(tmp_path / "empty.mp4", frames=6, fps=6.0)
    settings = Settings(preferred_device="cpu", default_sample_fps=2.0)
    pipeline = LocalInferencePipeline(settings, model_factory=lambda _: _FakeModel(empty=True))
    app = create_app(settings=settings, local_pipeline=pipeline)
    client = TestClient(app)

    with video.open("rb") as fh:
        resp = client.post(
            "/api/v1/analyze/file",
            files={"file": ("empty.mp4", fh, "video/mp4")},
            data={"provider": "local"},
        )
    assert resp.status_code == 200
    assert resp.json()["status"] == "empty"
    assert resp.json()["detections"] == []


def test_invalid_video_upload_returns_422():
    settings = Settings(preferred_device="cpu")
    pipeline = LocalInferencePipeline(settings, model_factory=lambda _: _FakeModel())
    app = create_app(settings=settings, local_pipeline=pipeline)
    client = TestClient(app)

    resp = client.post(
        "/api/v1/analyze/file",
        files={"file": ("corrupt.mp4", b"not-a-valid-video", "video/mp4")},
        data={"provider": "local"},
    )
    assert resp.status_code == 422


def test_empty_upload_returns_400():
    settings = Settings(preferred_device="cpu")
    pipeline = LocalInferencePipeline(settings, model_factory=lambda _: _FakeModel())
    app = create_app(settings=settings, local_pipeline=pipeline)
    client = TestClient(app)

    resp = client.post(
        "/api/v1/analyze/file",
        files={"file": ("empty.mp4", b"", "video/mp4")},
        data={"provider": "local"},
    )
    assert resp.status_code == 400


def test_live_analysis_local_and_provider_error():
    settings = Settings(preferred_device="cpu", gemini_api_key="")
    pipeline = LocalInferencePipeline(settings, model_factory=lambda _: _FakeModel())
    app = create_app(settings=settings, local_pipeline=pipeline)
    client = TestClient(app)

    jpg = _make_jpeg_bytes()
    resp_local = client.post(
        "/api/v1/analyze/live",
        files={"frame": ("frame.jpg", jpg, "image/jpeg")},
        data={"provider": "local", "timestamp": "1.5"},
    )
    assert resp_local.status_code == 200
    assert resp_local.json()["provider"] == "local"
    assert resp_local.json()["detections"][0]["track_id"] == 7

    # Gemini without API key returns explicit error status (no silent fallback)
    resp_gem = client.post(
        "/api/v1/analyze/live",
        files={"frame": ("frame.jpg", jpg, "image/jpeg")},
        data={"provider": "gemini", "timestamp": "1.5"},
    )
    assert resp_gem.status_code == 200
    assert resp_gem.json()["provider"] == "gemini"
    assert resp_gem.json()["status"] == "error"
    assert resp_gem.json()["performance"]["failed_requests"] == 1


def test_sequential_benchmark_and_reports(tmp_path: Path):
    video = _make_sample_video(tmp_path / "bench.mp4", frames=12, fps=6.0)
    settings = Settings(preferred_device="cpu", gemini_api_key="")
    local = LocalInferencePipeline(settings, model_factory=lambda _: _FakeModel())
    gemini = GeminiClient(settings)

    out_dir = tmp_path / "out"
    report = run_benchmark(
        video_path=video,
        sample_fps=2.0,
        max_frames=4,
        settings=settings,
        local_pipeline=local,
        gemini_client=gemini,
        ground_truth_boxes=[
            {"frame_index": 0, "class": "person", "bbox": [14.0, 20.0, 114.0, 220.0]}
        ],
        ground_truth_events=["BENIGN"],
        output_dir=out_dir,
    )

    assert (out_dir / "benchmark_results.json").exists()
    assert (out_dir / "benchmark_results.csv").exists()
    assert (out_dir / "benchmark_summary.md").exists()
    assert report["engines"]["local"]["status"] == "success"
    assert report["engines"]["gemini"]["status"] == "error"
    assert report["accuracy_metrics"]["local_detection"]["true_positives"] == 1
    assert report["accuracy_metrics"]["local_detection"]["map_50"] == 1.0


def test_event_ground_truth_metric():
    resp = AnalysisResponse(
        provider="gemini",
        analysis_type="semantic_incident_analysis",
        status="success",
        model="gemini-2.5-flash",
        device="cloud",
        threat_assessment=ThreatAssessment(
            status="benign",
            reason="Routine activity",
            events=[{"classification": "BENIGN"}],
        ),
        performance=PerformanceMetrics(),
    )
    metrics = evaluate_event_ground_truth(resp, ["BENIGN"])
    assert metrics["exact_match"] is True
    assert metrics["f1_score"] == 1.0
