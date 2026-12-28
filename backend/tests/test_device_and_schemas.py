"""Unit tests for Apple Silicon device selection and standardized response schemas."""

from backend.device import detect_device
from backend.schemas import AnalysisResponse, Detection, PerformanceMetrics, ThreatAssessment


def test_detect_device_explicit_cpu():
    info = detect_device("cpu")
    assert info.device == "cpu"
    assert "CPU" in info.reason


def test_detect_device_auto_returns_valid_backend():
    info = detect_device("auto")
    assert info.device in {"mps", "cpu"}
    assert info.os_name != ""


def test_standardized_response_contract_alias():
    det = Detection(
        timestamp=12.5,
        **{"class": "person"},
        confidence=0.92,
        bbox=[120, 80, 340, 600],
        track_id=5,
        frame_index=25,
    )
    resp = AnalysisResponse(
        provider="local",
        analysis_type="object_detection_tracking",
        status="success",
        model="yolo11n.pt",
        device="mps",
        detections=[det],
        unique_tracks=1,
        class_counts={"person": 1},
        threat_assessment=ThreatAssessment(
            status="not_evaluated",
            reason="Dedicated threat classifiers are not configured.",
        ),
        performance=PerformanceMetrics(
            processing_time_ms=120.0,
            average_inference_time_ms=20.0,
        ),
    )
    dumped = resp.model_dump(by_alias=True)
    assert dumped["provider"] == "local"
    assert dumped["detections"][0]["class"] == "person"
    assert dumped["detections"][0]["track_id"] == 5
    assert dumped["threat_assessment"]["status"] == "not_evaluated"
