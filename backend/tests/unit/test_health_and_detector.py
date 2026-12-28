"""Unit tests for ModelRegistry, stateless YoloDetector, and honest /api/v1/health."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.health import build_health_router
from backend.config import Settings
from backend.core.enums import ComponentState, ProviderReadiness
from backend.detection.base import RawDetection
from backend.detection.registry import ModelRegistry, ModelRegistryEntry, compute_sha256
from backend.detection.yolo_detector import YoloDetector


class _FakeTensor:
    def __init__(self, values):
        self._values = values

    def cpu(self):
        return self

    def tolist(self):
        return self._values


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)

    def __len__(self):
        return len(self.xyxy._values)


class _FakePredictModel:
    def __init__(self, fail_devices: set[str] | None = None):
        self.fail_devices = fail_devices or set()
        self.predict_calls: list[dict] = []

    def predict(self, source, device="cpu", conf=0.10, imgsz=640, verbose=False, **kwargs):
        self.predict_calls.append({"device": device, "conf": conf, "imgsz": imgsz})
        if device in self.fail_devices:
            raise RuntimeError(f"Simulated {device} operator failure")
        return [
            SimpleNamespace(
                boxes=_FakeBoxes(
                    xyxy=[[10.0, 20.0, 110.0, 220.0]],
                    conf=[0.88],
                    cls=[0],
                ),
                names={0: "person"},
            )
        ]


def test_health_distinguishes_loaded_from_inference_verified():
    registry = ModelRegistry()
    registry.register(
        ModelRegistryEntry(
            model_id="yolo11n",
            display_name="YOLO11n",
            task="object_detection",
            runtime="ultralytics",
            repository_url="https://github.com/ultralytics/ultralytics",
            checkpoint_path="yolo11n.pt",
            code_license="AGPL-3.0-or-Enterprise",
            weight_license="AGPL-3.0-or-Enterprise",
            installed=True,
            loaded=True,
            inference_verified=False,
            status=ComponentState.MODEL_LOADED,
            device_requested="auto",
            device_actual="mps",
        )
    )

    app = FastAPI()
    app.include_router(build_health_router(registry=registry, gemini_configured=False))
    client = TestClient(app)

    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    local = body["providers"]["local"]
    assert local["components"]["yolo"]["status"] == ComponentState.MODEL_LOADED.value
    assert local["components"]["yolo"]["status"] != ComponentState.INFERENCE_VERIFIED.value
    assert local["status"] != ProviderReadiness.READY.value
    assert local["status"] in {ProviderReadiness.PARTIAL.value, ProviderReadiness.DEGRADED.value}


def test_health_reports_partial_with_verified_yolo_and_uninstalled_specialists():
    registry = ModelRegistry()
    registry.register(
        ModelRegistryEntry(
            model_id="yolo11n",
            display_name="YOLO11n",
            task="object_detection",
            runtime="ultralytics",
            repository_url="https://github.com/ultralytics/ultralytics",
            checkpoint_path="yolo11n.pt",
            code_license="AGPL-3.0-or-Enterprise",
            weight_license="AGPL-3.0-or-Enterprise",
            installed=True,
            loaded=True,
            inference_verified=True,
            status=ComponentState.INFERENCE_VERIFIED,
            device_requested="auto",
            device_actual="mps",
        )
    )

    app = FastAPI()
    app.include_router(build_health_router(registry=registry, gemini_configured=True))
    client = TestClient(app)

    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["api"]["status"] == "READY"
    assert body["providers"]["gemini"]["status"] == "CONFIGURED"
    local = body["providers"]["local"]
    assert local["components"]["yolo"]["status"] == "INFERENCE_VERIFIED"
    assert local["components"]["weapon_detector"]["status"] == "NOT_INSTALLED"
    assert local["components"]["violence_detector"]["status"] == "NOT_INSTALLED"
    assert local["components"]["audio_classifier"]["status"] == "NOT_INSTALLED"
    assert local["components"]["ollama_reasoner"]["status"] == "NOT_CONFIGURED"
    assert local["status"] == ProviderReadiness.PARTIAL.value


def test_detector_mps_failure_falls_back_to_cpu_and_records_actual_device():
    fake_model = _FakePredictModel(fail_devices={"mps"})
    settings = Settings(preferred_device="mps", confidence_threshold=0.10, image_size=640)
    registry = ModelRegistry()
    detector = YoloDetector(
        settings=settings,
        registry=registry,
        model_factory=lambda _: fake_model,
        force_device_for_test="mps",
    )

    state = detector.warmup()
    assert state == ComponentState.DEGRADED
    assert detector.device_requested == "mps"
    assert detector.device_actual == "cpu"
    assert detector.inference_verified is True
    assert detector.fallback_reason is not None and "mps" in detector.fallback_reason.lower()

    entry = registry.get("yolo11n")
    assert entry is not None
    assert entry.device_requested == "mps"
    assert entry.device_actual == "cpu"
    assert entry.inference_verified is True
    assert entry.status == ComponentState.DEGRADED


def test_detector_detect_is_stateless_and_uses_predict_with_conf_floor():
    fake_model = _FakePredictModel()
    settings = Settings(preferred_device="cpu", confidence_threshold=0.10, image_size=640)
    detector = YoloDetector(
        settings=settings,
        model_factory=lambda _: fake_model,
        force_device_for_test="cpu",
    )
    assert detector.warmup() == ComponentState.INFERENCE_VERIFIED

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = detector.detect(frame)
    assert len(dets) == 1
    assert isinstance(dets[0], RawDetection)
    assert dets[0].class_id == 0
    assert dets[0].class_name == "person"
    assert dets[0].confidence == 0.88
    assert dets[0].bbox_xyxy == [10.0, 20.0, 110.0, 220.0]
    assert not hasattr(fake_model, "track")
    assert fake_model.predict_calls[-1]["conf"] == 0.10
    assert fake_model.predict_calls[-1]["device"] == "cpu"


def test_registry_records_checkpoint_sha256(tmp_path: Path):
    weights = tmp_path / "dummy.pt"
    weights.write_bytes(b"sentinel-weights")
    digest = compute_sha256(weights)
    assert digest is not None and len(digest) == 64

    registry = ModelRegistry()
    registry.register(
        ModelRegistryEntry(
            model_id="yolo11n",
            display_name="YOLO11n",
            task="object_detection",
            runtime="ultralytics",
            repository_url="https://github.com/ultralytics/ultralytics",
            checkpoint_path=str(weights),
            checkpoint_sha256=digest,
            code_license="AGPL-3.0-or-Enterprise",
            weight_license="AGPL-3.0-or-Enterprise",
        )
    )
    snap = registry.snapshot()
    assert snap["yolo11n"]["checkpoint_sha256"] == digest
    assert snap["yolo11n"]["code_license"] == "AGPL-3.0-or-Enterprise"
