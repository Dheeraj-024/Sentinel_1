"""Stateless YOLO11n detector with MPS warm-up verification and explicit CPU fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from backend.config import Settings
from backend.core.enums import ComponentState
from backend.device import detect_device

from .base import RawDetection
from .registry import ModelRegistry, ModelRegistryEntry, compute_sha256

logger = logging.getLogger("sentinel.detector.yolo")


class YoloDetector:
    """Stateless YOLO object detector (never maintains tracker state)."""

    def __init__(
        self,
        settings: Settings,
        registry: Optional[ModelRegistry] = None,
        model_factory: Optional[Callable[[str], Any]] = None,
        force_device_for_test: Optional[str] = None,
    ) -> None:
        self.settings = settings
        self.registry = registry or ModelRegistry()
        self._model_factory = model_factory
        self._model: Any = None
        self.model_id = "yolo11n"

        if force_device_for_test is not None:
            self.device_requested = force_device_for_test
            self.device_actual = force_device_for_test
        else:
            dev_info = detect_device(settings.preferred_device)
            self.device_requested = settings.preferred_device
            self.device_actual = dev_info.device

        self.inference_verified = False
        self.fallback_reason: Optional[str] = None
        self.state = ComponentState.DEPENDENCIES_INSTALLED

        weights_path = Path(settings.local_model_name)
        sha = compute_sha256(weights_path) if weights_path.exists() else None
        if self.registry.get(self.model_id) is None:
            self.registry.register(
                ModelRegistryEntry(
                    model_id=self.model_id,
                    display_name="YOLO11n",
                    task="object_detection",
                    runtime="ultralytics",
                    repository_url="https://github.com/ultralytics/ultralytics",
                    checkpoint_path=settings.local_model_name,
                    checkpoint_sha256=sha,
                    code_license="AGPL-3.0",
                    weight_license="AGPL-3.0",
                    installed=True,
                    loaded=False,
                    inference_verified=False,
                    status=self.state,
                    device_requested=self.device_requested,
                    device_actual=self.device_actual,
                    known_limitations=[
                        "COCO-trained general detector; not a threat classifier.",
                        "Detections alone never imply danger or authorization status.",
                    ],
                )
            )

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        self.registry.update_state(self.model_id, status=ComponentState.MODEL_LOADING)
        if self._model_factory is not None:
            self._model = self._model_factory(self.settings.local_model_name)
        else:
            from ultralytics import YOLO

            self._model = YOLO(self.settings.local_model_name)

        sha = compute_sha256(self.settings.local_model_name)
        self.state = ComponentState.MODEL_LOADED
        self.registry.update_state(
            self.model_id,
            status=ComponentState.MODEL_LOADED,
            loaded=True,
            inference_verified=False,
            checkpoint_sha256=sha,
        )
        return self._model

    def warmup(self) -> ComponentState:
        """Load weights and verify real inference via a 640x640 dummy frame."""
        try:
            model = self._load_model()
        except Exception as exc:
            logger.exception("YOLO model load failed: %s", exc)
            self.state = ComponentState.FAILED
            self.inference_verified = False
            self.fallback_reason = f"Load failed: {exc}"
            self.registry.update_state(
                self.model_id,
                status=ComponentState.FAILED,
                loaded=False,
                inference_verified=False,
                fallback_reason=self.fallback_reason,
            )
            return self.state

        dummy = np.zeros((self.settings.image_size, self.settings.image_size, 3), dtype=np.uint8)
        target_device = self.device_actual
        try:
            model.predict(
                source=dummy,
                device=target_device,
                conf=self.settings.confidence_threshold,
                imgsz=self.settings.image_size,
                verbose=False,
            )
            self.inference_verified = True
            self.state = ComponentState.INFERENCE_VERIFIED
            self.registry.update_state(
                self.model_id,
                status=ComponentState.INFERENCE_VERIFIED,
                loaded=True,
                inference_verified=True,
                device_requested=self.device_requested,
                device_actual=target_device,
            )
            logger.info("YOLO11n warm-up INFERENCE_VERIFIED on device=%s", target_device)
            return self.state
        except Exception as exc:
            if target_device == "mps":
                reason = f"MPS warm-up failed ({exc}); fell back to CPU."
                logger.warning(reason)
                try:
                    model.predict(
                        source=dummy,
                        device="cpu",
                        conf=self.settings.confidence_threshold,
                        imgsz=self.settings.image_size,
                        verbose=False,
                    )
                    self.device_actual = "cpu"
                    self.fallback_reason = reason
                    self.inference_verified = True
                    self.state = ComponentState.DEGRADED
                    self.registry.update_state(
                        self.model_id,
                        status=ComponentState.DEGRADED,
                        loaded=True,
                        inference_verified=True,
                        device_requested=self.device_requested,
                        device_actual="cpu",
                        fallback_reason=reason,
                    )
                    return self.state
                except Exception as cpu_exc:
                    exc = cpu_exc

            self.inference_verified = False
            self.state = ComponentState.FAILED
            self.fallback_reason = f"Warm-up failed: {exc}"
            self.registry.update_state(
                self.model_id,
                status=ComponentState.FAILED,
                loaded=True,
                inference_verified=False,
                device_requested=self.device_requested,
                device_actual=self.device_actual,
                fallback_reason=self.fallback_reason,
            )
            return self.state

    def detect(self, frame: np.ndarray) -> list[RawDetection]:
        """Run stateless prediction on a single BGR frame (never calls model.track)."""
        model = self._load_model()
        results = model.predict(
            source=frame,
            device=self.device_actual,
            conf=self.settings.confidence_threshold,
            iou=self.settings.iou_threshold,
            imgsz=self.settings.image_size,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        names = getattr(res, "names", {}) or {}
        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()

        detections: list[RawDetection] = []
        for coords, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
            cid = int(cls_id)
            detections.append(
                RawDetection(
                    class_id=cid,
                    class_name=names.get(cid, str(cid)),
                    confidence=round(float(conf), 4),
                    bbox_xyxy=[round(float(v), 2) for v in coords[:4]],
                )
            )
        return detections
