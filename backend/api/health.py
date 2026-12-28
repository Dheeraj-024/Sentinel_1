"""Honest /api/v1/health router distinguishing installed, loaded, and verified states."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
from typing import Optional

from fastapi import APIRouter

from backend.api.schemas import HealthV1Response
from backend.core.enums import ComponentState, ProviderReadiness
from backend.detection.registry import ModelRegistry


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def build_health_router(
    *,
    registry: ModelRegistry,
    gemini_configured: bool,
    ollama_status: str = "NOT_CONFIGURED",
    api_version: str = "0.3.0",
) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["health"])

    @router.get("/health", response_model=HealthV1Response)
    def get_health_v1() -> HealthV1Response:
        yolo_entry = registry.get("yolo11n")
        if yolo_entry is not None:
            yolo_status = yolo_entry.status.value
            device_requested = yolo_entry.device_requested
            device_actual = yolo_entry.device_actual
            yolo_component = {
                "status": yolo_status,
                "model": yolo_entry.checkpoint_path or "yolo11n.pt",
                "checkpoint_sha256": yolo_entry.checkpoint_sha256,
                "inference_verified": yolo_entry.inference_verified,
                "fallback_reason": yolo_entry.fallback_reason,
            }
        else:
            yolo_status = ComponentState.NOT_INSTALLED.value
            device_requested = None
            device_actual = None
            yolo_component = {"status": yolo_status, "model": "yolo11n.pt"}

        trackers_ver = _package_version("trackers")
        bytetrack_component = (
            {"status": "AVAILABLE", "version": trackers_ver}
            if trackers_ver
            else {"status": ComponentState.NOT_INSTALLED.value}
        )

        # V1 always has specialist classifiers uninstalled; never advertise local READY
        # unless YOLO itself is INFERENCE_VERIFIED *and* specialists are present.
        if yolo_status == ComponentState.INFERENCE_VERIFIED.value:
            local_readiness = ProviderReadiness.PARTIAL
        elif yolo_status in {
            ComponentState.MODEL_LOADED.value,
            ComponentState.DEGRADED.value,
            ComponentState.DEPENDENCIES_INSTALLED.value,
            ComponentState.MODEL_LOADING.value,
        }:
            local_readiness = ProviderReadiness.DEGRADED
        else:
            local_readiness = ProviderReadiness.UNAVAILABLE

        return HealthV1Response(
            api={"status": "READY", "version": api_version},
            providers={
                "gemini": {
                    "configured": gemini_configured,
                    "status": "CONFIGURED" if gemini_configured else "UNAVAILABLE",
                },
                "local": {
                    "status": local_readiness.value,
                    "device_requested": device_requested,
                    "device_actual": device_actual,
                    "components": {
                        "yolo": yolo_component,
                        "bytetrack": bytetrack_component,
                        "intrusion_rules": {"status": "AVAILABLE"},
                        "loitering_rules": {"status": "AVAILABLE"},
                        "weapon_detector": {"status": ComponentState.NOT_INSTALLED.value},
                        "violence_detector": {"status": ComponentState.NOT_INSTALLED.value},
                        "audio_classifier": {"status": ComponentState.NOT_INSTALLED.value},
                        "ollama_reasoner": {"status": ollama_status},
                    },
                },
            },
        )

    return router
