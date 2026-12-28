"""Backend model registry tracking provenance, licences, checksums, and readiness."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from backend.core.enums import ComponentState


def compute_sha256(path: str | Path) -> Optional[str]:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    hasher = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ModelRegistryEntry:
    model_id: str
    display_name: str
    task: str
    runtime: str
    repository_url: str
    checkpoint_path: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    model_version: Optional[str] = None
    code_license: str = "UNKNOWN"
    weight_license: str = "UNKNOWN"
    dataset_license: Optional[str] = None
    installed: bool = False
    loaded: bool = False
    inference_verified: bool = False
    status: ComponentState = ComponentState.NOT_INSTALLED
    device_requested: Optional[str] = None
    device_actual: Optional[str] = None
    fallback_reason: Optional[str] = None
    last_health_check_utc: Optional[str] = None
    known_limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


class ModelRegistry:
    """In-memory registry for active and deferred Sentinel models."""

    def __init__(self) -> None:
        self._entries: dict[str, ModelRegistryEntry] = {}

    def register(self, entry: ModelRegistryEntry) -> None:
        if entry.last_health_check_utc is None:
            entry.last_health_check_utc = _utc_now()
        self._entries[entry.model_id] = entry

    def get(self, model_id: str) -> Optional[ModelRegistryEntry]:
        return self._entries.get(model_id)

    def update_state(
        self,
        model_id: str,
        *,
        status: ComponentState,
        loaded: Optional[bool] = None,
        inference_verified: Optional[bool] = None,
        device_requested: Optional[str] = None,
        device_actual: Optional[str] = None,
        fallback_reason: Optional[str] = None,
        checkpoint_sha256: Optional[str] = None,
    ) -> None:
        entry = self._entries.get(model_id)
        if entry is None:
            raise KeyError(f"Model '{model_id}' is not registered.")
        entry.status = status
        if loaded is not None:
            entry.loaded = loaded
        if inference_verified is not None:
            entry.inference_verified = inference_verified
        if device_requested is not None:
            entry.device_requested = device_requested
        if device_actual is not None:
            entry.device_actual = device_actual
        if fallback_reason is not None:
            entry.fallback_reason = fallback_reason
        if checkpoint_sha256 is not None:
            entry.checkpoint_sha256 = checkpoint_sha256
        entry.last_health_check_utc = _utc_now()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {k: v.to_dict() for k, v in self._entries.items()}
