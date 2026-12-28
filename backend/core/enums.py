"""Canonical v1.2 enums shared across backend modules and API contracts."""

from __future__ import annotations

from enum import Enum


class Provider(str, Enum):
    GEMINI = "GEMINI"
    LOCAL = "LOCAL"


class InputMode(str, Enum):
    FILE = "FILE"
    IMAGE = "IMAGE"
    VIDEO = "VIDEO"
    LIVE = "LIVE"


class PipelineState(str, Enum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class AssessmentStatus(str, Enum):
    """V1 assessment states. Note: BENIGN is intentionally excluded from V1."""

    NOT_ASSESSED = "NOT_ASSESSED"
    OBSERVATION = "OBSERVATION"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    HIGH_PRIORITY_REVIEW = "HIGH_PRIORITY_REVIEW"
    NO_ALERT_TRIGGERED = "NO_ALERT_TRIGGERED"


class ComponentState(str, Enum):
    NOT_INSTALLED = "NOT_INSTALLED"
    DEPENDENCIES_INSTALLED = "DEPENDENCIES_INSTALLED"
    WEIGHTS_MISSING = "WEIGHTS_MISSING"
    MODEL_LOADING = "MODEL_LOADING"
    MODEL_LOADED = "MODEL_LOADED"
    INFERENCE_VERIFIED = "INFERENCE_VERIFIED"
    DEGRADED = "DEGRADED"
    FAILED = "FAILED"


class ProviderReadiness(str, Enum):
    READY = "READY"
    PARTIAL = "PARTIAL"
    UNAVAILABLE = "UNAVAILABLE"
    DEGRADED = "DEGRADED"


class ScoreType(str, Enum):
    NONE = "NONE"
    RAW_CONFIDENCE = "RAW_CONFIDENCE"
    CALIBRATED_PROBABILITY = "CALIBRATED_PROBABILITY"
