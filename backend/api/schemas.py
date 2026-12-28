"""Canonical v1.2 Pydantic models aligned with the Sentinel V1 design spec."""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator

from backend.core.enums import (
    AssessmentStatus,
    InputMode,
    PipelineState,
    Provider,
    ScoreType,
)


class DetectionObservation(BaseModel):
    observation_id: str
    provider: Provider
    camera_id: str
    session_id: Optional[str] = None
    job_id: Optional[str] = None
    frame_index: Optional[int] = Field(None, ge=0)
    frame_sequence: Optional[int] = Field(None, ge=0)
    media_time_seconds: Optional[float] = Field(None, ge=0.0)
    capture_time_utc: Optional[str] = None
    received_at_utc: Optional[str] = None
    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: list[float] = Field(..., min_length=4, max_length=4)
    track_id: Optional[int] = None
    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    detector: str
    detector_version: str


class EvidenceSignal(BaseModel):
    signal_id: str
    signal_type: str
    source_type: str
    source_name: str
    source_version: str
    camera_id: str
    session_id: Optional[str] = None
    job_id: Optional[str] = None
    track_id: Optional[int] = None
    media_time_seconds: Optional[float] = Field(None, ge=0.0)
    capture_time_utc: Optional[str] = None
    score: Optional[float] = None
    score_type: ScoreType = ScoreType.NONE
    correlation_group_id: str
    evidence_refs: list[str] = Field(default_factory=list)
    explanation: str
    uncertainties: list[str] = Field(default_factory=list)


class IncidentAssessment(BaseModel):
    incident_id: str
    camera_id: str
    provider: Provider
    assessment_status: AssessmentStatus
    assessment_scope: list[str] = Field(default_factory=list)
    not_assessed: list[str] = Field(default_factory=list)
    incident_type: str
    priority: str
    first_seen_media_time_seconds: Optional[float] = Field(None, ge=0.0)
    last_seen_media_time_seconds: Optional[float] = Field(None, ge=0.0)
    track_ids: list[int] = Field(default_factory=list)
    signal_ids: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    summary: str
    uncertainties: list[str] = Field(default_factory=list)
    requires_human_review: bool = True


class JobResultEnvelope(BaseModel):
    job_id: str
    provider: Provider
    input_mode: InputMode
    pipeline_state: PipelineState
    assessment_status: AssessmentStatus
    assessment_scope: list[str] = Field(default_factory=list)
    not_assessed: list[str] = Field(default_factory=list)
    degraded_components: list[str] = Field(default_factory=list)
    assessment_reasons: list[str] = Field(default_factory=list)
    media_metadata: dict[str, Any] = Field(default_factory=dict)
    processing: dict[str, Any] = Field(default_factory=dict)
    detections: list[DetectionObservation] = Field(default_factory=list)
    signals: list[EvidenceSignal] = Field(default_factory=list)
    incidents: list[IncidentAssessment] = Field(default_factory=list)
    capabilities_used: list[str] = Field(default_factory=list)
    capabilities_unavailable: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    raw_provider_output: Optional[dict[str, Any]] = None
    error: Optional[str] = None


class ZoneConfig(BaseModel):
    zone_id: str
    camera_id: str
    zone_type: str = "RESTRICTED"
    coordinates_normalized: list[list[float]] = Field(..., min_length=3)
    enabled: bool = True
    configuration_version: int = Field(1, ge=1)
    loiter_threshold_seconds: float = Field(30.0, gt=0.0)

    @field_validator("coordinates_normalized")
    @classmethod
    def _validate_points(cls, points: list[list[float]]) -> list[list[float]]:
        if len(points) < 3:
            raise ValueError("Polygon must contain at least 3 vertices.")
        unique = set()
        for pt in points:
            if len(pt) != 2:
                raise ValueError("Each polygon vertex must be [x, y].")
            x, y = float(pt[0]), float(pt[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("Polygon coordinates must be normalized in [0.0, 1.0].")
            unique.add((round(x, 6), round(y, 6)))
        if len(unique) < 3:
            raise ValueError("Polygon must contain at least 3 unique vertices.")
        return points


class HealthV1Response(BaseModel):
    api: dict[str, Any]
    providers: dict[str, dict[str, Any]]


class LiveSessionCreateRequest(BaseModel):
    camera_id: str
    source_type: str = "BROWSER_CAMERA"
    provider: Provider = Provider.LOCAL
    profile: str = "BALANCED"
    sampling_fps: float = Field(8.0, gt=0.0, le=30.0)
    assessment_scope: list[str] = Field(default_factory=lambda: ["INTRUSION", "LOITERING"])


class LiveSessionStatus(BaseModel):
    session_id: str
    camera_id: str
    provider: Provider
    state: str
    last_frame_sequence: int = 0
    received_frames: int = 0
    processed_frames: int = 0
    dropped_frames: int = 0
    actual_device: Optional[str] = None
    last_activity_utc: Optional[str] = None
