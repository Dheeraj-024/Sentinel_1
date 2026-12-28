"""Standardized response schemas shared by Local AI Pipeline and Gemini API."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

ProviderType = Literal["local", "gemini"]
AnalysisStatus = Literal["success", "empty", "error"]
ThreatStatus = Literal["not_evaluated", "benign", "suspicious", "critical"]


class VideoMetadata(BaseModel):
    duration: Optional[float] = Field(None, description="Video duration in seconds.")
    fps: Optional[float] = Field(None, description="Source video frames per second.")
    resolution: Optional[str] = Field(None, description="Frame resolution as WxH.")
    total_frames: Optional[int] = Field(None, description="Total frames in source video.")
    processed_frames: int = Field(0, description="Number of frames analyzed.")
    sample_fps: Optional[float] = Field(None, description="Effective sampling FPS used.")


class Detection(BaseModel):
    timestamp: float = Field(..., ge=0.0, description="Timestamp in seconds from video start.")
    class_name: str = Field(..., alias="class", description="Detected object class label.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence score.")
    bbox: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Pixel bounding box [x1, y1, x2, y2].",
    )
    track_id: Optional[int] = Field(None, description="Persistent ByteTrack ID when available.")
    frame_index: Optional[int] = Field(None, description="0-based source frame index.")

    model_config = {"populate_by_name": True}


class ThreatAssessment(BaseModel):
    status: ThreatStatus = "not_evaluated"
    threat_level: Optional[int] = Field(None, ge=1, le=10)
    reason: str
    action_required: Optional[str] = None
    events: list[dict[str, Any]] = Field(default_factory=list)


class PerformanceMetrics(BaseModel):
    processing_time_ms: float = Field(0.0, ge=0.0)
    average_inference_time_ms: float = Field(0.0, ge=0.0)
    p50_latency_ms: Optional[float] = Field(None, ge=0.0)
    p95_latency_ms: Optional[float] = Field(None, ge=0.0)
    effective_fps: Optional[float] = Field(None, ge=0.0)
    model_startup_time_ms: Optional[float] = Field(None, ge=0.0)
    peak_memory_mb: Optional[float] = Field(None, ge=0.0)
    failed_requests: int = Field(0, ge=0)
    frame_latencies_ms: list[float] = Field(default_factory=list)


class AnalysisResponse(BaseModel):
    provider: ProviderType
    analysis_type: str
    status: AnalysisStatus
    model: str
    device: str
    video_metadata: VideoMetadata = Field(default_factory=VideoMetadata)
    detections: list[Detection] = Field(default_factory=list)
    unique_tracks: int = Field(0, ge=0)
    class_counts: dict[str, int] = Field(default_factory=dict)
    threat_assessment: ThreatAssessment
    performance: PerformanceMetrics = Field(default_factory=PerformanceMetrics)
    limitations: list[str] = Field(default_factory=list)
    raw_provider_output: Optional[dict[str, Any]] = None
    error: Optional[str] = None


class ProviderStatus(BaseModel):
    available: bool
    model: str
    device: Optional[str] = None
    mps_available: Optional[bool] = None
    capabilities: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded", "error"]
    local: ProviderStatus
    gemini: ProviderStatus
    ollama: ProviderStatus
    busy: bool = False
