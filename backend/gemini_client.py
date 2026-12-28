"""Server-side Gemini API client returning the standardized Sentinel AnalysisResponse."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import psutil

from .config import Settings
from .local_pipeline import InvalidVideoError, compute_percentile
from .schemas import (
    AnalysisResponse,
    PerformanceMetrics,
    ProviderStatus,
    ThreatAssessment,
    ThreatStatus,
    VideoMetadata,
)

logger = logging.getLogger("sentinel.gemini")

GEMINI_CAPABILITIES = [
    "semantic_incident_analysis",
    "behavioural_reasoning",
    "natural_language_justification",
    "multimodal_frame_analysis",
]

GEMINI_LIMITATIONS = [
    "Requires internet connectivity and a valid server-side GEMINI_API_KEY.",
    "Does not provide persistent ByteTrack object track IDs across frames.",
    "Video frames leave the local machine for cloud processing.",
    "Cloud API latency depends on network and rate limits.",
]

GEMINI_FILE_PROMPT = """You are Sentinel AI Core analyzing sampled CCTV frames.
Return ONLY valid JSON matching this schema (no markdown fences):
{
  "camera_id": "string",
  "analysis_status": "SUCCESS" | "NO_ANOMALY",
  "events": [
    {
      "classification": "BENIGN" | "SUSPICIOUS" | "CRITICAL",
      "threat_level": integer (1-10),
      "confidence_score": float (0.0 to 1.0),
      "spatial_coordinates": {"x": number (0-100), "y": number (0-100)},
      "timestamps": {"event_onset": "MM:SS", "event_conclusion": "MM:SS"},
      "subjects_tracked": [
        {"type": "PERSON" | "VEHICLE", "description": "string", "concealment_detected": boolean}
      ],
      "action_required": "IGNORE" | "LOG" | "DISPATCH_AUTHORITIES",
      "soc_justification": "One sentence strictly explaining the observation."
    }
  ]
}
Never classify a person as dangerous merely for being present."""

GEMINI_LIVE_PROMPT = """You are Sentinel AI Core analyzing a single live CCTV frame.
Return ONLY valid JSON matching this schema (no markdown fences):
{
  "analysis": {
    "subjects_detected": ["string"],
    "primary_activity": "string",
    "is_authorized_behavior": boolean,
    "confidence_score": float (0.0 to 1.0),
    "subjects": [
      {"box_2d": [ymin, xmin, ymax, xmax], "label": "string", "is_primary": boolean, "threat_contribution": "string"}
    ]
  },
  "threat_assessment": {
    "level": integer (1-10),
    "indicators": ["string"],
    "status": "BENIGN" | "SUSPICIOUS" | "CRITICAL"
  },
  "recommendation": {
    "action": "IGNORE" | "LOG" | "DISPATCH_AUTHORITIES",
    "justification": "string"
  }
}
Never classify a person as dangerous merely for being present."""


def _get_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def _strip_json_fences(text: str) -> str:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _map_threat_status(raw: str | None) -> ThreatStatus:
    val = (raw or "").strip().upper()
    if val == "CRITICAL":
        return "critical"
    if val == "SUSPICIOUS":
        return "suspicious"
    if val == "BENIGN":
        return "benign"
    return "not_evaluated"


class GeminiClient:
    """Server-side wrapper around google-genai SDK."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def is_configured(self) -> bool:
        key = (self.settings.gemini_api_key or "").strip()
        return bool(key and key != "MY_GEMINI_API_KEY")

    def get_status(self) -> ProviderStatus:
        if not self.is_configured:
            return ProviderStatus(
                available=False,
                model=self.settings.gemini_model,
                device="cloud",
                capabilities=GEMINI_CAPABILITIES,
                limitations=GEMINI_LIMITATIONS,
                error="GEMINI_API_KEY is not configured in the backend environment.",
            )
        return ProviderStatus(
            available=True,
            model=self.settings.gemini_model,
            device="cloud",
            capabilities=GEMINI_CAPABILITIES,
            limitations=GEMINI_LIMITATIONS,
        )

    def _build_client(self) -> Any:
        if not self.is_configured:
            raise RuntimeError("GEMINI_API_KEY is not configured on the backend server.")
        from google import genai

        return genai.Client(api_key=self.settings.gemini_api_key)

    def _sample_video_frames_jpeg(
        self,
        video_path: str | Path,
        sample_fps: float,
        max_frames: int,
    ) -> tuple[list[tuple[float, bytes]], VideoMetadata]:
        path = Path(video_path)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise InvalidVideoError(f"Unable to open video file: {path.name}")

        try:
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if width <= 0 or height <= 0:
                raise InvalidVideoError(f"Video has invalid dimensions ({width}x{height}).")

            stride = max(1, int(round(source_fps / max(sample_fps, 0.1))))
            frames: list[tuple[float, bytes]] = []
            idx = 0
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    # Downscale wide frames to keep payload reasonable
                    h, w = frame.shape[:2]
                    if w > 768:
                        scale = 768 / w
                        frame = cv2.resize(frame, (768, int(h * scale)))
                    ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok_enc:
                        frames.append((round(idx / source_fps, 3), buf.tobytes()))
                idx += 1

            meta = VideoMetadata(
                duration=round(total_frames / source_fps, 3) if total_frames > 0 else None,
                fps=round(source_fps, 2),
                resolution=f"{width}x{height}",
                total_frames=total_frames or idx,
                processed_frames=len(frames),
                sample_fps=round(source_fps / stride, 2),
            )
            return frames, meta
        finally:
            cap.release()

    def analyze_video_file(
        self,
        video_path: str | Path,
        camera_id: str = "UNKNOWN",
        sample_fps: float = 1.0,
        max_frames: int = 12,
    ) -> AnalysisResponse:
        t0 = time.perf_counter()
        if not self.is_configured:
            return AnalysisResponse(
                provider="gemini",
                analysis_type="semantic_incident_analysis",
                status="error",
                model=self.settings.gemini_model,
                device="cloud",
                threat_assessment=ThreatAssessment(
                    status="not_evaluated",
                    reason="GEMINI_API_KEY is not configured in backend environment.",
                ),
                performance=PerformanceMetrics(
                    processing_time_ms=round((time.perf_counter() - t0) * 1000, 2),
                    peak_memory_mb=_get_rss_mb(),
                    failed_requests=1,
                ),
                limitations=GEMINI_LIMITATIONS,
                error="GEMINI_API_KEY is not configured in backend environment.",
            )

        frames, meta = self._sample_video_frames_jpeg(video_path, sample_fps, max_frames)
        if not frames:
            raise InvalidVideoError("Video contained no readable frames.")

        from google.genai import types

        parts: list[Any] = [
            f"{GEMINI_FILE_PROMPT}\nCamera_ID: {camera_id}\nSampled frame timestamps (s): {[t for t, _ in frames]}"
        ]
        for _, jpg_bytes in frames:
            parts.append(types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg"))

        client = self._build_client()
        t_inf = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=parts,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                ),
            )
            inf_ms = round((time.perf_counter() - t_inf) * 1000, 2)
            raw_text = _strip_json_fences(response.text or "{}")
            parsed = json.loads(raw_text)
        except Exception as exc:
            total_ms = round((time.perf_counter() - t0) * 1000, 2)
            logger.exception("Gemini video analysis failed: %s", exc)
            return AnalysisResponse(
                provider="gemini",
                analysis_type="semantic_incident_analysis",
                status="error",
                model=self.settings.gemini_model,
                device="cloud",
                video_metadata=meta,
                threat_assessment=ThreatAssessment(
                    status="not_evaluated",
                    reason=f"Gemini request failed: {exc}",
                ),
                performance=PerformanceMetrics(
                    processing_time_ms=total_ms,
                    average_inference_time_ms=total_ms,
                    peak_memory_mb=_get_rss_mb(),
                    failed_requests=1,
                ),
                limitations=GEMINI_LIMITATIONS,
                error=str(exc),
            )

        events = parsed.get("events", []) if isinstance(parsed, dict) else []
        top_event = max(events, key=lambda e: int(e.get("threat_level", 0)), default=None)
        total_ms = round((time.perf_counter() - t0) * 1000, 2)

        return AnalysisResponse(
            provider="gemini",
            analysis_type="semantic_incident_analysis",
            status="success" if events else "empty",
            model=self.settings.gemini_model,
            device="cloud",
            video_metadata=meta,
            detections=[],
            unique_tracks=0,
            class_counts={},
            threat_assessment=ThreatAssessment(
                status=_map_threat_status(top_event.get("classification") if top_event else None),
                threat_level=int(top_event["threat_level"]) if top_event and top_event.get("threat_level") is not None else None,
                reason=top_event.get("soc_justification", "No anomalous events reported.") if top_event else "No anomalous events reported.",
                action_required=top_event.get("action_required") if top_event else "IGNORE",
                events=events,
            ),
            performance=PerformanceMetrics(
                processing_time_ms=total_ms,
                average_inference_time_ms=inf_ms,
                p50_latency_ms=compute_percentile([inf_ms], 50),
                p95_latency_ms=compute_percentile([inf_ms], 95),
                effective_fps=round(len(frames) / (total_ms / 1000.0), 2) if total_ms > 0 else 0.0,
                peak_memory_mb=_get_rss_mb(),
                failed_requests=0,
                frame_latencies_ms=[inf_ms],
            ),
            limitations=GEMINI_LIMITATIONS,
            raw_provider_output=parsed,
        )

    def analyze_frame_bytes(self, image_bytes: bytes, timestamp: float = 0.0) -> AnalysisResponse:
        t0 = time.perf_counter()
        if not image_bytes:
            raise InvalidVideoError("Empty frame payload received.")

        np_arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise InvalidVideoError("Invalid image frame bytes.")
        h, w = frame.shape[:2]

        if not self.is_configured:
            return AnalysisResponse(
                provider="gemini",
                analysis_type="semantic_incident_analysis",
                status="error",
                model=self.settings.gemini_model,
                device="cloud",
                video_metadata=VideoMetadata(resolution=f"{w}x{h}", total_frames=1, processed_frames=0),
                threat_assessment=ThreatAssessment(
                    status="not_evaluated",
                    reason="GEMINI_API_KEY is not configured in backend environment.",
                ),
                performance=PerformanceMetrics(
                    processing_time_ms=round((time.perf_counter() - t0) * 1000, 2),
                    peak_memory_mb=_get_rss_mb(),
                    failed_requests=1,
                ),
                limitations=GEMINI_LIMITATIONS,
                error="GEMINI_API_KEY is not configured in backend environment.",
            )

        from google.genai import types

        client = self._build_client()
        t_inf = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=[
                    GEMINI_LIVE_PROMPT,
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                ],
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            inf_ms = round((time.perf_counter() - t_inf) * 1000, 2)
            parsed = json.loads(_strip_json_fences(response.text or "{}"))
        except Exception as exc:
            total_ms = round((time.perf_counter() - t0) * 1000, 2)
            logger.exception("Gemini live frame analysis failed: %s", exc)
            return AnalysisResponse(
                provider="gemini",
                analysis_type="semantic_incident_analysis",
                status="error",
                model=self.settings.gemini_model,
                device="cloud",
                video_metadata=VideoMetadata(resolution=f"{w}x{h}", total_frames=1, processed_frames=0),
                threat_assessment=ThreatAssessment(
                    status="not_evaluated",
                    reason=f"Gemini request failed: {exc}",
                ),
                performance=PerformanceMetrics(
                    processing_time_ms=total_ms,
                    peak_memory_mb=_get_rss_mb(),
                    failed_requests=1,
                ),
                limitations=GEMINI_LIMITATIONS,
                error=str(exc),
            )

        ta = parsed.get("threat_assessment", {}) if isinstance(parsed, dict) else {}
        rec = parsed.get("recommendation", {}) if isinstance(parsed, dict) else {}
        total_ms = round((time.perf_counter() - t0) * 1000, 2)

        return AnalysisResponse(
            provider="gemini",
            analysis_type="semantic_incident_analysis",
            status="success",
            model=self.settings.gemini_model,
            device="cloud",
            video_metadata=VideoMetadata(resolution=f"{w}x{h}", total_frames=1, processed_frames=1),
            detections=[],
            threat_assessment=ThreatAssessment(
                status=_map_threat_status(ta.get("status")),
                threat_level=int(ta["level"]) if ta.get("level") is not None else None,
                reason=rec.get("justification", "Gemini frame analysis complete."),
                action_required=rec.get("action"),
            ),
            performance=PerformanceMetrics(
                processing_time_ms=total_ms,
                average_inference_time_ms=inf_ms,
                p50_latency_ms=inf_ms,
                p95_latency_ms=inf_ms,
                effective_fps=round(1000.0 / total_ms, 2) if total_ms > 0 else 0.0,
                peak_memory_mb=_get_rss_mb(),
                failed_requests=0,
                frame_latencies_ms=[inf_ms],
            ),
            limitations=GEMINI_LIMITATIONS,
            raw_provider_output=parsed,
        )
