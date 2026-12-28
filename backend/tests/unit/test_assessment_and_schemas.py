"""Unit tests for canonical v1.2 enums, schemas, assessment logic, and config defaults."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.api.schemas import (
    DetectionObservation,
    EvidenceSignal,
    HealthV1Response,
    IncidentAssessment,
    JobResultEnvelope,
    ZoneConfig,
)
from backend.config import Settings
from backend.core.assessment import evaluate_assessment
from backend.core.enums import (
    AssessmentStatus,
    ComponentState,
    InputMode,
    PipelineState,
    Provider,
    ProviderReadiness,
    ScoreType,
)


def test_missing_zones_with_observations_returns_not_assessed():
    """Regression test for Review Focus #2: missing zones MUST return NOT_ASSESSED even when objects are detected."""
    status, scope, not_assessed, reasons = evaluate_assessment(
        requested_scope=["INTRUSION", "LOITERING"],
        evaluated_scope=[],
        triggered_rules=[],
        failed_components=[],
        has_observations=True,
    )
    assert status == AssessmentStatus.NOT_ASSESSED
    assert scope == []
    assert not_assessed == ["INTRUSION", "LOITERING"]
    assert status.value != "BENIGN"
    assert reasons


def test_empty_requested_scope_with_observations_returns_observation():
    status, scope, not_assessed, reasons = evaluate_assessment(
        requested_scope=[],
        evaluated_scope=[],
        triggered_rules=[],
        failed_components=[],
        has_observations=True,
    )
    assert status == AssessmentStatus.OBSERVATION
    assert scope == []
    assert not_assessed == []
    assert reasons


def test_empty_scope_zero_detections_is_not_assessed():
    status, scope, not_assessed, reasons = evaluate_assessment(
        requested_scope=["INTRUSION"],
        evaluated_scope=[],
        triggered_rules=[],
        failed_components=[],
        has_observations=False,
    )
    assert status == AssessmentStatus.NOT_ASSESSED
    assert scope == []
    assert not_assessed == ["INTRUSION"]
    assert reasons


def test_full_scope_without_triggers_returns_no_alert_triggered():
    status, scope, not_assessed, reasons = evaluate_assessment(
        requested_scope=["INTRUSION", "LOITERING"],
        evaluated_scope=["INTRUSION", "LOITERING"],
        triggered_rules=[],
        failed_components=[],
        has_observations=True,
    )
    assert status == AssessmentStatus.NO_ALERT_TRIGGERED
    assert scope == ["INTRUSION", "LOITERING"]
    assert not_assessed == []
    assert reasons


def test_partial_scope_without_triggers_never_returns_no_alert_triggered():
    status, scope, not_assessed, _ = evaluate_assessment(
        requested_scope=["INTRUSION", "LOITERING"],
        evaluated_scope=["INTRUSION"],
        triggered_rules=[],
        failed_components=[],
        has_observations=False,
    )
    assert status == AssessmentStatus.NOT_ASSESSED
    assert scope == ["INTRUSION"]
    assert not_assessed == ["LOITERING"]


def test_triggered_rule_returns_review_required():
    status, scope, not_assessed, _ = evaluate_assessment(
        requested_scope=["INTRUSION", "LOITERING"],
        evaluated_scope=["INTRUSION"],
        triggered_rules=["INTRUSION"],
        failed_components=[],
        has_observations=True,
    )
    assert status == AssessmentStatus.REVIEW_REQUIRED
    assert scope == ["INTRUSION"]
    assert not_assessed == ["LOITERING"]


def test_high_priority_rule_returns_high_priority_review():
    status, _, _, _ = evaluate_assessment(
        requested_scope=["INTRUSION"],
        evaluated_scope=["INTRUSION"],
        triggered_rules=["HIGH_PRIORITY:INTRUSION"],
        failed_components=[],
        has_observations=True,
    )
    assert status == AssessmentStatus.HIGH_PRIORITY_REVIEW


def test_failed_component_excludes_from_assessed_scope():
    status, scope, not_assessed, reasons = evaluate_assessment(
        requested_scope=["INTRUSION", "LOITERING"],
        evaluated_scope=["INTRUSION", "LOITERING"],
        triggered_rules=[],
        failed_components=["LOITERING"],
        has_observations=False,
    )
    assert status == AssessmentStatus.NOT_ASSESSED
    assert scope == ["INTRUSION"]
    assert not_assessed == ["LOITERING"]
    assert any("LOITERING" in r for r in reasons)


def test_canonical_schemas_match_v1_2_contract():
    obs = DetectionObservation(
        observation_id="obs_1",
        provider=Provider.LOCAL,
        camera_id="CAM-01",
        session_id="session_1",
        frame_index=42,
        media_time_seconds=12.5,
        class_id=0,
        class_name="person",
        confidence=0.94,
        bbox_xyxy=[120, 80, 320, 600],
        track_id=12,
        image_width=1280,
        image_height=720,
        detector="YOLO11n",
        detector_version="yolo11n.pt",
    )
    assert obs.bbox_xyxy == [120, 80, 320, 600]

    sig = EvidenceSignal(
        signal_id="signal_1",
        signal_type="ZONE_INTRUSION",
        source_type="BEHAVIOUR_RULE",
        source_name="intrusion_rule_v1",
        source_version="1",
        camera_id="CAM-01",
        session_id="session_1",
        track_id=12,
        media_time_seconds=12.5,
        score=None,
        score_type=ScoreType.NONE,
        correlation_group_id="event-window-1",
        evidence_refs=["evidence/frame_000042.jpg"],
        explanation="Track 12 crossed into restricted_01.",
        uncertainties=["Authorization source is not connected."],
    )
    assert sig.score is None
    assert sig.score_type == ScoreType.NONE

    inc = IncidentAssessment(
        incident_id="incident_1",
        camera_id="CAM-01",
        provider=Provider.LOCAL,
        assessment_status=AssessmentStatus.REVIEW_REQUIRED,
        assessment_scope=["INTRUSION"],
        not_assessed=["LOITERING", "WEAPON", "VIOLENCE", "AUDIO", "ANOMALY"],
        incident_type="ZONE_INTRUSION",
        priority="MEDIUM",
        first_seen_media_time_seconds=12.5,
        last_seen_media_time_seconds=18.0,
        track_ids=[12],
        signal_ids=["signal_1"],
        evidence_refs=["evidence/frame_000042.jpg"],
        summary="A tracked person crossed into a configured restricted zone.",
        uncertainties=["Authorization information is not connected."],
        requires_human_review=True,
    )
    assert inc.requires_human_review is True

    env = JobResultEnvelope(
        job_id="job_1",
        provider=Provider.LOCAL,
        input_mode=InputMode.VIDEO,
        pipeline_state=PipelineState.COMPLETED,
        assessment_status=AssessmentStatus.OBSERVATION,
        assessment_scope=[],
        not_assessed=["INTRUSION", "LOITERING"],
        degraded_components=[],
        assessment_reasons=["No zones configured."],
    )
    assert env.pipeline_state == PipelineState.COMPLETED
    assert env.assessment_status == AssessmentStatus.OBSERVATION

    health = HealthV1Response(
        api={"status": "READY", "version": "0.3.0"},
        providers={
            "local": {
                "status": ProviderReadiness.PARTIAL.value,
                "device_requested": "auto",
                "device_actual": "mps",
                "components": {
                    "yolo": {"status": ComponentState.INFERENCE_VERIFIED.value, "model": "yolo11n.pt"},
                },
            }
        },
    )
    assert health.providers["local"]["components"]["yolo"]["status"] == "INFERENCE_VERIFIED"


def test_zone_config_validates_normalized_coordinates():
    valid = ZoneConfig(
        zone_id="restricted_01",
        camera_id="CAM-01",
        zone_type="RESTRICTED",
        coordinates_normalized=[[0.1, 0.2], [0.8, 0.2], [0.8, 0.9]],
        loiter_threshold_seconds=30.0,
    )
    assert valid.configuration_version == 1

    with pytest.raises(ValidationError):
        ZoneConfig(
            zone_id="bad_coords",
            camera_id="CAM-01",
            zone_type="RESTRICTED",
            coordinates_normalized=[[1.5, 0.2], [0.8, 0.2], [0.8, 0.9]],
        )

    with pytest.raises(ValidationError):
        ZoneConfig(
            zone_id="too_few",
            camera_id="CAM-01",
            zone_type="RESTRICTED",
            coordinates_normalized=[[0.1, 0.2], [0.8, 0.2]],
        )


def test_settings_v1_2_defaults():
    cfg = Settings()
    assert cfg.default_sample_fps == 8.0
    assert cfg.confidence_threshold == 0.10
    assert cfg.max_duration_s == 600
    assert cfg.max_long_edge == 960
    assert cfg.live_session_idle_s == 300
    assert cfg.evidence_retention_days == 7
    assert cfg.db_path == "data/sentinel.db"
    assert cfg.storage_dir == "data/storage"
