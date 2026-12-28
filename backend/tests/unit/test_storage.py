"""Unit tests for SQLite WAL database, all 10 tables, repositories, and retention cleanup."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backend.api.schemas import IncidentAssessment, ZoneConfig
from backend.core.enums import AssessmentStatus, InputMode, PipelineState, Provider
from backend.storage.database import Database
from backend.storage.repositories import (
    IncidentRepository,
    JobRepository,
    RetentionCleaner,
    SessionRepository,
    ZoneRepository,
)

EXPECTED_TABLES = {
    "analysis_jobs",
    "live_sessions",
    "frame_observations",
    "detections",
    "evidence_signals",
    "incidents",
    "incident_evidence",
    "model_runs",
    "camera_zones",
    "configuration_versions",
}


def test_wal_mode_foreign_keys_and_all_10_tables(tmp_path: Path):
    db_path = tmp_path / "sentinel.db"
    db = Database(db_path)
    db.init_schema()
    # Idempotent re-init
    db.init_schema()

    with db.connect() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk == 1

        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
        table_names = {r[0] for r in rows}
        assert EXPECTED_TABLES.issubset(table_names)


def test_foreign_key_constraint_is_enforced(tmp_path: Path):
    db = Database(tmp_path / "sentinel.db")
    db.init_schema()

    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO incident_evidence (incident_id, evidence_ref, sha256, created_at_utc)
                VALUES (?, ?, ?, ?)
                """,
                ("nonexistent_incident", "evidence/f1.jpg", "abc123", "2026-12-28T00:00:00+00:00"),
            )


def test_job_creation_transitions_and_cancellation_persist_across_reopen(tmp_path: Path):
    db_path = tmp_path / "sentinel.db"
    db1 = Database(db_path)
    db1.init_schema()
    jobs1 = JobRepository(db1)

    jobs1.create(
        job_id="job_01",
        provider=Provider.LOCAL,
        input_mode=InputMode.VIDEO,
        camera_id="CAM-1",
        upload_id="upload_01",
    )
    jobs1.update_state("job_01", PipelineState.PROCESSING, processed_frames=10)
    jobs1.cancel("job_01")

    # Reopen fresh Database instance
    db2 = Database(db_path)
    jobs2 = JobRepository(db2)
    job = jobs2.get("job_01")
    assert job is not None
    assert job["pipeline_state"] == PipelineState.CANCELLED.value
    assert job["processed_frames"] == 10
    assert job["provider"] == Provider.LOCAL.value


def test_session_repository_lifecycle(tmp_path: Path):
    db = Database(tmp_path / "sentinel.db")
    db.init_schema()
    sessions = SessionRepository(db)

    sessions.create(session_id="sess_1", camera_id="CAM-A", provider=Provider.LOCAL)
    sessions.update_counters(
        "sess_1",
        last_frame_sequence=5,
        received_frames=6,
        processed_frames=5,
        dropped_frames=1,
        actual_device="mps",
    )
    sessions.close("sess_1")

    row = sessions.get("sess_1")
    assert row is not None
    assert row["state"] == "CLOSED"
    assert row["dropped_frames"] == 1
    assert row["actual_device"] == "mps"


def test_zone_updates_increment_version_and_preserve_history(tmp_path: Path):
    db = Database(tmp_path / "sentinel.db")
    db.init_schema()
    zones = ZoneRepository(db)

    z1 = ZoneConfig(
        zone_id="z_front",
        camera_id="CAM-1",
        zone_type="RESTRICTED",
        coordinates_normalized=[[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]],
        loiter_threshold_seconds=20.0,
    )
    saved1 = zones.upsert(z1)
    assert saved1.configuration_version == 1

    z2 = ZoneConfig(
        zone_id="z_front",
        camera_id="CAM-1",
        zone_type="RESTRICTED",
        coordinates_normalized=[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8]],
        loiter_threshold_seconds=45.0,
    )
    saved2 = zones.upsert(z2)
    assert saved2.configuration_version == 2

    active = zones.list_by_camera("CAM-1")
    assert len(active) == 1
    assert active[0].configuration_version == 2
    assert active[0].loiter_threshold_seconds == 45.0

    history = zones.get_history("CAM-1", "z_front")
    assert [h["configuration_version"] for h in history] == [1, 2]
    assert history[0]["payload"]["loiter_threshold_seconds"] == 20.0
    assert history[1]["payload"]["loiter_threshold_seconds"] == 45.0


def test_incident_provenance_persists_and_rejects_inline_image_blobs(tmp_path: Path):
    db = Database(tmp_path / "sentinel.db")
    db.init_schema()
    incidents = IncidentRepository(db)

    inc = IncidentAssessment(
        incident_id="inc_01",
        camera_id="CAM-1",
        provider=Provider.LOCAL,
        assessment_status=AssessmentStatus.REVIEW_REQUIRED,
        assessment_scope=["INTRUSION"],
        not_assessed=["LOITERING", "WEAPON"],
        incident_type="ZONE_INTRUSION",
        priority="MEDIUM",
        first_seen_media_time_seconds=12.5,
        last_seen_media_time_seconds=15.0,
        track_ids=[7],
        signal_ids=["sig_1"],
        evidence_refs=["evidence/inc_01/frame_0001.jpg"],
        summary="Track 7 crossed into restricted zone.",
        uncertainties=["Authorization source not connected."],
        requires_human_review=True,
    )
    incidents.save(inc, evidence_checksums={"evidence/inc_01/frame_0001.jpg": "deadbeef" * 8})

    loaded = incidents.get("inc_01")
    assert loaded is not None
    assert loaded["provider"] == "LOCAL"
    assert loaded["assessment_status"] == "REVIEW_REQUIRED"
    assert loaded["assessment_scope"] == ["INTRUSION"]
    assert loaded["not_assessed"] == ["LOITERING", "WEAPON"]
    assert loaded["evidence"][0]["evidence_ref"] == "evidence/inc_01/frame_0001.jpg"

    bad_inc = inc.model_copy(
        update={
            "incident_id": "inc_bad",
            "evidence_refs": ["data:image/jpeg;base64,/9j/4AAQSkZJRg=="],
        }
    )
    with pytest.raises(ValueError):
        incidents.save(bad_inc)


def test_retention_cleanup_deletes_expired_records_and_files_safely(tmp_path: Path):
    storage = tmp_path / "storage"
    ev_dir = storage / "evidence"
    ev_dir.mkdir(parents=True)
    expired_file = ev_dir / "old.jpg"
    expired_file.write_bytes(b"old-frame")
    fresh_file = ev_dir / "new.jpg"
    fresh_file.write_bytes(b"new-frame")

    outside_file = tmp_path / "must_not_delete.jpg"
    outside_file.write_bytes(b"keep-me")

    db = Database(tmp_path / "sentinel.db")
    db.init_schema()
    incidents = IncidentRepository(db)

    old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    new_ts = datetime.now(timezone.utc).isoformat()

    old_inc = IncidentAssessment(
        incident_id="inc_old",
        camera_id="CAM-1",
        provider=Provider.LOCAL,
        assessment_status=AssessmentStatus.REVIEW_REQUIRED,
        incident_type="ZONE_INTRUSION",
        priority="MEDIUM",
        evidence_refs=["evidence/old.jpg", "../must_not_delete.jpg"],
        summary="Expired incident",
    )
    fresh_inc = IncidentAssessment(
        incident_id="inc_fresh",
        camera_id="CAM-1",
        provider=Provider.LOCAL,
        assessment_status=AssessmentStatus.REVIEW_REQUIRED,
        incident_type="ZONE_INTRUSION",
        priority="MEDIUM",
        evidence_refs=["evidence/new.jpg"],
        summary="Fresh incident",
    )
    incidents.save(old_inc, created_at_utc=old_ts)
    incidents.save(fresh_inc, created_at_utc=new_ts)

    cleaner = RetentionCleaner(db, storage_dir=storage, retention_days=7)
    summary = cleaner.cleanup()

    assert summary["deleted_incidents"] == 1
    assert summary["deleted_files"] == 1
    assert not expired_file.exists()
    assert fresh_file.exists()
    assert outside_file.exists()
    assert incidents.get("inc_old") is None
    assert incidents.get("inc_fresh") is not None


def test_multiple_wal_connections_read_concurrent_write(tmp_path: Path):
    db_path = tmp_path / "sentinel.db"
    db_writer = Database(db_path)
    db_writer.init_schema()
    db_reader = Database(db_path)

    jobs_w = JobRepository(db_writer)
    jobs_r = JobRepository(db_reader)

    jobs_w.create("job_wal", Provider.LOCAL, InputMode.IMAGE, "CAM-2", "up_2")
    fetched = jobs_r.get("job_wal")
    assert fetched is not None
    assert fetched["job_id"] == "job_wal"
