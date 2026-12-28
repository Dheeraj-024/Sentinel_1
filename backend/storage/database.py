"""SQLite (WAL mode) database connection and idempotent schema migrations."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_jobs (
    job_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    input_mode TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    upload_id TEXT,
    pipeline_state TEXT NOT NULL,
    assessment_status TEXT,
    processed_frames INTEGER NOT NULL DEFAULT 0,
    total_frames INTEGER,
    error TEXT,
    result_json TEXT,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS live_sessions (
    session_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    state TEXT NOT NULL,
    last_frame_sequence INTEGER NOT NULL DEFAULT 0,
    received_frames INTEGER NOT NULL DEFAULT 0,
    processed_frames INTEGER NOT NULL DEFAULT 0,
    dropped_frames INTEGER NOT NULL DEFAULT 0,
    actual_device TEXT,
    created_at_utc TEXT NOT NULL,
    last_activity_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    job_id TEXT,
    session_id TEXT,
    device_requested TEXT,
    device_actual TEXT,
    fallback_reason TEXT,
    startup_time_ms REAL,
    checkpoint_sha256 TEXT,
    started_at_utc TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    FOREIGN KEY (session_id) REFERENCES live_sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS frame_observations (
    observation_id TEXT PRIMARY KEY,
    job_id TEXT,
    session_id TEXT,
    camera_id TEXT NOT NULL,
    frame_index INTEGER,
    frame_sequence INTEGER,
    media_time_seconds REAL,
    capture_time_utc TEXT,
    received_at_utc TEXT,
    timestamp_method TEXT,
    image_width INTEGER NOT NULL,
    image_height INTEGER NOT NULL,
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    FOREIGN KEY (session_id) REFERENCES live_sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS detections (
    detection_id TEXT PRIMARY KEY,
    observation_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    class_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    confidence REAL NOT NULL,
    bbox_json TEXT NOT NULL,
    track_id INTEGER,
    detector TEXT NOT NULL,
    detector_version TEXT NOT NULL,
    FOREIGN KEY (observation_id) REFERENCES frame_observations(observation_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evidence_signals (
    signal_id TEXT PRIMARY KEY,
    signal_type TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_version TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    job_id TEXT,
    session_id TEXT,
    track_id INTEGER,
    media_time_seconds REAL,
    capture_time_utc TEXT,
    score REAL,
    score_type TEXT NOT NULL,
    correlation_group_id TEXT NOT NULL,
    explanation TEXT NOT NULL,
    uncertainties_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    FOREIGN KEY (session_id) REFERENCES live_sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS incidents (
    incident_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    assessment_status TEXT NOT NULL,
    assessment_scope_json TEXT NOT NULL,
    not_assessed_json TEXT NOT NULL,
    incident_type TEXT NOT NULL,
    priority TEXT NOT NULL,
    first_seen_media_time_seconds REAL,
    last_seen_media_time_seconds REAL,
    track_ids_json TEXT NOT NULL,
    signal_ids_json TEXT NOT NULL,
    summary TEXT NOT NULL,
    uncertainties_json TEXT NOT NULL,
    requires_human_review INTEGER NOT NULL DEFAULT 1,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS incident_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id TEXT NOT NULL,
    evidence_ref TEXT NOT NULL,
    sha256 TEXT,
    created_at_utc TEXT NOT NULL,
    FOREIGN KEY (incident_id) REFERENCES incidents(incident_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS camera_zones (
    camera_id TEXT NOT NULL,
    zone_id TEXT NOT NULL,
    zone_type TEXT NOT NULL,
    coordinates_json TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    configuration_version INTEGER NOT NULL,
    loiter_threshold_seconds REAL NOT NULL,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY (camera_id, zone_id)
);

CREATE TABLE IF NOT EXISTS configuration_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    configuration_version INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    UNIQUE (entity_type, camera_id, entity_id, configuration_version)
);
"""

MIGRATIONS: list[tuple[int, str]] = [
    (1, SCHEMA_V1),
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Thin stdlib sqlite3 wrapper configured for WAL mode and FK enforcement."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at_utc TEXT NOT NULL
                );
                """
            )
            applied = {
                row["version"]
                for row in conn.execute("SELECT version FROM schema_migrations;").fetchall()
            }
            for version, sql in MIGRATIONS:
                if version in applied:
                    continue
                conn.executescript(sql)
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at_utc) VALUES (?, ?);",
                    (version, utc_now_iso()),
                )
