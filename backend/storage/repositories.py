"""Typed SQLite repositories and safe retention cleanup for Sentinel V1."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from backend.api.schemas import IncidentAssessment, ZoneConfig
from backend.core.enums import InputMode, PipelineState, Provider

from .database import Database, utc_now_iso


def _reject_inline_blob(ref: str) -> None:
    lowered = (ref or "").strip().lower()
    if lowered.startswith("data:image/") or ";base64," in lowered:
        raise ValueError(
            "Inline base64 image data is forbidden in incident_evidence; store disk references only."
        )


class JobRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create(
        self,
        job_id: str,
        provider: Provider,
        input_mode: InputMode,
        camera_id: str,
        upload_id: Optional[str] = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO analysis_jobs (
                    job_id, provider, input_mode, camera_id, upload_id,
                    pipeline_state, processed_frames, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    job_id,
                    provider.value,
                    input_mode.value,
                    camera_id,
                    upload_id,
                    PipelineState.QUEUED.value,
                    now,
                    now,
                ),
            )
        return self.get(job_id) or {}

    def update_state(
        self,
        job_id: str,
        pipeline_state: PipelineState,
        *,
        assessment_status: Optional[str] = None,
        processed_frames: Optional[int] = None,
        total_frames: Optional[int] = None,
        error: Optional[str] = None,
        result_json: Optional[dict[str, Any]] = None,
    ) -> None:
        fields = ["pipeline_state = ?", "updated_at_utc = ?"]
        params: list[Any] = [pipeline_state.value, utc_now_iso()]
        if assessment_status is not None:
            fields.append("assessment_status = ?")
            params.append(assessment_status)
        if processed_frames is not None:
            fields.append("processed_frames = ?")
            params.append(processed_frames)
        if total_frames is not None:
            fields.append("total_frames = ?")
            params.append(total_frames)
        if error is not None:
            fields.append("error = ?")
            params.append(error)
        if result_json is not None:
            fields.append("result_json = ?")
            params.append(json.dumps(result_json))
        params.append(job_id)
        with self.db.connect() as conn:
            conn.execute(
                f"UPDATE analysis_jobs SET {', '.join(fields)} WHERE job_id = ?",
                tuple(params),
            )

    def cancel(self, job_id: str) -> None:
        self.update_state(job_id, PipelineState.CANCELLED)

    def get(self, job_id: str) -> Optional[dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        if data.get("result_json"):
            data["result_json"] = json.loads(data["result_json"])
        return data


class SessionRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, session_id: str, camera_id: str, provider: Provider) -> dict[str, Any]:
        now = utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO live_sessions (
                    session_id, camera_id, provider, state, created_at_utc, last_activity_utc
                ) VALUES (?, ?, ?, 'ACTIVE', ?, ?)
                """,
                (session_id, camera_id, provider.value, now, now),
            )
        return self.get(session_id) or {}

    def update_counters(
        self,
        session_id: str,
        *,
        last_frame_sequence: int,
        received_frames: int,
        processed_frames: int,
        dropped_frames: int,
        actual_device: Optional[str] = None,
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE live_sessions
                SET last_frame_sequence = ?, received_frames = ?, processed_frames = ?,
                    dropped_frames = ?, actual_device = COALESCE(?, actual_device),
                    last_activity_utc = ?
                WHERE session_id = ?
                """,
                (
                    last_frame_sequence,
                    received_frames,
                    processed_frames,
                    dropped_frames,
                    actual_device,
                    utc_now_iso(),
                    session_id,
                ),
            )

    def close(self, session_id: str) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE live_sessions SET state = 'CLOSED', last_activity_utc = ? WHERE session_id = ?",
                (utc_now_iso(), session_id),
            )

    def get(self, session_id: str) -> Optional[dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM live_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return dict(row) if row is not None else None


class ZoneRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def upsert(self, zone: ZoneConfig) -> ZoneConfig:
        now = utc_now_iso()
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT configuration_version FROM camera_zones WHERE camera_id = ? AND zone_id = ?",
                (zone.camera_id, zone.zone_id),
            ).fetchone()
            next_version = (int(row["configuration_version"]) + 1) if row is not None else 1
            versioned = zone.model_copy(update={"configuration_version": next_version})

            conn.execute(
                """
                INSERT INTO camera_zones (
                    camera_id, zone_id, zone_type, coordinates_json, enabled,
                    configuration_version, loiter_threshold_seconds, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (camera_id, zone_id) DO UPDATE SET
                    zone_type = excluded.zone_type,
                    coordinates_json = excluded.coordinates_json,
                    enabled = excluded.enabled,
                    configuration_version = excluded.configuration_version,
                    loiter_threshold_seconds = excluded.loiter_threshold_seconds,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    versioned.camera_id,
                    versioned.zone_id,
                    versioned.zone_type,
                    json.dumps(versioned.coordinates_normalized),
                    1 if versioned.enabled else 0,
                    next_version,
                    versioned.loiter_threshold_seconds,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO configuration_versions (
                    entity_type, camera_id, entity_id, configuration_version, payload_json, created_at_utc
                ) VALUES ('CAMERA_ZONE', ?, ?, ?, ?, ?)
                """,
                (
                    versioned.camera_id,
                    versioned.zone_id,
                    next_version,
                    json.dumps(versioned.model_dump()),
                    now,
                ),
            )
        return versioned

    def list_by_camera(self, camera_id: str) -> list[ZoneConfig]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM camera_zones WHERE camera_id = ? ORDER BY zone_id",
                (camera_id,),
            ).fetchall()
        return [
            ZoneConfig(
                zone_id=r["zone_id"],
                camera_id=r["camera_id"],
                zone_type=r["zone_type"],
                coordinates_normalized=json.loads(r["coordinates_json"]),
                enabled=bool(r["enabled"]),
                configuration_version=int(r["configuration_version"]),
                loiter_threshold_seconds=float(r["loiter_threshold_seconds"]),
            )
            for r in rows
        ]

    def get_history(self, camera_id: str, zone_id: str) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT configuration_version, payload_json, created_at_utc
                FROM configuration_versions
                WHERE entity_type = 'CAMERA_ZONE' AND camera_id = ? AND entity_id = ?
                ORDER BY configuration_version ASC
                """,
                (camera_id, zone_id),
            ).fetchall()
        return [
            {
                "configuration_version": int(r["configuration_version"]),
                "payload": json.loads(r["payload_json"]),
                "created_at_utc": r["created_at_utc"],
            }
            for r in rows
        ]

    def delete(self, camera_id: str, zone_id: str) -> bool:
        with self.db.connect() as conn:
            cur = conn.execute(
                "DELETE FROM camera_zones WHERE camera_id = ? AND zone_id = ?",
                (camera_id, zone_id),
            )
        return cur.rowcount > 0


class IncidentRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def save(
        self,
        incident: IncidentAssessment,
        *,
        evidence_checksums: Optional[dict[str, str]] = None,
        created_at_utc: Optional[str] = None,
    ) -> None:
        for ref in incident.evidence_refs:
            _reject_inline_blob(ref)

        ts = created_at_utc or utc_now_iso()
        checksums = evidence_checksums or {}
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO incidents (
                    incident_id, camera_id, provider, assessment_status,
                    assessment_scope_json, not_assessed_json, incident_type, priority,
                    first_seen_media_time_seconds, last_seen_media_time_seconds,
                    track_ids_json, signal_ids_json, summary, uncertainties_json,
                    requires_human_review, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    incident.incident_id,
                    incident.camera_id,
                    incident.provider.value,
                    incident.assessment_status.value,
                    json.dumps(incident.assessment_scope),
                    json.dumps(incident.not_assessed),
                    incident.incident_type,
                    incident.priority,
                    incident.first_seen_media_time_seconds,
                    incident.last_seen_media_time_seconds,
                    json.dumps(incident.track_ids),
                    json.dumps(incident.signal_ids),
                    incident.summary,
                    json.dumps(incident.uncertainties),
                    1 if incident.requires_human_review else 0,
                    ts,
                ),
            )
            for ref in incident.evidence_refs:
                conn.execute(
                    """
                    INSERT INTO incident_evidence (incident_id, evidence_ref, sha256, created_at_utc)
                    VALUES (?, ?, ?, ?)
                    """,
                    (incident.incident_id, ref, checksums.get(ref), ts),
                )

    def get(self, incident_id: str) -> Optional[dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)
            ).fetchone()
            if row is None:
                return None
            ev_rows = conn.execute(
                "SELECT evidence_ref, sha256, created_at_utc FROM incident_evidence WHERE incident_id = ?",
                (incident_id,),
            ).fetchall()

        data = dict(row)
        data["assessment_scope"] = json.loads(data.pop("assessment_scope_json"))
        data["not_assessed"] = json.loads(data.pop("not_assessed_json"))
        data["track_ids"] = json.loads(data.pop("track_ids_json"))
        data["signal_ids"] = json.loads(data.pop("signal_ids_json"))
        data["uncertainties"] = json.loads(data.pop("uncertainties_json"))
        data["requires_human_review"] = bool(data["requires_human_review"])
        data["evidence"] = [dict(r) for r in ev_rows]
        return data


class RetentionCleaner:
    """Safely purges expired SQLite records and associated disk evidence files."""

    def __init__(self, db: Database, storage_dir: str | Path, retention_days: int = 7) -> None:
        self.db = db
        self.storage_root = Path(storage_dir).resolve()
        self.retention_days = max(0, int(retention_days))

    def _safe_unlink(self, rel_ref: str) -> bool:
        try:
            target = (self.storage_root / rel_ref).resolve()
            if not target.is_relative_to(self.storage_root):
                return False
            if target.exists() and target.is_file():
                target.unlink()
                return True
        except OSError:
            return False
        return False

    def cleanup(self) -> dict[str, int]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.retention_days)).isoformat()
        deleted_files = 0
        deleted_incidents = 0
        deleted_jobs = 0

        with self.db.connect() as conn:
            expired_ev = conn.execute(
                """
                SELECT ie.evidence_ref
                FROM incident_evidence ie
                JOIN incidents i ON i.incident_id = ie.incident_id
                WHERE i.created_at_utc < ?
                """,
                (cutoff,),
            ).fetchall()
            for row in expired_ev:
                if self._safe_unlink(row["evidence_ref"]):
                    deleted_files += 1

            cur_inc = conn.execute(
                "DELETE FROM incidents WHERE created_at_utc < ?", (cutoff,)
            )
            deleted_incidents = cur_inc.rowcount

            cur_jobs = conn.execute(
                "DELETE FROM analysis_jobs WHERE updated_at_utc < ? AND pipeline_state IN ('COMPLETED', 'FAILED', 'CANCELLED')",
                (cutoff,),
            )
            deleted_jobs = cur_jobs.rowcount

        return {
            "deleted_incidents": deleted_incidents,
            "deleted_jobs": deleted_jobs,
            "deleted_files": deleted_files,
        }
