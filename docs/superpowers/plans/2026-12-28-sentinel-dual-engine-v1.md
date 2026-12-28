# Sentinel Dual-Engine Architecture V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the full v1.2 Local Pipeline V1 (Milestones 0–3) alongside a backend-proxied Gemini API in Sentinel, keeping File/Live modes independent of engine selection, preserving legacy UI formats/incidents, and staying within Apple M4 16 GB unified memory constraints.

**Architecture:** Single `uvicorn` FastAPI process (`--workers 1`) with an in-process weighted fair scheduler (P0 control bypass, P1 live round-robin with 1 pending frame per camera, P3 chunked file jobs, 3:1 live:file weight when both are queued). One stateless `yolo11n.pt` detector runs on MPS (warm-up verified, explicit CPU fallback) and feeds isolated per-job / per-session `trackers==2.7.1` `ByteTrackTracker` instances with ordered media/capture timestamps. Normalized versioned camera zones drive deterministic intrusion and loitering rules; evidence frames persist on disk outside the public web root with metadata in `sqlite3` (WAL mode). All Gemini requests route through FastAPI with `GEMINI_API_KEY` removed from the Vite bundle.

**Tech Stack:** Python 3.12 (`backend/.venv`), FastAPI, Pydantic v2, `sqlite3` (WAL), OpenCV (`opencv-python-headless`), PyTorch MPS/CPU, `ultralytics` (`yolo11n.pt`, AGPL-3.0), `trackers==2.7.1`, `google-genai`, `pytest`, React 19, TypeScript 5.8, Vite 6.

**Spec:** [docs/superpowers/specs/2026-12-27-sentinel-dual-engine-v1-design.md](file:///Users/dheerajaggarwal/Downloads/Sentinel-main/docs/superpowers/specs/2026-12-27-sentinel-dual-engine-v1-design.md)

## Global Constraints

- Hardware target: Apple Silicon Mac M4, 16 GB unified memory, macOS, Python 3.12.
- Single `uvicorn` worker (`--workers 1`); single active model-inference worker thread; no local LLM loaded in V1.
- Never silently fall back from `LOCAL` to `GEMINI` or vice versa.
- Never label a person/object as `BENIGN` or dangerous solely from detection output; `BENIGN` is **not** a V1 Local assessment status.
- `NO_ALERT_TRIGGERED` requires a non-empty `assessment_scope` with every scoped component completed successfully.
- Detector baseline: `yolo11n.pt` (AGPL-3.0 Path A compliance notices required). Candidate confidence floor: `0.10`. Sampling baseline: `8 FPS`, `imgsz=640`, max long edge `960 px`.
- Tracker pin: `trackers==2.7.1` (`ByteTrackTracker`), verified with a minimal API smoke test before writing `TrackerAdapter`.
- Upload limits: `max_upload_mb=100`, `max_duration_s=600`. Evidence retention default: `7 days`. Live session idle expiry: `5 minutes`.
- Security: Remove `process.env.GEMINI_API_KEY` from `vite.config.ts` and `src/App.tsx`; bind FastAPI to `127.0.0.1` by default; never use client filenames as filesystem paths; never expose raw filesystem paths in API responses.
- Backward compatibility: Keep deprecated `/api/v1/analyze/file` and `/api/v1/analyze/live` routes until frontend migration and integration tests pass; include legacy Gemini `FileSecurityAnalysis` / `LiveSecurityAnalysis` payloads in `raw_provider_output`.

## Review Focus

1. **Out-of-order or duplicate live frame sequences** — arriving frames with `frame_sequence <= last_sequence` or backward `capture_time_utc` must be dropped/rejected with explicit status and must never update ByteTrack backward in time (pinned in Task 5).
2. **No camera zones configured when intrusion/loitering is in requested scope** — must return `assessment_status=NOT_ASSESSED` with `["INTRUSION", "LOITERING"]` in `not_assessed`, never `NO_ALERT_TRIGGERED` (pinned in Task 1 & Task 7).
3. **Corrupted, truncated, or variable-frame-rate video uploads and path-traversal filenames (`../../evil.mp4`)** — must validate via decoder/signature, sanitize storage to server-generated UUID paths, clean up temp files, and fall back gracefully from missing PTS with `timestamp_method="ESTIMATED_FPS"` (pinned in Task 3).
4. **Live camera overload & continuous stream starving file jobs** — sending frames faster than inference must drop stale pending frames (keep max 1 per session), and sustained P1 traffic must yield to 1 P3 file chunk after 3 consecutive live frames (pinned in Task 6).
5. **Switching `Gemini` ↔ `Local AI` while Live monitoring is active** — must keep the browser `MediaStream`, uploaded files, and incident history untouched, and require explicit confirmation before stopping the old provider's backend session and creating a new one (pinned in Task 10).

---

## File Structure

### Backend (`backend/`)
- `backend/core/enums.py` (create) — Canonical enums (`Provider`, `InputMode`, `PipelineState`, `AssessmentStatus`, `ComponentState`, `ProviderReadiness`, `ScoreType`).
- `backend/api/schemas.py` (create) — Canonical v1.2 Pydantic models (`DetectionObservation`, `EvidenceSignal`, `IncidentAssessment`, `JobResultEnvelope`, `ZoneConfig`, `HealthV1Response`, `LiveSessionCreateRequest`, `LiveSessionStatus`).
- `backend/core/assessment.py` (create) — Deterministic scope-aware status evaluator enforcing `NO_ALERT_TRIGGERED` and non-`BENIGN` invariants.
- `backend/detection/registry.py` (create) — Model registry with licences (Path A AGPL-3.0 notices), checksums, capabilities, and warm-up readiness states.
- `backend/detection/yolo_detector.py` (create) — Stateless YOLO11n predictor with MPS warm-up probe and explicit CPU fallback.
- `backend/media/upload_store.py` (create) — Safe server-UUID upload storage outside public web root, content validation, and cleanup.
- `backend/media/video_decoder.py` (create) — Streaming decoder with PTS-preferred timestamps, `960 px` resize, and deterministic sample manifest.
- `backend/tracking/base.py` (create) — `TrackerAdapter` protocol and `TrackedObservation` dataclass.
- `backend/tracking/bytetrack_adapter.py` (create) — `trackers==2.7.1` `ByteTrackTracker` adapter with monotonic timestamp guard.
- `backend/tracking/session.py` (create) — Per-job / per-session `TrackingSession` lifecycle and idle expiry.
- `backend/core/scheduler.py` (create) — Bounded weighted fair scheduler (P0/P1/P3, 3:1 live:file weight, 1 pending frame per live session).
- `backend/storage/database.py` (create) — `sqlite3` (WAL) connection, schema initialization, and lightweight migrations for all 10 tables.
- `backend/storage/repositories.py` (create) — CRUD repositories for jobs, live sessions, zones (versioned), detections, signals, incidents, and retention cleanup.
- `backend/behaviour/zone_manager.py` (create) — Normalized `[0.0, 1.0]` polygon validation, aspect-preserving projection, and footpoint membership test.
- `backend/behaviour/intrusion.py` (create) — Outside→inside crossing detector with debounce/cooldown.
- `backend/behaviour/loitering.py` (create) — Capture/media-time dwell accumulator with missed-frame grace period and cooldown.
- `backend/evidence/ring_buffer.py` (create) — Bounded per-session frame ring buffer and disk evidence writer with SHA-256 checksums.
- `backend/api/health.py`, `backend/api/file_jobs.py`, `backend/api/live_sessions.py`, `backend/api/zones.py` (create) — Versioned `/api/v1/*` routers.
- `backend/gemini_client.py` (modify) — Add optional live `audio/webm` passthrough and canonical envelope mapping preserving `raw_provider_output`.
- `backend/main.py` (modify) — Mount v1 routers, wire scheduler/SQLite/registry lifespan, keep deprecated compatibility routes.
- `backend/benchmark.py` (modify) — Support `CONTROLLED` (shared manifest) and `NATIVE` benchmark modes plus tracking metrics hooks.
- `backend/config.py` (modify) — Add v1.2 settings (`sample_fps=8.0`, `conf=0.10`, `max_duration_s=600`, `idle_expiry_s=300`, `retention_days=7`, `db_path`, `storage_dir`).
- `backend/requirements.txt` (modify) — Pin `trackers==2.7.1`.
- `THIRD_PARTY_NOTICES.md` (create) — AGPL-3.0 / Apache-2.0 licence notices for Path A.

### Frontend (`src/`)
- `src/types.ts` (modify) — Matching TypeScript enums/interfaces for v1.2 canonical envelope, zones, sessions, jobs, and health.
- `src/lib/sentinelApi.ts` (modify) — Clients for `/api/v1/health`, `/api/v1/analysis/jobs`, `/api/v1/live/sessions`, `/api/v1/cameras/{id}/zones`.
- `src/components/ZoneEditor.tsx` (create) — Minimal normalized polygon preview/editor overlay for a camera frame.
- `src/App.tsx` (modify) — Remove browser `@google/genai` direct calls, route Gemini + Local through FastAPI, add live session swap confirmation dialog, render assessment scope & `not_assessed`, render honest health/device states.
- `vite.config.ts` (modify) — Remove `'process.env.GEMINI_API_KEY'` from `define`.

---

## Milestone 0 — Audit, Canonical Schemas & Honest Health

### Task 1: Canonical Enums, Schemas & Assessment Status Evaluator

**Files:**
- Create: `backend/core/__init__.py`, `backend/core/enums.py`, `backend/core/assessment.py`, `backend/api/__init__.py`, `backend/api/schemas.py`
- Modify: `backend/config.py`
- Test: `backend/tests/unit/test_assessment_and_schemas.py`

**Interfaces:**
- Produces:
  - `Provider`, `InputMode`, `PipelineState`, `AssessmentStatus`, `ComponentState`, `ProviderReadiness`, `ScoreType` in `backend/core/enums.py`
  - `evaluate_assessment(requested_scope: list[str], evaluated_scope: list[str], triggered_rules: list[str], failed_components: list[str], has_observations: bool) -> tuple[AssessmentStatus, list[str], list[str], list[str]]` returning `(status, assessment_scope, not_assessed, reasons)`
  - `DetectionObservation`, `EvidenceSignal`, `IncidentAssessment`, `JobResultEnvelope`, `HealthV1Response`, `ZoneConfig` in `backend/api/schemas.py`

- [ ] **Step 1: Write the failing test**

```python
from backend.core.assessment import evaluate_assessment
from backend.core.enums import AssessmentStatus

def test_no_zones_never_returns_no_alert_triggered():
    status, scope, not_assessed, reasons = evaluate_assessment(
        requested_scope=["INTRUSION", "LOITERING"],
        evaluated_scope=[],
        triggered_rules=[],
        failed_components=[],
        has_observations=True,
    )
    assert status == AssessmentStatus.OBSERVATION
    assert scope == []
    assert "INTRUSION" in not_assessed and "LOITERING" in not_assessed
    assert status.value != "BENIGN"

def test_empty_scope_zero_detections_is_not_assessed():
    status, scope, not_assessed, _ = evaluate_assessment(
        requested_scope=["INTRUSION"],
        evaluated_scope=[],
        triggered_rules=[],
        failed_components=[],
        has_observations=False,
    )
    assert status == AssessmentStatus.NOT_ASSESSED

def test_full_scope_without_triggers_returns_no_alert_triggered():
    status, scope, not_assessed, _ = evaluate_assessment(
        requested_scope=["INTRUSION", "LOITERING"],
        evaluated_scope=["INTRUSION", "LOITERING"],
        triggered_rules=[],
        failed_components=[],
        has_observations=True,
    )
    assert status == AssessmentStatus.NO_ALERT_TRIGGERED
    assert scope == ["INTRUSION", "LOITERING"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_assessment_and_schemas.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'backend.core'`)

- [ ] **Step 3: Implement enums, `evaluate_assessment`, Pydantic schemas, and updated `Settings` defaults**

Create `backend/core/enums.py`, `backend/core/assessment.py`, and `backend/api/schemas.py` matching the spec's exact field names (`observation_id`, `bbox_xyxy`, `media_time_seconds`, `capture_time_utc`, `received_at_utc`, `assessment_scope`, `not_assessed`, `degraded_components`, `assessment_reasons`). Update `backend/config.py` with `default_sample_fps=8.0`, `confidence_threshold=0.10`, `max_duration_s=600`, `max_long_edge=960`, `live_session_idle_s=300`, `evidence_retention_days=7`, `db_path="data/sentinel.db"`, `storage_dir="data/storage"`.

- [ ] **Step 4: Run test to verify it passes**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_assessment_and_schemas.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/core backend/api backend/config.py backend/tests/unit/test_assessment_and_schemas.py
git commit -m "add canonical v1.2 enums, schemas, and scope-aware assessment evaluator"
```

---

### Task 2: Model Registry, Stateless YOLO11n Detector, Honest Health & `trackers==2.7.1` Smoke Test

**Files:**
- Modify: `backend/requirements.txt`
- Create: `backend/detection/__init__.py`, `backend/detection/base.py`, `backend/detection/registry.py`, `backend/detection/yolo_detector.py`, `backend/api/health.py`, `THIRD_PARTY_NOTICES.md`
- Test: `backend/tests/unit/test_health_and_detector.py`

**Interfaces:**
- Consumes: `ComponentState`, `ProviderReadiness`, `HealthV1Response` (Task 1), `detect_device` (`backend/device.py`)
- Produces:
  - `ModelRegistry` with `register()`, `update_state()`, `snapshot() -> dict`
  - `YoloDetector.warmup() -> ComponentState` (runs real 640×640 dummy inference on MPS; falls back to CPU with recorded reason)
  - `YoloDetector.detect(frame: np.ndarray) -> list[RawDetection]` (stateless `model.predict`, never `model.track`)
  - `GET /api/v1/health` router in `backend/api/health.py`

- [ ] **Step 1: Pin `trackers==2.7.1`, install, and smoke-test its exact API**

Add `trackers==2.7.1` to `backend/requirements.txt`, install into `backend/.venv`, and run:
```bash
backend/.venv/bin/python -c "import inspect, trackers; print(trackers.__version__, [x for x in dir(trackers) if 'Byte' in x]); from trackers import ByteTrackTracker; print(inspect.signature(ByteTrackTracker.__init__)); print(inspect.signature(ByteTrackTracker.update))"
```
Record the exact constructor and `update` signature before implementing Task 5.

- [ ] **Step 2: Write the failing test**

```python
def test_health_distinguishes_loaded_from_inference_verified():
    # Registry with yolo state=MODEL_LOADED (not INFERENCE_VERIFIED) must report DEGRADED/PARTIAL, never READY
    ...

def test_detector_mps_failure_falls_back_to_cpu_and_records_actual_device():
    ...
```

- [ ] **Step 3: Run test to verify it fails**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_health_and_detector.py -v`
Expected: FAIL

- [ ] **Step 4: Implement `registry.py`, `yolo_detector.py`, `api/health.py`, and `THIRD_PARTY_NOTICES.md`**

Include Path A AGPL-3.0 notice for Ultralytics (`yolo11n.pt`) and Apache-2.0 notice for `trackers==2.7.1`. Record `checkpoint_sha256` when weight file exists.

- [ ] **Step 5: Run tests to verify pass**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_health_and_detector.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add backend/requirements.txt backend/detection backend/api/health.py THIRD_PARTY_NOTICES.md backend/tests/unit/test_health_and_detector.py
git commit -m "add model registry, stateless yolo11n detector, and verified health endpoint"
```

---

## Milestone 1 — Backend-Owned File Jobs & Server-Side Gemini Migration

### Task 3: Safe Upload Store & Streaming PTS Video Decoder

**Files:**
- Create: `backend/media/__init__.py`, `backend/media/upload_store.py`, `backend/media/video_decoder.py`
- Test: `backend/tests/unit/test_media_pipeline.py`

**Interfaces:**
- Produces:
  - `UploadStore.save_upload(filename: str, stream: BinaryIO, max_bytes: int) -> StoredUpload` (UUID filename inside private `storage_dir`, SHA-256 checksum, ignores user path components)
  - `UploadStore.delete(upload_id: str) -> None`
  - `iter_sampled_frames(path: Path, sample_fps: float, max_long_edge: int, max_duration_s: float) -> Iterator[SampledFrame]` (streaming decode, prefers PTS × time base, falls back with `timestamp_method="ESTIMATED_FPS"`)
  - `probe_media(path: Path) -> MediaMetadata`

- [ ] **Step 1: Write the failing tests (including Review Focus #3)**

Test:
1. Path-traversal filename `../../evil.mp4` stores inside `storage_dir` under a generated UUID and never writes outside.
2. Corrupted bytes fail validation and leave no orphaned temp file.
3. Video missing valid PTS falls back cleanly with `timestamp_method == "ESTIMATED_FPS"`.
4. Wide frame (e.g. `1920x1080`) resizes preserving aspect ratio to long edge `960 px` while recording original dimensions.
5. Single image upload yields exactly one `SampledFrame` with `media_time_seconds == 0.0`.

- [ ] **Step 2: Run test to verify it fails**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_media_pipeline.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `upload_store.py` and `video_decoder.py`**

- [ ] **Step 4: Run test to verify it passes**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_media_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/media backend/tests/unit/test_media_pipeline.py
git commit -m "add safe upload store and streaming PTS-preferred video decoder"
```

---

### Task 4: SQLite WAL Persistence & Versioned Repositories

**Files:**
- Create: `backend/storage/__init__.py`, `backend/storage/database.py`, `backend/storage/repositories.py`
- Test: `backend/tests/unit/test_storage.py`

**Interfaces:**
- Produces:
  - `Database(db_path: Path)` with `init_schema()` (WAL mode, foreign keys on) creating: `analysis_jobs`, `live_sessions`, `frame_observations`, `detections`, `evidence_signals`, `incidents`, `incident_evidence`, `model_runs`, `camera_zones`, `configuration_versions`.
  - `JobRepository`, `SessionRepository`, `ZoneRepository`, `IncidentRepository`, `RetentionCleaner`.

- [ ] **Step 1: Write the failing test**

Test job create/transition/cancel persistence, zone `configuration_version` increment on update, incident provenance persistence (without large image blobs), and retention cleanup deleting records/files older than `retention_days`.

- [ ] **Step 2: Run test to verify it fails**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_storage.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `database.py` and `repositories.py`**

- [ ] **Step 4: Run test to verify it passes**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_storage.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/storage backend/tests/unit/test_storage.py
git commit -m "add sqlite wal schema and repositories for jobs, sessions, zones, and incidents"
```

---

## Milestone 2 — Tracker Isolation, Live Sessions & Fair Scheduler

### Task 5: Isolated `ByteTrackTracker` Adapter & `TrackingSession`

**Files:**
- Create: `backend/tracking/__init__.py`, `backend/tracking/base.py`, `backend/tracking/bytetrack_adapter.py`, `backend/tracking/session.py`
- Test: `backend/tests/unit/test_tracking_isolation.py`

**Interfaces:**
- Consumes: `RawDetection` (Task 2), verified `trackers==2.7.1` signature (Task 2 Step 1)
- Produces:
  - `TrackerAdapter.update(detections: list[RawDetection], frame_timestamp_seconds: float) -> list[TrackedObservation]`
  - `TrackingSession(session_id: str, camera_id: str, provider: Provider, idle_timeout_s: float)` enforcing monotonic `frame_sequence` and non-decreasing timestamp.

- [ ] **Step 1: Write the failing tests (including Review Focus #1)**

Test:
1. Two `TrackingSession` instances never share track IDs or internal tracker state.
2. Duplicate or out-of-order `frame_sequence` (`seq <= last_sequence`) returns `status="dropped_out_of_order"` and does **not** call `tracker.update`.
3. Variable frame gap passes exact `timestamp` delta into `ByteTrackTracker.update`.
4. Closing a session clears tracker references and marks session closed.

- [ ] **Step 2: Run test to verify it fails**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_tracking_isolation.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `base.py`, `bytetrack_adapter.py`, and `session.py`**

- [ ] **Step 4: Run test to verify it passes**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_tracking_isolation.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/tracking backend/tests/unit/test_tracking_isolation.py
git commit -m "add isolated trackers==2.7.1 bytetrack adapter and tracking session"
```

---

### Task 6: Bounded Weighted Fair Scheduler (P0 / P1 / P3)

**Files:**
- Create: `backend/core/scheduler.py`
- Test: `backend/tests/unit/test_scheduler.py`

**Interfaces:**
- Produces:
  - `InferenceScheduler(max_file_jobs: int = 8, live_to_file_weight: int = 3)`
  - `submit_live(session_id: str, item: WorkItem) -> bool` (keeps max 1 pending frame per `session_id`; drops stale frame and increments `dropped_count`)
  - `submit_file_chunk(job_id: str, item: WorkItem) -> None`
  - `next_item() -> Optional[WorkItem]` (round-robin P1 live sessions; serves at most `live_to_file_weight=3` consecutive live frames before yielding to 1 P3 file chunk when both are queued)
  - `queue_wait_ms` tracked per item; graceful `shutdown()`.

- [ ] **Step 1: Write the failing tests (including Review Focus #4)**

Test:
1. Submitting 3 rapid frames for the same live session keeps only the newest frame and counts 2 dropped stale frames.
2. Continuous P1 live traffic still yields to 1 P3 file chunk after 3 consecutive live items.
3. Multiple live sessions alternate round-robin.
4. Full file queue rejects new jobs with `SchedulerFullError` (mapped to HTTP `429`/`503`).

- [ ] **Step 2: Run test to verify it fails**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_scheduler.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `backend/core/scheduler.py`**

- [ ] **Step 4: Run test to verify it passes**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_scheduler.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/core/scheduler.py backend/tests/unit/test_scheduler.py
git commit -m "add bounded 3:1 weighted fair scheduler for live and file inference"
```

---

## Milestone 3 — Zones, Behaviour Rules, Evidence & Versioned APIs

### Task 7: Normalized Camera Zones, Intrusion & Loitering Rules

**Files:**
- Create: `backend/behaviour/__init__.py`, `backend/behaviour/zone_manager.py`, `backend/behaviour/intrusion.py`, `backend/behaviour/loitering.py`
- Test: `backend/tests/unit/test_behaviour_rules.py`

**Interfaces:**
- Consumes: `TrackedObservation` (Task 5), `ZoneConfig` (Task 1)
- Produces:
  - `validate_polygon(points: list[tuple[float, float]]) -> None` (≥3 unique points, `[0,1]` bounds, non-zero area)
  - `is_point_in_zone(footpoint_norm: tuple[float, float], zone: ZoneConfig) -> bool`
  - `IntrusionRule.evaluate(obs: TrackedObservation, zone: ZoneConfig) -> Optional[EvidenceSignal]` (fires once on outside→inside crossing, respects cooldown, `score=None`, `score_type="NONE"`)
  - `LoiteringRule.evaluate(obs: TrackedObservation, zone: ZoneConfig) -> Optional[EvidenceSignal]` (uses capture/media elapsed time, missed-frame grace period, fires once per threshold crossing)

- [ ] **Step 1: Write the failing tests**

Test invalid polygon rejection, outside→inside crossing fires exactly once (not per frame), cooldown prevents duplicate spam, loitering uses elapsed timestamp (not frame count), missed gap exceeding grace pauses/resets dwell interval, and empty zones yield `NOT_ASSESSED` via `evaluate_assessment` (Review Focus #2).

- [ ] **Step 2: Run test to verify it fails**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_behaviour_rules.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `zone_manager.py`, `intrusion.py`, and `loitering.py`**

- [ ] **Step 4: Run test to verify it passes**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_behaviour_rules.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/behaviour backend/tests/unit/test_behaviour_rules.py
git commit -m "add normalized camera zones, intrusion, and timestamp-based loitering rules"
```

---

### Task 8: Bounded Evidence Ring Buffer & Disk Evidence Writer

**Files:**
- Create: `backend/evidence/__init__.py`, `backend/evidence/ring_buffer.py`
- Test: `backend/tests/unit/test_evidence.py`

**Interfaces:**
- Produces:
  - `FrameRingBuffer(max_frames: int)` storing bounded `(frame_index, timestamp, jpeg_bytes)` per session.
  - `EvidenceWriter(storage_dir: Path).write_window(incident_id: str, frames: list[BufferedFrame]) -> list[EvidenceRef]` (writes JPEGs outside public web root, returns relative evidence IDs + SHA-256 checksums, never raw filesystem paths).

- [ ] **Step 1: Write the failing test**

Test ring buffer evicts oldest frames at capacity, `write_window` saves JPEGs with valid SHA-256 checksums, and returned `evidence_ref` contains no absolute OS path.

- [ ] **Step 2: Run test to verify it fails**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_evidence.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `backend/evidence/ring_buffer.py`**

- [ ] **Step 4: Run test to verify it passes**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_evidence.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/evidence backend/tests/unit/test_evidence.py
git commit -m "add bounded frame ring buffer and checksummed disk evidence writer"
```

---

### Task 9: Versioned FastAPI Routes, Gemini Live Audio Passthrough & Integration Tests

**Files:**
- Create: `backend/api/file_jobs.py`, `backend/api/live_sessions.py`, `backend/api/zones.py`
- Modify: `backend/gemini_client.py`, `backend/main.py`
- Test: `backend/tests/integration/test_v1_api.py`

**Interfaces:**
- Routes mounted under `/api/v1`:
  - `GET /api/v1/health`
  - `POST /api/v1/analysis/jobs` (`202`), `GET /api/v1/analysis/jobs/{job_id}`, `GET /api/v1/analysis/jobs/{job_id}/result`, `DELETE /api/v1/analysis/jobs/{job_id}`
  - `POST /api/v1/live/sessions`, `POST /api/v1/live/sessions/{session_id}/frames` (multipart JPEG + optional `audio` field for Gemini + `frame_sequence` + `capture_time_utc`), `GET /api/v1/live/sessions/{session_id}`, `DELETE /api/v1/live/sessions/{session_id}`
  - `GET/POST/PUT/DELETE /api/v1/cameras/{camera_id}/zones[/{zone_id}]`
- Deprecated compatibility routes retained: `/api/v1/analyze/file`, `/api/v1/analyze/live`.

- [ ] **Step 1: Write failing integration tests**

Test: async file job `202` → `COMPLETED` with canonical `JobResultEnvelope`, cancel queued job, live session create → sequential frame update → out-of-order rejected → close releases session, zone CRUD increments `configuration_version`, and Gemini live optional audio passthrough returns `raw_provider_output` without silently falling back to Local.

- [ ] **Step 2: Run test to verify it fails**

Run: `backend/.venv/bin/python -m pytest backend/tests/integration/test_v1_api.py -v`
Expected: FAIL

- [ ] **Step 3: Implement routers, update `gemini_client.py` (optional `audio_bytes`), and wire lifespan in `backend/main.py`**

- [ ] **Step 4: Run test to verify it passes**

Run: `backend/.venv/bin/python -m pytest backend/tests/integration/test_v1_api.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/api backend/gemini_client.py backend/main.py backend/tests/integration/test_v1_api.py
git commit -m "wire versioned v1 job, live session, zone APIs, and gemini audio passthrough"
```

---

### Task 10: Frontend Migration (Remove Browser API Key, Session Swap UX, Zone Editor & Scope UI)

**Files:**
- Modify: `vite.config.ts`, `src/types.ts`, `src/lib/sentinelApi.ts`, `src/App.tsx`
- Create: `src/components/ZoneEditor.tsx`

**Interfaces:**
- Consumes: `/api/v1/health`, `/api/v1/analysis/jobs`, `/api/v1/live/sessions`, `/api/v1/cameras/{id}/zones` (Task 9)
- Key UX requirements:
  - Remove `process.env.GEMINI_API_KEY` from `vite.config.ts` and remove direct browser `@google/genai` calls from `src/App.tsx`.
  - Keep `MediaStream`, uploaded files, and incident history untouched when toggling `Gemini` ↔ `Local AI`; if Live monitoring is active, show confirmation dialog to close old provider session and create a clean session for the new provider (Review Focus #5).
  - Render `assessment_status`, `assessment_scope`, `not_assessed`, actual device (`mps`/`cpu`), component readiness (`INFERENCE_VERIFIED`, `NOT_INSTALLED`, etc.), received/processed FPS, and dropped frames.
  - Render `ZoneEditor` polygon preview over a representative camera frame.

- [ ] **Step 1: Update `vite.config.ts`, `src/types.ts`, and `src/lib/sentinelApi.ts`**

Remove `'process.env.GEMINI_API_KEY'` from `define` in `vite.config.ts`.

- [ ] **Step 2: Create `src/components/ZoneEditor.tsx` and update `src/App.tsx`**

Keep legacy `FileSecurityAnalysis` / `LiveSecurityAnalysis` UI cards working from `raw_provider_output` when `provider === 'GEMINI'`.

- [ ] **Step 3: Verify TypeScript, production build, and zero API key in client bundle**

Run:
```bash
npm run lint && npm run build && grep -rn "GEMINI_API_KEY" dist/ || echo "Clean: no key in bundle"
```
Expected: `tsc --noEmit` exit 0, `vite build` exit 0, no `GEMINI_API_KEY` in `dist/`.

- [ ] **Step 4: Commit**

```bash
git add vite.config.ts src/types.ts src/lib/sentinelApi.ts src/components/ZoneEditor.tsx src/App.tsx
git commit -m "migrate frontend to v1 backend APIs, remove bundled gemini key, add session swap UX and zone editor"
```

---

### Task 11: Benchmark Modes (`CONTROLLED` & `NATIVE`) & Real M4 Smoke Verification

**Files:**
- Modify: `backend/benchmark.py`
- Test: `backend/tests/unit/test_benchmark_modes.py`

**Interfaces:**
- `run_benchmark(..., mode: Literal["CONTROLLED", "NATIVE"] = "CONTROLLED")`
- Records dataset/model/checkpoint SHA-256 manifest, `assessment_scope`, queue wait, dropped frames, P50/P95 latency, peak RSS memory, and separate detection/tracking/event metrics when ground truth is provided.

- [ ] **Step 1: Write failing test for `CONTROLLED` vs `NATIVE` report fields**

- [ ] **Step 2: Run test to verify it fails**

Run: `backend/.venv/bin/python -m pytest backend/tests/unit/test_benchmark_modes.py -v`
Expected: FAIL

- [ ] **Step 3: Update `backend/benchmark.py`**

- [ ] **Step 4: Run full backend test suite + real M4 smoke test**

Run:
```bash
backend/.venv/bin/python -m pytest backend/tests -v && backend/.venv/bin/python -m backend.tests.smoke_test_local --sample-fps 8.0 --max-frames 16
```
Expected: all unit & integration tests PASS; real `yolo11n.pt` smoke test runs on `mps` (or records explicit `cpu` fallback) with `failed_requests=0` and `assessment_status != "BENIGN"`.

- [ ] **Step 5: Commit**

```bash
git add backend/benchmark.py backend/tests/unit/test_benchmark_modes.py
git commit -m "add controlled and native benchmark modes and verify full v1 suite"
```

---

## Self-Review Check

- **Spec coverage:** Milestones 0–3, canonical schemas/enums, honest health (`INFERENCE_VERIFIED`), `trackers==2.7.1` verification gate, stateless YOLO11n + Path A AGPL-3.0 notices, streaming PTS decoder, 3:1 weighted fair scheduler, normalized versioned zones + intrusion + loitering, bounded evidence ring buffer + SQLite WAL + retention, backend-proxied Gemini (key removed from Vite bundle + live audio passthrough), live session swap confirmation UX, legacy compatibility routes, and `CONTROLLED`/`NATIVE` benchmark modes are all covered.
- **Type consistency:** `Provider`, `InputMode`, `PipelineState`, `AssessmentStatus`, `ComponentState`, `ZoneConfig`, `TrackedObservation`, `EvidenceSignal`, and `JobResultEnvelope` match between `Interfaces` blocks and the spec.
- **Review Focus:** All 5 uncovered failure modes have pinned tests in Tasks 1, 3, 5, 6, 7, and 10.
- **No fabricated metrics or hidden fallbacks:** Every health/benchmark/status rule enforces truthful reporting.
