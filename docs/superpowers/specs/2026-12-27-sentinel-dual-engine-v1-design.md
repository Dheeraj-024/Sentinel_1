# Sentinel Dual-Engine Architecture — V1 Design Document

**Date:** 2026-12-27  
**Status:** Draft — awaiting user approval (no code changes made)  
**Target Platform:** Apple Silicon Mac M4, 16 GB unified memory, macOS, Python 3.12  
**Scope:** Full v1.2 Local Pipeline V1 (Milestones 0–3) alongside Backend-Proxied Gemini API  

---

## 1. Intent and Why

Sentinel needs a credible, reproducible **dual-engine architecture** supporting two independently selectable AI providers:

1. **Gemini API** — cloud multimodal analysis for semantic incident reasoning and optional audio analysis.
2. **Local AI Pipeline** — offline computer-vision detection (`YOLO11n`), isolated per-job/per-session tracking (`trackers==2.7.1` `ByteTrackTracker`), deterministic camera-zone rules (intrusion & loitering), evidence capture, and honest scope-aware reporting.

The core motivation is to establish a **trustworthy, measurable V1 baseline** on an M4 Mac (16 GB RAM) without overstating what has or has not been assessed—never claiming a scene is "safe" or `BENIGN` merely because objects were detected, and never silently falling back between cloud and local providers.

---

## 2. Current Repository Baseline (Audit Summary)

From inspecting the workspace before drafting this design:

- **Engine selector & FastAPI baseline exist:** `src/App.tsx` already exposes an independent `Gemini` / `Local AI` selector and calls FastAPI (`backend/main.py`) via Vite's dev proxy.
- **Tracker state is currently shared:** `backend/local_pipeline.py` uses `model.track(..., tracker="bytetrack.yaml")` on one shared YOLO model instance rather than stateless detection + isolated per-job/per-session `ByteTrackTracker`.
- **Schema mismatch vs v1.2:** `backend/schemas.py` uses a flat `AnalysisResponse` (`status: success|empty|error`) without separating `pipeline_state` from `assessment_status`, or carrying `assessment_scope` and `not_assessed`.
- **Browser-side Gemini key exposure:** `src/App.tsx` still calls Gemini directly using `process.env.GEMINI_API_KEY` injected by `vite.config.ts`, even though `backend/gemini_client.py` exists server-side.
- **Not yet built:** Async file jobs, persistent live sessions, fair scheduler, normalized versioned camera zones, intrusion/loitering rules, evidence ring buffer, SQLite persistence, and real warm-up inference verification in `/api/v1/health`.
- **Licensing note:** `ultralytics` (`yolo11n.pt`) is installed (AGPL-3.0 / Enterprise).

---

## 3. Goals, Non-Goals, and Anti-Goals

### Goals (V1: Milestones 0–3)
- Keep **File** and **Live** operating modes completely independent of **Engine** selection (`GEMINI` vs `LOCAL`).
- Preserve existing browser camera streams, uploaded videos, incident history, and legacy result formats (`FileSecurityAnalysis` / `LiveSecurityAnalysis`).
- Route **all Gemini calls through FastAPI** and remove `GEMINI_API_KEY` from the Vite client bundle.
- Process uploaded images/videos through backend-owned validation, decoding, PTS-preferred sampling, and async jobs.
- Maintain persistent backend live sessions for browser cameras with isolated `trackers==2.7.1` `ByteTrackTracker` state and ordered timestamps.
- Implement normalized, versioned camera zones with deterministic **restricted-zone intrusion** and **loitering** rules.
- Capture bounded pre/post-event evidence frames on disk (outside the public web root) with checksums and SQLite metadata.
- Report truthful health states distinguishing installed dependencies, loaded weights, and `INFERENCE_VERIFIED` warm-up execution, plus actual device (`mps` vs `cpu`).
- Provide reproducible M4 performance and labelled-event benchmarks.

### Non-Goals (Deferred to Release 2+)
- Weapon detection, violence/action recognition, audio classification, and general video anomaly models.
- Ollama / Qwen local evidence summarization.
- RTSP camera ingestion and multi-host horizontal scaling.
- Face recognition, biometric matching, or cross-camera re-identification.
- Automatic dispatch of emergency services or autonomous consequential action.

### Anti-Goals (Failure even if code runs)
- Labeling a person/object as dangerous or `BENIGN` solely from detection output.
- Returning `NO_ALERT_TRIGGERED` when assessment scope is empty or required components failed.
- Silently falling back from Local to Gemini or vice versa.
- Exposing `GEMINI_API_KEY` in the frontend bundle.
- Loading multiple heavy vision-language models simultaneously on the 16 GB M4.
- Reporting fabricated accuracy metrics or claiming real-time throughput without measurements.

---

## 4. Locked User Decisions

| Decision | Choice | Notes |
|---|---|---|
| **V1 Scope** | **Full v1.2 V1 (Milestones 0–3)** | Canonical schemas, async file jobs, persistent live sessions, `trackers==2.7.1` isolation, zones/intrusion/loitering, evidence, SQLite. |
| **Gemini Routing** | **Backend-proxied via FastAPI** | Remove `GEMINI_API_KEY` from Vite bundle. Preserve legacy `FileSecurityAnalysis` / `LiveSecurityAnalysis` payloads inside the canonical outer response so existing UI cards & incident history stay intact. Live microphone audio (`audio/webm`) passes through FastAPI when enabled. |
| **Engine Switching (Live)** | **Keep camera stream open; prompt to swap session** | Flipping `Gemini` ↔ `Local AI` never stops the webcam preview, clears uploaded files, or drops past incidents. If Live monitoring is active, a confirmation dialog closes the current provider's backend session and starts a clean session for the new provider. |
| **Detector Licensing** | **Path A — Ultralytics under AGPL-3.0 (for now)** | Keep `yolo11n.pt` baseline; add AGPL-3.0 compliance notices and record model/code/weight licences in the model registry. |
| **Backend Architecture** | **Approach A — Single FastAPI process + in-process fair scheduler** | One `uvicorn` worker (`--workers 1`) + dedicated inference thread. |

---

## 5. Approaches Considered

| Approach | Summary | Trade-offs | Outcome |
|---|---|---|---|
| **A — Single FastAPI + In-Process Fair Scheduler** | One `uvicorn` process (`--workers 1`) with a background inference thread, priority queue (P0 control, P1 live round-robin w/ 1 pending frame, P3 file chunks), stateless YOLO11n + isolated per-session ByteTrack, SQLite (WAL), disk evidence. | Lowest RAM (~0.5–1 GB RSS on M4), zero external broker setup, deterministic ordering, clean cancellation. Single-machine only (fits V1). | **Selected** |
| **B — FastAPI + Separate Worker Process (Redis / Celery)** | Split HTTP API and inference via broker/IPC. | Stronger crash isolation if a decoder faults, but adds Redis setup, frame serialization overhead at 8 FPS, and higher RAM on 16 GB unified memory. | Rejected (overkill for V1) |
| **C — Synchronous Endpoints + Mutex** | Extend existing blocking `/api/v1/analyze/*` routes. | Smallest diff, but file jobs starve live cameras, no cancellation/progress, no fair scheduling, HTTP timeout risk. | Rejected (violates v1.2 V1) |

---

## 6. Architecture & Data Flow

```mermaid
flowchart TD
    UI["React + TS Frontend (Vite)"]
    UI -->|"Provider: GEMINI or LOCAL (independent of File/Live)"| API["FastAPI Backend (1 worker, localhost:8000)"]
    API -->|"P0: Control (health, close, cancel)"| CTRL["Session / Job Manager"]
    API -->|"File upload (multipart)"| STORE["Private Upload Store"]
    API -->|"Live frame (binary JPEG + seq + capture_time)"| SCHED["Bounded Fair Scheduler"]
    STORE --> DEC["Streaming Decoder & PTS Sampler"]
    DEC -->|"P3: Chunked file frames"| SCHED
    SCHED -->|"provider=LOCAL"| YOLO["Stateless YOLO11n (MPS w/ CPU fallback)"]
    YOLO --> TRK["Isolated ByteTrackTracker (trackers==2.7.1)"]
    TRK --> RULES["Camera Zones: Intrusion & Loitering"]
    RULES --> EVID["Bounded Ring Buffer -> Disk Evidence"]
    RULES --> FUSE["Deterministic Scope-Aware Fusion"]
    SCHED -->|"provider=GEMINI"| GEM["Server-Side Gemini Client (key in env)"]
    FUSE --> DB["SQLite (WAL): jobs, sessions, detections, signals, incidents, zones"]
    GEM --> DB
    DB --> UI
```

### Four Independent Concepts
1. **Provider:** `GEMINI` | `LOCAL`
2. **Input mode:** `FILE` | `IMAGE` | `LIVE`
3. **Pipeline state:** `QUEUED` | `PROCESSING` | `COMPLETED` | `FAILED` | `CANCELLED`
4. **Assessment state:** `NOT_ASSESSED` | `OBSERVATION` | `REVIEW_REQUIRED` | `HIGH_PRIORITY_REVIEW` | `NO_ALERT_TRIGGERED`

Every completed result carries explicit `assessment_scope`, `not_assessed`, `degraded_components`, and `assessment_reasons`. `BENIGN` is **not** a V1 Local assessment status.

---

## 7. Key Subsystem Design

### 7.1 Fair Bounded Scheduler & M4 Memory Policy
- **P0 — Control:** `/health`, session close, job cancellation bypass inference.
- **P1 — Live:** Fair round-robin across active live sessions; max **1 pending frame** per session (stale frames dropped, never queued into latency backlog).
- **P3 — File:** Uploaded file jobs execute in short chunks, yielding between chunks to eligible live work; weighted policy prevents continuous live traffic from permanently starving file jobs.
- **Capacity limits:** Return `429` / `503` when bounded queue limits are reached.
- **Memory discipline:** One `yolo11n.pt` loaded once and reused; no local LLM in V1; streaming decode (never hold full video in RAM); bounded frame ring buffers.

### 7.2 Time, Ordering & Sampling Contract
- **Uploaded media:** Prefer decoder PTS × stream time base (`media_time_seconds`, `frame_index`, `timestamp_method`). Fall back to `frame_index / nominal_fps` only when PTS is missing, flagged as estimated.
- **Live frames:** Browser sends `frame_sequence`, `capture_time_utc`, and optional `capture_monotonic_ns`. Backend records `received_at_utc` and `processed_at_utc`. Duplicate/out-of-order sequences are rejected or marked dropped—never sent backward into the tracker.
- **Initial sampling defaults (configurable):** 8 FPS file/live experiment baseline (compare 5/8/10 FPS), `imgsz=640`, max long edge `960 px`, detector candidate confidence floor `0.10` (tuned on validation set, not final test set).

### 7.3 Stateless Detector + Isolated Tracker (`trackers==2.7.1`)
- Run YOLO detection statelessly (`model.predict`), returning raw COCO observations (`person` + selected vehicle classes).
- Pin `trackers==2.7.1` (`ByteTrackTracker`). **Gate before adapter coding:** run a minimal smoke test verifying exact import path, constructor arguments, and `update(..., timestamp=...)` signature in the installed environment.
- Wrap behind `TrackerAdapter.update(detections, frame_timestamp_seconds) -> list[TrackedObservation]`.
- One tracker instance per file job and per live session; IDs are scoped to `job_id`/`session_id` only.

### 7.4 Camera Zones, Intrusion & Loitering
- Polygons stored normalized in `[0.0, 1.0]` with `zone_id`, `camera_id`, `zone_type`, `configuration_version`, `enabled`, `loiter_threshold_seconds`.
- Validate ≥3 unique points and non-zero area. Visual polygon preview over a representative frame before activation.
- **Intrusion:** Detect outside→inside footpoint crossing, emit one debounced signal with cooldown and zone version.
- **Loitering:** Accumulate elapsed source/capture time for confirmed tracks inside the zone with configurable missed-frame grace period; emit one candidate at threshold, close on exit/loss.
- **No zones configured:** Intrusion and loitering are explicitly marked `NOT_ASSESSED`, never `NO_ALERT_TRIGGERED`.

### 7.5 Evidence & SQLite Persistence
- SQLite (WAL mode) tables: `analysis_jobs`, `live_sessions` (metadata only), `frame_observations`, `detections`, `evidence_signals`, `incidents`, `incident_evidence`, `model_runs`, `camera_zones`, `configuration_versions`.
- Store original uploaded files and evidence frames on disk outside the public web root, referenced by server-generated IDs and SHA-256 checksums. No large base64 images in SQLite or standard API responses.
- Configurable retention cleanup for failed, cancelled, and expired jobs.

### 7.6 API Surface (`/api/v1`) & Backward Compatibility
- `GET /api/v1/health` — truthful component states (`NOT_INSTALLED`, `DEPENDENCIES_INSTALLED`, `WEIGHTS_MISSING`, `MODEL_LOADING`, `MODEL_LOADED`, `INFERENCE_VERIFIED`, `DEGRADED`, `FAILED`), `device_requested`, `device_actual`.
- `POST /api/v1/analysis/jobs` (`202 Accepted`), `GET /api/v1/analysis/jobs/{job_id}`, `GET /api/v1/analysis/jobs/{job_id}/result`, `DELETE /api/v1/analysis/jobs/{job_id}`.
- `POST /api/v1/live/sessions`, `POST /api/v1/live/sessions/{session_id}/frames`, `GET /api/v1/live/sessions/{session_id}`, `DELETE /api/v1/live/sessions/{session_id}`.
- `GET/POST/PUT/DELETE /api/v1/cameras/{camera_id}/zones[/{zone_id}]`.
- **Legacy compatibility:** Keep existing `/api/v1/analyze/file` and `/api/v1/analyze/live` temporarily (marked deprecated in OpenAPI) until frontend migration and integration tests pass. Include legacy Gemini `FileSecurityAnalysis` / `LiveSecurityAnalysis` fields inside `raw_provider_output` so existing UI cards and incident history require no destructive rewrite.

### 7.7 Security & Privacy
- Remove `process.env.GEMINI_API_KEY` from `vite.config.ts` and `src/App.tsx`.
- Bind FastAPI to `127.0.0.1` by default; restrict CORS to localhost dev origins.
- Validate uploads by content signature/decoder, size, duration, resolution, and codec; never use user filenames as filesystem paths; never expose raw filesystem paths in API responses.

---

## 8. Architectural Risks & Mitigations

| Risk | Mitigation |
|---|---|
| `trackers==2.7.1` API differs from docs | Mandatory minimal smoke test before writing `TrackerAdapter`. |
| M4 memory pressure / MPS operator fallback | Single inference worker, bounded ring buffers, warm-up MPS probe with explicit CPU fallback logged as `device_actual`. |
| File jobs starving live sessions (or vice versa) | Weighted fair scheduler yielding between file chunks; max 1 pending frame per live camera; track queue wait separately from inference time. |
| Variable frame rate / dropped live frames corrupting timers | PTS-preferred media time + capture timestamps; reject/drop out-of-order sequences; never pass backward timestamps to tracker. |
| Gemini live audio migration breaking existing UX | Multipart/optional audio clip passthrough on `/api/v1/live/sessions/{id}/frames` when `provider=GEMINI` and audio is enabled; mark Local audio explicitly `NOT_INSTALLED`. |
| Provider switch losing state | Keep `MediaStream`, uploaded files, and incidents untouched; prompt user before closing/recreating an active live session. |
| Overstated safety claims | Enforce schema invariant: `NO_ALERT_TRIGGERED` requires non-empty `assessment_scope` with all scoped components completed successfully. |

---

## 9. Milestones & Exit Criteria (Implementation Order)

1. **Milestone 0 — Audit, Canonical Schemas & Honest Health**
   - Canonical enums/schemas (`pipeline_state`, `assessment_status`, `assessment_scope`, `not_assessed`), matching TypeScript types, model registry with AGPL-3.0 notices, warm-up inference check in `/api/v1/health`, and `trackers==2.7.1` API smoke test.
2. **Milestone 1 — Backend-Owned File Jobs & Gemini Server Migration**
   - Private upload store, streaming PTS decoder & deterministic sampler, async job queue/status/result/cancel, server-side Gemini routing (remove key from Vite bundle), File Feed UI migration, YOLO11n vs YOLO26n M4 baseline comparison (keep YOLO11n unless YOLO26n wins on labelled M4 eval).
3. **Milestone 2 — Tracker Isolation, Live Sessions & Fair Scheduler**
   - `TrackingSession` + `TrackerAdapter` (`trackers==2.7.1`), live session CRUD & ordered JPEG/audio frame ingestion, fair P0/P1/P3 scheduler, stale-frame dropping, idle expiry, engine-switch confirmation UX in `src/App.tsx`.
4. **Milestone 3 — Camera Zones, Intrusion/Loitering, Evidence & SQLite**
   - Normalized versioned zone CRUD + UI polygon editor, intrusion & loitering rules with debounce/grace periods, bounded ring buffer & disk evidence writer, SQLite WAL persistence, retention cleanup, full M4 hardware smoke test & reproducible benchmark (`CONTROLLED` and `NATIVE` modes).

---

## 10. Builder Calls (Sensible Defaults for Review)

These details weren't asked separately and are proposed as defaults you can adjust while reviewing:

1. **SQLite library:** Standard library `sqlite3` with explicit lightweight schema migrations (no heavy ORM needed for V1).
2. **File upload limits:** Configurable via env (`max_upload_mb=100`, `max_duration_s=600`, allowed video/image MIME + decoder signature check).
3. **Live session idle expiry:** Default 5 minutes of inactivity automatically closes the session and releases tracker/ring-buffer memory.
4. **Live audio in Gemini mode:** Passed as an optional multipart field (`audio`) on the live frame endpoint; skipped/marked `NOT_INSTALLED` in Local mode.
5. **Evidence retention:** Default 7 days (configurable), with immediate cleanup on failed/cancelled jobs.
6. **File-vs-Live scheduler weighting:** Serve up to 3 consecutive P1 live frames before forcing 1 P3 file chunk when both queues are populated, preventing starvation in either direction.
7. **Benchmark modes:** Both `CONTROLLED` (same frame manifest for Local and Gemini) and `NATIVE` (each provider's intended input path) supported in `backend/benchmark.py`.
