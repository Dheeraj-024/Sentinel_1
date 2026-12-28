"""FastAPI backend server for Sentinel AI (Local YOLO11n+ByteTrack & Gemini API)."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings, get_settings
from .gemini_client import GeminiClient
from .local_pipeline import (
    InferenceBusyError,
    InvalidVideoError,
    LocalInferencePipeline,
    ModelLoadError,
)
from .ollama_client import check_ollama_status
from .schemas import AnalysisResponse, HealthResponse

logging.basicConfig(
    level=os.getenv("SENTINEL_LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("sentinel.api")


def create_app(
    settings: Optional[Settings] = None,
    local_pipeline: Optional[LocalInferencePipeline] = None,
    gemini_client: Optional[GeminiClient] = None,
) -> FastAPI:
    cfg = settings or get_settings()
    local = local_pipeline or LocalInferencePipeline(cfg)
    gemini = gemini_client or GeminiClient(cfg)

    app = FastAPI(
        title="Sentinel AI Backend",
        version="0.1.0",
        description="Unified CCTV analysis API supporting Local (YOLO11n + ByteTrack) and Gemini API.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.local_pipeline = local
    app.state.gemini_client = gemini

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        local_status = local.get_status()
        gemini_status = gemini.get_status()
        ollama_status = check_ollama_status(cfg.ollama_base_url, cfg.ollama_model)

        if local_status.available and gemini_status.available:
            overall: Literal["healthy", "degraded", "error"] = "healthy"
        elif local_status.available or gemini_status.available:
            overall = "degraded"
        else:
            overall = "error"

        return HealthResponse(
            status=overall,
            local=local_status,
            gemini=gemini_status,
            ollama=ollama_status,
            busy=local.is_busy,
        )

    @app.get("/api/v1/providers")
    def providers() -> dict:
        return {
            "local": local.get_status().model_dump(),
            "gemini": gemini.get_status().model_dump(),
            "ollama": check_ollama_status(cfg.ollama_base_url, cfg.ollama_model).model_dump(),
        }

    @app.post("/api/v1/analyze/file", response_model=AnalysisResponse)
    async def analyze_file(
        file: UploadFile = File(...),
        provider: Literal["local", "gemini"] = Form("local"),
        camera_id: str = Form("UNKNOWN"),
        sample_fps: Optional[float] = Form(None),
        max_frames: Optional[int] = Form(None),
    ) -> AnalysisResponse:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing uploaded filename.")

        max_bytes = cfg.max_upload_mb * 1024 * 1024
        suffix = Path(file.filename).suffix or ".mp4"
        tmp_path: Optional[Path] = None

        try:
            content = await file.read()
            if not content:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            if len(content) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds max upload size of {cfg.max_upload_mb} MB.",
                )

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(content)
                tmp_path = Path(tmp.name)

            if provider == "local":
                return local.analyze_video_file(
                    tmp_path,
                    sample_fps=sample_fps,
                    max_frames=max_frames,
                )

            res = gemini.analyze_video_file(
                tmp_path,
                camera_id=camera_id,
                sample_fps=sample_fps or 1.0,
                max_frames=max_frames or 12,
            )
            return res

        except InvalidVideoError as exc:
            logger.warning("Invalid video upload '%s': %s", file.filename, exc)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InferenceBusyError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ModelLoadError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    @app.post("/api/v1/analyze/live", response_model=AnalysisResponse)
    async def analyze_live(
        frame: UploadFile = File(...),
        provider: Literal["local", "gemini"] = Form("local"),
        timestamp: float = Form(0.0),
    ) -> AnalysisResponse:
        try:
            frame_bytes = await frame.read()
            if not frame_bytes:
                raise HTTPException(status_code=400, detail="Empty frame payload.")

            if provider == "local":
                return local.analyze_frame_bytes(frame_bytes, timestamp=timestamp)
            return gemini.analyze_frame_bytes(frame_bytes, timestamp=timestamp)

        except InvalidVideoError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InferenceBusyError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ModelLoadError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


app = create_app()
