"""Runtime configuration for Sentinel backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # Local YOLO + ByteTrack settings
    local_model_name: str = os.getenv("SENTINEL_LOCAL_MODEL", "yolo11n.pt")
    preferred_device: str = os.getenv("SENTINEL_DEVICE", "auto")  # auto | mps | cpu
    confidence_threshold: float = float(os.getenv("SENTINEL_CONF_THRESHOLD", "0.10"))
    iou_threshold: float = float(os.getenv("SENTINEL_IOU_THRESHOLD", "0.45"))
    tracker_config: str = os.getenv("SENTINEL_TRACKER", "bytetrack.yaml")
    default_sample_fps: float = float(os.getenv("SENTINEL_SAMPLE_FPS", "8.0"))
    max_file_frames: int = int(os.getenv("SENTINEL_MAX_FILE_FRAMES", "120"))
    max_upload_mb: int = int(os.getenv("SENTINEL_MAX_UPLOAD_MB", "100"))
    max_duration_s: int = int(os.getenv("SENTINEL_MAX_DURATION_S", "600"))
    max_long_edge: int = int(os.getenv("SENTINEL_MAX_LONG_EDGE", "960"))
    image_size: int = int(os.getenv("SENTINEL_IMGSZ", "640"))

    # Session, retention, and storage settings (v1.2)
    live_session_idle_s: int = int(os.getenv("SENTINEL_LIVE_IDLE_S", "300"))
    evidence_retention_days: int = int(os.getenv("SENTINEL_RETENTION_DAYS", "7"))
    db_path: str = os.getenv("SENTINEL_DB_PATH", "data/sentinel.db")
    storage_dir: str = os.getenv("SENTINEL_STORAGE_DIR", "data/storage")

    # Gemini settings (kept strictly server-side)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("SENTINEL_GEMINI_MODEL", "gemini-2.5-flash")

    # Optional Ollama status probe
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "")

    # CORS origins for local dev
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "SENTINEL_CORS_ORIGINS",
            "http://localhost:3000,http://localhost:3001,http://127.0.0.1:3000,http://127.0.0.1:3001",
        ).split(",")
        if origin.strip()
    )


def get_settings() -> Settings:
    return Settings()
