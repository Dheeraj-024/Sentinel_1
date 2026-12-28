"""Local inference pipeline: Video/Frame -> YOLO11n -> ByteTrack -> Structured Detections."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import psutil

from .config import Settings
from .device import DeviceInfo, detect_device
from .schemas import (
    AnalysisResponse,
    Detection,
    PerformanceMetrics,
    ProviderStatus,
    ThreatAssessment,
    VideoMetadata,
)

logger = logging.getLogger("sentinel.local_pipeline")

LOCAL_CAPABILITIES = [
    "object_detection",
    "multi_object_tracking",
    "bounding_boxes",
    "timestamps",
    "offline_execution",
]

LOCAL_LIMITATIONS = [
    "Dedicated weapon detection is not configured.",
    "Violence and behavioural threat classifiers are not configured.",
    "Audio classification is not supported by YOLO11n.",
    "Detections alone never imply threat or danger.",
]


class InvalidVideoError(ValueError):
    """Raised when a video file or frame cannot be decoded."""


class ModelLoadError(RuntimeError):
    """Raised when YOLO model weights cannot be loaded."""


class InferenceBusyError(RuntimeError):
    """Raised when another local inference job is already running."""


def compute_percentile(values: list[float], percentile: float) -> Optional[float]:
    if not values:
        return None
    arr = np.array(values, dtype=np.float64)
    return round(float(np.percentile(arr, percentile)), 2)


def get_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


class LocalInferencePipeline:
    """Thread-safe YOLO11n + ByteTrack pipeline optimized for Apple Silicon M4."""

    def __init__(
        self,
        settings: Settings,
        model_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.settings = settings
        self._model_factory = model_factory
        self._model: Any = None
        self._device_info: DeviceInfo = detect_device(settings.preferred_device)
        self._startup_time_ms: Optional[float] = None
        self._load_error: Optional[str] = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_busy(self) -> bool:
        return self._inference_lock.locked()

    @property
    def device_info(self) -> DeviceInfo:
        return self._device_info

    @property
    def startup_time_ms(self) -> Optional[float]:
        return self._startup_time_ms

    def load_model(self) -> Any:
        """Lazily load pretrained YOLO11n weights once."""
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is not None:
                return self._model

            t0 = time.perf_counter()
            model_name = self.settings.local_model_name
            logger.info(
                "Loading local detection model '%s' on device '%s'...",
                model_name,
                self._device_info.device,
            )
            try:
                if self._model_factory is not None:
                    self._model = self._model_factory(model_name)
                else:
                    from ultralytics import YOLO

                    self._model = YOLO(model_name)
                self._startup_time_ms = round((time.perf_counter() - t0) * 1000, 2)
                self._load_error = None
                logger.info(
                    "Loaded model '%s' in %.2f ms (RSS=%.2f MB, device=%s)",
                    model_name,
                    self._startup_time_ms,
                    get_rss_mb(),
                    self._device_info.device,
                )
                return self._model
            except Exception as exc:
                self._load_error = str(exc)
                logger.exception("Failed to load local model '%s': %s", model_name, exc)
                raise ModelLoadError(f"Failed to load YOLO model '{model_name}': {exc}") from exc

    def reset_tracker(self) -> None:
        """Reset ByteTrack state between independent video analyses."""
        if self._model is None:
            return
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None:
            trackers = getattr(predictor, "trackers", None)
            if trackers:
                for tracker in trackers:
                    reset_fn = getattr(tracker, "reset", None)
                    if callable(reset_fn):
                        reset_fn()

    def get_status(self) -> ProviderStatus:
        return ProviderStatus(
            available=self._load_error is None,
            model=self.settings.local_model_name,
            device=self._device_info.device,
            mps_available=self._device_info.mps_available,
            capabilities=LOCAL_CAPABILITIES,
            limitations=LOCAL_LIMITATIONS,
            error=self._load_error,
        )

    def _extract_detections(
        self,
        results: Any,
        timestamp: float,
        frame_index: int,
    ) -> list[Detection]:
        detections: list[Detection] = []
        if not results:
            return detections

        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        names = getattr(res, "names", {}) or {}
        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        id_tensor = getattr(boxes, "id", None)
        id_list = id_tensor.cpu().tolist() if id_tensor is not None else [None] * len(xyxy_list)

        for coords, conf, cls_id, track_id in zip(xyxy_list, conf_list, cls_list, id_list):
            label = names.get(int(cls_id), str(int(cls_id)))
            bbox = [round(float(v), 2) for v in coords[:4]]
            detections.append(
                Detection(
                    timestamp=round(float(timestamp), 3),
                    **{"class": label},
                    confidence=round(float(conf), 4),
                    bbox=bbox,
                    track_id=int(track_id) if track_id is not None else None,
                    frame_index=frame_index,
                )
            )
        return detections

    def _run_frame_tracking(self, model: Any, frame: np.ndarray) -> Any:
        try:
            return model.track(
                source=frame,
                persist=True,
                tracker=self.settings.tracker_config,
                conf=self.settings.confidence_threshold,
                iou=self.settings.iou_threshold,
                imgsz=self.settings.image_size,
                device=self._device_info.device,
                verbose=False,
            )
        except Exception as exc:
            # If MPS hits an unsupported op at runtime, fall back cleanly to CPU once.
            if self._device_info.device == "mps":
                logger.warning("MPS inference failed (%s); falling back to CPU.", exc)
                self._device_info = detect_device("cpu")
                return model.track(
                    source=frame,
                    persist=True,
                    tracker=self.settings.tracker_config,
                    conf=self.settings.confidence_threshold,
                    iou=self.settings.iou_threshold,
                    imgsz=self.settings.image_size,
                    device="cpu",
                    verbose=False,
                )
            raise

    def analyze_video_file(
        self,
        video_path: str | Path,
        sample_fps: Optional[float] = None,
        max_frames: Optional[int] = None,
    ) -> AnalysisResponse:
        """Analyze a video file with YOLO11n + ByteTrack and return standardized response."""
        path = Path(video_path)
        if not path.exists() or not path.is_file():
            raise InvalidVideoError(f"Video file not found: {path}")

        if not self._inference_lock.acquire(blocking=False):
            raise InferenceBusyError(
                "Local inference pipeline is busy processing another request. Try again shortly."
            )

        t_total_start = time.perf_counter()
        peak_mem_mb = get_rss_mb()
        frame_latencies_ms: list[float] = []
        all_detections: list[Detection] = []
        failed_requests = 0
        processed_frames = 0
        cap: Optional[cv2.VideoCapture] = None

        try:
            model = self.load_model()
            self.reset_tracker()

            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise InvalidVideoError(f"Unable to open video file (corrupted or unsupported): {path.name}")

            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            if width <= 0 or height <= 0:
                raise InvalidVideoError(f"Video has invalid frame dimensions ({width}x{height}).")

            effective_source_fps = source_fps if source_fps > 0 else 30.0
            duration = round(total_frames / effective_source_fps, 3) if total_frames > 0 else None
            target_sample_fps = sample_fps if (sample_fps and sample_fps > 0) else self.settings.default_sample_fps
            frame_stride = max(1, int(round(effective_source_fps / target_sample_fps)))
            frame_cap = max_frames if (max_frames and max_frames > 0) else self.settings.max_file_frames

            logger.info(
                "Analyzing video '%s' (%dx%d, %.2f fps, %d total frames, stride=%d, max_frames=%d, device=%s)",
                path.name,
                width,
                height,
                effective_source_fps,
                total_frames,
                frame_stride,
                frame_cap,
                self._device_info.device,
            )

            frame_index = 0
            while processed_frames < frame_cap:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_index % frame_stride == 0:
                    timestamp = frame_index / effective_source_fps
                    t_frame = time.perf_counter()
                    try:
                        results = self._run_frame_tracking(model, frame)
                        dets = self._extract_detections(results, timestamp, frame_index)
                        all_detections.extend(dets)
                        elapsed_ms = round((time.perf_counter() - t_frame) * 1000, 2)
                        frame_latencies_ms.append(elapsed_ms)
                        processed_frames += 1
                    except Exception as exc:
                        failed_requests += 1
                        logger.warning("Frame %d inference failed: %s", frame_index, exc)

                    mem_now = get_rss_mb()
                    if mem_now > peak_mem_mb:
                        peak_mem_mb = mem_now

                frame_index += 1

            if processed_frames == 0 and failed_requests == 0:
                raise InvalidVideoError(f"Video '{path.name}' contained no readable frames.")

            total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
            avg_ms = round(sum(frame_latencies_ms) / len(frame_latencies_ms), 2) if frame_latencies_ms else 0.0
            eff_fps = round((processed_frames / (total_ms / 1000.0)), 2) if total_ms > 0 else 0.0

            class_counts = dict(Counter(d.class_name for d in all_detections))
            unique_tracks = len({d.track_id for d in all_detections if d.track_id is not None})

            status = "success" if all_detections else "empty"
            if failed_requests > 0 and processed_frames == 0:
                status = "error"

            logger.info(
                "Local video analysis finished: status=%s frames=%d detections=%d tracks=%d total_ms=%.2f avg_ms=%.2f peak_rss_mb=%.2f",
                status,
                processed_frames,
                len(all_detections),
                unique_tracks,
                total_ms,
                avg_ms,
                peak_mem_mb,
            )

            return AnalysisResponse(
                provider="local",
                analysis_type="object_detection_tracking",
                status=status,
                model=self.settings.local_model_name,
                device=self._device_info.device,
                video_metadata=VideoMetadata(
                    duration=duration,
                    fps=round(effective_source_fps, 2),
                    resolution=f"{width}x{height}",
                    total_frames=total_frames or frame_index,
                    processed_frames=processed_frames,
                    sample_fps=round(effective_source_fps / frame_stride, 2),
                ),
                detections=all_detections,
                unique_tracks=unique_tracks,
                class_counts=class_counts,
                threat_assessment=ThreatAssessment(
                    status="not_evaluated",
                    threat_level=None,
                    reason="Dedicated threat classifiers are not configured. Detections alone do not indicate danger.",
                    action_required=None,
                ),
                performance=PerformanceMetrics(
                    processing_time_ms=total_ms,
                    average_inference_time_ms=avg_ms,
                    p50_latency_ms=compute_percentile(frame_latencies_ms, 50),
                    p95_latency_ms=compute_percentile(frame_latencies_ms, 95),
                    effective_fps=eff_fps,
                    model_startup_time_ms=self._startup_time_ms,
                    peak_memory_mb=peak_mem_mb,
                    failed_requests=failed_requests,
                    frame_latencies_ms=frame_latencies_ms,
                ),
                limitations=LOCAL_LIMITATIONS,
            )
        finally:
            if cap is not None:
                cap.release()
            self._inference_lock.release()

    def analyze_frame_bytes(
        self,
        image_bytes: bytes,
        timestamp: float = 0.0,
    ) -> AnalysisResponse:
        """Analyze a single live camera frame (JPEG/PNG bytes) with YOLO11n + ByteTrack."""
        if not image_bytes:
            raise InvalidVideoError("Empty frame payload received.")

        np_arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise InvalidVideoError("Unable to decode image frame (invalid JPEG/PNG bytes).")

        if not self._inference_lock.acquire(blocking=False):
            raise InferenceBusyError(
                "Local inference pipeline is busy processing another frame."
            )

        t_start = time.perf_counter()
        try:
            model = self.load_model()
            height, width = frame.shape[:2]

            t_inf = time.perf_counter()
            results = self._run_frame_tracking(model, frame)
            inf_ms = round((time.perf_counter() - t_inf) * 1000, 2)

            detections = self._extract_detections(results, timestamp, 0)
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            class_counts = dict(Counter(d.class_name for d in detections))
            unique_tracks = len({d.track_id for d in detections if d.track_id is not None})
            peak_mem_mb = get_rss_mb()

            return AnalysisResponse(
                provider="local",
                analysis_type="object_detection_tracking",
                status="success" if detections else "empty",
                model=self.settings.local_model_name,
                device=self._device_info.device,
                video_metadata=VideoMetadata(
                    duration=None,
                    fps=None,
                    resolution=f"{width}x{height}",
                    total_frames=1,
                    processed_frames=1,
                    sample_fps=None,
                ),
                detections=detections,
                unique_tracks=unique_tracks,
                class_counts=class_counts,
                threat_assessment=ThreatAssessment(
                    status="not_evaluated",
                    threat_level=None,
                    reason="Dedicated threat classifiers are not configured. Detections alone do not indicate danger.",
                    action_required=None,
                ),
                performance=PerformanceMetrics(
                    processing_time_ms=total_ms,
                    average_inference_time_ms=inf_ms,
                    p50_latency_ms=inf_ms,
                    p95_latency_ms=inf_ms,
                    effective_fps=round(1000.0 / total_ms, 2) if total_ms > 0 else 0.0,
                    model_startup_time_ms=self._startup_time_ms,
                    peak_memory_mb=peak_mem_mb,
                    failed_requests=0,
                    frame_latencies_ms=[inf_ms],
                ),
                limitations=LOCAL_LIMITATIONS,
            )
        finally:
            self._inference_lock.release()
