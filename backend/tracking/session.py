"""Per-job and per-session tracking lifecycle with strict ordering and idle expiry."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from backend.core.enums import Provider
from backend.detection.base import RawDetection

from .base import TrackedObservation, TrackerAdapter
from .bytetrack_adapter import ByteTrackAdapter


@dataclass(frozen=True)
class FrameProcessingResult:
    status: str  # "processed" | "dropped_out_of_order" | "session_closed"
    frame_sequence: int
    frame_timestamp_seconds: float
    observations: list[TrackedObservation] = field(default_factory=list)
    reason: Optional[str] = None


class TrackingSession:
    """Owns an isolated TrackerAdapter instance and enforces ordered updates."""

    def __init__(
        self,
        *,
        session_id: str,
        camera_id: str,
        provider: Provider = Provider.LOCAL,
        tracker: Optional[TrackerAdapter] = None,
        frame_rate: float = 8.0,
        idle_timeout_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.session_id = session_id
        self.camera_id = camera_id
        self.provider = provider
        self.idle_timeout_s = idle_timeout_s
        self._clock = clock
        self._lock = threading.Lock()
        self._tracker: Optional[TrackerAdapter] = (
            tracker
            if tracker is not None
            else ByteTrackAdapter(frame_rate=frame_rate)
        )
        self.state = "ACTIVE"
        self.last_frame_sequence: Optional[int] = None
        self.last_timestamp_seconds: Optional[float] = None
        self.received_frames = 0
        self.processed_frames = 0
        self.dropped_frames = 0
        self.last_activity_monotonic = clock()

    def process_frame(
        self,
        detections: list[RawDetection],
        *,
        frame_sequence: int,
        frame_timestamp_seconds: float,
    ) -> FrameProcessingResult:
        with self._lock:
            self.received_frames += 1
            if self.state != "ACTIVE" or self._tracker is None:
                self.dropped_frames += 1
                return FrameProcessingResult(
                    status="session_closed",
                    frame_sequence=frame_sequence,
                    frame_timestamp_seconds=frame_timestamp_seconds,
                    reason="Tracking session is closed.",
                )

            if self.last_frame_sequence is not None and frame_sequence <= self.last_frame_sequence:
                self.dropped_frames += 1
                return FrameProcessingResult(
                    status="dropped_out_of_order",
                    frame_sequence=frame_sequence,
                    frame_timestamp_seconds=frame_timestamp_seconds,
                    reason=(
                        f"Duplicate or out-of-order frame_sequence "
                        f"({frame_sequence} <= {self.last_frame_sequence})."
                    ),
                )

            if (
                self.last_timestamp_seconds is not None
                and frame_timestamp_seconds < self.last_timestamp_seconds
            ):
                self.dropped_frames += 1
                return FrameProcessingResult(
                    status="dropped_out_of_order",
                    frame_sequence=frame_sequence,
                    frame_timestamp_seconds=frame_timestamp_seconds,
                    reason=(
                        f"Backward frame timestamp "
                        f"({frame_timestamp_seconds} < {self.last_timestamp_seconds})."
                    ),
                )

            observations = self._tracker.update(detections, frame_timestamp_seconds)
            self.last_frame_sequence = frame_sequence
            self.last_timestamp_seconds = frame_timestamp_seconds
            self.processed_frames += 1
            self.last_activity_monotonic = self._clock()
            return FrameProcessingResult(
                status="processed",
                frame_sequence=frame_sequence,
                frame_timestamp_seconds=frame_timestamp_seconds,
                observations=observations,
            )

    def is_expired(self) -> bool:
        if self.state != "ACTIVE":
            return False
        return (self._clock() - self.last_activity_monotonic) >= self.idle_timeout_s

    def expire_if_idle(self) -> bool:
        if self.is_expired():
            self.close()
            return True
        return False

    def close(self) -> None:
        with self._lock:
            self.state = "CLOSED"
            self._tracker = None
