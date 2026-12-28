"""TrackerAdapter protocol and canonical TrackedObservation dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

from backend.detection.base import RawDetection


@dataclass(frozen=True)
class TrackedObservation:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]
    track_id: Optional[int]
    timestamp_seconds: float

    @property
    def footpoint_xy(self) -> tuple[float, float]:
        x1, _y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, y2)


class TrackerAdapter(Protocol):
    def update(
        self,
        detections: list[RawDetection],
        frame_timestamp_seconds: float,
    ) -> list[TrackedObservation]:
        """Update tracker state with ordered detections and return tracked observations."""
        ...
