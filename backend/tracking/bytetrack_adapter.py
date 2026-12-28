"""ByteTrackTracker adapter built against the verified trackers==2.7.1 API."""

from __future__ import annotations

from typing import Optional

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from backend.detection.base import RawDetection

from .base import TrackedObservation


class ByteTrackAdapter:
    """Wraps a single isolated ``trackers.ByteTrackTracker`` instance."""

    def __init__(
        self,
        *,
        lost_track_buffer: int = 30,
        frame_rate: float = 8.0,
        track_activation_threshold: float = 0.25,
        minimum_consecutive_frames: int = 1,
        minimum_iou_threshold: float = 0.1,
        high_conf_det_threshold: float = 0.25,
    ) -> None:
        self._tracker = ByteTrackTracker(
            lost_track_buffer=lost_track_buffer,
            frame_rate=frame_rate,
            track_activation_threshold=track_activation_threshold,
            minimum_consecutive_frames=minimum_consecutive_frames,
            minimum_iou_threshold=minimum_iou_threshold,
            high_conf_det_threshold=high_conf_det_threshold,
        )
        self._last_timestamp: Optional[float] = None

    def update(
        self,
        detections: list[RawDetection],
        frame_timestamp_seconds: float,
    ) -> list[TrackedObservation]:
        if self._last_timestamp is not None and frame_timestamp_seconds < self._last_timestamp:
            raise ValueError(
                f"Non-monotonic timestamp passed to ByteTrackAdapter: "
                f"{frame_timestamp_seconds} < {self._last_timestamp}"
            )
        self._last_timestamp = frame_timestamp_seconds

        class_names = {d.class_id: d.class_name for d in detections}
        if not detections:
            sv_dets = sv.Detections.empty()
        else:
            sv_dets = sv.Detections(
                xyxy=np.array([d.bbox_xyxy for d in detections], dtype=np.float32),
                confidence=np.array([d.confidence for d in detections], dtype=np.float32),
                class_id=np.array([d.class_id for d in detections], dtype=int),
            )

        tracked = self._tracker.update(sv_dets, timestamp=frame_timestamp_seconds)
        if len(tracked) == 0:
            return []

        xyxy_arr = tracked.xyxy
        conf_arr = tracked.confidence if tracked.confidence is not None else np.zeros(len(tracked))
        cls_arr = tracked.class_id if tracked.class_id is not None else np.full(len(tracked), -1)
        tid_arr = tracked.tracker_id if tracked.tracker_id is not None else np.full(len(tracked), -1)

        observations: list[TrackedObservation] = []
        for bbox, conf, cid, tid in zip(xyxy_arr, conf_arr, cls_arr, tid_arr):
            class_id = int(cid)
            raw_tid = int(tid)
            observations.append(
                TrackedObservation(
                    class_id=class_id,
                    class_name=class_names.get(class_id, str(class_id)),
                    confidence=round(float(conf), 4),
                    bbox_xyxy=[round(float(v), 2) for v in bbox[:4]],
                    track_id=raw_tid if raw_tid >= 0 else None,
                    timestamp_seconds=float(frame_timestamp_seconds),
                )
            )
        return observations
