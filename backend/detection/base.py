"""Base interfaces and raw detection dataclass for stateless detectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class RawDetection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]


class ObjectDetector(Protocol):
    def detect(self, frame: np.ndarray) -> list[RawDetection]:
        """Run stateless detection on a single BGR frame."""
        ...
