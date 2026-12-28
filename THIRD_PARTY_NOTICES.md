# Third-Party Notices

This document records verified code/weight licence metadata inspected directly from the installed `backend/.venv` environment on **2026-12-28**.

> **Disclaimer:** These notices are engineering attribution records, not legal advice.

## Sentinel V1 Licensing Path: Path A (Ultralytics AGPL-3.0)

Sentinel keeps `ultralytics` (`yolo11n.pt`) as its baseline object detector under **Path A** (AGPL-3.0 compliance for portfolio/open-source use). Distribution outside AGPL-3.0 obligations requires separate Enterprise licensing from Ultralytics or replacing the detector with a permissively licensed alternative.

## Verified Core Dependencies

| Package | Installed Version | Verified Metadata License | Source URL |
|---|---|---|---|
| `ultralytics` | `8.4.262` | `AGPL-3.0` | https://github.com/ultralytics/ultralytics |
| `trackers` | `2.7.1` | `Apache License 2.0` | https://pypi.org/project/trackers/2.7.1/ |
| `supervision` | `0.34.3` | `MIT` | https://github.com/roboflow/supervision |

## Notes
- `trackers==2.7.1` does not expose a `trackers.__version__` attribute; version introspection uses `importlib.metadata.version("trackers")`.
- Verified `ByteTrackTracker.update` signature accepts `timestamp: float | None = None` for dynamic frame-rate updates.
- Model weights (`*.pt`) are not committed to Git; their SHA-256 checksum is recorded dynamically by `backend/detection/registry.py` at runtime.
