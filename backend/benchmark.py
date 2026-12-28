"""Reusable sequential Gemini vs Local benchmark and report generator.

Usage:
    python -m backend.benchmark --video path/to/cctv.mp4 --output-dir benchmark_output
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import Settings, get_settings
from .gemini_client import GeminiClient
from .local_pipeline import LocalInferencePipeline
from .schemas import AnalysisResponse, Detection

logger = logging.getLogger("sentinel.benchmark")


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _compute_ap(precisions: list[float], recalls: list[float]) -> float:
    if not precisions or not recalls:
        return 0.0
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap


def evaluate_detection_ground_truth(
    detections: list[Detection],
    gt_annotations: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate YOLO bounding-box detections against ground-truth boxes.

    Expected ground-truth item format:
        {"frame_index": 0, "class": "person", "bbox": [x1, y1, x2, y2]}
    """
    gt_by_key: dict[tuple[int, str], list[list[float]]] = defaultdict(list)
    for item in gt_annotations:
        gt_by_key[(int(item["frame_index"]), str(item["class"]).lower())].append(
            [float(v) for v in item["bbox"][:4]]
        )

    matched_gt: dict[tuple[int, str], set[int]] = defaultdict(set)
    tp = 0
    fp = 0

    sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    class_records: dict[str, list[tuple[float, int]]] = defaultdict(list)
    class_gt_counts: dict[str, int] = defaultdict(int)
    for (_, cls_name), boxes in gt_by_key.items():
        class_gt_counts[cls_name] += len(boxes)

    for det in sorted_dets:
        cls_name = det.class_name.lower()
        key = (int(det.frame_index or 0), cls_name)
        gt_boxes = gt_by_key.get(key, [])
        best_iou = 0.0
        best_idx = -1
        for idx, gt_box in enumerate(gt_boxes):
            if idx in matched_gt[key]:
                continue
            iou = compute_iou(det.bbox, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_iou >= iou_threshold and best_idx >= 0:
            matched_gt[key].add(best_idx)
            tp += 1
            class_records[cls_name].append((det.confidence, 1))
        else:
            fp += 1
            class_records[cls_name].append((det.confidence, 0))

    total_gt = sum(class_gt_counts.values())
    fn = total_gt - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    aps: list[float] = []
    for cls_name, gt_count in class_gt_counts.items():
        if gt_count == 0:
            continue
        recs = sorted(class_records.get(cls_name, []), key=lambda x: x[0], reverse=True)
        cum_tp = 0
        cum_fp = 0
        p_list: list[float] = []
        r_list: list[float] = []
        for _, is_tp in recs:
            cum_tp += is_tp
            cum_fp += 1 - is_tp
            p_list.append(cum_tp / (cum_tp + cum_fp))
            r_list.append(cum_tp / gt_count)
        aps.append(_compute_ap(p_list, r_list))

    map50 = sum(aps) / len(aps) if aps else None

    return {
        "iou_threshold": iou_threshold,
        "true_positives": tp,
        "false_positives": fp,
        "missed_detections": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "map_50": round(map50, 4) if map50 is not None else None,
    }


def evaluate_event_ground_truth(
    gemini_response: AnalysisResponse,
    gt_events: list[str],
) -> dict[str, Any]:
    """Evaluate Gemini semantic incident categories separately from box metrics."""
    pred_labels = {
        str(ev.get("classification", "")).upper()
        for ev in gemini_response.threat_assessment.events
        if ev.get("classification")
    }
    gt_labels = {label.upper() for label in gt_events if label}
    if not gt_labels and not pred_labels:
        return {"exact_match": True, "predicted_labels": [], "ground_truth_labels": [], "precision": 1.0, "recall": 1.0, "f1_score": 1.0}

    tp = len(pred_labels & gt_labels)
    fp = len(pred_labels - gt_labels)
    fn = len(gt_labels - pred_labels)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "exact_match": pred_labels == gt_labels,
        "predicted_labels": sorted(pred_labels),
        "ground_truth_labels": sorted(gt_labels),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }


def _fmt_metric(value: Any, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    return f"{value}{suffix}"


def generate_markdown_summary(report: dict[str, Any]) -> str:
    local = report["engines"]["local"]
    gemini = report["engines"]["gemini"]
    meta = report["metadata"]

    lines = [
        "# Sentinel Benchmark Summary: Gemini vs Local",
        "",
        f"- **Generated (UTC):** {meta['timestamp_utc']}",
        f"- **Video:** `{meta['video_path']}`",
        f"- **Sampling Config:** `sample_fps={meta['sample_fps']}`, `max_frames={meta['max_frames']}`",
        f"- **Platform:** {meta['platform']} ({meta['machine']})",
        f"- **Local Model / Device:** `{local['model']}` on `{local['device']}`",
        f"- **Gemini Model:** `{gemini['model']}` (cloud)",
        "",
        "## Operational Performance Comparison",
        "",
        "| Metric | Gemini | Local |",
        "|---|---|---|",
        f"| Status | {gemini['status']} | {local['status']} |",
        f"| Processing time | {_fmt_metric(gemini['performance']['processing_time_ms'], ' ms')} | {_fmt_metric(local['performance']['processing_time_ms'], ' ms')} |",
        f"| Average inference latency | {_fmt_metric(gemini['performance']['average_inference_time_ms'], ' ms')} | {_fmt_metric(local['performance']['average_inference_time_ms'], ' ms')} |",
        f"| P50 latency | {_fmt_metric(gemini['performance']['p50_latency_ms'], ' ms')} | {_fmt_metric(local['performance']['p50_latency_ms'], ' ms')} |",
        f"| P95 latency | {_fmt_metric(gemini['performance']['p95_latency_ms'], ' ms')} | {_fmt_metric(local['performance']['p95_latency_ms'], ' ms')} |",
        f"| Effective FPS | {_fmt_metric(gemini['performance']['effective_fps'])} | {_fmt_metric(local['performance']['effective_fps'])} |",
        f"| Model startup time | N/A (cloud API) | {_fmt_metric(local['performance']['model_startup_time_ms'], ' ms')} |",
        f"| Peak RSS memory | {_fmt_metric(gemini['performance']['peak_memory_mb'], ' MB')} | {_fmt_metric(local['performance']['peak_memory_mb'], ' MB')} |",
        f"| Processed frames | {gemini['video_metadata']['processed_frames']} | {local['video_metadata']['processed_frames']} |",
        f"| Number of detections | {len(gemini['detections'])} (event-based) | {len(local['detections'])} ({local['unique_tracks']} tracks) |",
        f"| Failures | {gemini['performance']['failed_requests']} | {local['performance']['failed_requests']} |",
        "",
        "## Capability Differences",
        "",
        "| Capability | Gemini | Local (YOLO11n + ByteTrack) |",
        "|---|---|---|",
        "| Object bounding boxes | Approximate / semantic | Exact pixel `[x1, y1, x2, y2]` |",
        "| Persistent track IDs | No | Yes (ByteTrack) |",
        "| Semantic incident reasoning | Yes | Not evaluated (classifiers pending) |",
        "| Offline execution | No | Yes |",
        "| Dedicated weapon/violence models | Prompt-based only | Not configured |",
        "",
        "## Task-Specific Accuracy Metrics",
        "",
    ]

    det_metrics = report.get("accuracy_metrics", {}).get("local_detection")
    if det_metrics:
        lines.extend([
            "### Local Object Detection (vs Ground-Truth Bounding Boxes)",
            f"- Precision: `{det_metrics['precision']}`",
            f"- Recall: `{det_metrics['recall']}`",
            f"- F1-score: `{det_metrics['f1_score']}`",
            f"- mAP@50: `{det_metrics['map_50']}`",
            f"- False positives: `{det_metrics['false_positives']}` | Missed detections: `{det_metrics['missed_detections']}`",
            "",
        ])
    else:
        lines.append("- **Local Object Detection:** No ground-truth bounding-box annotations provided; performance measurements reported only.")

    ev_metrics = report.get("accuracy_metrics", {}).get("gemini_events")
    if ev_metrics:
        lines.extend([
            "### Gemini Semantic Event Classification (vs Ground-Truth Event Categories)",
            f"- Exact match: `{ev_metrics['exact_match']}`",
            f"- Precision: `{ev_metrics['precision']}` | Recall: `{ev_metrics['recall']}` | F1: `{ev_metrics['f1_score']}`",
            f"- Predicted: `{ev_metrics['predicted_labels']}` | Ground truth: `{ev_metrics['ground_truth_labels']}`",
            "",
        ])
    else:
        lines.append("- **Gemini Incident Classification:** No ground-truth event-category annotations provided; performance measurements reported only.")

    lines.extend([
        "",
        "> **Note:** YOLO bounding-box metrics and Gemini natural-language incident classifications measure fundamentally different tasks and are reported separately.",
        "",
    ])
    return "\n".join(lines)


def write_reports(report: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "benchmark_results.json"
    csv_path = out / "benchmark_results.csv"
    md_path = out / "benchmark_summary.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "gemini", "local"])
        g = report["engines"]["gemini"]
        l = report["engines"]["local"]
        rows = [
            ("status", g["status"], l["status"]),
            ("model", g["model"], l["model"]),
            ("device", g["device"], l["device"]),
            ("processing_time_ms", g["performance"]["processing_time_ms"], l["performance"]["processing_time_ms"]),
            ("average_inference_time_ms", g["performance"]["average_inference_time_ms"], l["performance"]["average_inference_time_ms"]),
            ("p50_latency_ms", g["performance"]["p50_latency_ms"], l["performance"]["p50_latency_ms"]),
            ("p95_latency_ms", g["performance"]["p95_latency_ms"], l["performance"]["p95_latency_ms"]),
            ("effective_fps", g["performance"]["effective_fps"], l["performance"]["effective_fps"]),
            ("model_startup_time_ms", "", l["performance"]["model_startup_time_ms"]),
            ("peak_memory_mb", g["performance"]["peak_memory_mb"], l["performance"]["peak_memory_mb"]),
            ("processed_frames", g["video_metadata"]["processed_frames"], l["video_metadata"]["processed_frames"]),
            ("num_detections", len(g["detections"]), len(l["detections"])),
            ("unique_tracks", g["unique_tracks"], l["unique_tracks"]),
            ("failed_requests", g["performance"]["failed_requests"], l["performance"]["failed_requests"]),
        ]
        writer.writerows(rows)

    md_path.write_text(generate_markdown_summary(report), encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "markdown": md_path}


def run_benchmark(
    video_path: str | Path,
    sample_fps: float = 1.0,
    max_frames: int = 12,
    settings: Optional[Settings] = None,
    local_pipeline: Optional[LocalInferencePipeline] = None,
    gemini_client: Optional[GeminiClient] = None,
    ground_truth_boxes: Optional[list[dict[str, Any]]] = None,
    ground_truth_events: Optional[list[str]] = None,
    output_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Run Local and Gemini sequentially on the same source video."""
    cfg = settings or get_settings()
    local = local_pipeline or LocalInferencePipeline(cfg)
    gemini = gemini_client or GeminiClient(cfg)
    vpath = Path(video_path)

    logger.info("Starting sequential benchmark on '%s' (sample_fps=%.2f, max_frames=%d)", vpath, sample_fps, max_frames)
    local_res = local.analyze_video_file(vpath, sample_fps=sample_fps, max_frames=max_frames)
    gemini_res = gemini.analyze_video_file(vpath, camera_id=vpath.stem, sample_fps=sample_fps, max_frames=max_frames)

    accuracy_metrics: dict[str, Any] = {}
    if ground_truth_boxes:
        accuracy_metrics["local_detection"] = evaluate_detection_ground_truth(
            local_res.detections, ground_truth_boxes
        )
    if ground_truth_events is not None:
        accuracy_metrics["gemini_events"] = evaluate_event_ground_truth(
            gemini_res, ground_truth_events
        )

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "video_path": str(vpath),
            "sample_fps": sample_fps,
            "max_frames": max_frames,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
        "engines": {
            "local": local_res.model_dump(by_alias=True),
            "gemini": gemini_res.model_dump(by_alias=True),
        },
        "accuracy_metrics": accuracy_metrics,
    }

    if output_dir is not None:
        write_reports(report, output_dir)

    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Benchmark Gemini vs Local AI Pipeline on one CCTV video.")
    parser.add_argument("--video", required=True, help="Path to CCTV video file.")
    parser.add_argument("--sample-fps", type=float, default=1.0, help="Frames per second to sample.")
    parser.add_argument("--max-frames", type=int, default=12, help="Maximum sampled frames per engine.")
    parser.add_argument("--gt-boxes", help="Optional JSON file with ground-truth bounding boxes.")
    parser.add_argument("--gt-events", help="Optional JSON file with ground-truth event labels.")
    parser.add_argument("--output-dir", default="benchmark_output", help="Directory to write report files.")
    args = parser.parse_args()

    gt_boxes = json.loads(Path(args.gt_boxes).read_text()) if args.gt_boxes else None
    gt_events = json.loads(Path(args.gt_events).read_text()) if args.gt_events else None

    run_benchmark(
        video_path=args.video,
        sample_fps=args.sample_fps,
        max_frames=args.max_frames,
        ground_truth_boxes=gt_boxes,
        ground_truth_events=gt_events,
        output_dir=args.output_dir,
    )
    print(f"Benchmark reports written to {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
