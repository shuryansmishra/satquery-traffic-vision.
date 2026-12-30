"""Paths, class mappings and box helpers shared by the traffic_vision scripts.

Boxes in this package are ``[x, y, width, height]`` in pixels, the COCO layout used by UVH-26.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from qa_tools.qa_bbox_validator import iou_matrix

PACKAGE = Path(__file__).resolve().parent
DATA = PACKAGE / "data"
FIGURES = PACKAGE / "figures"
METRICS = PACKAGE / "results" / "metrics_verified.json"
SAMPLE_LABELS = DATA / "sample_labels.json"
DETECTIONS = DATA / "yolo11s_detections.json.gz"
CACHE = PACKAGE / ".cache"  # Downloaded images and weights; not committed.

# The UVH-26 paper's mapping for comparing with COCO-trained models.
PAPER_GROUPS = {
    "Hatchback": "car", "Sedan": "car", "SUV": "car", "MUV": "car", "Van": "car",
    "Bus": "bus", "Mini-bus": "bus",
    "Truck": "truck",
}
COCO_VEHICLES = ("car", "bus", "truck", "motorcycle", "bicycle")

# The UVH-26 paper matched boxes drawn by different annotators at this IoU.
MATCH_IOU = 0.60
# Usual display threshold for a detector; AP uses every saved detection instead.
CONFIDENCE = 0.25


def pairwise_iou(first: Sequence[Sequence[float]], second: Sequence[Sequence[float]]) -> np.ndarray:
    """IoU of every box in ``first`` with every box in ``second``."""
    if not len(first) or not len(second):
        return np.zeros((len(first), len(second)))
    boxes = np.concatenate([np.asarray(first, float), np.asarray(second, float)])
    corners = np.column_stack([boxes[:, 1], boxes[:, 0], boxes[:, 1] + boxes[:, 3], boxes[:, 0] + boxes[:, 2]])
    return iou_matrix(corners)[: len(first), len(first):]


def match_boxes(ious: np.ndarray, threshold: float = MATCH_IOU) -> List[Tuple[int, int]]:
    """One-to-one matching, highest IoU first, for pairs at or above ``threshold``."""
    rows, cols = np.nonzero(ious >= threshold)
    order = np.argsort(-ious[rows, cols], kind="stable")
    used_rows, used_cols, pairs = set(), set(), []
    for row, col in zip(rows[order].tolist(), cols[order].tolist()):
        if row not in used_rows and col not in used_cols:
            used_rows.add(row)
            used_cols.add(col)
            pairs.append((row, col))
    return pairs


def drop_overlapping(detections: List[Dict[str, Any]], threshold: float = 0.7) -> List[Dict[str, Any]]:
    """Keep the most confident of detections that overlap, whatever their class."""
    ordered = sorted(detections, key=lambda d: -d["score"])
    ious = pairwise_iou([d["bbox"] for d in ordered], [d["bbox"] for d in ordered])
    kept: List[int] = []
    for i in range(len(ordered)):
        if all(ious[i, j] <= threshold for j in kept):
            kept.append(i)
    return [ordered[i] for i in kept]


def group_by_image(items: Sequence[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    groups: Dict[int, List[Dict[str, Any]]] = {}
    for item in items:
        groups.setdefault(item["image_id"], []).append(item)
    return groups


def read_json(path: Path) -> Any:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def load_labels() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return the sampled images and their labels, with class names added."""
    data = read_json(SAMPLE_LABELS)
    names = {category["id"]: category["name"] for category in data["categories"]}
    labels = [{**a, "label": names[a["category_id"]]} for a in data["annotations"]]
    return data["images"], labels


def save_metrics(section: str, values: Dict[str, Any]) -> None:
    """Replace one section of metrics_verified.json, the only source for README numbers."""
    metrics = read_json(METRICS) if METRICS.exists() else {}
    metrics[section] = values
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def draw_boxes(axis, picture, boxes: List[Dict[str, Any]], highlighted=frozenset()) -> None:
    """Draw labelled boxes on an image; ``highlighted`` holds the indexes to draw in dashed red."""
    from matplotlib.patches import Rectangle

    axis.imshow(picture)
    axis.set_axis_off()
    for index, box in enumerate(boxes):
        x, y, w, h = box["bbox"]
        marked = index in highlighted
        color = "#FF3B30" if marked else "#00E5FF"
        axis.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=1.6, linestyle="--" if marked else "-"))
        axis.text(
            x, y - 4, box["label"], fontsize=7, color="black", va="bottom", clip_on=True,
            bbox={"facecolor": "white", "edgecolor": color, "pad": 0.8, "linewidth": 0.6},
        )
