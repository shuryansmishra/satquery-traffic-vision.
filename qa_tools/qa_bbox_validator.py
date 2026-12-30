"""Flag suspicious bounding boxes without changing them.

Boxes are ``[ymin, xmin, ymax, xmax]``, in pixels or normalized to 0-1.
SatQuery's backend emits normalized ``[x1, y1, x2, y2]``: convert with ``xyxy_to_yxyx``.
"""
from __future__ import annotations

from collections import Counter
from enum import Enum
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

# Absorbs float rounding, so that a value exactly on a threshold is not flagged.
EPS = 1e-9

Box = Tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]


class IssueCode(str, Enum):
    OUT_OF_BOUNDS = "out_of_bounds"
    INVERTED = "inverted_or_zero_size"
    TOO_SMALL = "too_small"
    DUPLICATE = "duplicate"
    CLASS_CONFLICT = "class_conflict"
    LOW_CONFIDENCE = "low_confidence"


class ImageInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    file_name: Optional[str] = None


class BoxAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    box_id: str
    image_id: str
    label: str
    bbox: Box = Field(description="[ymin, xmin, ymax, xmax]")
    units: Literal["pixel", "normalized"] = "pixel"
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class QAConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_area_fraction: float = Field(default=0.001, ge=0.0, le=1.0)
    duplicate_iou: float = Field(default=0.85, ge=0.0, le=1.0)
    min_confidence: float = Field(default=0.25, ge=0.0, le=1.0)


class Issue(BaseModel):
    code: IssueCode
    box_id: str
    image_id: str
    detail: str
    related_box_id: Optional[str] = None


class QAReport(BaseModel):
    config: QAConfig
    total_boxes: int
    flagged_boxes: int
    issue_counts: Dict[str, int]
    issues: List[Issue]

    def codes_for(self, box_id: str) -> List[IssueCode]:
        return [issue.code for issue in self.issues if issue.box_id == box_id]


def xyxy_to_yxyx(box: Sequence[float]) -> Tuple[float, float, float, float]:
    """Convert ``[x1, y1, x2, y2]`` to ``[ymin, xmin, ymax, xmax]``."""
    x1, y1, x2, y2 = box
    return (y1, x1, y2, x2)


def normalized_bbox(box: BoxAnnotation, image: ImageInfo) -> np.ndarray:
    """Return the box as fractions of image height and width, unclipped."""
    coords = np.asarray(box.bbox, dtype=float)
    if box.units == "pixel":
        coords = coords / np.array([image.height, image.width, image.height, image.width], dtype=float)
    return coords


def iou_matrix(boxes: np.ndarray) -> np.ndarray:
    """Pairwise IoU of an (N, 4) array of ``[ymin, xmin, ymax, xmax]`` boxes."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    top_left = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    bottom_right = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    intersection = np.clip(bottom_right - top_left, 0.0, None).prod(axis=2)
    areas = np.clip(boxes[:, 2:] - boxes[:, :2], 0.0, None).prod(axis=1)
    union = areas[:, None] + areas[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def index_images(images: Sequence[ImageInfo], boxes: Sequence[BoxAnnotation]) -> Dict[str, ImageInfo]:
    """Index images by id. Raise ValueError on repeated ids or a box with no image."""
    for kind, ids in (("image_id", [i.image_id for i in images]), ("box_id", [b.box_id for b in boxes])):
        repeated = sorted(key for key, count in Counter(ids).items() if count > 1)
        if repeated:
            raise ValueError(f"Repeated {kind}: {repeated}")
    by_id = {image.image_id: image for image in images}
    unknown = sorted({box.image_id for box in boxes} - by_id.keys())
    if unknown:
        raise ValueError(f"Boxes refer to unknown image_id: {unknown}")
    return by_id


def validate_boxes(
    images: Sequence[ImageInfo],
    boxes: Sequence[BoxAnnotation],
    config: Optional[QAConfig] = None,
) -> QAReport:
    """Check every box and return the issues found. Inputs are never modified."""
    config = config or QAConfig()
    images_by_id = index_images(images, boxes)
    issues: List[Issue] = []
    comparable: Dict[str, List[Tuple[BoxAnnotation, np.ndarray]]] = {}

    def flag(code: IssueCode, box: BoxAnnotation, detail: str, related: Optional[str] = None) -> None:
        issues.append(
            Issue(code=code, box_id=box.box_id, image_id=box.image_id, detail=detail, related_box_id=related)
        )

    for box in boxes:
        coords = normalized_bbox(box, images_by_id[box.image_id])
        ymin, xmin, ymax, xmax = coords

        if (coords < -EPS).any() or (coords > 1.0 + EPS).any():
            flag(IssueCode.OUT_OF_BOUNDS, box, f"{list(box.bbox)} ({box.units}) lies outside the image")
        if ymax <= ymin or xmax <= xmin:
            flag(IssueCode.INVERTED, box, "needs ymax > ymin and xmax > xmin")
        else:
            area = float((ymax - ymin) * (xmax - xmin))
            if area < config.min_area_fraction - EPS:
                flag(IssueCode.TOO_SMALL, box, f"covers {area:.4%} of the image")
            comparable.setdefault(box.image_id, []).append((box, coords))
        if box.score is not None and box.score < config.min_confidence - EPS:
            flag(IssueCode.LOW_CONFIDENCE, box, f"score {box.score:.3f} is below {config.min_confidence}")

    for group in comparable.values():
        ious = iou_matrix(np.stack([coords for _, coords in group]))
        rows, cols = np.nonzero(np.triu(ious > config.duplicate_iou + EPS, k=1))
        for i, j in zip(rows, cols):
            first, second = group[i][0], group[j][0]
            detail = f"IoU {ious[i, j]:.3f}"
            if first.label != second.label:
                flag(IssueCode.CLASS_CONFLICT, first, f"{detail}, labels differ", second.box_id)
                flag(IssueCode.CLASS_CONFLICT, second, f"{detail}, labels differ", first.box_id)
                continue
            # Flag one box per pair: the lower score, or the later box when scores tie or are missing.
            keep, extra = first, second
            if first.score is not None and second.score is not None and second.score > first.score:
                keep, extra = second, first
            flag(IssueCode.DUPLICATE, extra, detail, keep.box_id)

    counts = Counter(issue.code for issue in issues)
    return QAReport(
        config=config,
        total_boxes=len(boxes),
        flagged_boxes=len({issue.box_id for issue in issues}),
        issue_counts={code.value: counts[code] for code in IssueCode},
        issues=issues,
    )
