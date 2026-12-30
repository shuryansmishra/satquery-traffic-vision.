"""Export validated boxes to COCO detection JSON."""
from __future__ import annotations

import json
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Sequence, Tuple, Union

from qa_tools.qa_bbox_validator import (
    BoxAnnotation,
    ImageInfo,
    IssueCode,
    QAReport,
    index_images,
    normalized_bbox,
)

INVALID_GEOMETRY = frozenset({IssueCode.OUT_OF_BOUNDS, IssueCode.INVERTED})


def to_coco(
    images: Sequence[ImageInfo],
    boxes: Sequence[BoxAnnotation],
    report: QAReport,
    drop_codes: AbstractSet[IssueCode] = INVALID_GEOMETRY,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Return ``(coco, skipped)``.

    Boxes with any issue in ``drop_codes`` are skipped and listed with their issues.
    COCO cannot hold a box with no size, so inverted boxes are always skipped.
    Ids start at 1: images and boxes in input order, categories by name.
    """
    images_by_id = index_images(images, boxes)
    drop = set(drop_codes) | {IssueCode.INVERTED}
    image_ids = {image.image_id: n for n, image in enumerate(images, start=1)}
    category_ids = {label: n for n, label in enumerate(sorted({box.label for box in boxes}), start=1)}

    annotations: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for box in boxes:
        reasons = [code.value for code in report.codes_for(box.box_id) if code in drop]
        if reasons:
            skipped.append({"box_id": box.box_id, "image_id": box.image_id, "reasons": reasons})
            continue
        image = images_by_id[box.image_id]
        ymin, xmin, ymax, xmax = (float(value) for value in normalized_bbox(box, image))
        width = (xmax - xmin) * image.width
        height = (ymax - ymin) * image.height
        annotation: Dict[str, Any] = {
            "id": len(annotations) + 1,
            "image_id": image_ids[box.image_id],
            "category_id": category_ids[box.label],
            "bbox": [round(v, 4) for v in (xmin * image.width, ymin * image.height, width, height)],
            "area": round(width * height, 4),
            "iscrowd": 0,
            "segmentation": [],
        }
        if box.score is not None:
            annotation["score"] = box.score
        annotations.append(annotation)

    coco = {
        "images": [
            {
                "id": image_ids[image.image_id],
                "file_name": image.file_name or image.image_id,
                "width": image.width,
                "height": image.height,
            }
            for image in images
        ],
        "annotations": annotations,
        "categories": [{"id": n, "name": label} for label, n in category_ids.items()],
    }
    return coco, skipped


def write_json(data: Any, path: Union[str, Path]) -> None:
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
