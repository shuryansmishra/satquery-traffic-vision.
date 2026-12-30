"""Prepare images for a manual audit in Label Studio, and read the corrected boxes back.

Usage: python -m traffic_vision.label_studio_io --output audit_package
The package holds raw YOLO boxes only. The UVH-26 labels stay out of it so that they cannot bias the audit.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
from pathlib import Path
from typing import Any, Dict, List

from traffic_vision.common import (
    COCO_VEHICLES, CONFIDENCE, DETECTIONS, PAPER_GROUPS, drop_overlapping, group_by_image, load_labels, read_json,
)

AUDIT_SIZE = 15
SEED = 7
# Class name, colour in Label Studio. The number keys 1-9 select them in this order.
CLASSES = {
    "Auto-rickshaw": "#E69F00", "Two-wheeler": "#0072B2", "Car": "#D55E00", "Bus": "#CC79A7", "Truck": "#009E73",
    "Light commercial vehicle": "#56B4E9", "Tempo-traveller": "#F0E442", "Bicycle": "#882255", "Other vehicle": "#999999",
}
FROM_COCO = {"car": "Car", "bus": "Bus", "truck": "Truck", "motorcycle": "Two-wheeler", "bicycle": "Bicycle"}
FROM_UVH = {
    **{name: group.capitalize() for name, group in PAPER_GROUPS.items()},
    "Three-wheeler": "Auto-rickshaw", "Two-wheeler": "Two-wheeler", "LCV": "Light commercial vehicle",
    "Tempo-traveller": "Tempo-traveller", "Bicycle": "Bicycle", "Others": "Other vehicle",
}


def audit_images() -> List[Dict[str, Any]]:
    """Seeded choice among sampled images with 5-20 labelled vehicles, at least one of them a three-wheeler."""
    images, labels = load_labels()
    by_image = group_by_image(labels)
    suitable = [
        image for image in images
        if 5 <= len(by_image.get(image["id"], [])) <= 20
        and any(a["label"] == "Three-wheeler" for a in by_image[image["id"]])
    ]
    return sorted(random.Random(SEED).sample(suitable, AUDIT_SIZE), key=lambda image: image["file_name"])


def raw_boxes(image_id: int, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """YOLO's confident vehicle boxes for one image, with audit class names and stable ids."""
    kept = drop_overlapping([
        d for d in detections if d["image_id"] == image_id and d["score"] >= CONFIDENCE and d["label"] in COCO_VEHICLES
    ])
    return [
        {"id": f"yolo-{image_id}-{n}", "label": FROM_COCO[d["label"]], "bbox": d["bbox"], "score": d["score"]}
        for n, d in enumerate(kept)
    ]


def labeling_config() -> str:
    labels = "\n".join(
        f'    <Label value="{name}" background="{color}" hotkey="{n}"/>' for n, (name, color) in enumerate(CLASSES.items(), 1)
    )
    return (
        "<View>\n"
        '  <Image name="image" value="$image" zoom="true" zoomControl="true"/>\n'
        '  <RectangleLabels name="label" toName="image">\n'
        f"{labels}\n"
        "  </RectangleLabels>\n"
        "</View>\n"
    )


def to_task(image: Dict[str, Any], image_url: str, boxes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build one Label Studio task. Label Studio stores box positions as percentages of the image."""
    width, height = image["width"], image["height"]
    results = []
    for box in boxes:
        x, y, w, h = box["bbox"]
        results.append({
            "id": box["id"], "type": "rectanglelabels", "from_name": "label", "to_name": "image",
            "original_width": width, "original_height": height, "image_rotation": 0,
            "value": {
                "x": 100 * x / width, "y": 100 * y / height, "width": 100 * w / width, "height": 100 * h / height,
                "rotation": 0, "rectanglelabels": [box["label"]],
            },
        })
    return {
        "data": {"image": image_url, "image_id": image["id"], "file_name": image["file_name"]},
        "predictions": [{"model_version": "yolo11s-coco", "result": results}],
    }


def read_export(tasks: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """Read a Label Studio JSON export. Tasks that were skipped or not submitted are left out."""
    audited = {}
    for task in tasks:
        submitted = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not submitted:
            continue
        latest = max(submitted, key=lambda a: a.get("updated_at") or "")
        boxes = []
        for region in latest["result"]:
            if region.get("type") != "rectanglelabels":
                continue
            value = region["value"]
            if value.get("rotation"):
                raise ValueError(f"Rotated box in {task['data']['file_name']}; draw boxes without rotation")
            if not value.get("rectanglelabels"):
                raise ValueError(f"Box without a class in {task['data']['file_name']}")
            width, height = region["original_width"] / 100, region["original_height"] / 100
            boxes.append({
                "id": region["id"], "label": value["rectanglelabels"][0],
                "bbox": [value["x"] * width, value["y"] * height, value["width"] * width, value["height"] * height],
            })
        audited[task["data"]["image_id"]] = boxes
    return audited


def jpeg_data_url(path: Path) -> str:
    """Embed the image in the task, so that Label Studio needs no file storage set-up."""
    from PIL import Image

    buffer = io.BytesIO()
    with Image.open(path) as picture:
        picture.convert("RGB").save(buffer, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def main() -> None:
    from traffic_vision.sample_uvh26 import image_path

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    detections = read_json(DETECTIONS)["detections"]
    tasks = [
        to_task(image, jpeg_data_url(image_path(image["file_name"])), raw_boxes(image["id"], detections))
        for image in audit_images()
    ]
    (output / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    (output / "labeling_config.xml").write_text(labeling_config(), encoding="utf-8")
    print(f"{len(tasks)} images, {sum(len(t['predictions'][0]['result']) for t in tasks)} raw boxes")


if __name__ == "__main__":
    main()
