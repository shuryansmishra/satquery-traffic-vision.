"""Run IISc's published YOLO11s, trained on UVH-26, on the same 200 images and compare it with the COCO model.

Usage: python -m traffic_vision.compare_trained_model   (run evaluate_detector first; no GPU needed)

IISc trained this model, not this project. The comparison shows how much Indian training data changes the result.
"""
from __future__ import annotations

import gzip
import json
import time
from typing import Any, Dict, List

from traffic_vision.common import (
    CACHE, CONFIDENCE, DATA, MATCH_IOU, PAPER_GROUPS, drop_overlapping, group_by_image, load_labels, read_json, save_metrics,
)
from traffic_vision.evaluate_detector import average_precision, label_outcomes, summarise
from traffic_vision.sample_uvh26 import download, image_path

REVISION = "4a22412775adb6f97f22735647afee976b4638a0"
WEIGHTS = (
    f"https://huggingface.co/iisc-aim/UVH-26/resolve/{REVISION}/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt"
)
IMAGE_SIZES = (640, 1280)  # It was trained at 640; the COCO model was run at 1280.
DETECTIONS = DATA / "uvh26_yolo11s_detections.json.gz"
MIN_SCORE = 0.01
DISPLAY_NAMES = {"tempo-traveller": "Tempo-traveller", "bicycle": "Bicycle"}


def class_name(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


def predict() -> Dict[str, List[Dict[str, Any]]]:
    import ultralytics

    model = ultralytics.YOLO(download(WEIGHTS, CACHE / "uvh26_yolo11s.pt"))
    found: Dict[str, List[Dict[str, Any]]] = {}
    for size in IMAGE_SIZES:
        start, boxes = time.time(), []
        for image in read_json(DATA / "sample_labels.json")["images"]:
            result = model.predict(image_path(image["file_name"]), imgsz=size, conf=MIN_SCORE, device="cpu", verbose=False)[0]
            for (x1, y1, x2, y2), score, cls in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
            ):
                boxes.append({
                    "image_id": image["id"], "label": class_name(model.names[int(cls)]), "score": round(score, 4),
                    "bbox": [round(v, 2) for v in (x1, y1, x2 - x1, y2 - y1)],
                })
        found[str(size)] = boxes
        print(f"{size}: {len(boxes)} detections in {time.time() - start:.0f} s")
    DETECTIONS.write_bytes(gzip.compress(json.dumps(found).encode("utf-8"), mtime=0))
    return found


def confident_boxes(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        d for group in group_by_image([d for d in detections if d["score"] >= CONFIDENCE]).values()
        for d in drop_overlapping(group)
    ]


def evaluate(images, labels, detections) -> Dict[str, Any]:
    confident = confident_boxes(detections)
    outcomes = label_outcomes(labels, confident)
    matched = [o for o in outcomes if o["detected"]]
    named_right = sum(o["label"] == o["detected"] for o in matched)
    classes = {}
    for name in sorted({a["label"] for a in labels}):
        row = summarise(outcomes, name)
        classes[name] = {**row, "correct_class_share": round(row["outcomes"].get(name, 0) / row["labels"], 3)}
    grouped = [{**d, "label": PAPER_GROUPS[d["label"]]} for d in detections if d["label"] in PAPER_GROUPS]
    return {
        "found_share": round(len(matched) / len(labels), 3),
        "right_class_share_of_found": round(named_right / len(matched), 3),
        "box_precision": round(len(matched) / len(confident), 3),
        "average_precision_car_bus_truck": average_precision(images, labels, grouped, False),
        "outcomes_by_class": classes,
    }


def main() -> None:
    images, labels = load_labels()
    found = read_json(DETECTIONS) if DETECTIONS.exists() else predict()
    save_metrics("iisc_trained_model", {
        "model": "YOLO11s trained on UVH-26 by IISc (iisc-aim/UVH-26, majority-voting labels)",
        "revision": REVISION, "images": len(images), "labels": len(labels),
        "confidence_threshold": CONFIDENCE, "match_iou": MATCH_IOU,
        "caveat": "Trained by IISc on the same cameras as these images; the validation images may have guided their choice of epoch.",
        "by_image_size": {size: evaluate(images, labels, boxes) for size, boxes in found.items()},
    })


if __name__ == "__main__":
    main()
