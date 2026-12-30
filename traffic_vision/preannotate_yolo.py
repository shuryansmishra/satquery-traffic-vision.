"""Run COCO-pretrained YOLO11s on the sampled images and save its raw boxes.

Usage: python -m traffic_vision.preannotate_yolo   (needs requirements.txt; no GPU needed)
"""
from __future__ import annotations

import gzip
import json

from traffic_vision.common import CACHE, COCO_VEHICLES, DETECTIONS, SAMPLE_LABELS, read_json
from traffic_vision.sample_uvh26 import download, image_path

WEIGHTS = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt"
IMAGE_SIZE = 1280  # The frames are 1920 pixels wide, and many vehicles are small.
MIN_SCORE = 0.01  # Low, so that average precision can use the whole ranking.


def main() -> None:
    import ultralytics

    model = ultralytics.YOLO(download(WEIGHTS, CACHE / "yolo11s.pt"))
    wanted = [i for i, name in model.names.items() if name in COCO_VEHICLES + ("person",)]
    detections = []
    for image in read_json(SAMPLE_LABELS)["images"]:
        result = model.predict(
            image_path(image["file_name"]), imgsz=IMAGE_SIZE, conf=MIN_SCORE, classes=wanted, device="cpu", verbose=False
        )[0]
        for (x1, y1, x2, y2), score, cls in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
        ):
            detections.append({
                "image_id": image["id"], "label": model.names[int(cls)], "score": round(score, 4),
                "bbox": [round(v, 2) for v in (x1, y1, x2 - x1, y2 - y1)],
            })
    output = {
        "model": "YOLO11s, COCO-pretrained, not fine-tuned", "weights": WEIGHTS,
        "ultralytics": ultralytics.__version__, "image_size": IMAGE_SIZE, "min_score": MIN_SCORE,
        "detections": detections,
    }
    # mtime=0 keeps the file identical between runs.
    DETECTIONS.write_bytes(gzip.compress(json.dumps(output).encode("utf-8"), mtime=0))
    print(f"{len(detections)} detections")


if __name__ == "__main__":
    main()
