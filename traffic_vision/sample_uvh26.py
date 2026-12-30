"""Download a fixed random sample of UVH-26 validation images and check every validation box.

Usage: python -m traffic_vision.sample_uvh26
"""
from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from qa_tools.qa_bbox_validator import BoxAnnotation, ImageInfo, validate_boxes
from traffic_vision.common import CACHE, SAMPLE_LABELS, read_json, save_metrics

REVISION = "59f82c57821e8a54dc40bc1f42e83909dbad0b70"
DATASET = "iisc-aim/UVH-26"
FILES = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
LISTING = f"https://huggingface.co/api/datasets/{DATASET}/revision/{REVISION}"
LABEL_FILE = "UVH-26-Val/UVH-26-MV-Val.json"
SAMPLE_SIZE = 200
SEED = 42


def fetch(url: str, attempts: int = 8) -> bytes:
    """Download a URL. When the server limits requests, wait for as long as it asks."""
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == attempts - 1:
                raise
            reset = re.search(r"t=(\d+)", error.headers.get("RateLimit", ""))
            time.sleep(int(reset.group(1)) + 1 if reset else 30)
    raise AssertionError("unreachable")


def download(url: str, target: Path) -> Path:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(fetch(url))
        partial.rename(target)
    return target


def image_path(file_name: str) -> Path:
    return CACHE / "images" / file_name


def check_all_labels(data: dict) -> dict:
    """Run the box validator on every label in the validation split."""
    names = {category["id"]: category["name"] for category in data["categories"]}
    images = [ImageInfo(image_id=str(i["id"]), width=i["width"], height=i["height"]) for i in data["images"]]
    boxes = []
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        boxes.append(
            BoxAnnotation(
                box_id=str(a["id"]), image_id=str(a["image_id"]), label=names[a["category_id"]],
                bbox=(y, x, y + h, x + w),
            )
        )
    report = validate_boxes(images, boxes)
    return {
        "dataset": DATASET, "revision": REVISION, "label_file": LABEL_FILE,
        "images": len(images), "boxes": len(boxes),
        "flagged_boxes": report.flagged_boxes, "issue_counts": report.issue_counts,
        "class_counts": dict(Counter(box.label for box in boxes).most_common()),
        "thresholds": report.config.model_dump(),
    }


def main() -> None:
    labels_path = download(f"{FILES}/{LABEL_FILE}", CACHE / "UVH-26-MV-Val.json")
    data = read_json(labels_path)
    save_metrics("label_structure_check", check_all_labels(data))

    if SAMPLE_LABELS.exists():
        sample = read_json(SAMPLE_LABELS)
    else:
        listing = json.loads(fetch(LISTING))
        paths = {Path(s["rfilename"]).name: s["rfilename"] for s in listing["siblings"] if "Val/data" in s["rfilename"]}
        images = sorted(data["images"], key=lambda image: image["file_name"])
        chosen = sorted(random.Random(SEED).sample(images, SAMPLE_SIZE), key=lambda image: image["file_name"])
        ids = {image["id"] for image in chosen}
        sample = {
            "info": {
                "source": f"https://huggingface.co/datasets/{DATASET}", "revision": REVISION,
                "license": "CC BY 4.0", "citation": "arXiv:2511.02563",
                "changes": f"Random sample of {SAMPLE_SIZE} images (seed {SEED}) from {LABEL_FILE}",
            },
            "images": [
                {k: image[k] for k in ("id", "file_name", "width", "height")} | {"path": paths[image["file_name"]]}
                for image in chosen
            ],
            "annotations": [
                {k: a[k] for k in ("id", "image_id", "category_id", "bbox", "area", "iscrowd")}
                for a in data["annotations"] if a["image_id"] in ids
            ],
            "categories": data["categories"],
        }
        SAMPLE_LABELS.parent.mkdir(parents=True, exist_ok=True)
        SAMPLE_LABELS.write_text(json.dumps(sample) + "\n", encoding="utf-8")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: download(f"{FILES}/{i['path']}", image_path(i["file_name"])), sample["images"]))
    print(f"{len(sample['images'])} images, {len(sample['annotations'])} labels")


if __name__ == "__main__":
    main()
