"""Compare the raw YOLO boxes with the human-corrected ones, and both with the UVH-26 labels.

Usage: python -m traffic_vision.audit_diff label_studio_export.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from qa_tools.coco_exporter import to_coco, write_json
from qa_tools.qa_bbox_validator import BoxAnnotation, ImageInfo, validate_boxes
from traffic_vision.common import (
    DETECTIONS, FIGURES, MATCH_IOU, PACKAGE, draw_boxes, group_by_image, load_labels, match_boxes, pairwise_iou, read_json, save_metrics,
)
from traffic_vision.label_studio_io import AUDIT_SIZE, FROM_UVH, audit_images, raw_boxes, read_export


def compare(raw: List[Dict[str, Any]], audited: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Classify every change in one image.

    Label Studio keeps a box's id when it is edited, so boxes are paired by id first. The rest are
    paired by IoU, for a box that was deleted and drawn again.
    """
    audited_index = {box["id"]: j for j, box in enumerate(audited)}
    pairs = [(i, audited_index[box["id"]]) for i, box in enumerate(raw) if box["id"] in audited_index]
    left = sorted(set(range(len(raw))) - {i for i, _ in pairs})
    right = sorted(set(range(len(audited))) - {j for _, j in pairs})
    rest = match_boxes(pairwise_iou([raw[i]["bbox"] for i in left], [audited[j]["bbox"] for j in right]))
    pairs += [(left[i], right[j]) for i, j in rest]
    ious = pairwise_iou([b["bbox"] for b in raw], [b["bbox"] for b in audited])
    return {
        "removed": sorted(set(range(len(raw))) - {i for i, _ in pairs}),
        "added": sorted(set(range(len(audited))) - {j for _, j in pairs}),
        "relabelled": [(i, j) for i, j in pairs if raw[i]["label"] != audited[j]["label"]],
        "ious": [float(ious[i, j]) for i, j in pairs],
    }


def agreement(boxes: Dict[int, List[Dict[str, Any]]], reference: Dict[int, List[Dict[str, Any]]]) -> Dict[str, float]:
    """Precision, recall and F1 against the reference: same class, IoU of at least MATCH_IOU."""
    correct = total = expected = 0
    for image_id, here in boxes.items():
        truth = reference.get(image_id, [])
        ious = pairwise_iou([b["bbox"] for b in here], [t["bbox"] for t in truth])
        same = np.array([[b["label"] == t["label"] for t in truth] for b in here], dtype=float).reshape(ious.shape)
        correct += len(match_boxes(ious * same))
        total += len(here)
        expected += len(truth)
    precision, recall = correct / total if total else 0.0, correct / expected if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if correct else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3), "boxes": total}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path, help="JSON export from Label Studio")
    audited = read_export(read_json(parser.parse_args().export))
    images = [image for image in audit_images() if image["id"] in audited]
    if not images:
        raise SystemExit("The export has no submitted audit image.")
    detections = read_json(DETECTIONS)["detections"]
    raw = {image["id"]: raw_boxes(image["id"], detections) for image in images}
    audited = {image["id"]: audited[image["id"]] for image in images}
    reference = {
        image_id: [{"label": FROM_UVH[a["label"]], "bbox": a["bbox"]} for a in group]
        for image_id, group in group_by_image(load_labels()[1]).items()
    }

    changes = {image_id: compare(raw[image_id], audited[image_id]) for image_id in raw}
    corrections = Counter(
        f"{raw[i][a]['label']} -> {audited[i][b]['label']}" for i, c in changes.items() for a, b in c["relabelled"]
    )
    ious = [iou for c in changes.values() for iou in c["ious"]]
    save_metrics("human_audit", {
        "images_audited": len(images), "images_planned": AUDIT_SIZE,
        "raw_boxes": sum(map(len, raw.values())), "audited_boxes": sum(map(len, audited.values())),
        "false_positives_removed": sum(len(c["removed"]) for c in changes.values()),
        "missed_objects_recovered": sum(len(c["added"]) for c in changes.values()),
        "class_corrections": sum(corrections.values()), "class_correction_pairs": dict(corrections.most_common()),
        "mean_iou_shift": round(1 - float(np.mean(ious)), 3) if ious else None,
        "agreement_with_uvh26": {"raw": agreement(raw, reference), "audited": agreement(audited, reference)},
        "match_iou": MATCH_IOU,
    })

    infos = [
        ImageInfo(image_id=str(i["id"]), width=i["width"], height=i["height"], file_name=i["file_name"]) for i in images
    ]
    boxes = [
        BoxAnnotation(box_id=f"{image_id}:{b['id']}", image_id=str(image_id), label=b["label"], bbox=(y, x, y + h, x + w))
        for image_id, group in audited.items() for b in group for x, y, w, h in [b["bbox"]]
    ]
    report = validate_boxes(infos, boxes)
    coco, skipped = to_coco(infos, boxes, report)
    write_json(coco, PACKAGE / "results" / "audited_coco.json")
    print(f"Structure check of audited boxes: {report.issue_counts}; skipped in COCO: {len(skipped)}")
    plot_examples(images, raw, audited, changes)


def plot_examples(images, raw, audited, changes) -> None:
    """Show the three images with the most changes: raw boxes on the left, audited on the right."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from traffic_vision.sample_uvh26 import image_path

    def effort(image):
        change = changes[image["id"]]
        return len(change["removed"]) + len(change["added"]) + len(change["relabelled"])

    chosen = sorted(images, key=effort, reverse=True)[:3]
    figure, axes = plt.subplots(len(chosen), 2, figsize=(13, 3.9 * len(chosen)), layout="constrained", squeeze=False)
    for row, image in zip(axes, chosen):
        change = changes[image["id"]]
        wrong_raw = set(change["removed"]) | {i for i, _ in change["relabelled"]}
        new = set(change["added"]) | {j for _, j in change["relabelled"]}
        picture = plt.imread(image_path(image["file_name"]))
        draw_boxes(row[0], picture, raw[image["id"]], wrong_raw)
        draw_boxes(row[1], picture, audited[image["id"]], new)
    axes[0, 0].set_title("Raw pretrained YOLO11s (dashed red: wrong)", loc="left")
    axes[0, 1].set_title("After my audit (dashed red: added or renamed)", loc="left")
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / "raw_vs_audited_qa.png", dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    main()
