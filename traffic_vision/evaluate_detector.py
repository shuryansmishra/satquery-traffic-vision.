"""Compare raw YOLO boxes with the UVH-26 labels and save the results and a figure.

Usage: python -m traffic_vision.evaluate_detector
"""
from __future__ import annotations

import contextlib
import io
from collections import Counter
from typing import Any, Dict, List

import numpy as np

from traffic_vision.common import (
    COCO_VEHICLES, CONFIDENCE, DETECTIONS, FIGURES, MATCH_IOU, PAPER_GROUPS,
    draw_boxes, drop_overlapping, group_by_image, load_labels, match_boxes, pairwise_iou, read_json, save_metrics,
)

GROUPS = ("car", "bus", "truck")
BOOTSTRAP_SAMPLES = 2000
SEED = 42


def average_precision(images, labels, detections, ignore_other_vehicles: bool) -> Dict[str, Dict[str, float]]:
    """Standard COCO AP for car, bus and truck.

    COCO has no class for vehicles such as auto-rickshaws or light commercial vehicles.
    By default a detection on one of them counts as a false positive. With
    ``ignore_other_vehicles`` it is left out if it matches such a vehicle better than any car, bus or truck.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    category_ids = {name: n for n, name in enumerate(GROUPS, start=1)}
    kept = [d for d in detections if d["label"] in GROUPS]
    if ignore_other_vehicles:
        labels_by_image, filtered = group_by_image(labels), []
        for image_id, group in group_by_image(kept).items():
            here = labels_by_image.get(image_id, [])
            ious = pairwise_iou([d["bbox"] for d in group], [a["bbox"] for a in here])
            for detection, row in zip(group, ious):
                best = int(row.argmax()) if len(row) else -1
                on_other = best >= 0 and row[best] >= 0.5 and here[best]["label"] not in PAPER_GROUPS
                if not on_other:
                    filtered.append(detection)
        kept = filtered

    truth = {
        "info": {}, "images": images, "categories": [{"id": i, "name": n} for n, i in category_ids.items()],
        "annotations": [
            {**a, "category_id": category_ids[PAPER_GROUPS[a["label"]]]} for a in labels if a["label"] in PAPER_GROUPS
        ],
    }
    results = [
        {"image_id": d["image_id"], "category_id": category_ids[d["label"]], "bbox": d["bbox"], "score": d["score"]}
        for d in kept
    ]
    scores = {}
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = truth
        coco.createIndex()
        for name in GROUPS + ("mean",):
            evaluation = COCOeval(coco, coco.loadRes(results), "bbox")
            if name != "mean":
                evaluation.params.catIds = [category_ids[name]]
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
            scores[name] = {"ap50_95": round(float(evaluation.stats[0]), 3), "ap50": round(float(evaluation.stats[1]), 3)}
    return scores


def label_outcomes(labels, detections, match_iou: float = MATCH_IOU) -> List[Dict[str, Any]]:
    """For each labelled vehicle, record the class of the detection matched to it, or None if missed."""
    by_image = group_by_image(detections)
    outcomes = []
    for image_id, here in group_by_image(labels).items():
        found = by_image.get(image_id, [])
        matches = dict(match_boxes(pairwise_iou([a["bbox"] for a in here], [d["bbox"] for d in found]), match_iou))
        for index, label in enumerate(here):
            detected = found[matches[index]]["label"] if index in matches else None
            outcomes.append({"image_id": image_id, "label": label["label"], "detected": detected})
    return outcomes


def merge_riders(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extend each motorcycle or bicycle box over the people on it, as UVH-26 labels do.

    A person belongs to the overlapping two-wheeler with the highest IoU, provided the
    person's horizontal centre lies within it.
    """
    merged = []
    for group in group_by_image(detections).values():
        bikes = [dict(d) for d in group if d["label"] in ("motorcycle", "bicycle")]
        people = [d for d in group if d["label"] == "person"]
        merged += [d for d in group if d["label"] not in ("motorcycle", "bicycle", "person")]
        spans = [(b["bbox"][0], b["bbox"][0] + b["bbox"][2]) for b in bikes]
        ious = pairwise_iou([p["bbox"] for p in people], [b["bbox"] for b in bikes])
        for person, row in zip(people, ious):
            x, y, w, h = person["bbox"]
            owners = [j for j, (left, right) in enumerate(spans) if row[j] > 0 and left <= x + w / 2 <= right]
            if owners:
                bike = bikes[max(owners, key=lambda j: row[j])]
                bx, by, bw, bh = bike["bbox"]
                left, top = min(x, bx), min(y, by)
                bike["bbox"] = [left, top, max(x + w, bx + bw) - left, max(y + h, by + bh) - top]
        merged += bikes
    return merged


def missed_interval(outcomes, label: str) -> List[float]:
    """95% bootstrap interval for the missed share, resampling whole images."""
    per_image: Dict[int, List[int]] = {}
    for o in outcomes:
        if o["label"] == label:
            counts = per_image.setdefault(o["image_id"], [0, 0])
            counts[0] += o["detected"] is None
            counts[1] += 1
    counts = np.array(list(per_image.values()))
    draws = np.random.default_rng(SEED).integers(0, len(counts), (BOOTSTRAP_SAMPLES, len(counts)))
    totals = counts[draws].sum(axis=1)
    return [round(float(v), 3) for v in np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])]


def summarise(outcomes, label: str) -> Dict[str, Any]:
    detected = Counter(o["detected"] or "missed" for o in outcomes if o["label"] == label)
    total = sum(detected.values())
    return {
        "labels": total, "outcomes": dict(sorted(detected.items())),
        "missed_share": round(detected["missed"] / total, 3), "missed_share_95ci": missed_interval(outcomes, label),
    }


def main() -> None:
    images, labels = load_labels()
    saved = read_json(DETECTIONS)
    detections = saved["detections"]
    confident = [d for d in detections if d["score"] >= CONFIDENCE]
    vehicles = [
        d for group in group_by_image([d for d in confident if d["label"] in COCO_VEHICLES]).values()
        for d in drop_overlapping(group)
    ]
    people = [d for d in confident if d["label"] == "person"]
    outcomes = label_outcomes(labels, vehicles)
    with_riders = label_outcomes(labels, merge_riders(vehicles + people))

    looser = label_outcomes(labels, vehicles, 0.5)

    class_names = sorted({a["label"] for a in labels}, key=lambda n: -sum(a["label"] == n for a in labels))
    by_class = {name: summarise(outcomes, name) for name in class_names}
    save_metrics("detector", {
        "model": saved["model"], "image_size": saved["image_size"],
        "images": len(images), "labels": len(labels),
        "average_precision_other_vehicles_count_as_errors": average_precision(images, labels, detections, False),
        "average_precision_other_vehicles_ignored": average_precision(images, labels, detections, True),
        "confidence_threshold": CONFIDENCE, "match_iou": MATCH_IOU,
        "outcomes_by_class": by_class,
        "two_wheeler_raw_boxes": by_class["Two-wheeler"],
        "two_wheeler_with_rider_merged": summarise(with_riders, "Two-wheeler"),
        "missed_share_if_matched_at_iou_0.5": {
            name: summarise(looser, name)["missed_share"] for name in ("Three-wheeler", "Two-wheeler")
        },
    })
    plot_outcomes(by_class)
    plot_examples(images, labels, vehicles)


def plot_outcomes(by_class: Dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = list(COCO_VEHICLES) + ["missed"]
    share = np.array([[r["outcomes"].get(c, 0) / r["labels"] for c in columns] for r in by_class.values()]) * 100
    plt.rcParams.update({"font.size": 10})
    figure, axis = plt.subplots(figsize=(7.2, 6), layout="constrained")
    picture = axis.imshow(share, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (row, column), value in np.ndenumerate(share):
        axis.text(column, row, f"{value:.0f}", ha="center", va="center", color="white" if value > 55 else "black")
    axis.set_xticks(range(len(columns)), [c.capitalize() for c in columns])
    axis.set_yticks(range(len(by_class)), [f"{name} (n={r['labels']})" for name, r in by_class.items()])
    axis.set_xlabel("What pretrained YOLO11s called it")
    axis.set_ylabel("UVH-26 label")
    axis.set_title("COCO classes do not cover Indian vehicle types", loc="left", fontsize=11)
    figure.colorbar(picture, label="Share of labelled vehicles (%)", shrink=0.7)
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / "detector_outcomes.png", dpi=200)
    plt.close(figure)


def plot_examples(images, labels, vehicles) -> None:
    """Show two images side by side: YOLO's boxes and the UVH-26 labels.

    They are the sampled images with the most three-wheelers, leaving out those kept for the human audit.
    """
    import matplotlib.pyplot as plt

    from traffic_vision.label_studio_io import audit_images
    from traffic_vision.sample_uvh26 import image_path

    reserved = {image["id"] for image in audit_images()}
    labels_by_image, vehicles_by_image = group_by_image(labels), group_by_image(vehicles)
    chosen = sorted(
        (image for image in images if image["id"] not in reserved),
        key=lambda image: -sum(a["label"] == "Three-wheeler" for a in labels_by_image.get(image["id"], [])),
    )[:2]
    figure, axes = plt.subplots(2, 2, figsize=(13, 7.8), layout="constrained")
    for row, image in zip(axes, chosen):
        picture = plt.imread(image_path(image["file_name"]))
        here = labels_by_image[image["id"]]
        draw_boxes(row[0], picture, vehicles_by_image.get(image["id"], []))
        draw_boxes(row[1], picture, here, {i for i, a in enumerate(here) if a["label"] == "Three-wheeler"})
    axes[0, 0].set_title("Pretrained YOLO11s", loc="left")
    axes[0, 1].set_title("UVH-26 labels (dashed red: three-wheelers)", loc="left")
    figure.savefig(FIGURES / "yolo_vs_uvh26_examples.png", dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    main()
