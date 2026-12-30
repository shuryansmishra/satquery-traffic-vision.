"""Crop example vehicles for ANNOTATION_GUIDELINES.md from sampled images outside the audit set.

Usage: python -m traffic_vision.guideline_examples
"""
from __future__ import annotations

from traffic_vision.common import FIGURES, draw_boxes, group_by_image, load_labels
from traffic_vision.label_studio_io import FROM_UVH, audit_images
from traffic_vision.sample_uvh26 import image_path

# Chosen by eye: one clear example for each rule. (UVH-26 label id, caption)
EXAMPLES = [
    (30247, "1. Rider, pillion and vehicle: one box"),
    (137069, "2. Cargo three-wheeler: Auto-rickshaw"),
    (35279, "3. Small goods carrier: Light commercial"),
    (81026, "4. Tempo-traveller, not Bus"),
    (133988, "4. Mini-bus: Bus"),
    (283660, "5. Partly hidden: box the visible part"),
]


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images, labels = load_labels()
    reserved = {image["id"] for image in audit_images()}
    by_id, names = {a["id"]: a for a in labels}, {image["id"]: image["file_name"] for image in images}
    by_image = group_by_image(labels)
    figure, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for axis, (label_id, caption) in zip(axes.flat, EXAMPLES):
        label = by_id[label_id]
        if label["image_id"] in reserved:
            raise ValueError(f"Label {label_id} is in the audit set")
        x, y, w, h = label["bbox"]
        side = max(w, h) * 1.5
        left, top = x + w / 2 - side / 2, y + h / 2 - side / 2
        shown = [{**a, "label": FROM_UVH[a["label"]]} for a in by_image[label["image_id"]]]
        shown.sort(key=lambda a: a["id"] != label_id)
        draw_boxes(axis, plt.imread(image_path(names[label["image_id"]])), shown, {0})
        axis.set_xlim(max(left, 0), min(left + side, 1920))
        axis.set_ylim(min(top + side, 1080), max(top, 0))
        axis.set_title(caption, loc="left", fontsize=11)
    figure.savefig(FIGURES / "guideline_examples.png", dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    main()
