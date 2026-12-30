"""Rank suspicious labels, and test the ranking on labels with known, artificial mistakes.

The three checks follow the idea of ObjectLab (Tkachenko et al., arXiv:2309.00832): compare
labels with a detector that never saw them. ObjectLab scores whole images. This simplified
version scores single boxes, because a reviewer fixes boxes, and uses plain IoU and confidence.

Usage: python -m traffic_vision.label_checks
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Sequence

import numpy as np

from traffic_vision.common import (
    CONFIDENCE, DETECTIONS, FIGURES, PAPER_GROUPS, drop_overlapping, group_by_image, load_labels, pairwise_iou,
    read_json, save_metrics,
)

GROUPS = ("car", "bus", "truck")
KINDS = ("missing", "misplaced", "wrong_class")
MISTAKE_SHARE = 0.15  # 5% of labels for each kind of mistake.
RUNS = 20
SAME_OBJECT_IOU = 0.5
BUDGETS = (0.05, 0.10, 0.20, 0.30)


def rank_suspicious(labels: Sequence[Dict[str, Any]], detections: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Score everything a reviewer could check in one image; higher is more suspicious.

    ``labels`` have ``label`` set to car, bus, truck or another vehicle name. Other vehicles are never
    scored, but a detection on one of them is not reported as a missing label.
    With c the detector confidence and IoU the overlap with a label:
      wrong_class: highest c * IoU among other classes, times (1 - highest c * IoU for the same class)
      misplaced:   c * (1 - IoU) for the same-class detection that overlaps most
      missing:     c * (1 - highest IoU with any label), for each detection under IoU 0.5 with every label
    """
    ious = pairwise_iou([a["bbox"] for a in labels], [d["bbox"] for d in detections])
    scores = np.array([d["score"] for d in detections])
    classes = np.array([d["label"] for d in detections])
    candidates = []
    for index, label in enumerate(labels):
        if label["label"] not in GROUPS:
            continue
        wrong_class = misplaced = 0.0
        if len(detections):
            support = scores * ious[index]
            same = classes == label["label"]
            wrong_class = float(support[~same].max(initial=0.0) * (1.0 - support[same].max(initial=0.0)))
            if same.any():
                best = int(np.where(same, ious[index], -1.0).argmax())
                if ious[index, best] > 0:
                    misplaced = float(scores[best] * (1.0 - ious[index, best]))
        kind = "wrong_class" if wrong_class >= misplaced else "misplaced"
        candidates.append({"kind": kind, "score": max(wrong_class, misplaced), "label_index": index, "bbox": label["bbox"]})
    for index, detection in enumerate(detections):
        overlap = float(ious[:, index].max()) if len(labels) else 0.0
        if overlap >= SAME_OBJECT_IOU:
            continue
        candidates.append({
            "kind": "missing", "score": float(scores[index] * (1.0 - overlap)), "label_index": None,
            "bbox": detection["bbox"],
        })
    return candidates


def add_mistakes(labels: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    """Copy the labels with known mistakes in MISTAKE_SHARE of the car, bus and truck labels.

    Every returned label has ``mistake`` set to None or its kind. Labels with the "missing" mistake
    stay in the list so that they can be counted; hide them before checking.
    """
    result = [{**a, "mistake": None} for a in labels]
    eligible = [i for i, a in enumerate(labels) if a["label"] in GROUPS]
    per_kind = round(len(eligible) * MISTAKE_SHARE / len(KINDS))
    chosen = rng.sample(eligible, per_kind * len(KINDS))
    for position, index in enumerate(chosen):
        kind = KINDS[position % len(KINDS)]
        label = result[index]
        label["mistake"] = kind
        if kind == "misplaced":
            x, y, w, h = label["bbox"]
            # A shift of 25-50% of the box size in both directions leaves an IoU between 0.14 and 0.39.
            dx, dy = (rng.choice((-1, 1)) * rng.uniform(0.25, 0.5) for _ in range(2))
            label["bbox"] = [x + dx * w, y + dy * h, w, h]
        elif kind == "wrong_class":
            label["label"] = rng.choice([g for g in GROUPS if g != label["label"]])
    return result


def run_once(labels_by_image, detections_by_image, image_ids, seed: int) -> Dict[str, Any]:
    rng = random.Random(seed)
    flat = add_mistakes([a for i in image_ids for a in labels_by_image.get(i, [])], rng)
    noisy = group_by_image(flat)
    candidates = []
    for image_id in image_ids:
        here = noisy.get(image_id, [])
        visible = [a for a in here if a["mistake"] != "missing"]
        hidden = [a for a in here if a["mistake"] == "missing"]
        for candidate in rank_suspicious(visible, detections_by_image.get(image_id, [])):
            finds = None
            if candidate["label_index"] is not None:
                label = visible[candidate["label_index"]]
                finds = label["id"] if label["mistake"] else None
            elif hidden:
                overlaps = pairwise_iou([candidate["bbox"]], [a["bbox"] for a in hidden])[0]
                if overlaps.max() >= SAME_OBJECT_IOU:
                    finds = hidden[int(overlaps.argmax())]["id"]
            candidates.append((candidate["score"], finds))
    mistakes = {a["id"]: a["mistake"] for a in flat if a["mistake"]}

    def found_share(order) -> Dict[str, List[float]]:
        first_seen: Dict[int, int] = {}
        for rank, index in enumerate(order):
            if candidates[index][1] is not None:
                first_seen.setdefault(candidates[index][1], rank)
        output = {}
        for kind in ("all",) + KINDS:
            ids = [i for i, k in mistakes.items() if kind in ("all", k)]
            ranks = np.array([first_seen.get(i, np.inf) for i in ids])
            output[kind] = [float((ranks < share * len(candidates)).mean()) for share in np.linspace(0, 1, 101)]
        return output

    shuffled = list(range(len(candidates)))
    rng.shuffle(shuffled)
    # Shuffle before the stable sort, so that ties are in random order.
    ranked = sorted(shuffled, key=lambda i: -candidates[i][0])
    return {"ranked": found_share(ranked), "random": found_share(shuffled), "candidates": len(candidates), "mistakes": len(mistakes)}


def main() -> None:
    images, labels = load_labels()
    labels = [{**a, "label": PAPER_GROUPS.get(a["label"], a["label"])} for a in labels]
    detections = [d for d in read_json(DETECTIONS)["detections"] if d["label"] in GROUPS and d["score"] >= CONFIDENCE]
    detections_by_image = {i: drop_overlapping(group) for i, group in group_by_image(detections).items()}
    labels_by_image, image_ids = group_by_image(labels), [image["id"] for image in images]
    runs = [run_once(labels_by_image, detections_by_image, image_ids, seed) for seed in range(RUNS)]

    def curve(order: str, kind: str) -> np.ndarray:
        return np.array([run[order][kind] for run in runs])

    save_metrics("label_check_experiment", {
        "mistakes_are_artificial": True, "runs": RUNS, "classes": list(GROUPS),
        "eligible_labels": sum(a["label"] in GROUPS for a in labels),
        "mistakes_per_run": runs[0]["mistakes"],
        "boxes_to_review_per_run_mean": round(float(np.mean([run["candidates"] for run in runs])), 1),
        "share_of_mistakes_found": {
            order: {
                kind: {
                    f"review_{budget:.0%}": {
                        "mean": round(float(curve(order, kind)[:, round(budget * 100)].mean()), 3),
                        "sd_over_runs": round(float(curve(order, kind)[:, round(budget * 100)].std(ddof=1)), 3),
                    } for budget in BUDGETS
                } for kind in ("all",) + KINDS
            } for order in ("ranked", "random")
        },
        "share_reachable_by_full_review": {k: round(float(curve("ranked", k)[:, 100].mean()), 3) for k in ("all",) + KINDS},
    })
    plot_curves(curve)


def plot_curves(curve) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10})
    figure, axis = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
    x = np.arange(101)
    styles = [
        ("ranked", "misplaced", "Misplaced", "#0072B2", "--"), ("ranked", "wrong_class", "Wrong class", "#009E73", "-."),
        ("ranked", "missing", "Missing", "#D55E00", ":"), ("ranked", "all", "All mistakes, ranked", "black", "-"),
        ("random", "all", "All mistakes, random order", "#6B6B6B", (0, (1, 1))),
    ]
    for order, kind, name, color, dash in styles:
        values = curve(order, kind) * 100
        mean, spread = values.mean(axis=0), values.std(axis=0, ddof=1)
        axis.plot(x, mean, color=color, linestyle=dash, linewidth=2.4 if kind == "all" else 1.6, label=name)
        if kind == "all":
            axis.fill_between(x, mean - spread, mean + spread, color=color, alpha=0.15, linewidth=0)
    axis.set(xlabel="Share of boxes reviewed (%)", ylabel="Share of added mistakes found (%)", xlim=(0, 100), ylim=(0, 102))
    axis.grid(alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_title(f"Ranked review of artificial label mistakes (mean of {RUNS} runs, band = SD)", loc="left", fontsize=11)
    figure.legend(loc="outside lower center", ncols=3, frameon=False)
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / "label_check_curves.png", dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    main()
