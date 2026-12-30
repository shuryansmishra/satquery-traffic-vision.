"""Tests for traffic_vision. They need no images, model or network.

Run from the repository root: pytest tests/test_traffic_vision.py
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_vision import label_studio_io as studio  # noqa: E402
from traffic_vision.audit_diff import agreement, compare  # noqa: E402
from traffic_vision.common import (  # noqa: E402
    DETECTIONS, PAPER_GROUPS, drop_overlapping, load_labels, match_boxes, pairwise_iou, read_json,
)
from traffic_vision.evaluate_detector import average_precision, label_outcomes, merge_riders  # noqa: E402
from traffic_vision.label_checks import add_mistakes, rank_suspicious  # noqa: E402

IMAGE = {"id": 1, "file_name": "1.png", "width": 200, "height": 100}


def found(label, bbox, score=0.9):
    return {"image_id": 1, "label": label, "bbox": bbox, "score": score}


def test_pairwise_iou():
    assert pairwise_iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 10, 10], [50, 50, 5, 5]])[0] == pytest.approx([1, 1 / 3, 0])
    assert pairwise_iou([], [[0, 0, 1, 1]]).shape == (0, 1)


def test_matching_is_one_to_one_and_best_first():
    assert match_boxes(np.array([[0.7, 0.9], [0.65, 0.8]])) == [(0, 1), (1, 0)]
    assert match_boxes(np.array([[0.59]])) == []
    assert match_boxes(np.array([[0.60]])) == [(0, 0)]


def test_drop_overlapping_keeps_the_most_confident_class():
    kept = drop_overlapping([found("truck", [0, 0, 10, 10], 0.5), found("bus", [0, 0, 10, 10], 0.8), found("car", [50, 50, 10, 10], 0.3)])
    assert [d["label"] for d in kept] == ["bus", "car"]


def test_class_mapping_follows_the_paper():
    names = {category["name"] for category in read_json(ROOT / "traffic_vision/data/sample_labels.json")["categories"]}
    assert set(PAPER_GROUPS) < names
    assert not {"Three-wheeler", "Two-wheeler", "LCV", "Others"} & set(PAPER_GROUPS)
    assert set(studio.FROM_UVH) == names
    assert set(studio.FROM_UVH.values()) == set(studio.CLASSES)
    assert set(studio.FROM_COCO.values()) <= set(studio.CLASSES)


def test_label_outcomes_records_the_name_or_a_miss():
    labels = [{"image_id": 1, "label": "Three-wheeler", "bbox": [0, 0, 10, 10]}, {"image_id": 1, "label": "Car", "bbox": [50, 0, 10, 10]}]
    outcomes = label_outcomes(labels, [found("car", [0, 0, 10, 9])])
    assert [(o["label"], o["detected"]) for o in outcomes] == [("Three-wheeler", "car"), ("Car", None)]


def test_merge_riders_extends_the_right_two_wheeler():
    bikes = [found("motorcycle", [0, 20, 20, 20]), found("motorcycle", [60, 20, 20, 20])]
    people = [found("person", [5, 0, 10, 30]), found("person", [150, 0, 10, 30])]
    assert sorted(d["bbox"] for d in merge_riders(bikes + people)) == [[0, 0, 20, 40], [60, 20, 20, 20]]


def test_merge_riders_includes_the_pillion():
    people = [found("person", [2, 0, 8, 30]), found("person", [8, 5, 8, 30])]
    assert [d["bbox"] for d in merge_riders([found("motorcycle", [0, 20, 20, 20])] + people)] == [[0, 0, 20, 40]]


def test_average_precision_with_and_without_other_vehicles():
    labels = [
        {"id": 1, "image_id": 1, "label": "Sedan", "bbox": [0, 0, 40, 40], "area": 1600, "iscrowd": 0},
        {"id": 2, "image_id": 1, "label": "Three-wheeler", "bbox": [100, 0, 40, 40], "area": 1600, "iscrowd": 0},
    ]
    # The more confident box is on the auto-rickshaw, so counting it as an error halves precision.
    detections = [found("car", [100, 0, 40, 40], 0.9), found("car", [0, 0, 40, 40], 0.8)]
    assert average_precision([IMAGE], labels, detections, False)["car"]["ap50"] == 0.5
    assert average_precision([IMAGE], labels, detections, True)["car"]["ap50"] == 1.0


def top(labels, detections):
    return max(rank_suspicious(labels, detections), key=lambda c: c["score"])


def test_ranking_finds_each_kind_of_mistake():
    good = [found("car", [0, 0, 40, 40]), found("bus", [100, 0, 60, 60])]
    car, bus = {"label": "car", "bbox": [0, 0, 40, 40]}, {"label": "bus", "bbox": [100, 0, 60, 60]}
    assert max(c["score"] for c in rank_suspicious([car, bus], good)) == pytest.approx(0)
    assert top([car], good)["kind"] == "missing"
    renamed = top([car, {**bus, "label": "truck"}], good)
    assert (renamed["kind"], renamed["label_index"]) == ("wrong_class", 1)
    shifted = top([{**car, "bbox": [15, 15, 40, 40]}, bus], good)
    assert (shifted["kind"], shifted["label_index"]) == ("misplaced", 0)


def test_other_vehicles_are_not_scored_or_reported_missing():
    assert rank_suspicious([{"label": "Three-wheeler", "bbox": [0, 0, 40, 40]}], [found("car", [0, 0, 40, 40])]) == []


def test_added_mistakes_are_balanced_reproducible_and_leave_the_input_alone():
    labels = [{"id": i, "label": "car", "bbox": [i * 50, 0, 40, 40]} for i in range(100)]
    before = json.dumps(labels)
    noisy = add_mistakes(labels, random.Random(3))
    assert json.dumps(labels) == before
    assert noisy == add_mistakes(labels, random.Random(3))
    by_kind = {k: [a for a in noisy if a["mistake"] == k] for k in ("missing", "misplaced", "wrong_class")}
    assert {k: len(v) for k, v in by_kind.items()} == {"missing": 5, "misplaced": 5, "wrong_class": 5}
    assert all(a["label"] in ("bus", "truck") for a in by_kind["wrong_class"])
    for label in by_kind["misplaced"]:
        assert 0.14 < pairwise_iou([label["bbox"]], [labels[label["id"]]["bbox"]])[0, 0] < 0.4


def export(task, **changes):
    """What Label Studio exports after someone submits a task."""
    return [{"data": task["data"], "annotations": [{"was_cancelled": False, "result": task["predictions"][0]["result"], **changes}]}]


def test_label_studio_round_trip():
    boxes = [{"id": "a", "label": "Car", "bbox": [20, 10, 100, 40]}]
    task = studio.to_task(IMAGE, "image-url", boxes)
    value = task["predictions"][0]["result"][0]["value"]
    assert (value["x"], value["y"], value["width"], value["height"]) == (10, 10, 50, 40)
    (restored,) = studio.read_export(export(task))[1]
    assert (restored["id"], restored["label"]) == ("a", "Car")
    assert restored["bbox"] == pytest.approx([20, 10, 100, 40])


def test_export_skips_unsubmitted_tasks_and_rejects_bad_boxes():
    task = studio.to_task(IMAGE, "u", [{"id": "a", "label": "Car", "bbox": [0, 0, 10, 10]}])
    assert studio.read_export([{"data": task["data"], "annotations": []}]) == {}
    assert studio.read_export(export(task, was_cancelled=True)) == {}
    task["predictions"][0]["result"][0]["value"]["rotation"] = 15
    with pytest.raises(ValueError, match="Rotated"):
        studio.read_export(export(task))


def test_audit_package_does_not_reveal_the_reference():
    detections = read_json(DETECTIONS)["detections"]
    images = studio.audit_images()
    assert len(images) == studio.AUDIT_SIZE
    text = json.dumps([studio.to_task(i, "u", studio.raw_boxes(i["id"], detections)) for i in images])
    assert "Auto-rickshaw" not in text  # COCO models cannot produce this class.
    assert "UVH" not in text


def test_compare_counts_every_kind_of_change():
    raw = [
        {"id": "keep", "label": "Car", "bbox": [0, 0, 10, 10]}, {"id": "rename", "label": "Car", "bbox": [20, 0, 10, 10]},
        {"id": "stretch", "label": "Two-wheeler", "bbox": [40, 10, 10, 10]}, {"id": "drop", "label": "Bus", "bbox": [60, 0, 10, 10]},
        {"id": "redraw", "label": "Car", "bbox": [80, 0, 10, 10]},
    ]
    audited = [
        raw[0], {**raw[1], "label": "Auto-rickshaw"}, {**raw[2], "bbox": [40, 0, 10, 20]},
        {"id": "new", "label": "Car", "bbox": [80, 0, 10, 10]}, {"id": "found", "label": "Truck", "bbox": [120, 0, 10, 10]},
    ]
    result = compare(raw, audited)
    assert (result["removed"], result["added"], result["relabelled"]) == ([3], [4], [(1, 1)])
    assert sorted(result["ious"]) == pytest.approx([0.5, 1, 1, 1])


def test_agreement_needs_the_same_class():
    truth = {1: [{"label": "Car", "bbox": [0, 0, 10, 10]}, {"label": "Bus", "bbox": [50, 0, 10, 10]}]}
    boxes = {1: [{"label": "Car", "bbox": [0, 0, 10, 10]}, {"label": "Truck", "bbox": [50, 0, 10, 10]}]}
    assert agreement(boxes, truth) == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "boxes": 2}


def test_sample_is_consistent():
    images, labels = load_labels()
    ids = {image["id"] for image in images}
    assert len(images) == len(ids) == 200
    assert {a["image_id"] for a in labels} <= ids
    assert {d["image_id"] for d in read_json(DETECTIONS)["detections"]} <= ids


def test_readme_numbers_match_the_saved_metrics():
    readme = (ROOT / "traffic_vision/README.md").read_text(encoding="utf-8")
    metrics = read_json(ROOT / "traffic_vision/results/metrics_verified.json")
    detector, checks, structure = (metrics[k] for k in ("detector", "label_check_experiment", "label_structure_check"))
    auto, raw = detector["outcomes_by_class"]["Three-wheeler"], detector["two_wheeler_raw_boxes"]
    low, high = (round(100 * v) for v in auto["missed_share_95ci"])
    share = {name: round(100 * n / auto["labels"]) for name, n in auto["outcomes"].items()}
    small, total = structure["issue_counts"]["too_small"], structure["boxes"]
    missed = {name: round(100 * r["outcomes"]["missed"] / r["labels"]) for name, r in
              (("raw", raw), ("merged", detector["two_wheeler_with_rider_merged"]))}
    assert structure["flagged_boxes"] == small
    expected = [
        f"{detector['images']} validation images with {detector['labels']:,} labelled vehicles",
        f"Of {auto['labels']} labelled three-wheelers, {share['missed']}% were missed (95% interval {low}-{high}%), "
        f"{share['car']}% were called a car and {share['truck']}% a truck",
        f"missed {missed['raw']}% of {raw['labels']:,} two-wheelers", f"lowered that to {missed['merged']}%",
        f"all {total:,} validation labels", f"flag {small:,} ({small / total:.1%})",
        f"With IoU 0.50, {round(100 * detector['missed_share_if_matched_at_iou_0.5']['Three-wheeler'])}% of three-wheelers",
        f"({checks['mistakes_per_run']} of {checks['eligible_labels']})", f"mean of {checks['runs']} random runs",
    ]
    strict, lenient = (detector[f"average_precision_other_vehicles_{k}"] for k in ("count_as_errors", "ignored"))
    expected += [f"| {n.capitalize()} | {strict[n]['ap50_95']:.3f} | {lenient[n]['ap50_95']:.3f} |" for n in strict]
    trained, browser = metrics["iisc_trained_model"]["by_image_size"], metrics["browser_check"]

    def missed_cell(row):
        low, high = (round(100 * v) for v in row["missed_share_95ci"])
        return f"{100 * row['outcomes']['missed'] / row['labels']:.0f}% ({low}-{high}%)"

    for name in ("Three-wheeler", "Two-wheeler", "Truck", "Bus"):
        before, after = detector["outcomes_by_class"][name], trained["640"]["outcomes_by_class"][name]
        expected.append(f"| {name} | {before['labels']:,} | {missed_cell(before)} | {missed_cell(after)} |")
    small_ap, large_ap = (trained[s]["average_precision_car_bus_truck"]["mean"]["ap50_95"] for s in ("640", "1280"))
    expected += [
        f"{large_ap:.3f} against {small_ap:.3f}",
        f"named {trained['640']['outcomes_by_class']['Three-wheeler']['correct_class_share']:.0%} of all of them correctly",
        f"{browser['matched_at_iou_0.8']} of {browser['python_detections']} detections on {browser['images']} images",
    ]
    found_share = checks["share_of_mistakes_found"]
    expected += [
        f"| {b}% | {found_share['ranked']['all'][f'review_{b}%']['mean']:.0%} | {found_share['random']['all'][f'review_{b}%']['mean']:.0%} |"
        for b in (5, 10, 20, 30)
    ]
    detections = read_json(DETECTIONS)["detections"]
    boxes = sum(len(studio.raw_boxes(image["id"], detections)) for image in studio.audit_images())
    expected.append(f"{studio.AUDIT_SIZE} images with {boxes} raw YOLO boxes")
    assert [text for text in expected if text not in readme] == []
