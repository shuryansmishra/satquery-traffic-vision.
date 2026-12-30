"""Tests for qa_tools. Run from the repository root: pytest tests/test_qa_bbox_validator.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qa_tools import demo_saved_qwen  # noqa: E402
from qa_tools.coco_exporter import to_coco, write_json  # noqa: E402
from qa_tools.qa_bbox_validator import (  # noqa: E402
    BoxAnnotation,
    ImageInfo,
    IssueCode,
    QAConfig,
    iou_matrix,
    validate_boxes,
    xyxy_to_yxyx,
)

# Not square, so that swapping x and y breaks a test.
IMAGE = ImageInfo(image_id="img", width=200, height=100)


def box(box_id, bbox, label="car", **kwargs):
    return BoxAnnotation(box_id=box_id, image_id="img", label=label, bbox=bbox, **kwargs)


def codes(*boxes, config=None):
    report = validate_boxes([IMAGE], boxes, config)
    return {b.box_id: report.codes_for(b.box_id) for b in boxes}


def test_clean_box_has_no_issues():
    assert codes(box("a", (10, 20, 50, 120), score=0.9)) == {"a": []}


@pytest.mark.parametrize("bbox", [(0, 0, 100, 200), (0, 150, 50, 200)])
def test_box_touching_the_edge_is_in_bounds(bbox):
    assert codes(box("a", bbox)) == {"a": []}


@pytest.mark.parametrize("bbox", [(-1, 0, 50, 50), (0, -1, 50, 50), (0, 0, 101, 50), (0, 0, 50, 201)])
def test_each_side_out_of_bounds(bbox):
    assert codes(box("a", bbox)) == {"a": [IssueCode.OUT_OF_BOUNDS]}


def test_pixel_values_declared_as_normalized_are_out_of_bounds():
    assert codes(box("a", (0, 0, 476, 476), units="normalized")) == {"a": [IssueCode.OUT_OF_BOUNDS]}


@pytest.mark.parametrize("bbox", [(50, 10, 10, 50), (10, 50, 50, 10), (10, 10, 10, 50), (10, 10, 50, 10)])
def test_inverted_or_zero_size(bbox):
    assert codes(box("a", bbox)) == {"a": [IssueCode.INVERTED]}


def test_small_box_threshold_is_exclusive():
    # 0.1% of 200 x 100 is 20 square pixels.
    result = codes(box("at", (0, 0, 4, 5)), box("under", (50, 50, 54, 54.9)))
    assert result == {"at": [], "under": [IssueCode.TOO_SMALL]}


def test_small_box_threshold_is_configurable():
    small = box("a", (0, 0, 4, 4))
    assert codes(small, config=QAConfig(min_area_fraction=0.0)) == {"a": []}


def test_duplicate_flags_the_lower_score():
    result = codes(box("low", (0, 0, 50, 100), score=0.5), box("high", (0, 0, 50, 99), score=0.9))
    assert result == {"low": [IssueCode.DUPLICATE], "high": []}


def test_duplicate_without_scores_flags_the_later_box():
    report = validate_boxes([IMAGE], [box("first", (0, 0, 50, 100)), box("second", (0, 0, 50, 100))])
    assert [(i.box_id, i.related_box_id) for i in report.issues] == [("second", "first")]


def test_duplicate_threshold_is_exclusive():
    # The boxes share one corner, so IoU is the ratio of widths: exactly 0.85.
    pair = [box("a", (0, 0, 50, 100)), box("b", (0, 0, 50, 85))]
    assert codes(*pair) == {"a": [], "b": []}
    assert codes(*pair, config=QAConfig(duplicate_iou=0.84)) == {"a": [], "b": [IssueCode.DUPLICATE]}


def test_same_place_different_class_is_a_conflict():
    result = codes(box("a", (0, 0, 50, 100), label="car"), box("b", (0, 0, 50, 100), label="auto-rickshaw"))
    assert result == {"a": [IssueCode.CLASS_CONFLICT], "b": [IssueCode.CLASS_CONFLICT]}


def test_same_box_in_two_images_is_not_a_duplicate():
    images = [IMAGE, ImageInfo(image_id="other", width=200, height=100)]
    second = BoxAnnotation(box_id="b", image_id="other", label="car", bbox=(0, 0, 50, 100))
    assert validate_boxes(images, [box("a", (0, 0, 50, 100)), second]).issues == []


def test_duplicate_across_units():
    pixel = box("pixel", (0, 0, 50, 100))
    normalized = box("normalized", (0, 0, 0.5, 0.5), units="normalized")
    assert codes(pixel, normalized)["normalized"] == [IssueCode.DUPLICATE]


def test_confidence_threshold_is_exclusive_and_optional():
    boxes = [
        box("at", (0, 0, 20, 20), score=0.25),
        box("under", (30, 30, 50, 50), score=0.24),
        box("none", (60, 60, 80, 80)),
    ]
    assert codes(*boxes) == {"at": [], "under": [IssueCode.LOW_CONFIDENCE], "none": []}
    assert codes(*boxes, config=QAConfig(min_confidence=0.0))["under"] == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_coordinates_are_rejected(bad):
    with pytest.raises(ValidationError):
        box("a", (0, 0, bad, 10))


def test_score_outside_zero_to_one_is_rejected():
    with pytest.raises(ValidationError):
        box("a", (0, 0, 10, 10), score=1.2)


def test_unknown_image_and_repeated_box_id_raise():
    with pytest.raises(ValueError, match="unknown image_id"):
        validate_boxes([], [box("a", (0, 0, 10, 10))])
    with pytest.raises(ValueError, match="Repeated box_id"):
        validate_boxes([IMAGE], [box("a", (0, 0, 10, 10)), box("a", (0, 0, 10, 10))])


def test_empty_input():
    report = validate_boxes([IMAGE], [])
    assert (report.total_boxes, report.flagged_boxes, report.issues) == (0, 0, [])
    assert set(report.issue_counts.values()) == {0}
    assert iou_matrix(np.empty((0, 4))).shape == (0, 0)


def test_iou_matrix_known_values():
    ious = iou_matrix(np.array([[0, 0, 2, 2], [1, 1, 3, 3], [5, 5, 6, 6]]))
    assert ious == pytest.approx(np.array([[1, 1 / 7, 0], [1 / 7, 1, 0], [0, 0, 1]]))


def test_xyxy_to_yxyx():
    assert xyxy_to_yxyx([1, 2, 3, 4]) == (2, 1, 4, 3)


def test_coco_structure_and_box_format(tmp_path):
    boxes = [
        box("a", (10, 20, 50, 120), label="truck", score=0.9),
        box("b", (0.1, 0.1, 0.5, 0.6), label="car", units="normalized"),
        box("bad", (0, 0, 500, 50), label="car"),
    ]
    coco, skipped = to_coco([IMAGE], boxes, validate_boxes([IMAGE], boxes))
    assert coco["images"] == [{"id": 1, "file_name": "img", "width": 200, "height": 100}]
    assert coco["categories"] == [{"id": 1, "name": "car"}, {"id": 2, "name": "truck"}]
    first, second = coco["annotations"]
    assert first == {
        "id": 1, "image_id": 1, "category_id": 2, "bbox": [20, 10, 100, 40],
        "area": 4000, "iscrowd": 0, "segmentation": [], "score": 0.9,
    }
    assert second["bbox"] == pytest.approx([20, 10, 100, 40])
    assert "score" not in second
    assert skipped == [{"box_id": "bad", "image_id": "img", "reasons": ["out_of_bounds"]}]

    write_json(coco, tmp_path / "coco.json")
    assert json.loads((tmp_path / "coco.json").read_text()) == coco


def test_coco_drop_codes():
    boxes = [box("a", (0, 0, 50, 100)), box("b", (0, 0, 50, 100)), box("bad", (50, 10, 10, 50))]
    report = validate_boxes([IMAGE], boxes)
    default, _ = to_coco([IMAGE], boxes, report)
    strict, _ = to_coco([IMAGE], boxes, report, drop_codes={IssueCode.DUPLICATE})
    assert (len(default["annotations"]), len(strict["annotations"])) == (2, 1)


def test_committed_demo_results_match_a_fresh_run():
    for name, data in demo_saved_qwen.run().items():
        assert json.loads((ROOT / "qa_tools" / "results" / name).read_text(encoding="utf-8")) == data
