"""Box parsing and the scene classifier's answers."""
import pytest

from engines.single_image_engine import SingleImageEngine
from models.schemas import ImageMeta, Modality


@pytest.fixture()
def image(tmp_path):
    from PIL import Image

    path = tmp_path / "scene.png"
    Image.new("RGB", (64, 64), (30, 60, 140)).save(path)
    return ImageMeta(file_id="x", path=str(path), modality=Modality.OPTICAL)


@pytest.mark.parametrize("answer", ["[0.1 0.2, 0.5 0.6]", "[0.1, 0.2, 0.5, 0.6]", "Box: [ 0.1,0.2 , 0.5,0.6 ]"])
def test_both_box_formats_are_read(image, answer):
    assert SingleImageEngine()._parse_qwen_output(answer, "find it", image, [])["bbox_pixel"] == [0.1, 0.2, 0.5, 0.6]


def test_answer_without_a_box_has_no_box(image):
    assert "bbox_pixel" not in SingleImageEngine()._parse_qwen_output("no", "find it", image, [])


def test_classifier_reports_its_own_scores(image):
    pytest.importorskip("torch")
    result = SingleImageEngine()._run_local_cnn("Is there any water?", image, [])
    top = max(result["raw_scores"], key=result["raw_scores"].get)
    assert result["land_cover_classes"][0] == top
    assert result["confidence"] == pytest.approx(result["raw_scores"][top], abs=0.006)
    assert "bbox_pixel" not in result
