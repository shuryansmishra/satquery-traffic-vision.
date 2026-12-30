"""Tests for the Streamlit app. Needs streamlit_app/requirements.txt; skipped without it."""
import io
import json
import sys
from pathlib import Path

import pytest

av = pytest.importorskip("av")
pytest.importorskip("onnxruntime")
testing = pytest.importorskip("streamlit.testing.v1")

APP = Path(__file__).resolve().parents[1] / "streamlit_app"
sys.path.insert(0, str(APP))

from PIL import Image  # noqa: E402

import detector as dt  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return dt.Detector()


@pytest.fixture(scope="module")
def result(model):
    return dt.analyse(dt.SAMPLE.read_bytes(), model, 0.25, 2, 6)


def make_video(size=(320, 240), seconds=2, fps=30):
    target = io.BytesIO()
    with av.open(target, "w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = *size, "yuv420p"
        for i in range(seconds * fps):
            out.mux(stream.encode(av.VideoFrame.from_image(Image.new("RGB", size, (i * 4 % 255, 90, 60)))))
        out.mux(stream.encode())
    return target.getvalue()


def test_frame_rate_and_time_limit():
    times = [at for at, _ in dt.read_frames(make_video(seconds=3), fps=5, max_seconds=2)]
    assert len(times) == 10
    assert times[0] == 0 and times[-1] < 2


def test_large_frames_are_reduced_to_even_sides():
    _, image = next(dt.read_frames(make_video(size=(1922, 1080)), 1, 1))
    assert max(image.size) <= dt.SHOWN_SIDE and not any(side % 2 for side in image.size)


def test_sample_gives_vehicles_and_a_playable_video(result):
    assert len(result.frames) == 12
    assert result.peak()["Three-wheeler"] >= 1
    with av.open(io.BytesIO(result.video)) as video:
        stream = video.streams.video[0]
        assert stream.codec_context.name == "h264" and stream.codec_context.pix_fmt == "yuv420p"
        assert sum(1 for _ in video.decode(stream)) == 12


def test_boxes_stay_inside_the_frame(result):
    width, height = result.size
    for _, found in result.frames:
        for d in found:
            assert 0 <= d.box[0] < d.box[2] <= width and 0 <= d.box[1] < d.box[3] <= height


def test_blank_video_has_no_vehicles(model):
    assert not dt.analyse(make_video(), model, 0.25, 2, 2).peak()


@pytest.mark.parametrize("junk", [b"", b"this is not a video" * 50])
def test_unreadable_files_give_a_handled_error(model, junk):
    with pytest.raises((ValueError, OSError)):
        dt.analyse(junk, model, 0.25, 2, 2)


def test_doubtful_boxes_are_marked():
    box = (100, 100, 300, 300)
    found = [dt.Detection("Bus", 0.9, box), dt.Detection("Truck", 0.8, box), dt.Detection("Sedan", 0.2, (0, 0, 5, 5)),
             dt.Detection("SUV", 0.9, (400, 400, 600, 600))]
    dt.add_checks(found, (1000, 1000))
    assert [bool(d.issues) for d in found] == [True, True, True, False]


def test_coco_export_is_consistent(result):
    coco = json.loads(json.dumps(result.coco("clip")))
    assert len(coco["images"]) == 12
    assert len(coco["annotations"]) == sum(len(found) for _, found in result.frames)
    assert {a["image_id"] for a in coco["annotations"]} <= {i["id"] for i in coco["images"]}


@pytest.mark.parametrize("page", ["pages_traffic.py", "pages_results.py", "pages_satquery.py"])
def test_pages_open_without_errors(page):
    assert not testing.AppTest.from_file(str(APP / page), default_timeout=60).run().exception
