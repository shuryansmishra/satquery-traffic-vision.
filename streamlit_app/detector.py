"""Vehicle detection for video: read frames, run YOLO11s through ONNX Runtime, check and draw the boxes.

The steps match frontend/src/traffic/boxes.js, so both apps give the same kind of result.
Licence: AGPL-3.0, like the rest of the YOLO code in this repository.
"""
from __future__ import annotations

import io
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

import av
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "frontend/public/models/uvh26-yolo11s.onnx"
SAMPLE = ROOT / "frontend/public/samples/uvh26-sample.mp4"

CLASSES = [
    "Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck", "Three-wheeler", "Two-wheeler",
    "LCV", "Mini-bus", "Tempo-traveller", "Bicycle", "Van", "Others",
]
GROUPS = {
    "Three-wheeler": "Auto-rickshaws", "Two-wheeler": "Two-wheelers", "Bicycle": "Two-wheelers",
    "Hatchback": "Cars and vans", "Sedan": "Cars and vans", "SUV": "Cars and vans", "MUV": "Cars and vans", "Van": "Cars and vans",
}
OTHER_GROUP = "Buses, trucks, others"
COLOURS = {
    "Auto-rickshaws": "#FF9F0A", "Two-wheelers": "#64B5FF",
    "Cars and vans": "#30D5A0", OTHER_GROUP: "#D59BFF",
}

LONG_SIDE = 640  # The size the model was trained at.
STRIDE = 32
NMS_IOU = 0.7
SHOWN_SIDE = 1280  # Longest side of the saved video.
# The first two limits match qa_tools/qa_bbox_validator.py.
CONFLICT_IOU, MIN_AREA, UNSURE_BELOW = 0.85, 0.001, 0.4


@dataclass
class Detection:
    label: str
    score: float
    box: Tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels of the frame
    issues: List[str] = field(default_factory=list)

    @property
    def group(self) -> str:
        return GROUPS.get(self.label, OTHER_GROUP)


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area - w * h)


def letterbox(image: Image.Image) -> Tuple[np.ndarray, float, int, int]:
    """Fit a frame into the model's input without distorting it."""
    scale = LONG_SIDE / max(image.size)
    w, h = (max(1, round(side * scale)) for side in image.size)
    input_w, input_h = (math.ceil(side / STRIDE) * STRIDE for side in (w, h))
    left, top = (input_w - w) // 2, (input_h - h) // 2
    canvas = Image.new("RGB", (input_w, input_h), (114, 114, 114))
    canvas.paste(image.resize((w, h), Image.Resampling.BILINEAR), (left, top))
    data = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    return np.ascontiguousarray(data), scale, left, top


def decode(output: np.ndarray, scale: float, left: int, top: int, size: Tuple[int, int], min_score: float) -> List[Detection]:
    """Model output [4 + classes, candidates] to boxes, after per-class non-maximum suppression."""
    scores = output[4:].max(axis=0)
    chosen = np.flatnonzero(scores >= min_score)
    chosen = chosen[np.argsort(-scores[chosen], kind="stable")]
    kept: List[Detection] = []
    for i in chosen:
        cx, cy, w, h = (float(v) for v in output[:4, i])
        box = (
            max(0.0, (cx - w / 2 - left) / scale), max(0.0, (cy - h / 2 - top) / scale),
            min(float(size[0]), (cx + w / 2 - left) / scale), min(float(size[1]), (cy + h / 2 - top) / scale),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        label = CLASSES[int(output[4:, i].argmax())]
        if all(k.label != label or iou(k.box, box) <= NMS_IOU for k in kept):
            kept.append(Detection(label, float(scores[i]), box))
    return kept


def add_checks(detections: List[Detection], size: Tuple[int, int]) -> None:
    """Mark the boxes a person should look at. Nothing is changed or removed."""
    for d in detections:
        d.issues = []
        if any(o is not d and o.label != d.label and iou(o.box, d.box) > CONFLICT_IOU for o in detections):
            d.issues.append("two names for one vehicle")
        if (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) < MIN_AREA * size[0] * size[1]:
            d.issues.append("very small")
        if d.score < UNSURE_BELOW:
            d.issues.append("low confidence")


class Detector:
    def __init__(self, model: Path = MODEL, threads: int = 2):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # Free hosts give about two cores, whatever the machine reports.
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, image: Image.Image, min_score: float) -> List[Detection]:
        data, scale, left, top = letterbox(image)
        output = self.session.run(None, {self.input_name: data})[0][0]
        detections = decode(output, scale, left, top, image.size, min_score)
        add_checks(detections, image.size)
        return detections


def draw(image: Image.Image, detections: List[Detection]) -> Image.Image:
    """Draw the boxes. Doubtful ones are dashed."""
    out = image.copy()
    pen = ImageDraw.Draw(out)
    unit = max(out.size) / 1280
    line = max(2, round(3 * unit))
    font = ImageFont.load_default(size=max(11, round(17 * unit)))
    for d in reversed(detections):
        colour = COLOURS[d.group]
        x1, y1, x2, y2 = d.box
        if d.issues:
            dash = max(5, round(9 * unit))
            for x in np.arange(x1, x2, 2 * dash):
                for y in (y1, y2):
                    pen.line([(x, y), (min(x + dash, x2), y)], fill=colour, width=line)
            for y in np.arange(y1, y2, 2 * dash):
                for x in (x1, x2):
                    pen.line([(x, y), (x, min(y + dash, y2))], fill=colour, width=line)
        else:
            pen.rectangle(d.box, outline=colour, width=line)
        text = f"{d.label} {d.score:.0%}"
        _, _, w, h = pen.textbbox((0, 0), text, font=font)
        x = max(0, min(x1, out.width - w - 6))
        y = y1 - h - 6 if y1 > h + 6 else y1
        pen.rectangle([x, y, x + w + 6, y + h + 6], fill=colour)
        pen.text((x + 3, y + 2), text, fill="#10151F", font=font)
    return out


def read_frames(video: bytes, fps: float, max_seconds: float) -> Iterator[Tuple[float, Image.Image]]:
    """Give (time, picture) at up to `fps` frames a second, turned upright and at most SHOWN_SIDE pixels long."""
    with av.open(io.BytesIO(video)) as container:
        if not container.streams.video:
            raise ValueError("This file has no video in it.")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        start, due = None, 0.0
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            start = frame.time if start is None else start
            seconds = frame.time - start
            if seconds >= max_seconds:
                return
            if seconds + 1e-3 < due:
                continue
            due = max(due + 1 / fps, seconds - 1 / fps)
            image = frame.to_image()
            if frame.rotation % 360:  # Phones often save the turn as a note instead of turning the pixels.
                image = image.rotate(frame.rotation, expand=True)
            scale = min(1.0, SHOWN_SIDE / max(image.size))
            size = tuple(max(2, int(side * scale) // 2 * 2) for side in image.size)  # H.264 needs even sides.
            yield seconds, image if size == image.size else image.resize(size, Image.Resampling.BILINEAR)


def video_seconds(video: bytes) -> Optional[float]:
    with av.open(io.BytesIO(video)) as container:
        return container.duration / av.time_base if container.duration else None


@dataclass
class Result:
    video: bytes
    size: Tuple[int, int]
    frames: List[Tuple[float, List[Detection]]]
    ms_per_frame: float

    def peak(self) -> Counter:
        """Most vehicles of each class seen in any one frame."""
        best: Counter = Counter()
        for _, detections in self.frames:
            best |= Counter(d.label for d in detections)
        return best

    def coco(self, name: str) -> dict:
        """Every analysed frame as COCO JSON, ready to correct in an annotation tool."""
        images, annotations = [], []
        for number, (seconds, detections) in enumerate(self.frames, 1):
            images.append({"id": number, "file_name": f"{name}_{seconds:07.2f}s.jpg", "width": self.size[0], "height": self.size[1]})
            for d in detections:
                x1, y1, x2, y2 = d.box
                annotations.append({
                    "id": len(annotations) + 1, "image_id": number, "category_id": CLASSES.index(d.label) + 1,
                    "bbox": [round(v, 2) for v in (x1, y1, x2 - x1, y2 - y1)], "area": round((x2 - x1) * (y2 - y1), 2),
                    "iscrowd": 0, "score": round(d.score, 4), "qa_issues": d.issues,
                })
        return {
            "info": {"description": "Machine-made boxes, not checked by a person"},
            "images": images, "annotations": annotations,
            "categories": [{"id": i, "name": c} for i, c in enumerate(CLASSES, 1)],
        }


def analyse(video: bytes, detector: Detector, min_score: float, fps: int, max_seconds: float,
            on_frame: Optional[Callable[[float, Image.Image, List[Detection]], None]] = None) -> Result:
    """Detect vehicles in a video and return it with the boxes drawn on (H.264 MP4, no sound)."""
    target, frames, spent, size = io.BytesIO(), [], 0.0, None
    with av.open(target, "w", format="mp4") as out:
        for seconds, image in read_frames(video, fps, max_seconds):
            if size is None:
                size = image.size
                stream = out.add_stream("libx264", rate=fps, options={"crf": "23", "preset": "veryfast"})
                stream.width, stream.height = size
                stream.pix_fmt = "yuv420p"
                stream.codec_context.time_base = Fraction(1, 1000)
            elif image.size != size:
                image = image.resize(size)
            began = time.perf_counter()
            detections = detector(image, min_score)
            spent += time.perf_counter() - began
            drawn = draw(image, detections)
            frame = av.VideoFrame.from_image(drawn)
            frame.pts, frame.time_base = round(seconds * 1000), Fraction(1, 1000)
            out.mux(stream.encode(frame))
            frames.append((seconds, detections))
            if on_frame:
                on_frame(seconds, drawn, detections)
        if size is None:
            raise ValueError("No frames could be read from this video.")
        out.mux(stream.encode())
    return Result(target.getvalue(), size, frames, 1000 * spent / len(frames))
