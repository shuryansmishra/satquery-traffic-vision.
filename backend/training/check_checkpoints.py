"""Check that SatQuery's saved models load and whether their answers depend on the picture.

This is a sanity check, not an accuracy test: the repository has no labelled satellite test set.
Usage, from backend/: python training/check_checkpoints.py   (needs the Git LFS files and requirements.txt)
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from engines.base import MOCK_CHANGE_CLASSES, MOCK_LAND_COVER_CLASSES  # noqa: E402
from models.vision_models import TinyDualEncoderFusion, TinySatCNN, TinySiameseChange  # noqa: E402


def load(model, name):
    model.load_state_dict(torch.load(BACKEND / "checkpoints" / name, map_location="cpu"), strict=True)
    return model.eval()


def prepare(array):
    """The same resizing and normalisation as the engines use."""
    tensor = torch.nn.functional.interpolate(torch.tensor(array, dtype=torch.float32)[None], size=(224, 224))
    return (tensor - tensor.mean()) / (tensor.std() + 1e-6)


def pictures():
    rng = np.random.default_rng(0)
    for path in sorted((BACKEND.parent / "demo_data").glob("optical*.tif")):
        with rasterio.open(path) as src:
            yield path.name, prepare(src.read([1, 2, 3]))
    for name, colour in {"blue": (20, 50, 140), "green": (30, 120, 30), "brown": (150, 110, 70), "grey": (130,) * 3}.items():
        yield name, prepare(rng.normal(0, 8, (3, 224, 224)) + np.array(colour)[:, None, None])
    yield "random noise", prepare(rng.uniform(0, 255, (3, 224, 224)))


def top(logits, names):
    scores = torch.softmax(logits, 1)[0]
    return {"class": names[int(scores.argmax())], "score": round(float(scores.max()), 3)}


@torch.no_grad()
def main():
    scene = load(TinySatCNN(len(MOCK_LAND_COVER_CLASSES)), "tinysat_cnn_best.pt")
    change = load(TinySiameseChange(len(MOCK_CHANGE_CLASSES)), "siamese_change_best.pt")
    fusion = load(TinyDualEncoderFusion(len(MOCK_LAND_COVER_CLASSES)), "optical_sar_fusion_best.pt")
    images = dict(pictures())
    names = list(images)
    report = {
        "note": "All three checkpoints load with every weight matched. Not an accuracy test.",
        "scene_classifier": {n: top(scene(x), MOCK_LAND_COVER_CLASSES) for n, x in images.items()},
        "change_model": {
            f"{a} -> {b}": top(change(images[a], images[b], ssim_score=1.0 if a == b else 0.3), MOCK_CHANGE_CLASSES)
            for a, b in [(names[0], names[0]), *zip(names, names[1:])]
        },
        "fusion_model": {n: top(fusion(x, x[:, :1]), MOCK_LAND_COVER_CLASSES) for n, x in images.items()},
    }
    for key in ("scene_classifier", "change_model", "fusion_model"):
        report[f"{key}_distinct_answers"] = len({r["class"] for r in report[key].values()})
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (BACKEND / "training" / "checkpoint_check.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
