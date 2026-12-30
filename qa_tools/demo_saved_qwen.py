"""Run the QA tools on the 10 Qwen answers saved in the preprocessing notebook.

No model runs here. The notebook asked pretrained Qwen2.5-VL-7B for normalized
``[x1 y1, x2 y2]`` boxes on satellite patches and printed the first 10 raw answers.

Usage, from the repository root:  python -m qa_tools.demo_saved_qwen
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from qa_tools.coco_exporter import to_coco, write_json
from qa_tools.qa_bbox_validator import BoxAnnotation, ImageInfo, validate_boxes, xyxy_to_yxyx

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "SatQuery_Preprocessing (5).ipynb"
PATCH_SIZE = 120  # The notebook prints "Image size: (120, 120)" for a rendered patch.
SAMPLE = re.compile(
    r"Sample (?P<n>\d+)\nQUESTION:\n(?P<question>.*?)\n\nGROUND TRUTH:\n(?P<truth>.*?)\n\nQWEN:\n(?P<qwen>.*?)\n\nGT PARSED:",
    re.DOTALL,
)


def read_saved_answers(notebook: Path) -> List[Dict[str, Any]]:
    """Return the samples printed by the last cell that shows raw bounding-box answers."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for index in range(len(cells) - 1, -1, -1):
        text = "".join("".join(output.get("text", [])) for output in cells[index].get("outputs", []))
        samples = [match.groupdict() for match in SAMPLE.finditer(text)]
        if samples:
            return [{**sample, "cell": index} for sample in samples]
    raise ValueError(f"No saved bounding-box answers in {notebook}")


def parse_numbers(text: str) -> List[float]:
    return [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", text)]


def run(notebook: Path = NOTEBOOK) -> Dict[str, Dict[str, Any]]:
    samples = read_saved_answers(notebook)
    images, predictions, references, no_box = [], [], [], []
    for sample in samples:
        image_id = f"saved_sample_{int(sample['n']):02d}"
        named_class = re.search(r"<ref>(.*?)</ref>", sample["question"])
        label = named_class.group(1) if named_class else "land cover instance"
        images.append(ImageInfo(image_id=image_id, width=PATCH_SIZE, height=PATCH_SIZE))
        for kind, text, target in (("qwen", sample["qwen"], predictions), ("reference", sample["truth"], references)):
            numbers = parse_numbers(text)
            if len(numbers) != 4:
                no_box.append({"image_id": image_id, "source": kind, "raw_answer": text})
                continue
            target.append(
                BoxAnnotation(
                    box_id=f"{image_id}_{kind}",
                    image_id=image_id,
                    label=label,
                    bbox=xyxy_to_yxyx(numbers),
                    units="normalized",
                )
            )

    report = validate_boxes(images, predictions)
    coco, skipped = to_coco(images, predictions, report)
    qa = {
        "source": {
            "notebook": notebook.name,
            "cell_index": samples[0]["cell"],
            "model": "Qwen/Qwen2.5-VL-7B-Instruct (pretrained, 4-bit, not fine-tuned)",
            "note": "Satellite patches, first 10 of 40 validation samples. The model gave no confidence scores.",
        },
        "answers": len(samples),
        "answers_without_a_box": [entry for entry in no_box if entry["source"] == "qwen"],
        "predictions": report.model_dump(mode="json"),
        "exported_to_coco": len(coco["annotations"]),
        "skipped_in_coco": skipped,
        "reference_boxes": validate_boxes(images, references).model_dump(mode="json"),
    }
    return {"qwen_saved_qa.json": qa, "qwen_saved_coco.json": coco}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results = run()
    for name, data in results.items():
        write_json(data, output_dir / name)
    qa = results["qwen_saved_qa.json"]
    print(f"Saved answers read:     {qa['answers']}")
    print(f"Answers without a box:  {len(qa['answers_without_a_box'])}")
    print(f"Boxes checked:          {qa['predictions']['total_boxes']}")
    print(f"Boxes flagged:          {qa['predictions']['flagged_boxes']} {qa['predictions']['issue_counts']}")
    print(f"Boxes exported to COCO: {qa['exported_to_coco']}")
    print(f"Reference boxes flagged: {qa['reference_boxes']['flagged_boxes']} of {qa['reference_boxes']['total_boxes']}")


if __name__ == "__main__":
    main()
