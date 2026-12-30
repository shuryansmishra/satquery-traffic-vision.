import test from "node:test";
import assert from "node:assert/strict";
import { CLASSES, addChecks, decode, iou, letterbox, toCoco, toTensorData } from "../src/traffic/boxes.js";

/** Build a raw model output from [cx, cy, w, h, class, score] rows. */
function rawOutput(rows) {
  const n = rows.length;
  const data = new Float32Array((4 + CLASSES.length) * n);
  rows.forEach(([cx, cy, w, h, label, score], i) => {
    [cx, cy, w, h].forEach((v, k) => { data[k * n + i] = v; });
    data[(4 + CLASSES.indexOf(label)) * n + i] = score;
  });
  return data;
}

test("a 16:9 frame is padded, not stretched", () => {
  assert.deepEqual(letterbox(1920, 1080), {
    scale: 1 / 3, w: 640, h: 360, inputWidth: 640, inputHeight: 384, left: 0, top: 12,
  });
  assert.equal(letterbox(1080, 1920).inputHeight, 640);
});

test("pixels become planar RGB", () => {
  assert.deepEqual([...toTensorData([255, 0, 0, 255, 0, 255, 0, 255])], [1, 0, 0, 1, 0, 0]);
});

test("decode undoes the padding and scale, and drops same-class overlaps", () => {
  const rows = [
    [100, 112, 60, 60, "Three-wheeler", 0.9],
    [101, 112, 60, 60, "Three-wheeler", 0.8],
    [101, 112, 60, 60, "Sedan", 0.7],
    [300, 200, 20, 20, "Bus", 0.05],
  ];
  const found = decode(rawOutput(rows), rows.length, letterbox(1920, 1080), 1920, 1080);
  assert.deepEqual(found.map((d) => d.label), ["Three-wheeler", "Sedan"]);
  found[0].bbox.forEach((v, i) => assert.ok(Math.abs(v - [210, 210, 180, 180][i]) < 1e-3));
});

test("boxes are clipped to the frame", () => {
  const rows = [[5, 14, 40, 40, "Truck", 0.9]];
  const [d] = decode(rawOutput(rows), 1, letterbox(1920, 1080), 1920, 1080);
  assert.equal(d.bbox[0], 0);
  assert.equal(d.bbox[1], 0);
});

test("checks mark conflicts, tiny boxes and low confidence", () => {
  const checked = addChecks([
    { label: "Van", score: 0.9, bbox: [0, 0, 100, 100] },
    { label: "LCV", score: 0.6, bbox: [2, 0, 100, 100] },
    { label: "Bus", score: 0.3, bbox: [500, 500, 10, 10] },
    { label: "Truck", score: 0.9, bbox: [300, 300, 200, 100] },
  ], 1000, 1000);
  assert.deepEqual(checked.map((d) => d.issues), [["conflict"], ["conflict"], ["tiny", "unsure"], []]);
});

test("IoU and COCO export", () => {
  assert.equal(iou([0, 0, 10, 10], [5, 0, 10, 10]), 1 / 3);
  const coco = toCoco([{ label: "Bicycle", score: 0.5, bbox: [1.234, 2, 3, 4], issues: ["tiny"] }], 640, 360, "f.png");
  assert.equal(coco.categories.length, 14);
  assert.deepEqual(coco.annotations[0], {
    id: 1, image_id: 1, category_id: 12, bbox: [1.23, 2, 3, 4], area: 12, iscrowd: 0, score: 0.5, qa_issues: ["tiny"],
  });
});
