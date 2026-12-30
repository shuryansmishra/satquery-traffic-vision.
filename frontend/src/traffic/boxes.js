/**
 * Pure helpers for the traffic detector: resizing, decoding, filtering, checks and COCO export.
 * Boxes are [x, y, width, height] in pixels of the analysed frame.
 */
export const CLASSES = [
  "Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck", "Three-wheeler", "Two-wheeler",
  "LCV", "Mini-bus", "Tempo-traveller", "Bicycle", "Van", "Others",
];

const GROUPS = {
  "Three-wheeler": "three", "Two-wheeler": "two", Bicycle: "two",
  Hatchback: "car", Sedan: "car", SUV: "car", MUV: "car", Van: "car",
};
export const groupOf = (label) => GROUPS[label] || "heavy";

export const LONG_SIDE = 640; // The size the model was trained at.
const STRIDE = 32;
export const MIN_SCORE = 0.1;
const NMS_IOU = 0.7;

/** Size and padding that fit a frame into the model's input without distorting it. */
export function letterbox(width, height, longSide = LONG_SIDE) {
  const scale = longSide / Math.max(width, height);
  const w = Math.round(width * scale);
  const h = Math.round(height * scale);
  const inputWidth = Math.ceil(w / STRIDE) * STRIDE;
  const inputHeight = Math.ceil(h / STRIDE) * STRIDE;
  return {
    scale, w, h, inputWidth, inputHeight,
    left: Math.floor((inputWidth - w) / 2), top: Math.floor((inputHeight - h) / 2),
  };
}

/** RGBA pixels to the planar 0-1 RGB layout the model expects. */
export function toTensorData(rgba) {
  const count = rgba.length / 4;
  const data = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    data[i] = rgba[i * 4] / 255;
    data[i + count] = rgba[i * 4 + 1] / 255;
    data[i + 2 * count] = rgba[i * 4 + 2] / 255;
  }
  return data;
}

export function iou(a, b) {
  const w = Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / (a[2] * a[3] + b[2] * b[3] - w * h);
}

/** Model output [1, 4 + classes, candidates] to boxes, after per-class non-maximum suppression. */
export function decode(output, candidates, box, frameWidth, frameHeight) {
  const found = [];
  for (let i = 0; i < candidates; i++) {
    let best = 0;
    let score = 0;
    for (let c = 0; c < CLASSES.length; c++) {
      const value = output[(4 + c) * candidates + i];
      if (value > score) { score = value; best = c; }
    }
    if (score < MIN_SCORE) continue;
    const cx = output[i];
    const cy = output[candidates + i];
    const w = output[2 * candidates + i];
    const h = output[3 * candidates + i];
    const x1 = Math.max(0, (cx - w / 2 - box.left) / box.scale);
    const y1 = Math.max(0, (cy - h / 2 - box.top) / box.scale);
    const x2 = Math.min(frameWidth, (cx + w / 2 - box.left) / box.scale);
    const y2 = Math.min(frameHeight, (cy + h / 2 - box.top) / box.scale);
    if (x2 > x1 && y2 > y1) found.push({ label: CLASSES[best], score, bbox: [x1, y1, x2 - x1, y2 - y1] });
  }
  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const d of found) {
    if (kept.every((k) => k.label !== d.label || iou(k.bbox, d.bbox) <= NMS_IOU)) kept.push(d);
  }
  return kept;
}

// The first two limits match qa_tools/qa_bbox_validator.py.
export const CHECKS = { conflictIou: 0.85, minArea: 0.001, unsureBelow: 0.4 };

/** Mark the boxes a person should look at. Nothing is changed or removed. */
export function addChecks(detections, frameWidth, frameHeight) {
  return detections.map((d, i) => {
    const issues = [];
    if (detections.some((o, j) => j !== i && o.label !== d.label && iou(o.bbox, d.bbox) > CHECKS.conflictIou)) {
      issues.push("conflict");
    }
    if (d.bbox[2] * d.bbox[3] < CHECKS.minArea * frameWidth * frameHeight) issues.push("tiny");
    if (d.score < CHECKS.unsureBelow) issues.push("unsure");
    return { ...d, issues };
  });
}

/** One frame as COCO JSON, ready to correct in an annotation tool. */
export function toCoco(detections, frameWidth, frameHeight, fileName) {
  const round = (v) => Math.round(v * 100) / 100;
  return {
    info: { description: "Machine-made boxes, not checked by a person" },
    images: [{ id: 1, file_name: fileName, width: frameWidth, height: frameHeight }],
    categories: CLASSES.map((name, i) => ({ id: i + 1, name })),
    annotations: detections.map((d, i) => ({
      id: i + 1, image_id: 1, category_id: CLASSES.indexOf(d.label) + 1,
      bbox: d.bbox.map(round), area: round(d.bbox[2] * d.bbox[3]), iscrowd: 0,
      score: Math.round(d.score * 1e4) / 1e4, qa_issues: d.issues || [],
    })),
  };
}
