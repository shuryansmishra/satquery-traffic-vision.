/** Runs the detector away from the page's main thread, on the GPU (WebGPU) if possible, otherwise the CPU. */
import { letterbox, toTensorData, decode } from "./boxes.js";

// Some computers only emulate a GPU, which is slower than using the CPU directly.
const SLOW_GPU_MS = 700;

let ort;
let session;
let backend;
let canvas;
let context;

async function download(url) {
  const response = await fetch(url);
  // A single-page host answers a missing file with index.html, so check the type too.
  if (!response.ok || (response.headers.get("content-type") || "").includes("text/html")) {
    throw new Error(`The model file could not be downloaded (${response.status}).`);
  }
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    if (total) postMessage({ type: "progress", share: Math.min(1, loaded / total) });
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  return bytes;
}

async function infer(data, height, width) {
  const input = new ort.Tensor("float32", data, [1, 3, height, width]);
  const results = await session.run({ [session.inputNames[0]]: input });
  const output = results[session.outputNames[0]];
  return { data: await output.getData(), candidates: output.dims[2] };
}

async function load(url, forceCpu) {
  const model = await download(url);
  postMessage({ type: "starting" });
  const adapter = forceCpu ? null : await self.navigator.gpu?.requestAdapter().catch(() => null);
  if (adapter) {
    try {
      ort = await import("onnxruntime-web/webgpu");
      session = await ort.InferenceSession.create(model, { executionProviders: ["webgpu"] });
      const blank = () => infer(new Float32Array(3 * 384 * 640), 384, 640);
      await blank(); // The first run also compiles the shaders.
      const start = performance.now();
      await blank();
      const ms = performance.now() - start;
      if (ms > SLOW_GPU_MS) throw new Error(`the GPU took ${Math.round(ms)} ms a frame`);
      backend = "GPU";
    } catch (error) {
      console.warn("WebGPU failed; using the CPU instead.", error);
      session = null;
    }
  }
  if (!session) {
    ort = await import("onnxruntime-web/wasm");
    session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
    backend = "CPU";
  }
  postMessage({ type: "ready", backend });
}

async function detect(id, frame) {
  const start = performance.now();
  const { width, height } = frame;
  const box = letterbox(width, height);
  if (!canvas || canvas.width !== box.inputWidth || canvas.height !== box.inputHeight) {
    canvas = new OffscreenCanvas(box.inputWidth, box.inputHeight);
    context = canvas.getContext("2d", { willReadFrequently: true });
  }
  context.fillStyle = "rgb(114,114,114)";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(frame, box.left, box.top, box.w, box.h);
  const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
  const { data, candidates } = await infer(toTensorData(pixels), canvas.height, canvas.width);
  const detections = decode(data, candidates, box, width, height);
  postMessage({ type: "result", id, detections, frame, ms: performance.now() - start }, [frame]);
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data.url, data.forceCpu);
    else await detect(data.id, data.frame);
  } catch (error) {
    postMessage({ type: "error", id: data.id, message: error?.message || String(error) });
  }
};
